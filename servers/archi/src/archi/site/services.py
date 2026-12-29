"""Clients for the public services that site models are built from.

GUGiK (Polish Head Office of Geodesy and Cartography), all free for any use:
- ULDK: parcel outlines by parcel id or by point
- UUG: address to coordinates
- NMT point service: terrain heights (1 m elevation model), sampled as a grid
- 3D buildings: LoD1 CityGML per county, cached after the first download

- BDOT10k topographic database: carriageways with measured widths and greenery (see greenery.py), per county;
  only the layers used are downloaded
- EGiB land register: every parcel in an area with its land use, from the national WFS

OpenStreetMap tiles are read in osm.py, zoning in zoning.py.

Only these functions go online. Requests carry a generic User-Agent and only the area being modelled.
"""

from __future__ import annotations

import io
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import certifi
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from ..config import ArchiError, Deadline
from .geo import parse_wkt_polygons, ring_area

USER_AGENT = "archi-site/0.1 (local architectural model tool)"
ULDK = "https://uldk.gugik.gov.pl/"
UUG = "https://services.gugik.gov.pl/uug/"
NMT_POINTS = "https://services.gugik.gov.pl/nmt/"
NMPT_WCS_URL = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMPT/GRID1/WCS/DigitalSurfaceModel"
BUILDINGS_WMS = "https://integracja.gugik.gov.pl/cgi-bin/ModeleBudynkow3D"
BUILDINGS_BASE = "https://integracja.gugik.gov.pl/Budynki3D/"
ORTHO_WMS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WMS/HighResolution"  # 10 cm or finer, else blank
ORTHO_ANY_WMS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WMS/StandardResolution"  # the newest of any pixel
ORTHO_INDEX = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WFS/Skorowidze"  # sheets by year, with pixel size
EGIB_WFS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/EGIB/WFS/UslugaZbiorcza"
BDOT500_WMS = "https://integracja.gugik.gov.pl/cgi-bin/KrajowaIntegracjaBazDanychObiektowTopograficznych"  # by county
# The height service answers at most 1,000 heights per request (checked December 2026): past that it lists the
# points without a height. Larger requests left nine points in ten to be filled from a neighbour.
POINTS_PER_REQUEST = 1000
NMT_WORKERS = 4  # requests in flight at once; one takes 2-3 s, so a 400 x 400 m grid at 1 m takes about 2 min
CACHE_DAYS = 180
WFS_PAGE = 1000  # the most the parcel service returns in one answer
WFS_MAX_PAGES = 30

SOURCES = {
    "parcel": {"source": "GUGiK ULDK (parcel register)", "url": ULDK, "licence": "Free for any use (Polish open geodata)"},
    "terrain": {"source": "GUGiK NMT, 1 m elevation model, PL-KRON86-NH heights", "url": NMT_POINTS,
                "licence": "Free for any use (Polish open geodata)"},
    "buildings": {"source": "GUGiK 3D building models, LoD1 (footprints from BDOT10k, heights from laser scanning)",
                  "url": BUILDINGS_BASE, "licence": "Free for any use; see GUGiK_Licencja_na_Budynki3D.pdf"},
    "buildings_lod2": {"source": "GUGiK 3D building models, LoD2 (roof shapes generated from laser scanning)",
                       "url": BUILDINGS_BASE, "licence": "Free for any use; see GUGiK_Licencja_na_Budynki3D.pdf"},
    "orthophoto": {"source": "GUGiK orthophoto (WMS): the newest photo of 10 cm or finer over the area, or the newest of "
                             "any pixel size where the last years have none that fine", "url": ORTHO_WMS,
                   "licence": "Free for any use (Polish open geodata)"},
    "lanes_orthophoto": {"source": "Road markings (lane lines, crossings, stop lines, arrows, words, hatched areas, "
                                   "parking bays, red cycle lanes and blue bays for the disabled) read from the GUGiK "
                                   "orthophoto, where it is fine enough "
                                   "(finer than 10 cm; 25 cm for crossings)",
                         "url": ORTHO_WMS, "licence": "Free for any use (Polish open geodata)"},
    "lanes_check": {"source": "County base maps 1:500 (BDOT500) through GUGiK's national view service, asked only whether "
                              "a traced line lies on a carriageway and off its kerbs (nothing of the map is kept), and "
                              "GUGiK's orthophotos of other years",
                    "url": BDOT500_WMS, "licence": "View services, free of charge and without access limits; the base "
                                                   "map's own vector data is sold by the counties and is not used"},
    "lanes": {"source": "OpenStreetMap lane tags, crossings, car parks and parking bays (Overpass API); what is drawn "
                        "from them alone is marked guessed",
              "url": "https://overpass-api.de", "licence": "(c) OpenStreetMap contributors, ODbL"},
    "surface": {"source": "GUGiK NMPT, the surface model (WCS), PL-KRON86-NH heights: the top of buildings and "
                          "everything else, on a 0.5 m grid in cities and 1 m elsewhere; used to rebuild landmarks",
                "url": NMPT_WCS_URL, "licence": "Free for any use (Polish open geodata)"},
    "roads": {"source": "OpenStreetMap roads and paths (OpenFreeMap vector tiles), widths measured in GUGiK "
                        "BDOT10k carriageways (OT_SKJZ_L) where they match",
              "url": "https://openfreemap.org; https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
              "licence": "OpenStreetMap: (c) OpenStreetMap contributors, ODbL; BDOT10k: free for any use"},
    "bridge_details": {"source": "Archi's parametric bridge templates (beam, arch, truss, cable-stayed, suspension). "
                                 "Parameters: width and use from OpenStreetMap, deck heights from GUGiK NMPT, the rest "
                                 "defaults, marked as guessed in bridges.json; a person may correct them from GUGiK "
                                 "orthophoto or Mapillary photos (CC BY-SA 4.0, read, not copied into the model)",
                       "url": "https://openfreemap.org; https://www.geoportal.gov.pl; https://www.mapillary.com",
                       "licence": "OpenStreetMap: ODbL; GUGiK: free for any use; Mapillary photos: CC BY-SA 4.0 "
                                  "(attribution)"},
    "deck_heights": {"source": "GUGiK NMPT, the surface model with bridge decks (WCS), sampled along bridge lines",
                     "url": NMPT_WCS_URL, "licence": "Free for any use"},
    "roads_bdot10k": {"source": "GUGiK BDOT10k carriageways (OT_SKJZ_L), with measured surface widths",
                      "url": "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
                      "licence": "Free for any use (Polish open geodata)"},
    "parcels": {"source": "GUGiK land register (EGiB), national WFS built from the county services",
                "url": EGIB_WFS, "licence": "Free for any use (Polish open geodata)"},
    "landcover": {"source": "OpenStreetMap land cover, parks and water (OpenFreeMap vector tiles)",
                  "url": "https://openfreemap.org",
                  "licence": "(c) OpenStreetMap contributors, ODbL; tiles (c) OpenMapTiles"},
    "buildings_egib": {"source": "GUGiK land register (EGiB) buildings, national WFS: footprints of buildings the 3D "
                                 "models lack, heights estimated from the number of floors",
                       "url": EGIB_WFS, "licence": "Free for any use (Polish open geodata)"},
    "buildings_osm": {"source": "OpenStreetMap buildings (OpenFreeMap vector tiles): footprints of buildings the 3D "
                                "models lack, where the land register gives none; heights estimated",
                      "url": "https://openfreemap.org",
                      "licence": "(c) OpenStreetMap contributors, ODbL; tiles (c) OpenMapTiles"},
    "street_land": {"source": "GUGiK BDOT10k land under roads (OT_PTKM_A) and squares (OT_PTPL_A), for sidewalks; "
                              "car parks (OT_KUKO_A)",
                    "url": "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
                    "licence": "Free for any use (Polish open geodata)"},
    "slopes": {"source": "GUGiK BDOT10k slopes (OT_RTLW_L, kind skarpa) and earthworks: embankments, cuttings, dikes "
                         "(OT_BUZM_L)",
               "url": "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
               "licence": "Free for any use (Polish open geodata)"},
    "greenery": {"source": "GUGiK BDOT10k woods (OT_PTLZ_A), shrubland (OT_PTRK_A), grass (OT_PTTR_A), hedges and "
                            "shrubs (OT_OIPR_L, OT_OIPR_P)",
                 "url": "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
                 "licence": "Free for any use (Polish open geodata)"},
    "trees": {"source": "GUGiK 3D tree models (Modele 3D drzew, LoD1, 2023), from airborne laser scanning; trunk "
                        "widths estimated from the height",
              "url": "https://opendata.geoportal.gov.pl/InneDane/Drzewa3D/",
              "licence": "CC BY 4.0, Główny Urząd Geodezji i Kartografii"},
    "zoning": {"source": "GUGiK national integration of local plans (KIMPZP) and of general plans (POG), WMS",
               "url": "https://mapy.geoportal.gov.pl/wss/ext/",
               "licence": "Public planning data; the binding text is the plan resolution"},
}


@lru_cache(maxsize=1)
def tls_context() -> ssl.SSLContext:
    """The system's certificates and certifi's: the root Lombardy's map server chains to (Actalis) is missing from
    some Windows stores until a browser has fetched it."""
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    return context


def _request(url: str, data: dict[str, str] | None = None, timeout: float = 60, retries: int = 2) -> bytes:
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout, context=tls_context()) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    host = urllib.parse.urlparse(url).netloc
    raise ArchiError(f"{host} did not answer ({last}). Check the internet connection and try again later.")


# ----------------------------------------------------------------------------- parcel and address


@dataclass
class Parcel:
    id: str
    polygons: list[list[np.ndarray]]  # EPSG:2180 rings
    county: str
    commune: str
    region: str
    number: str


def _parse_uldk(text: str, what: str) -> Parcel:
    lines = text.strip().splitlines()
    if not lines or lines[0].strip() != "0" or len(lines) < 2:
        msg = lines[0] if lines else "empty answer"
        raise ArchiError(f"ULDK found no parcel for {what} ({msg.strip()}). Check the parcel id, "
                         "e.g. 146510_8.0503.139/1, or give an address instead.")
    pid, teryt, county, commune, region, number, wkt = lines[1].split("|", 6)
    return Parcel(id=pid, polygons=parse_wkt_polygons(wkt), county=county, commune=commune, region=region,
                  number=number)


def parcel_by_id(parcel_id: str) -> Parcel:
    q = {"request": "GetParcelById", "id": parcel_id, "srid": "2180",
         "result": "id,teryt,county,commune,region,parcel,geom_wkt"}
    return _parse_uldk(_request(ULDK + "?" + urllib.parse.urlencode(q)).decode("utf-8", "replace"), parcel_id)


def parcel_at(east: float, north: float) -> Parcel:
    q = {"request": "GetParcelByXY", "xy": f"{east},{north},2180", "srid": "2180",
         "result": "id,teryt,county,commune,region,parcel,geom_wkt"}
    return _parse_uldk(_request(ULDK + "?" + urllib.parse.urlencode(q)).decode("utf-8", "replace"),
                       f"point {east:.1f}, {north:.1f}")


@dataclass
class LandParcel:
    """One parcel of the land register, as the national EGiB WFS gives it."""
    id: str
    number: str
    precinct: str
    commune: str
    uses: list[str]  # land use classes, e.g. ["B"], ["dr"], ["LsVI", "B"]
    area_m2: float | None  # register area; None when the county does not publish it
    polygons: list[list[np.ndarray]]  # EPSG:2180 rings, easting first


def _parse_parcels(xml: bytes) -> list[LandParcel]:
    """Parcels from a WFS 2.0 answer. EPSG:2180 in GML 3.2 lists northing first; rings come back easting first."""
    root = ET.fromstring(xml)
    if root.tag.endswith("ExceptionReport"):
        text = " ".join(t.strip() for t in root.itertext() if t.strip())
        raise ArchiError(f"The parcel service refused the request ({text[:200]}).")
    out = []
    for el in root.iter():
        if not el.tag.endswith("}dzialki"):
            continue
        props = {c.tag.rsplit("}", 1)[-1]: (c.text or "").strip() for c in el}
        polygons = []
        for poly in el.iter():
            if not poly.tag.endswith("}Polygon"):
                continue
            rings = []
            for part in poly:
                for pl in part.iter():
                    if pl.tag.endswith("}posList") and pl.text:
                        rings.append(np.array(pl.text.split(), dtype=np.float64).reshape(-1, 2)[:, ::-1].copy())
            if rings:
                polygons.append(rings)
        if not polygons:
            continue
        try:
            area_m2 = float(props.get("POLE_EWIDENYJNE", "")) * 10_000  # hectares in the register
        except ValueError:
            area_m2 = None
        uses = [u.strip() for u in props.get("KLASOUZYTKI_EGIB", "").split(",") if u.strip()]
        out.append(LandParcel(id=props.get("ID_DZIALKI", ""), number=props.get("NUMER_DZIALKI", ""),
                              precinct=props.get("NAZWA_OBREBU", ""), commune=props.get("NAZWA_GMINY", ""),
                              uses=uses, area_m2=area_m2, polygons=polygons))
    return out


def _egib_pages(typename: str, bbox: tuple[float, float, float, float], parse: Callable[[bytes], list[Any]],
                deadline: Deadline) -> list[Any]:
    """Every feature of an EGiB WFS layer touching the area, page by page."""
    e0, n0, e1, n1 = bbox
    out: list[Any] = []
    for page in range(WFS_MAX_PAGES):
        deadline.check()
        q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": typename,
             "SRSNAME": "urn:ogc:def:crs:EPSG::2180", "COUNT": str(WFS_PAGE), "STARTINDEX": str(page * WFS_PAGE),
             "BBOX": f"{n0},{e0},{n1},{e1},urn:ogc:def:crs:EPSG::2180"}  # northing first in this CRS
        batch = parse(_request(EGIB_WFS + "?" + urllib.parse.urlencode(q), timeout=180))
        out += batch
        if len(batch) < WFS_PAGE:
            break
    return out


def parcels_in(bbox: tuple[float, float, float, float], deadline: Deadline) -> list[LandParcel]:
    """Every parcel touching the area, from GUGiK's national EGiB WFS (built from the county services)."""
    found: dict[str, LandParcel] = {}
    for p in _egib_pages("ms:dzialki", bbox, _parse_parcels, deadline):
        found.setdefault(p.id or f"{p.precinct}/{p.number}/{len(found)}", p)
    return list(found.values())


# ----------------------------------------------------------------------------- buildings the 3D models lack

FLOOR_M = 3.0  # a storey, for heights estimated from the number of floors
ROOF_M = 1.5  # above the top storey: a pitched roof's ridge or a parapet (2 floors: 7.5 m, as LoD1 has houses)
DEFAULT_FLOORS = 2  # when neither the register nor the buildings around say more
MIN_FILL_M2 = 4.0  # a building, or the part of one the 3D models lack, smaller than this is left out
OSM_HEIGHT_SHARE = 0.3  # an OpenStreetMap building covering this share of a register building gives its height
BIG_GUESSED_M2 = 5000.0  # a building with a guessed height over this is worth checking (stadiums, halls, towers)
FILL_SHARE = 0.5  # a building the 3D models already cover this share of is theirs
NEIGHBOUR_M = 100.0  # without its floors, a building takes the median height of the 3D models' buildings this near
MIN_NEIGHBOURS = 3


@dataclass
class RegisteredBuilding:
    id: str
    kind: str  # the register's class: m residential, i other, b offices, h trade and services, ...
    floors: int | None  # above ground; None where the register doesn't say (some counties withhold it)
    polygons: list[list[np.ndarray]]  # rings of (e, n), the outline first


def _parse_registered_buildings(xml: bytes) -> list[RegisteredBuilding]:
    """Buildings from a WFS 2.0 answer of the EGiB service (northing first, as for parcels)."""
    root = ET.fromstring(xml)
    if root.tag.endswith("ExceptionReport"):
        text = " ".join(t.strip() for t in root.itertext() if t.strip())
        raise ArchiError(f"The land register service refused the request ({text[:200]}).")
    out = []
    for el in root.iter():
        if not el.tag.endswith("}budynki"):
            continue
        props = {c.tag.rsplit("}", 1)[-1]: (c.text or "").strip() for c in el}
        polygons = []
        for poly in el.iter():
            if not poly.tag.endswith("}Polygon"):
                continue
            rings = [np.array(pl.text.split(), dtype=np.float64).reshape(-1, 2)[:, ::-1].copy()
                     for part in poly for pl in part.iter() if pl.tag.endswith("}posList") and pl.text]
            if rings:
                polygons.append(rings)
        if not polygons:
            continue
        raw = props.get("KONDYGNACJE_NADZIEMNE", "")
        floors = int(raw) if raw.isdigit() else None  # "brak_uprawnień": the county withholds it
        out.append(RegisteredBuilding(props.get("ID_BUDYNKU", ""), props.get("RODZAJ", ""), floors, polygons))
    return out


def registered_buildings_in(bbox: tuple[float, float, float, float], deadline: Deadline) -> list[RegisteredBuilding]:
    """Every building of the land register touching the area, from GUGiK's national EGiB WFS."""
    found: dict[str, RegisteredBuilding] = {}
    for b in _egib_pages("ms:budynki", bbox, _parse_registered_buildings, deadline):
        found.setdefault(b.id or f"b{len(found)}", b)
    return list(found.values())


def heights_from_osm(candidates: list[dict[str, Any]], osm_buildings: list[dict[str, Any]]) -> int:
    """Give register (EGiB) candidates without a height the render_height of the OpenStreetMap building that
    overlaps each most, when that covers OSM_HEIGHT_SHARE of it: OpenStreetMap often knows a stadium's or a tower's
    height where the register's floor count gives a guess. Sets "height" and "height_how"; returns how many."""
    tall = [b for b in osm_buildings if b.get("height")]
    if not tall or not candidates:
        return 0
    shapes = [shapely.make_valid(Polygon(b["rings"][0], [r for r in b["rings"][1:] if len(r) >= 4]))
              for b in tall if len(b["rings"][0]) >= 4]
    tall = [b for b in tall if len(b["rings"][0]) >= 4]
    tree = shapely.STRtree(shapes)
    n = 0
    for c in candidates:
        if c.get("height"):
            continue
        shape = shapely.union_all([shapely.make_valid(Polygon(p[0], [r for r in p[1:] if len(r) >= 4]))
                                   for p in c["polygons"] if len(p[0]) >= 4])
        if shape.is_empty or shape.area <= 0:
            continue
        best, over = None, 0.0
        for j in tree.query(shape, predicate="intersects"):
            a = shape.intersection(shapes[int(j)]).area
            if a > over:
                best, over = int(j), a
        if best is not None and over >= OSM_HEIGHT_SHARE * shape.area:
            c["height"], c["height_how"] = float(tall[best]["height"]), "from OpenStreetMap (render_height)"
            n += 1
    return n


def big_guessed(buildings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Buildings with a guessed height and a footprint over BIG_GUESSED_M2: [{"id", "area_m2", "height_m"}], the
    biggest first."""
    out = []
    for b in buildings:
        if b.get("estimated") and len(b["footprint"]) >= 3:
            area = shapely.make_valid(Polygon(b["footprint"], [h for h in b.get("holes", []) if len(h) >= 3])).area
            if area > BIG_GUESSED_M2:
                out.append({"id": b["id"], "area_m2": round(area), "height_m": round(b["top_h"] - b["base_h"], 1)})
    return sorted(out, key=lambda x: -x["area_m2"])


def fill_missing(known: list[dict[str, Any]], candidates: list[dict[str, Any]],
                 ground: Callable[[np.ndarray], np.ndarray], source: str) -> list[dict[str, Any]]:
    """Buildings the 3D models lack, from another source, as buildings.json entries with an estimated height.

    known: buildings.json entries from the 3D models. candidates: {"id", "polygons" (rings of (e, n), the outline
    first), "floors" (above ground, or None), "height" (metres, or None)}. A candidate the 3D models cover
    FILL_SHARE of is theirs; of the others only the part they don't cover is kept, so no two buildings overlap.
    The height comes from the candidate, its floors, or the median of the 3D models' buildings around it.
    ground: heights of the ground at (n, 2) points (e, n).
    """
    shapes = [shapely.make_valid(Polygon(b["footprint"], [h for h in b.get("holes", []) if len(h) >= 3]))
              for b in known if len(b["footprint"]) >= 3]
    covered = shapely.union_all(shapes) if shapes else Polygon()
    centres = np.array([s.centroid.coords[0] for s in shapes]) if shapes else np.zeros((0, 2))
    tall = np.array([b["top_h"] - b["base_h"] for b in known if len(b["footprint"]) >= 3])
    out: list[dict[str, Any]] = []
    for c in candidates:
        if c.get("floors") == 0:
            continue  # underground only: a garage under a courtyard
        for k, rings in enumerate(c["polygons"]):
            if len(rings[0]) < 4:
                continue
            shape = shapely.make_valid(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]))
            if shape.area < MIN_FILL_M2:
                continue
            if not covered.is_empty:
                if shape.intersection(covered).area >= FILL_SHARE * shape.area:
                    continue
                shape = shape.difference(covered)
            parts = sorted((g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon"),
                           key=lambda g: -g.area)
            for j, part in enumerate(g for g in parts if g.area >= MIN_FILL_M2):
                if c.get("height"):
                    height, how = float(c["height"]), c.get("height_how", "from the source")
                elif c.get("floors"):
                    height, how = c["floors"] * FLOOR_M + ROOF_M, \
                        f"estimated from {c['floors']} floor{'' if c['floors'] == 1 else 's'}"
                else:
                    near = tall[np.hypot(*(centres - part.centroid.coords[0]).T) <= NEIGHBOUR_M] \
                        if len(centres) else tall
                    if len(near) >= MIN_NEIGHBOURS:
                        height, how = float(np.median(near)), "estimated from the buildings around it"
                    else:
                        height, how = DEFAULT_FLOORS * FLOOR_M + ROOF_M, f"estimated ({DEFAULT_FLOORS} floors assumed)"
                ring = np.asarray(part.exterior.coords)[:-1]
                base = float(np.nanmin(ground(ring)))
                suffix = (f"-{k + 1}" if len(c["polygons"]) > 1 else "") + (f"-{j + 1}" if j else "")
                out.append({"id": f"{c['id']}{suffix}", "footprint": np.round(ring, 3).tolist(),
                            "holes": [np.round(np.asarray(r.coords)[:-1], 3).tolist() for r in part.interiors],
                            "base_h": round(base, 2), "top_h": round(base + height, 2),
                            "source": f"{source}, height {how}", "estimated": True,
                            **({"floors": c["floors"]} if c.get("floors") else {})})
    return out


def geocode(address: str) -> tuple[float, float, str]:
    """Address to (easting, northing, normalised address) with GUGiK's geocoder."""
    raw = _request(UUG + "?" + urllib.parse.urlencode({"request": "GetAddress", "address": address}))
    try:
        data = json.loads(raw.decode("utf-8"))
        hit = data["results"]["1"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ArchiError(f"GUGiK's geocoder found no address '{address}'. Write it as 'Town, street number', "
                         "or give a parcel id.") from exc
    label = ", ".join(p for p in (hit.get("city"), hit.get("street"), hit.get("number")) if p)
    return float(hit["x"]), float(hit["y"]), label


# ----------------------------------------------------------------------------- terrain


def _heights(pts: np.ndarray, deadline: Deadline, depth: int = 0) -> np.ndarray:
    """Heights at points (northing, easting) from the height service, NaN where it gives none."""
    vals = np.full(len(pts), np.nan)
    for attempt in range(3):
        deadline.check()
        listing = ",".join(f"{n:.2f} {e:.2f}" for n, e in pts)
        text = _request(NMT_POINTS, {"request": "GetHByPointList", "list": listing}, timeout=90).decode()
        vals[:] = np.nan
        for i, item in enumerate(text.strip().split(",")[: len(pts)]):
            parts = item.split()
            if len(parts) >= 3:
                try:
                    vals[i] = float(parts[2])
                except ValueError:
                    pass
        # the service sometimes answers a whole batch with 0.0 when it is busy; ask again
        if np.nanmax(np.abs(vals), initial=0.0) > 0 or attempt == 2:
            break
        time.sleep(2.0)
    # points past the service's limit come back without a height: should the limit drop below
    # POINTS_PER_REQUEST, ask again for the rest, a request at a time
    missing = ~np.isfinite(vals) | (vals == 0.0)
    if missing.any() and not missing.all() and depth < 20:
        vals[missing] = _heights(pts[missing], deadline, depth + 1)
    return vals


NMPT_WCS = NMPT_WCS_URL
NMPT_COVERAGE = "DSM_PL-KRON86-NH"  # the surface model (ground, buildings, trees, bridge decks), same height datum
DECK_STEP_M = 1.0  # surface samples along a bridge line
DECK_CHUNK_M = 400.0  # one request covers this much of a line: the service takes about a minute per request
DECK_DISC_M = (1.0, 3.0)  # the median over a disc this wide (by half the deck's width) ignores vehicles and trees
DECK_BUDGET_S = 300.0  # sampling stops asking after this long; decks without samples use the computed height
DECK_WORKERS = 4


def _ascii_grid(raw: bytes) -> tuple[np.ndarray, float, float, float] | None:
    """(heights[rows = north, top row first], west, south, cell) from a WCS answer in ESRI ASCII grid format."""
    at = raw.find(b"ncols")
    if at < 0:
        return None
    end = raw.find(b"\r\n--wcs", at)
    lines = raw[at:end if end > 0 else len(raw)].decode("ascii", "ignore").split("\n")
    head, first = {}, 0
    while first < len(lines) and lines[first].strip()[:1].isalpha():  # header lines; the service may omit NODATA
        parts = lines[first].split(None, 1)
        if len(parts) == 2:
            head[parts[0].lower()] = parts[1].strip()
        first += 1
    try:
        cols, rows = int(head["ncols"]), int(head["nrows"])
        grid = np.array(" ".join(lines[first:]).split(), dtype=np.float64)[: rows * cols].reshape(rows, cols)
        nodata = float(head.get("nodata_value", -9999))
        grid[grid == nodata] = np.nan
        cell = float(head["cellsize"]) if "cellsize" in head else (float(head["dx"]) + float(head["dy"])) / 2
        return grid, float(head["xllcorner"]), float(head["yllcorner"]), cell
    except (KeyError, ValueError):
        return None


def _deck_chunk(chunk: np.ndarray, disc: float) -> list[list[float]]:
    """The surface model's height at points along a bridge: the median of the cells within disc of each."""
    (e0, n0), (e1, n1) = chunk.min(axis=0) - disc - 1, chunk.max(axis=0) + disc + 1
    query = urllib.parse.urlencode({
        "SERVICE": "WCS", "VERSION": "2.0.1", "REQUEST": "GetCoverage", "COVERAGEID": NMPT_COVERAGE,
        "FORMAT": "image/x-aaigrid", "SUBSETTINGCRS": "EPSG:2180"}) + \
        f"&SUBSET=x({e0:.2f},{e1:.2f})&SUBSET=y({n0:.2f},{n1:.2f})"
    got = _ascii_grid(_request(f"{NMPT_WCS}?{query}", timeout=180, retries=1))
    if got is None:
        return []
    grid, west, south, cell = got
    top = south + cell * grid.shape[0]
    ce = west + cell * (np.arange(grid.shape[1]) + 0.5)
    cn = top - cell * (np.arange(grid.shape[0]) + 0.5)
    out: list[list[float]] = []
    for e, n in chunk:
        cols = np.flatnonzero(abs(ce - e) <= disc)
        rows = np.flatnonzero(abs(cn - n) <= disc)
        if not len(cols) or not len(rows):
            continue
        cells = grid[np.ix_(rows, cols)]
        near = (ce[cols][None, :] - e) ** 2 + (cn[rows][:, None] - n) ** 2 <= disc * disc
        vals = cells[near & np.isfinite(cells)]
        if len(vals):
            out.append([round(float(e), 2), round(float(n), 2), round(float(np.median(vals)), 2)])
    return out


def deck_surface(roads: list[dict[str, Any]], deadline: Deadline) -> list[list[float]]:
    """The surface model's height along each bridge line: [[e, n, h], ...] every DECK_STEP_M, the median of the
    model's cells within a disc (DECK_DISC_M) so passing vehicles and overhanging trees don't count. Requests run
    DECK_WORKERS at a time for at most DECK_BUDGET_S; what could not be asked for or came back empty is missing,
    and the decks there keep their computed height."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .bridges import is_bridge

    work: list[tuple[np.ndarray, float]] = []
    for r in roads:
        if not is_bridge(r):
            continue
        line = np.asarray(r["line"], dtype=np.float64)
        seg = np.hypot(*np.diff(line, axis=0).T)
        s = np.arange(0.0, seg.sum() + 1e-9, DECK_STEP_M)
        along = np.r_[0.0, np.cumsum(seg)]
        pts = np.column_stack([np.interp(s, along, line[:, 0]), np.interp(s, along, line[:, 1])])
        disc = min(DECK_DISC_M[1], max(DECK_DISC_M[0], 0.6 * float(r.get("width_m", 4.0)) / 2))
        step = int(DECK_CHUNK_M / DECK_STEP_M)
        work += [(pts[a:a + step + 1], disc) for a in range(0, len(pts), step)]
    out: list[list[float]] = []
    start, failed = time.monotonic(), []
    with ThreadPoolExecutor(DECK_WORKERS) as pool:
        futures = [pool.submit(lambda c, d: _deck_chunk(c, d) if time.monotonic() - start < DECK_BUDGET_S else [],
                               c, d) for c, d in work]
        for f in as_completed(futures):
            deadline.check()
            try:
                out += f.result()
            except ArchiError as exc:
                failed.append(str(exc))
    if failed and not out:
        raise ArchiError(failed[0])
    return out


SURFACE_WINDOW_M = 250.0  # the surface model service takes about a minute a request, whatever its size
SURFACE_WORKERS = 4
SURFACE_BUDGET_S = 600.0


def surface_grid(bbox: tuple[float, float, float, float], deadline: Deadline
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GUGiK's surface model (NMPT, PL-KRON86-NH heights, like the terrain model) over the area, at its own cells
    (0.5 m in cities, 1 m elsewhere): (cell centres east, cell centres north, heights[rows = north]). Cells the
    service does not fill are NaN. Windows of SURFACE_WINDOW_M run SURFACE_WORKERS at a time."""
    e0, n0, e1, n1 = bbox
    windows = [(a, b, min(a + SURFACE_WINDOW_M, e1), min(b + SURFACE_WINDOW_M, n1))
               for a in np.arange(e0, e1, SURFACE_WINDOW_M) for b in np.arange(n0, n1, SURFACE_WINDOW_M)]
    start = time.monotonic()

    def window(w: tuple[float, float, float, float]) -> tuple[np.ndarray, float, float, float] | None:
        if time.monotonic() - start > SURFACE_BUDGET_S:
            return None
        a, b, c, d = w
        query = urllib.parse.urlencode({
            "SERVICE": "WCS", "VERSION": "2.0.1", "REQUEST": "GetCoverage", "COVERAGEID": NMPT_COVERAGE,
            "FORMAT": "image/x-aaigrid", "SUBSETTINGCRS": "EPSG:2180"}) + \
            f"&SUBSET=x({a - 1:.2f},{c + 1:.2f})&SUBSET=y({b - 1:.2f},{d + 1:.2f})"
        return _ascii_grid(_request(f"{NMPT_WCS}?{query}", timeout=240, retries=1))

    tiles, failed = [], []
    with ThreadPoolExecutor(SURFACE_WORKERS) as pool:
        for f in as_completed([pool.submit(window, w) for w in windows]):
            deadline.check()
            try:
                got = f.result()
            except ArchiError as exc:
                failed.append(str(exc))
                continue
            if got is not None:
                tiles.append(got)
    if not tiles:
        raise ArchiError(failed[0] if failed else "GUGiK's surface model returned no cells for this area.")
    cell = float(np.median([t[3] for t in tiles]))
    west = min(t[1] for t in tiles)
    south = min(t[2] for t in tiles)
    east = max(t[1] + t[3] * t[0].shape[1] for t in tiles)
    north = max(t[2] + t[3] * t[0].shape[0] for t in tiles)
    nx, ny = int(round((east - west) / cell)), int(round((north - south) / cell))
    out = np.full((ny, nx), np.nan)
    for grid, w, s, c in tiles:  # rows of a tile run north to south
        j = int(round((w - west) / cell))
        i = int(round((north - (s + c * grid.shape[0])) / cell))
        h, v = grid.shape
        out[i:i + h, j:j + v] = np.where(np.isfinite(grid), grid, out[i:i + h, j:j + v])
    es = west + cell * (np.arange(nx) + 0.5)
    ns = south + cell * (np.arange(ny) + 0.5)
    return es, ns, out[::-1]  # north up in the file, ascending in the arrays


def terrain_grid(bbox: tuple[float, float, float, float], resolution: float, deadline: Deadline
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample terrain heights on a regular grid. Returns (eastings, northings, heights[rows=north, cols=east])."""
    e0, n0, e1, n1 = bbox
    es = np.arange(e0, e1 + resolution * 0.5, resolution)
    ns = np.arange(n0, n1 + resolution * 0.5, resolution)
    ee, nn = np.meshgrid(es, ns)
    pts = np.column_stack([nn.ravel(), ee.ravel()])  # the service wants northing first
    heights = np.full(len(pts), np.nan)
    starts = range(0, len(pts), POINTS_PER_REQUEST)
    with ThreadPoolExecutor(NMT_WORKERS) as pool:
        jobs = {pool.submit(_heights, pts[s:s + POINTS_PER_REQUEST], deadline): s for s in starts}
        try:
            for done in as_completed(jobs):
                deadline.check()
                s = jobs[done]
                heights[s:s + POINTS_PER_REQUEST] = done.result()
        except BaseException:
            for j in jobs:
                j.cancel()
            raise
    grid = heights.reshape(len(ns), len(es))
    bad = ~np.isfinite(grid) | (grid == 0.0)
    if bad.all():
        raise ArchiError("The GUGiK height service returned no heights for this area. Try again in a few minutes.")
    if bad.any():
        from scipy import ndimage

        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        grid = grid[tuple(idx)]
    return es, ns, grid


# ----------------------------------------------------------------------------- buildings

GML = "{http://www.opengis.net/gml}"
BLDG = "{http://www.opengis.net/citygml/building/2.0}"
GEN = "{http://www.opengis.net/citygml/generics/2.0}"


@dataclass
class Building:
    id: str
    footprint: np.ndarray  # (n, 2) EPSG:2180, closed ring without the repeated point
    base_h: float
    top_h: float
    source: str
    holes: list[np.ndarray] = None  # courtyards


def building_packages(bbox: tuple[float, float, float, float], layer: str = "lod1") -> list[dict[str, str]]:
    """Which county packages of a layer ("lod1", or "lod2" where roofs are modelled: about 63% of Poland) cover the
    area, asked at the corners and the centre."""
    e0, n0, e1, n1 = bbox
    found: dict[str, dict[str, str]] = {}
    for e, n in ((e0, n0), (e1, n0), (e0, n1), (e1, n1), ((e0 + e1) / 2, (n0 + n1) / 2)):
        q = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetFeatureInfo", "LAYERS": layer,
             "QUERY_LAYERS": layer, "STYLES": "", "FORMAT": "image/png", "CRS": "EPSG:2180",
             "BBOX": f"{n - 50},{e - 50},{n + 50},{e + 50}", "WIDTH": "101", "HEIGHT": "101", "I": "50", "J": "50",
             "INFO_FORMAT": "text/plain"}
        text = _request(BUILDINGS_WMS + "?" + urllib.parse.urlencode(q)).decode("utf-8", "replace")
        link = re.search(r"link = '([^']+)'", text)
        teryt = re.search(r"teryt = '([^']+)'", text)
        name = re.search(r"nazwa = '([^']+)'", text)
        if link and teryt:
            found[teryt.group(1)] = {"teryt": teryt.group(1), "link": link.group(1),
                                     "county": name.group(1) if name else teryt.group(1)}
    return list(found.values())


def _package(cache: Path, pkg: dict[str, str], deadline: Deadline, kind: str = "lod1") -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{kind}_{pkg['teryt']}.zip"
    fresh = path.is_file() and (time.time() - path.stat().st_mtime) < CACHE_DAYS * 86400
    if not fresh:
        deadline.check()
        url = BUILDINGS_BASE + "pobierz.php?" + urllib.parse.urlencode({"d": "2", "plik": pkg["link"]})
        data = _request(url, timeout=600)
        if not data.startswith(b"PK"):
            raise ArchiError(f"GUGiK's 3D buildings download for {pkg['county']} did not return a zip file.")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


_ENVELOPE = re.compile(rb"<gml:lowerCorner>([^<]+)</gml:lowerCorner>\s*<gml:upperCorner>([^<]+)</gml:upperCorner>")


def _sheet_bbox(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> tuple[float, float, float, float] | None:
    with z.open(info) as f:
        head = f.read(8192)
    m = _ENVELOPE.search(head)
    if not m:
        return None
    lo, hi = (list(map(float, g.split())) for g in m.groups())
    return lo[0], lo[1], hi[0], hi[1]


def _parse_buildings(stream, bbox: tuple[float, float, float, float], source: str) -> list[Building]:
    e0, n0, e1, n1 = bbox
    out: list[Building] = []
    for _, el in ET.iterparse(stream, events=("end",)):
        if el.tag != BLDG + "Building":
            continue
        coords = []
        for pl in el.iter(GML + "posList"):
            v = np.array(pl.text.split(), dtype=np.float64)
            coords.append(v.reshape(-1, 3))
        bid = el.get(GML + "id") or ""
        el.clear()
        if not coords:
            continue
        allp = np.vstack(coords)
        if allp[:, 0].max() < e0 or allp[:, 0].min() > e1 or allp[:, 1].max() < n0 or allp[:, 1].min() > n1:
            continue
        base, top = float(allp[:, 2].min()), float(allp[:, 2].max())
        # the ground surface: rings whose points all sit at the base height; the largest is the
        # outline, the others are courtyards
        ground = [c[:-1, :2] if np.allclose(c[0], c[-1]) else c[:, :2]
                  for c in coords if len(c) >= 4 and np.allclose(c[:, 2], base, atol=0.01)]
        if not ground:
            ground = [coords[0][:, :2]]
        ground.sort(key=lambda r: -abs(ring_area(r)))
        ring, holes = ground[0], ground[1:]
        if len(ring) >= 3 and top - base > 0.5:
            out.append(Building(bid, ring, base, top, source, holes))
    return out


def buildings_in(bbox: tuple[float, float, float, float], cache: Path, deadline: Deadline,
                 pkgs: list[dict[str, str]] | None = None) -> tuple[list[Building], list[dict[str, str]]]:
    pkgs = building_packages(bbox) if pkgs is None else pkgs
    if not pkgs:
        return [], []
    result: list[Building] = []
    e0, n0, e1, n1 = bbox
    for pkg in pkgs:
        path = _package(cache, pkg, deadline)
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if not info.filename.lower().endswith(".gml"):
                    continue
                sb = _sheet_bbox(z, info)
                if sb is None or sb[2] < e0 or sb[0] > e1 or sb[3] < n0 or sb[1] > n1:
                    continue
                deadline.check()
                with z.open(info) as f:
                    result += _parse_buildings(io.BufferedReader(f), bbox, f"GUGiK LoD1 {pkg['county']}")
    seen, unique = set(), []
    for b in result:
        if b.id not in seen:
            seen.add(b.id)
            unique.append(b)
    return unique, pkgs


# ----------------------------------------------------------------------------- orthophoto

ORTHO_TILE_PX = 4096  # the most the WMS returns on a side
ORTHO_MAX_PIXELS = 64_000_000  # a larger area is fetched at a coarser pixel
ORTHO_YEARS = 12  # years back from this one that the sheet index is asked about
ORTHO_WORKERS = 4
ORTHO_FINE_M = 0.10  # a photo this fine shows lane markings. Towns are flown at 5 cm every two or three years and the
#                      whole country at 25 cm in between, so in a town the newest sheet is often the coarse one
ORTHO_FINE_LAG = 5  # a fine photo is taken over a newer coarse one when it is at most this many years older
ORTHO_PROBE_M, ORTHO_PROBE_PX = 20.0, 64  # the small picture that two years are compared on,
ORTHO_SAME = 1.0  # and the mean difference under which they are the same photo (the same: 0.0, two flights: 20 or more)
ORTHO_COVER_M = 5.0  # where a fine photo ends is found on a grid this fine (the service is blank from about 13 m)


def _ortho_picture(bbox: tuple[float, float, float, float], width: int, height: int, service: str,
                   year: int | None, png: bool = False) -> Any:
    """One picture from an orthophoto service (ORTHO_WMS or ORTHO_ANY_WMS), as it stood at the end of `year` (None:
    as it stands today). As a PNG it is transparent where the service has no photo."""
    from PIL import Image

    e0, n0, e1, n1 = bbox
    dated = year is not None
    q = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "STYLES": "", "CRS": "EPSG:2180",
         "LAYERS": "Image" if dated and service == ORTHO_WMS else "Raster",
         "FORMAT": "image/png" if png else "image/jpeg", "BBOX": f"{n0},{e0},{n1},{e1}",  # northing first in this CRS
         "WIDTH": str(width), "HEIGHT": str(height), **({"TRANSPARENT": "TRUE"} if png else {}),
         **({"TIME": f"{year}-12-31"} if dated else {})}
    data = _request(service + ("Time" if dated else "") + "?" + urllib.parse.urlencode(q), timeout=120)
    if not data.startswith(b"\x89PNG" if png else b"\xff\xd8"):
        raise ArchiError("GUGiK's orthophoto service did not return an image: " + data[:200].decode("utf-8", "replace"))
    return Image.open(io.BytesIO(data)).convert("RGBA" if png else "RGB")


def _ortho_shown(year: int, service: str, east: float, north: float) -> bool:
    """Does the service show a photo of that year there? The index lists a sheet before the service has it (in 4 of
    40 towns, December 2026), and the picture is then still the older photo, the same as a year earlier. A
    service that does not answer leaves the index believed."""
    r = ORTHO_PROBE_M / 2
    try:
        now, before = (np.asarray(_ortho_picture((east - r, north - r, east + r, north + r), ORTHO_PROBE_PX,
                                                 ORTHO_PROBE_PX, service, y, png=True), dtype=np.int16)
                       for y in (year, year - 1))
    except ArchiError:
        return True
    return float(np.abs(now - before).mean()) >= ORTHO_SAME


def _ortho_sheet_of(year: int, east: float, north: float) -> dict[str, Any] | None:
    """The finest photo of that year GUGiK's services show at a point: {"year", "pixel_m", "sheet"}, from the sheet
    index, or None. Only colour photos: the index lists infrared sheets as well."""
    q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": f"gugik:SkorowidzOrtofomapy{year}",
         "COUNT": "50", "BBOX": f"{north},{east},{north + 1},{east + 1},EPSG:2180"}  # northing first in this CRS
    try:
        text = _request(ORTHO_INDEX + "?" + urllib.parse.urlencode(q)).decode("utf-8", "replace")
    except ArchiError:
        return None
    found = []
    for member in text.split("<wfs:member>")[1:]:
        field = dict(re.findall(r"<gugik:(piksel|kolor|godlo)>([^<]*)<", member))
        if field.get("piksel") and field.get("kolor", "RGB") == "RGB":
            found.append({"year": year, "pixel_m": float(field["piksel"]), "sheet": field.get("godlo", "")})
    for service, of in ((ORTHO_WMS, [s for s in found if s["pixel_m"] <= ORTHO_FINE_M]),
                        (ORTHO_ANY_WMS, [s for s in found if s["pixel_m"] > ORTHO_FINE_M])):
        if of and _ortho_shown(year, service, east, north):
            return min(of, key=lambda s: s["pixel_m"])
    return None


def orthophoto_sheets(bbox: tuple[float, float, float, float], deadline: Deadline) -> Iterator[dict[str, Any]]:
    """The photos of the centre of the area that GUGiK's services show, newest year first, the finest of each year,
    as _ortho_sheet_of gives them, read as far back as the caller goes on."""
    e0, n0, e1, n1 = bbox
    this_year = datetime.now(timezone.utc).year
    for year in range(this_year, this_year - ORTHO_YEARS, -1):
        deadline.check()
        sheet = _ortho_sheet_of(year, (e0 + e1) / 2, (n0 + n1) / 2)
        if sheet is not None:
            yield sheet


def orthophoto_sheet(bbox: tuple[float, float, float, float], deadline: Deadline) -> dict[str, Any] | None:
    """The photo to use for the area, as orthophoto_sheets gives it: the newest of ORTHO_FINE_M or finer, or the newest
    of all where every fine one is more than ORTHO_FINE_LAG years older than that; None when no recent year has any."""
    newest = None
    for sheet in orthophoto_sheets(bbox, deadline):
        newest = newest or sheet
        if newest["year"] - sheet["year"] > ORTHO_FINE_LAG:
            break
        if sheet["pixel_m"] <= ORTHO_FINE_M:
            return sheet
    return newest


def orthophoto_years(bbox: tuple[float, float, float, float], before: int, most: int, back: int,
                     deadline: Deadline) -> list[dict[str, Any]]:
    """The photos of ORTHO_FINE_M or finer older than the year `before`, as orthophoto_sheets gives them: the `most`
    newest, none over `back` years older than that. The years are asked about together: the index is slow."""
    e0, n0, e1, n1 = bbox
    with ThreadPoolExecutor(ORTHO_WORKERS) as pool:
        sheets = list(pool.map(lambda year: _ortho_sheet_of(year, (e0 + e1) / 2, (n0 + n1) / 2),
                               range(before - 1, before - back - 1, -1)))
    deadline.check()
    return [s for s in sheets if s is not None and s["pixel_m"] <= ORTHO_FINE_M][:most]


def orthophoto_part(bbox: tuple[float, float, float, float], pixel: float, year: int) -> np.ndarray:
    """The fine photo of that year over a box of at most ORTHO_TILE_PX pixels a side: rows of (red, green, blue) from
    the north, white where the year has none."""
    size = [max(1, min(ORTHO_TILE_PX, round(d / pixel))) for d in (bbox[2] - bbox[0], bbox[3] - bbox[1])]
    return np.asarray(_ortho_picture(bbox, size[0], size[1], ORTHO_WMS, year))


def _boxes(cells: np.ndarray, bbox: tuple[float, float, float, float]) -> list[list[float]]:
    """The true cells of a north-up grid over the bbox, as boxes [e0, n0, e1, n1]: each run of a row, merged with
    the same run of the rows below it."""
    e0, n0, e1, n1 = bbox
    rows, cols = cells.shape
    open_runs: dict[tuple[int, int], int] = {}
    out = []
    for i in range(rows + 1):
        edge = np.diff(np.concatenate([[0], cells[i].astype(int), [0]])) if i < rows else np.zeros(1, dtype=int)
        runs = set(zip(np.flatnonzero(edge == 1).tolist(), np.flatnonzero(edge == -1).tolist()))
        for run in [r for r in open_runs if r not in runs]:
            top = open_runs.pop(run)
            out.append([round(e0 + (e1 - e0) * run[0] / cols, 2), round(n1 - (n1 - n0) * i / rows, 2),
                        round(e0 + (e1 - e0) * run[1] / cols, 2), round(n1 - (n1 - n0) * top / rows, 2)])
        for run in runs:
            open_runs.setdefault(run, i)
    return out


def orthophoto(bbox: tuple[float, float, float, float], deadline: Deadline, path: Path) -> dict[str, Any]:
    """The orthophoto of the area as a JPEG at `path`, north up, its corners on the bbox's corners; returns its
    description: bbox, pixel size in metres, size in pixels, the year and sheet of the photo at the centre. Where a
    fine photo ends inside the area the newest one of any pixel size fills the rest, and "coarse" lists those parts
    as boxes: too blurred to read markings on."""
    from PIL import Image
    from scipy import ndimage

    sheet = orthophoto_sheet(bbox, deadline) or {}
    e0, n0, e1, n1 = bbox
    native = float(sheet.get("pixel_m", ORTHO_FINE_M))
    service, year = (ORTHO_WMS if native <= ORTHO_FINE_M else ORTHO_ANY_WMS), sheet.get("year")
    pixel = max(native, 0.05)
    while ((e1 - e0) / pixel) * ((n1 - n0) / pixel) > ORTHO_MAX_PIXELS:
        pixel *= 1.25
    width, height = max(1, round((e1 - e0) / pixel)), max(1, round((n1 - n0) / pixel))
    image = Image.new("RGB", (width, height))
    jobs = []
    for x in range(0, width, ORTHO_TILE_PX):
        for y in range(0, height, ORTHO_TILE_PX):
            jobs.append((x, y, min(ORTHO_TILE_PX, width - x), min(ORTHO_TILE_PX, height - y)))

    def tile(job: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], Any]:
        x, y, w, h = job
        te0, te1 = e0 + (e1 - e0) * x / width, e0 + (e1 - e0) * (x + w) / width
        tn1, tn0 = n1 - (n1 - n0) * y / height, n1 - (n1 - n0) * (y + h) / height
        return job, _ortho_picture((te0, tn0, te1, tn1), w, h, service, year)

    with ThreadPoolExecutor(ORTHO_WORKERS) as pool:
        for job, part in pool.map(tile, jobs):
            deadline.check()
            image.paste(part, (job[0], job[1]))
    coarse: list[list[float]] = []
    if service == ORTHO_WMS:
        cols, rows = (max(1, min(ORTHO_TILE_PX, round(d / ORTHO_COVER_M))) for d in (e1 - e0, n1 - n0))
        alpha = np.asarray(_ortho_picture(bbox, cols, rows, service, year, png=True))[:, :, 3]
        if (alpha == 0).any():  # a cell more on every side, since the photo ends somewhere inside a cell
            blank = ndimage.binary_dilation(alpha == 0, structure=np.ones((3, 3), dtype=bool))
            coarse = _boxes(blank, bbox)
            size = [max(1, min(ORTHO_TILE_PX, round(d / 0.25))) for d in (e1 - e0, n1 - n0)]
            under = _ortho_picture(bbox, size[0], size[1], ORTHO_ANY_WMS, None).resize((width, height), Image.BICUBIC)
            image.paste(under, (0, 0), Image.fromarray(blank).resize((width, height), Image.NEAREST))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)
    return {"file": path.name, "bbox": [e0, n0, e1, n1], "pixel_m": round((e1 - e0) / width, 4), "size_px": [width, height],
            "year": year, "sheet": sheet.get("sheet", ""), "native_pixel_m": sheet.get("pixel_m"),
            **({"coarse": coarse} if coarse else {})}


# ----------------------------------------------------------------------------- county base maps, 1:500

BDOT500_INK = 24  # a pixel at least this opaque and not white is drawn on
BDOT500_ASK_M = 6.0  # a question is asked at the middle of a map this far across to each side


def _bdot500(request: str, bbox: tuple[float, float, float, float], width: int, height: int, **more: str) -> bytes:
    q = {"SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": request, "LAYERS": "bdot", "STYLES": "", "SRS": "EPSG:2180",
         "BBOX": ",".join(f"{v:.3f}" for v in bbox), "WIDTH": str(width), "HEIGHT": str(height), "FORMAT": "image/png",
         **more}
    return _request(BDOT500_WMS + "?" + urllib.parse.urlencode(q), timeout=30, retries=1)


def survey_outlines(bbox: tuple[float, float, float, float], pixel: float) -> np.ndarray:
    """Where the county's base map (BDOT500) draws anything, the outlines of its carriageways and pavements among it:
    a mask of cells `pixel` wide, north up. Empty where the county has no such map."""
    from PIL import Image

    width, height = (max(1, round(d / pixel)) for d in (bbox[2] - bbox[0], bbox[3] - bbox[1]))
    data = _bdot500("GetMap", bbox, width, height, TRANSPARENT="TRUE")
    if not data.startswith(b"\x89PNG"):
        raise ArchiError("The BDOT500 view service did not return an image: " + data[:200].decode("utf-8", "replace"))
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))
    return (a[:, :, 3] > BDOT500_INK) & (a[:, :, :3].min(axis=2) < 250)


def survey_codes(east: float, north: float) -> set[str]:
    """What the county's base map has at a point, as the codes of the national schema: OTKJ a carriageway, OTKC a
    pavement, OTKU a paved yard. Empty where nothing is mapped, and always in the counties whose servers draw the map
    but answer no questions (14 of 40 towns, December 2026)."""
    r = BDOT500_ASK_M
    data = _bdot500("GetFeatureInfo", (east - r, north - r, east + r, north + r), 240, 240, QUERY_LAYERS="bdot",
                    X="120", Y="120", INFO_FORMAT="text/xml", FEATURE_COUNT="10")
    return set(re.findall(r"\bOT[A-Z]{2}(?=\d{0,2}\b)", data.decode("utf-8", "replace")))


# ----------------------------------------------------------------------------- LoD2 roofs

ROOF_MIN_AREA_M2 = 0.5  # a roof polygon smaller than this (a sliver of the generated model) is left out


def _coords(ring: Any) -> np.ndarray | None:
    """The points of a gml:LinearRing, as (n, 3) with the closing point dropped; the LoD2 files write gml:pos."""
    pts = [np.array(p.text.split(), dtype=np.float64) for p in ring.iter(GML + "pos")]
    if pts:
        v = np.vstack(pts)
    else:
        lst = ring.find(GML + "posList")
        if lst is None or not lst.text:
            return None
        v = np.array(lst.text.split(), dtype=np.float64).reshape(-1, 3)
    if len(v) > 1 and np.allclose(v[0], v[-1]):
        v = v[:-1]
    return v if len(v) >= 3 and v.shape[1] == 3 else None


def _roofs(el: Any) -> list[dict[str, Any]]:
    """The roof surfaces of a bldg:Building: [{"ring": [[e, n, h], ...], "holes": [[...]]}], in EPSG:2180."""
    out = []
    for roof in el.iter(BLDG + "RoofSurface"):
        for poly in roof.iter(GML + "Polygon"):
            ext = poly.find(GML + "exterior")
            ring = _coords(ext) if ext is not None else None
            if ring is None or abs(ring_area(ring[:, :2])) < ROOF_MIN_AREA_M2:
                continue
            holes = [h for h in (_coords(i) for i in poly.findall(GML + "interior")) if h is not None]
            out.append({"ring": ring.round(2).tolist(), "holes": [h.round(2).tolist() for h in holes]})
    return out


def _parse_roofs(stream: Any, wanted: set[str]) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for _, el in ET.iterparse(stream, events=("end",)):
        if el.tag != BLDG + "Building":
            continue
        bid = el.get(GML + "id") or ""
        if bid in wanted:
            roofs = _roofs(el)
            if roofs:
                found[bid] = roofs
        el.clear()
    return found


def roofs_in(bbox: tuple[float, float, float, float], cache: Path, deadline: Deadline, wanted: set[str],
             pkgs: list[dict[str, str]] | None = None) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, str]]]:
    """The LoD2 roof surfaces of the buildings with these ids (those of the LoD1 buildings, which share ids with
    LoD2), and the county packages they came from. A building LoD2 lacks is simply not in the answer."""
    pkgs = building_packages(bbox, "lod2") if pkgs is None else pkgs
    found: dict[str, list[dict[str, Any]]] = {}
    e0, n0, e1, n1 = bbox
    for pkg in pkgs:
        path = _package(cache, pkg, deadline, "lod2")
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if not info.filename.lower().endswith(".gml"):
                    continue
                sb = _sheet_bbox(z, info)
                if sb is None or sb[2] < e0 or sb[0] > e1 or sb[3] < n0 or sb[1] > n1:
                    continue
                deadline.check()
                with z.open(info) as f:
                    found.update(_parse_roofs(io.BufferedReader(f), wanted))
    return found, pkgs


# ----------------------------------------------------------------------------- roads

BDOT10K = "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/{voiv}/{teryt}_GML.zip"
ROAD_LAYER = "OT_SKJZ_L"  # carriageways, with measured surface width
ROAD_WIDTH_M = {  # used when a carriageway has no width
    "autostrada": 11.0, "droga ekspresowa": 10.0, "droga główna ruchu przyspieszonego": 9.0,
    "droga główna": 8.0, "droga zbiorcza": 7.0, "droga lokalna": 6.0, "droga dojazdowa": 5.0, "inna": 4.0,
}
SKIP_POSITION = ("tunel", "pod ", "most", "wiadukt", "estakad")  # not on the ground surface


class RangeFile(io.RawIOBase):
    """A remote file read with HTTP range requests, so zipfile can pull single members of a big zip."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self.size = int(r.headers["Content-Length"])
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            raise ArchiError(f"Could not open {url} ({exc}).") from exc

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


@dataclass
class Road:
    id: str
    kind: str
    name: str
    surface: str
    width_m: float
    width_source: str  # measured | class default
    line: np.ndarray  # (n, 2) EPSG:2180 centreline


def bdot_layers(cache: Path, teryt: str, layers: tuple[str, ...], deadline: Deadline) -> dict[str, Path]:
    """The county's BDOT10k layers (such as OT_SKJZ_L), each pulled out of the package once and cached as its own
    zip; a layer the package lacks is left out of the answer."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = {layer: cache / f"{teryt}_{layer}.zip" for layer in layers}
    fresh = {layer: p for layer, p in paths.items()
             if p.is_file() and (time.time() - p.stat().st_mtime) < CACHE_DAYS * 86400}
    missing = [layer for layer in layers if layer not in fresh]
    if not missing:
        return fresh
    deadline.check()
    url = BDOT10K.format(voiv=teryt[:2], teryt=teryt)
    try:
        with zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=4 << 20)) as z:
            for layer in missing:
                member = next((i for i in z.infolist() if i.filename.endswith(f"__{layer}.xml")), None)
                if member is None:
                    continue
                data = z.read(member)
                tmp = paths[layer].with_suffix(".part")
                with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as out:
                    out.writestr(f"{teryt}_{layer}.xml", data)
                tmp.replace(paths[layer])
                fresh[layer] = paths[layer]
                deadline.check()
    except (zipfile.BadZipFile, urllib.error.URLError, TimeoutError) as exc:
        raise ArchiError(f"Could not read the BDOT10k package for county {teryt} ({exc}). Try again later.") from exc
    return fresh


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xy(el: Any) -> list[np.ndarray]:
    return [np.array(p.text.split(), dtype=np.float64).reshape(-1, 2) for p in el.iter()
            if _local(p.tag) in ("posList", "pos") and p.text]


def bdot_features(path: Path, layer: str, bbox: tuple[float, float, float, float]):
    """(attributes, kind, parts) of each feature of a cached BDOT10k layer that reaches into the area.

    kind is "Point", "LineString" or "Polygon". Parts are (n, 2) arrays of points or lines; for polygons each part
    is a list of rings, the outline first and then its holes.
    """
    e0, n0, e1, n1 = bbox
    with zipfile.ZipFile(path) as z, z.open(z.infolist()[0]) as f:
        for _, el in ET.iterparse(io.BufferedReader(f), events=("end",)):
            if not el.tag.endswith(layer):
                continue
            # BDOT10k uses GML 3.2, the 3D buildings GML 3.1: match tags by local name
            props = {_local(c.tag): (c.text or "").strip() for c in el}
            props["id"] = next((v for k, v in el.attrib.items() if k.endswith("}id")), "")
            polygons = [[*(_xy(e) for e in poly if _local(e.tag) == "exterior"),
                         *(_xy(e) for e in poly if _local(e.tag) == "interior")] for poly in el.iter()
                        if _local(poly.tag) == "Polygon"]
            polygons = [[np.vstack(r) for r in rings if r] for rings in polygons]
            polygons = [rings for rings in polygons if rings]
            if polygons:
                kind, parts = "Polygon", polygons
            else:
                lines = [np.vstack(_xy(g)) for g in el.iter()
                         if _local(g.tag) in ("LineString", "Curve") and _xy(g)]
                kind, parts = ("LineString", lines) if lines else ("Point", _xy(el))
            el.clear()
            if not parts:
                continue
            allc = np.vstack([np.vstack(q) if isinstance(q, list) else q for q in parts])
            if allc[:, 0].max() < e0 or allc[:, 0].min() > e1 or allc[:, 1].max() < n0 or allc[:, 1].min() > n1:
                continue
            yield props, kind, parts


def roads_in(bbox: tuple[float, float, float, float], counties: list[str], cache: Path, deadline: Deadline
             ) -> list[Road]:
    """Carriageways from BDOT10k crossing the area, for the given county TERYT codes."""
    roads: list[Road] = []
    for teryt in counties:
        path = bdot_layers(cache, teryt, (ROAD_LAYER,), deadline).get(ROAD_LAYER)
        if path is None:
            raise ArchiError(f"The BDOT10k package for county {teryt} has no carriageway layer.")
        for props, _, parts in bdot_features(path, ROAD_LAYER, bbox):
            line = np.vstack(parts)
            position = props.get("polozenie", "").lower()
            if any(s in position for s in SKIP_POSITION):
                continue
            kind = props.get("klasaDrogi", "inna")
            try:
                width, source = float(props["szerokoscNawierzchni"]), "measured"
            except (KeyError, ValueError):
                width, source = ROAD_WIDTH_M.get(kind, 5.0), "class default"
            if width <= 0:
                width, source = ROAD_WIDTH_M.get(kind, 5.0), "class default"
            name = " ".join(p for p in (props.get("ulicaCecha", ""), props.get("ulicaNazwa1", "")) if p)
            roads.append(Road(props["id"], kind, name, props.get("materialNawierzchni", ""), width, source, line))
        deadline.check()
    return roads


# land under roads and railways; squares; transport complexes, of which car parks are kept
STREET_LAND = {"OT_PTKM_A": "roads", "OT_PTPL_A": "squares", "OT_KUKO_A": "parking"}
PARKING = "parking"
CLIP_MARGIN_M = 30.0


def clipped(shape: Any, bbox: tuple[float, float, float, float]) -> list[list[list[list[float]]]]:
    """A shape cut to the area and a margin around it, as polygons (rings of [e, n], the outline first)."""
    e0, n0, e1, n1 = bbox
    m = CLIP_MARGIN_M
    shape = shapely.make_valid(shape).intersection(shapely.box(e0 - m, n0 - m, e1 + m, n1 + m))
    out = []
    for g in getattr(shape, "geoms", [shape]):
        if g.geom_type == "Polygon" and g.area > 0.5:
            out.append([np.round(np.asarray(g.exterior.coords), 2).tolist()]
                       + [np.round(np.asarray(r.coords), 2).tolist() for r in g.interiors])
        elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
            out += clipped(g, bbox)
    return out


def street_land_in(bbox: tuple[float, float, float, float], counties: list[str], cache: Path, deadline: Deadline
                   ) -> dict[str, list[list[list[list[float]]]]]:
    """BDOT10k's land under roads and railways, its squares and its car parks, reaching into the area: {"roads",
    "squares", "parking"}, each a list of polygons. Where the land register gives no land use (Warsaw, for one), the
    land under roads is the street from facade to facade, which tells sidewalks from plots."""
    out: dict[str, list[Any]] = {"roads": [], "squares": [], "parking": []}
    for teryt in counties:
        for layer, path in bdot_layers(cache, teryt, tuple(STREET_LAND), deadline).items():
            for props, kind, parts in bdot_features(path, layer, bbox):
                if STREET_LAND[layer] == "parking" and props.get("rodzaj", "") != PARKING:
                    continue  # filling stations, depots, stations
                if kind == "Polygon":
                    for rings in parts:
                        if len(rings[0]) >= 4:
                            out[STREET_LAND[layer]] += clipped(Polygon(rings[0], [r for r in rings[1:]
                                                                                  if len(r) >= 4]), bbox)
            deadline.check()
    return out


SLOPE_LAYERS = ("OT_RTLW_L", "OT_BUZM_L")  # height lines (contours, slopes, ravines); earthworks
SLOPE = "skarpa"
MIN_WIDTH_M = 0.5  # an earthwork narrower than this at its crown or base is drawn by its middle line


def slopes_in(bbox: tuple[float, float, float, float], counties: list[str], cache: Path, deadline: Deadline
              ) -> list[dict[str, Any]]:
    """Slopes and earthworks reaching into the area, as lines: [{"kind", "line"}], kind "slope" (the top edge of a
    slope, as BDOT10k draws it), "embankment", "cutting" or "dike".

    BDOT10k draws an earthwork by its middle line, with the widths of its crown and base; it is given here by the
    edges of both, where they are known, which is how a site plan shows it."""
    kinds = {"nasyp": "embankment", "fosa sucha lub wykop": "cutting", "wał przeciwpowodziowy lub grobla": "dike"}
    e0, n0, e1, n1 = bbox
    m = CLIP_MARGIN_M
    frame = shapely.box(e0 - m, n0 - m, e1 + m, n1 + m)
    out: list[dict[str, Any]] = []

    def add(kind: str, line: Any) -> None:
        for g in getattr(line, "geoms", [line]):
            if g.geom_type == "LineString" and g.length > 0.5:
                out.append({"kind": kind, "line": np.round(np.asarray(g.coords), 2).tolist()})

    def width(props: dict[str, str], key: str) -> float:
        try:
            return float(props.get(key, "") or 0)
        except ValueError:
            return 0.0

    for teryt in counties:
        for layer, path in bdot_layers(cache, teryt, SLOPE_LAYERS, deadline).items():
            for props, kind, parts in bdot_features(path, layer, bbox):
                what = props.get("rodzaj", "")
                if kind != "LineString" or (layer == "OT_RTLW_L" and what != SLOPE):
                    continue
                for pts in parts:
                    if len(pts) < 2:
                        continue
                    line = LineString(pts)
                    if layer == "OT_RTLW_L":
                        add("slope", line.intersection(frame))
                        continue
                    edges = [w for w in (width(props, "szerokoscKorony"), width(props, "szerokoscPodstawy"))
                             if w >= MIN_WIDTH_M]
                    for w in edges or [0.0]:
                        for side in ((-w / 2, w / 2) if w else (0.0,)):
                            off = line.offset_curve(side, quad_segs=4, join_style="mitre") if side else line
                            add(kinds.get(what, "embankment"), off.intersection(frame))
            deadline.check()
    return out


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
