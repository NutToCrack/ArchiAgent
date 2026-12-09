"""Clients for the public services that site models are built from.

GUGiK (Polish Head Office of Geodesy and Cartography), all free for any use:
- ULDK: parcel outlines by parcel id or by point
- UUG: address to coordinates
- NMT point service: terrain heights (1 m elevation model), sampled as a grid
- 3D buildings: LoD1 CityGML per county, cached after the first download

- BDOT10k topographic database: carriageways with measured widths, per county, only the road layer is downloaded
- EGiB land register: every parcel in an area with its land use, from the national WFS

OpenStreetMap tiles are read in osm.py, zoning in zoning.py.

Only these functions go online. Requests carry a generic User-Agent and only the area being modelled.
"""

from __future__ import annotations

import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ArchiError, Deadline
from .geo import parse_wkt_polygons, ring_area

USER_AGENT = "archi-site/0.1 (local architectural model tool)"
ULDK = "https://uldk.gugik.gov.pl/"
UUG = "https://services.gugik.gov.pl/uug/"
NMT_POINTS = "https://services.gugik.gov.pl/nmt/"
BUILDINGS_WMS = "https://integracja.gugik.gov.pl/cgi-bin/ModeleBudynkow3D"
BUILDINGS_BASE = "https://integracja.gugik.gov.pl/Budynki3D/"
EGIB_WFS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/EGIB/WFS/UslugaZbiorcza"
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
    "roads": {"source": "OpenStreetMap roads and paths (OpenFreeMap vector tiles), widths measured in GUGiK "
                        "BDOT10k carriageways (OT_SKJZ_L) where they match",
              "url": "https://openfreemap.org; https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
              "licence": "OpenStreetMap: (c) OpenStreetMap contributors, ODbL; BDOT10k: free for any use"},
    "roads_bdot10k": {"source": "GUGiK BDOT10k carriageways (OT_SKJZ_L), with measured surface widths",
                      "url": "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/",
                      "licence": "Free for any use (Polish open geodata)"},
    "parcels": {"source": "GUGiK land register (EGiB), national WFS built from the county services",
                "url": EGIB_WFS, "licence": "Free for any use (Polish open geodata)"},
    "landcover": {"source": "OpenStreetMap land cover, parks and water (OpenFreeMap vector tiles)",
                  "url": "https://openfreemap.org",
                  "licence": "(c) OpenStreetMap contributors, ODbL; tiles (c) OpenMapTiles"},
    "zoning": {"source": "GUGiK national integration of local plans (KIMPZP) and of general plans (POG), WMS",
               "url": "https://mapy.geoportal.gov.pl/wss/ext/",
               "licence": "Public planning data; the binding text is the plan resolution"},
}


def _request(url: str, data: dict[str, str] | None = None, timeout: float = 60, retries: int = 2) -> bytes:
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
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


def parcels_in(bbox: tuple[float, float, float, float], deadline: Deadline) -> list[LandParcel]:
    """Every parcel touching the area, from GUGiK's national EGiB WFS (built from the county services)."""
    e0, n0, e1, n1 = bbox
    found: dict[str, LandParcel] = {}
    for page in range(WFS_MAX_PAGES):
        deadline.check()
        q = {"SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature", "TYPENAMES": "ms:dzialki",
             "SRSNAME": "urn:ogc:def:crs:EPSG::2180", "COUNT": str(WFS_PAGE), "STARTINDEX": str(page * WFS_PAGE),
             "BBOX": f"{n0},{e0},{n1},{e1},urn:ogc:def:crs:EPSG::2180"}  # northing first in this CRS
        batch = _parse_parcels(_request(EGIB_WFS + "?" + urllib.parse.urlencode(q), timeout=180))
        for p in batch:
            found.setdefault(p.id or f"{p.precinct}/{p.number}/{len(found)}", p)
        if len(batch) < WFS_PAGE:
            break
    return list(found.values())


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


def building_packages(bbox: tuple[float, float, float, float]) -> list[dict[str, str]]:
    """Which county LoD1 packages cover the area, asked at the corners and the centre."""
    e0, n0, e1, n1 = bbox
    found: dict[str, dict[str, str]] = {}
    for e, n in ((e0, n0), (e1, n0), (e0, n1), (e1, n1), ((e0 + e1) / 2, (n0 + n1) / 2)):
        q = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetFeatureInfo", "LAYERS": "lod1",
             "QUERY_LAYERS": "lod1", "STYLES": "", "FORMAT": "image/png", "CRS": "EPSG:2180",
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


def _package(cache: Path, pkg: dict[str, str], deadline: Deadline) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"lod1_{pkg['teryt']}.zip"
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


def _road_layer(cache: Path, teryt: str, deadline: Deadline) -> Path:
    """The county's carriageway layer, pulled out of the BDOT10k package once and cached."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{teryt}_{ROAD_LAYER}.zip"
    if path.is_file() and (time.time() - path.stat().st_mtime) < CACHE_DAYS * 86400:
        return path
    deadline.check()
    url = BDOT10K.format(voiv=teryt[:2], teryt=teryt)
    try:
        with zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=4 << 20)) as z:
            member = next((i for i in z.infolist() if i.filename.endswith(f"__{ROAD_LAYER}.xml")), None)
            if member is None:
                raise ArchiError(f"The BDOT10k package for county {teryt} has no carriageway layer.")
            data = z.read(member)
    except (zipfile.BadZipFile, urllib.error.URLError, TimeoutError) as exc:
        raise ArchiError(f"Could not read the BDOT10k package for county {teryt} ({exc}). Try again later.") from exc
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(f"{teryt}_{ROAD_LAYER}.xml", data)
    tmp.replace(path)
    return path


def roads_in(bbox: tuple[float, float, float, float], counties: list[str], cache: Path, deadline: Deadline
             ) -> list[Road]:
    """Carriageways from BDOT10k crossing the area, for the given county TERYT codes."""
    e0, n0, e1, n1 = bbox
    roads: list[Road] = []
    for teryt in counties:
        path = _road_layer(cache, teryt, deadline)
        with zipfile.ZipFile(path) as z, z.open(z.infolist()[0]) as f:
            for _, el in ET.iterparse(io.BufferedReader(f), events=("end",)):
                if not el.tag.endswith(ROAD_LAYER):
                    continue
                props = {c.tag.rsplit("}", 1)[-1]: (c.text or "").strip() for c in el}
                # BDOT10k uses GML 3.2, the 3D buildings GML 3.1: match tags by local name
                coords = [np.array(p.text.split(), dtype=np.float64).reshape(-1, 2) for p in el.iter()
                          if p.tag.endswith("}posList") and p.text]
                fid = next((v for k, v in el.attrib.items() if k.endswith("}id")), "")
                el.clear()
                if not coords:
                    continue
                line = np.vstack(coords)
                if line[:, 0].max() < e0 or line[:, 0].min() > e1 or line[:, 1].max() < n0 or line[:, 1].min() > n1:
                    continue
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
                roads.append(Road(fid, kind, name, props.get("materialNawierzchni", ""), width, source, line))
            deadline.check()
    return roads


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
