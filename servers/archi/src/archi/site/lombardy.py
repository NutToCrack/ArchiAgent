"""Site data for Lombardy, in EPSG:7791 (RDN2008 / UTM zone 32N).

Regione Lombardia's topographic database (DBGT) gives the buildings with their heights, the carriageways and
pavements, green areas, woods, single trees and slopes; it comes as one GeoPackage (SQLite) per comune. The region's
map server gives the 5 m elevation model, the AGEA orthophoto and the zoning of the municipal plans (PGT, "Tavola
delle previsioni di piano"). Parcels come from the Agenzia delle Entrate's cadastral WFS, addresses from
OpenStreetMap's Nominatim. Roads, water and land cover come from OpenStreetMap as they do in Poland.

The region's map services do not hand out the database's shapes, only pictures and attributes, so the download per
comune is the one way to them. A city's is several hundred megabytes; each is kept in the cache for CACHE_DAYS.

Each function returns what its Polish counterpart in services.py and greenery.py returns, so the job's files and
everything that reads them are the same in both.
"""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import sqlite3
import time
import urllib.error
import urllib.parse
from functools import lru_cache
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import shapely
from PIL import Image, ImageChops, ImageDraw
from shapely import wkb
from shapely.geometry import LineString, Point, Polygon, box

from ..config import ArchiError, Deadline
from ..i18n import tr
from . import services
from .geo import from_site, ring_area, to_site

SERVER = "https://www.cartografia.servizirl.it/"
DTM = SERVER + "arcgis2/rest/services/BaseMap/DTM5_RL_img/ImageServer"
ORTHO = SERVER + "arcgis2/rest/services/BaseMap/Ortofoto2021/ImageServer"
ORTHO_YEAR = 2021
COMUNI = SERVER + "arcgis1/rest/services/territorio/DBGT_Download_Vettoriali/MapServer/2"
PGT = SERVER + "arcgis1/rest/services/territorio/tav_previsioni_b/MapServer"
CADASTRE = "https://wfs.cartografia.agenziaentrate.gov.it/inspire/wfs/owfs01.php"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
# the ArcGIS services work in EPSG:32632, which is EPSG:7791 to within a metre
ARC_SR = 32632

# the licences are those of the region's catalogue records and the cadastre's service page, read 29 Dec 2026
OPEN = ("CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), Regione Lombardia; when you share the result, "
        "name the region, link the licence and say the data was reworked")
SOURCES = {
    "terrain": {"source": "Regione Lombardia DTM 5x5 m (2015), made from the topographic database and LiDAR along "
                          "the rivers, Italian national heights", "url": DTM, "licence": OPEN},
    "buildings": {"source": "Regione Lombardia DBGT volumetric units: footprints with surveyed heights",
                  "url": "https://www.geoportale.regione.lombardia.it", "licence": OPEN},
    "buildings_osm": services.SOURCES["buildings_osm"],
    "parcel": {"source": "Agenzia delle Entrate, cadastral map (INSPIRE WFS)", "url": CADASTRE,
               "licence": "CC BY 4.0, Agenzia delle Entrate (name it as the owner of the data)"},
    "parcels": {"source": "Agenzia delle Entrate, cadastral map (INSPIRE WFS): outlines and numbers, no land use",
                "url": CADASTRE, "licence": "CC BY 4.0, Agenzia delle Entrate (name it as the owner of the data)"},
    "roads": {"source": "OpenStreetMap roads and paths (OpenFreeMap vector tiles), widths measured on the DBGT's "
                        "carriageways where they match", "url": "https://openfreemap.org",
              "licence": "OpenStreetMap: (c) OpenStreetMap contributors, ODbL; DBGT: " + OPEN},
    "street_land": {"source": "Regione Lombardia DBGT carriageways and pedestrian areas, for sidewalks",
                    "url": "https://www.geoportale.regione.lombardia.it", "licence": OPEN},
    "greenery": {"source": "Regione Lombardia DBGT woods and green areas",
                 "url": "https://www.geoportale.regione.lombardia.it", "licence": OPEN},
    "trees": {"source": "Regione Lombardia DBGT single trees: positions surveyed; height, crown and trunk assumed",
              "url": "https://www.geoportale.regione.lombardia.it", "licence": OPEN},
    "slopes": {"source": "Regione Lombardia DBGT slope edges", "url": "https://www.geoportale.regione.lombardia.it",
               "licence": OPEN},
    "landcover": services.SOURCES["landcover"],
    "orthophoto": {"source": f"AGEA orthophoto {ORTHO_YEAR}, 20 cm, served by Regione Lombardia", "url": ORTHO,
                   "licence": "Copyright, not open data (the region's catalogue); AGEA's CC BY 4.0 covers only the photos "
                              "downloaded from AGEA's own geoportal, not this one. Do not publish it without permission"},
    "lanes_orthophoto": {"source": f"Zebra crossings and stop lines traced on the AGEA orthophoto {ORTHO_YEAR}",
                         "url": ORTHO, "licence": "Derived from a photo listed as copyright: ask Regione Lombardia "
                                                  "before publishing what was traced from it"},
    "zoning": {"source": "Regione Lombardia, PGT Tavola delle previsioni di piano: the municipal plans' zones",
               "url": PGT, "licence": OPEN + ". The binding text is the comune's approved PGT"},
}


def _json(url: str, params: dict[str, Any], timeout: float = 120) -> dict[str, Any]:
    body = {k: str(v) for k, v in {"f": "json", **params}.items()}
    raw = services._request(url, body, timeout=timeout)
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except ValueError as exc:
        raise ArchiError(f"{urllib.parse.urlparse(url).netloc} sent no JSON: {raw[:200]!r}") from exc
    if "error" in data:
        raise ArchiError(f"{urllib.parse.urlparse(url).netloc} refused the request "
                         f"({str(data['error'].get('message', ''))[:200]}).")
    return data


def _envelope(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    return {"geometry": ",".join(f"{v:.2f}" for v in bbox), "geometryType": "esriGeometryEnvelope",
            "inSR": ARC_SR, "spatialRel": "esriSpatialRelIntersects"}


# ----------------------------------------------------------------------------- address


@lru_cache(maxsize=256)
def _nominatim(url: str) -> bytes:
    """Kept, as Nominatim's usage policy asks: the same address is not asked twice."""
    return services._request(url)


def geocode(address: str) -> tuple[float, float, str]:
    """Address to (easting, northing, short address), asked of OpenStreetMap's Nominatim, within Lombardy."""
    q = {"q": address, "format": "jsonv2", "addressdetails": "1", "limit": "1", "countrycodes": "it",
         "viewbox": "8.4,46.7,11.5,44.6", "bounded": "1"}
    raw = _nominatim(NOMINATIM + "?" + urllib.parse.urlencode(q))
    try:
        hit = json.loads(raw.decode("utf-8"))[0]
        e, n = to_site(float(hit["lat"]), float(hit["lon"]))
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ArchiError(f"OpenStreetMap found no address '{address}' in Lombardy. Write it as 'Street number, "
                         "Town', or give point [latitude, longitude].") from exc
    a = hit.get("address", {})
    town = a.get("city") or a.get("town") or a.get("village") or a.get("municipality") or ""
    label = ", ".join(x for x in (town, a.get("road"), a.get("house_number")) if x) or address
    return float(e), float(n), label


# ----------------------------------------------------------------------------- comuni and their databases


@dataclass
class Comune:
    name: str
    code: str  # the cadastral code, e.g. F205
    surveyed: str  # the year or years its database was surveyed or updated
    url: str


def comuni_in(bbox: tuple[float, float, float, float]) -> list[Comune]:
    data = _json(COMUNI + "/query", {**_envelope(bbox), "outFields": "NOME_COM,BELFIORE,ANNO_RIL_AGG,DOWNLOAD",
                                     "returnGeometry": "false"})
    found = [Comune(a["NOME_COM"], a.get("BELFIORE") or "", str(a.get("ANNO_RIL_AGG") or ""), a.get("DOWNLOAD") or "")
             for a in (f["attributes"] for f in data.get("features", []))]
    return sorted(found, key=lambda c: c.name)


DB_NAME = "dbgt.gpkg"


def database(comune: Comune, cache: Path, deadline: Deadline) -> Path:
    """The comune's DBGT as a GeoPackage, downloaded once and kept for services.CACHE_DAYS."""
    if not comune.url.startswith("https://www.geoportale.regione.lombardia.it/"):
        raise ArchiError(f"Regione Lombardia publishes no database download for {comune.name}.")
    name = re.sub(r"[^A-Za-z0-9]+", "-", comune.code or comune.name)
    path = cache / f"{name}.gpkg"
    if path.is_file() and time.time() - path.stat().st_mtime < services.CACHE_DAYS * 86400:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    part, unpacked = cache / f"{name}.zip.part", cache / f"{name}.gpkg.part"
    try:
        req = urllib.request.Request(comune.url, headers={"User-Agent": services.USER_AGENT})
        with urllib.request.urlopen(req, timeout=120, context=services.tls_context()) as r, part.open("wb") as out:
            while chunk := r.read(1 << 20):
                deadline.check()
                out.write(chunk)
        with zipfile.ZipFile(part) as z, z.open(DB_NAME) as src, unpacked.open("wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
        unpacked.replace(path)
    except (urllib.error.URLError, TimeoutError, ConnectionError, zipfile.BadZipFile, KeyError) as exc:
        raise ArchiError(f"The database of {comune.name} could not be downloaded ({exc}). Try again later.") from exc
    finally:
        part.unlink(missing_ok=True)
        unpacked.unlink(missing_ok=True)
    return path


def geometry(blob: bytes) -> Any:
    """A GeoPackage geometry: a header, an optional envelope, then WKB."""
    envelope = (0, 32, 48, 48, 64)[(blob[3] >> 1) & 7]
    return wkb.loads(bytes(blob[8 + envelope:]))


def features(path: Path, table: str, bbox: tuple[float, float, float, float], columns: tuple[str, ...] = ()
             ) -> Iterator[tuple[dict[str, Any], Any]]:
    """(attributes, geometry) of a table's features reaching into the area; nothing where a comune's database has no
    such table."""
    e0, n0, e1, n1 = bbox
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        found = db.execute("select column_name from gpkg_geometry_columns where table_name=?", (table,)).fetchone()
        if not found:
            return
        geom = found[0]
        wanted = "".join(f', t."{c}"' for c in columns)
        rows = db.execute(f'select t."{geom}"{wanted} from "{table}" t join "rtree_{table}_{geom}" r on t.rowid = r.id '
                          "where r.maxx >= ? and r.minx <= ? and r.maxy >= ? and r.miny <= ?", (e0, e1, n0, n1))
        for row in rows:
            if row[0] is not None:
                yield dict(zip(columns, row[1:])), geometry(row[0])


def _parts(shape: Any, kind: str) -> list[Any]:
    return [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == kind and not g.is_empty]


def _flat(shape: Any) -> Any:
    return shapely.make_valid(shapely.force_2d(shape))


def _areas(paths: list[Path], table: str, bbox: tuple[float, float, float, float], column: str = "",
           starts: tuple[str, ...] = ()) -> list[Any]:
    """The polygons of a table in the area; with column and starts, those whose code begins so."""
    out = []
    for path in paths:
        for row, shape in features(path, table, bbox, (column,) if column else ()):
            if not column or str(row[column]).startswith(starts):
                out.append(_flat(shape))
    return out


# ----------------------------------------------------------------------------- buildings

MIN_AREA_M2 = 2.0
ELEVATED_M = 0.5  # a volume whose top is no higher above the ground than this is under it: a garage, a cellar


def buildings(comuni: list[tuple[Comune, Path]], bbox: tuple[float, float, float, float], ground: Any,
              deadline: Deadline) -> list[dict[str, Any]]:
    """buildings.json entries from the DBGT's volumetric units. A building has one unit for each part of its own
    height; units of a building with the same height are joined. ground: heights of the ground at (n, 2) points."""
    out: list[dict[str, Any]] = []
    for comune, path in comuni:
        groups: dict[tuple[Any, float], list[tuple[Any, float, float]]] = {}
        for i, (row, shape) in enumerate(features(path, "UN_VOL", bbox, ("UN_VOL_AV", "CEDIUV"))):
            height = float(row["UN_VOL_AV"] or 0.0)
            coords = shapely.get_coordinates(shape, include_z=True)
            if height <= 0 or not len(coords):
                continue
            base = float(np.nanmin(coords[:, 2])) if np.isfinite(coords[:, 2]).any() else math.nan
            flat = _flat(shape)
            at = np.asarray([flat.representative_point().coords[0]])
            floor = float(ground(at)[0])
            base = floor if not math.isfinite(base) else base
            top = base + height
            if top <= floor + ELEVATED_M:
                continue
            key = (row["CEDIUV"] or i, round(top, 1))
            groups.setdefault(key, []).append((flat, base, top))
            if i % 500 == 0:
                deadline.check()
        where = f"DBGT Regione Lombardia, {comune.name.title()}" + (f", surveyed {comune.surveyed}" if comune.surveyed else "")
        for k, units in enumerate(groups.values()):
            shape = units[0][0] if len(units) == 1 else shapely.union_all([u[0] for u in units], grid_size=0.001)
            base, top = min(u[1] for u in units), max(u[2] for u in units)
            for j, poly in enumerate(_parts(shape, "Polygon")):
                if poly.area < MIN_AREA_M2:
                    continue
                out.append({"id": f"dbgt-{comune.code}-{k}" + (f"-{j}" if j else ""),
                            "footprint": np.round(np.asarray(poly.exterior.coords)[:-1, :2], 3).tolist(),
                            "holes": [np.round(np.asarray(r.coords)[:-1, :2], 3).tolist() for r in poly.interiors],
                            "base_h": round(base, 2), "top_h": round(top, 2), "source": where})
    return out


# ----------------------------------------------------------------------------- roads, street land

# AC_VEI_ZON codes: 01.. a carriageway, 02.. junctions, roundabouts and squares; the rest are bays and parking
CARRIAGEWAY = ("01", "02")
CROSS_M = 15.0  # how far to each side of a road's line its carriageway is looked for
WIDTH_STEP_M = 5.0
WIDTH_M = (2.0, 30.0)


def road_widths(paths: list[Path], bbox: tuple[float, float, float, float], deadline: Deadline
                ) -> list[services.Road]:
    """The DBGT's road elements with the width of the carriageway around them, measured across every few metres, as
    roads.from_osm takes BDOT10k's."""
    surface = _areas(paths, "AC_VEI_AC_VEI_SUP_SR", bbox, "AC_VEI_ZON", CARRIAGEWAY)
    if not surface:
        return []
    tree = shapely.STRtree(surface)
    out: list[services.Road] = []
    for path in paths:
        for _, shape in features(path, "EL_STR", bbox):
            for k, line in enumerate(_parts(shapely.force_2d(shape), "LineString")):
                deadline.check()
                widths = []
                for at in np.arange(WIDTH_STEP_M / 2, line.length, WIDTH_STEP_M):
                    p = line.interpolate(at)
                    a, b = line.interpolate(max(at - 1.0, 0.0)), line.interpolate(min(at + 1.0, line.length))
                    d = np.array([b.x - a.x, b.y - a.y])
                    length = float(np.hypot(*d))
                    if length == 0:
                        continue
                    across = np.array([-d[1], d[0]]) / length * CROSS_M
                    cut = LineString([(p.x - across[0], p.y - across[1]), (p.x + across[0], p.y + across[1])])
                    near = tree.query(cut)
                    if not len(near):
                        continue
                    on = shapely.union_all([surface[i] for i in near]).intersection(cut)
                    widths += [s.length for s in _parts(on, "LineString") if s.distance(p) < 0.5]
                width = float(np.median(widths)) if widths else 0.0
                measured = WIDTH_M[0] <= width <= WIDTH_M[1]
                out.append(services.Road(f"dbgt-{len(out)}-{k}", "", "", "", round(width, 2) if measured else 5.0,
                                         "measured" if measured else "class default",
                                         np.asarray(line.coords, dtype=np.float64)))
    return out


def _clipped_union(shapes: list[Any], bbox: tuple[float, float, float, float]) -> list[Any]:
    return services.clipped(shapely.union_all(shapes, grid_size=0.01), bbox) if shapes else []


def street_land(paths: list[Path], bbox: tuple[float, float, float, float]) -> dict[str, list[Any]]:
    """The street from side to side ("roads": carriageways and pedestrian areas together, which tells sidewalks from
    plots), and the surveyed carriageways and parking areas in it, which are drawn as they are."""
    carriageway: list[Any] = []
    parking: list[Any] = []
    vehicles: list[Any] = []
    columns = ("AC_VEI_ZON", "AC_VEI_SED", "AC_VEI_LIV")
    for path in paths:
        for row, shape in features(path, "AC_VEI_AC_VEI_SUP_SR", bbox, columns):
            shape = _flat(shape)
            vehicles.append(shape)
            if not str(row["AC_VEI_ZON"]).startswith(CARRIAGEWAY):
                parking.append(shape)
            # a deck or an underpass is not the ground: bridges are built from OpenStreetMap's
            elif str(row["AC_VEI_SED"] or "01") == "01" and str(row["AC_VEI_LIV"] or "02") != "01":
                carriageway.append(shape)
    return {"roads": _clipped_union(vehicles + _areas(paths, "AC_PED_AC_PED_SUP_SR", bbox), bbox), "squares": [],
            "parking": _clipped_union(parking, bbox), "carriageways": _clipped_union(carriageway, bbox),
            "area": services.clipped(box(*bbox), bbox)}


# ----------------------------------------------------------------------------- greenery, trees, slopes


def greenery(paths: list[Path], bbox: tuple[float, float, float, float]) -> dict[str, list[Any]]:
    return {"high": _clipped_union(_areas(paths, "BOSCO", bbox), bbox), "medium": [],
            "low": _clipped_union(_areas(paths, "AR_VRD_AR_VRD_SUP", bbox), bbox)}


# the database has where a tree stands and nothing about its size: a middle-sized street tree
TREE_HEIGHT_M, TREE_CROWN_M, TREE_TRUNK_M, TREE_CLEAR_M = 8.0, 2.5, 0.2, 3.0


def _crown() -> tuple[np.ndarray, np.ndarray]:
    """An assumed crown around (0, 0) standing on 0: points and triangles of an ellipsoid."""
    from scipy.spatial import ConvexHull

    half = (TREE_HEIGHT_M - TREE_CLEAR_M) / 2
    points = [(0.0, 0.0, -1.0), (0.0, 0.0, 1.0)]
    for z, turn in ((-0.6, 0.0), (0.0, 0.5), (0.6, 0.0)):
        r = math.sqrt(1 - z * z)
        points += [(r * math.cos((k + turn) * math.pi / 3), r * math.sin((k + turn) * math.pi / 3), z)
                   for k in range(6)]
    v = np.array(points) * [TREE_CROWN_M, TREE_CROWN_M, half] + [0.0, 0.0, TREE_CLEAR_M + half]
    return v, ConvexHull(v).simplices.astype(np.int32)


def trees(paths: list[Path], bbox: tuple[float, float, float, float], ground: Any
          ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """The DBGT's single trees, as greenery.trees_in gives GUGiK's: (records, crown meshes)."""
    e0, n0, e1, n1 = bbox
    at: list[tuple[float, float]] = []
    for path in paths:
        for _, shape in features(path, "ALBERO", bbox):
            x, y = shapely.get_coordinates(shape)[0]
            if e0 <= x <= e1 and n0 <= y <= n1:
                at.append((float(x), float(y)))
    heights = ground(np.asarray(at)) if at else []
    crown_v, crown_f = _crown()
    records, verts = [], []
    for i, ((x, y), h) in enumerate(zip(at, heights)):
        records.append({"id": f"dbgt-tree-{i + 1}", "e": round(x, 2), "n": round(y, 2), "ground": round(float(h), 2),
                        "height": TREE_HEIGHT_M, "trunk_d": TREE_TRUNK_M, "crown_e": round(x, 2),
                        "crown_n": round(y, 2), "crown_r": TREE_CROWN_M, "crown_base": round(float(h) + TREE_CLEAR_M, 2),
                        "crown_top": round(float(h) + TREE_HEIGHT_M, 2), "scanned": ""})
        verts.append(crown_v + [x, y, float(h)])
    meshes = {
        "crown_at": np.arange(len(records) + 1, dtype=np.int64) * len(crown_v),
        "face_at": np.arange(len(records) + 1, dtype=np.int64) * len(crown_f),
        "crown_v": np.vstack(verts) if verts else np.zeros((0, 3)),
        "crown_f": np.tile(crown_f, (len(records), 1)) if records else np.zeros((0, 3), np.int32),
    }
    return records, meshes


def slopes(paths: list[Path], bbox: tuple[float, float, float, float]) -> list[dict[str, Any]]:
    e0, n0, e1, n1 = bbox
    m = services.CLIP_MARGIN_M
    frame = box(e0 - m, n0 - m, e1 + m, n1 + m)
    out = []
    for path in paths:
        for _, shape in features(path, "SCARPT_SCARPT_SUP_L", bbox):
            for g in _parts(shapely.force_2d(shape).intersection(frame), "LineString"):
                if g.length > 0.5:
                    out.append({"kind": "slope", "line": np.round(np.asarray(g.coords), 2).tolist()})
    return out


# ----------------------------------------------------------------------------- terrain and orthophoto

DTM_CELL_M = 5.0
DTM_PAD_M = 20.0


def _export_image(service: str, bbox: tuple[float, float, float, float], width: int, height: int, **more: str
                  ) -> bytes:
    q = {"bbox": ",".join(f"{v:.3f}" for v in bbox), "bboxSR": ARC_SR, "imageSR": ARC_SR,
         "size": f"{width},{height}", "f": "image", **more}
    return services._request(service + "/exportImage?" + urllib.parse.urlencode(q), timeout=180)


def terrain_grid(bbox: tuple[float, float, float, float], resolution: float, deadline: Deadline
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground heights on a regular grid, as services.terrain_grid gives them, taken from the 5 m model."""
    from scipy import ndimage
    from scipy.interpolate import RegularGridInterpolator

    e0, n0, e1, n1 = bbox
    es = np.arange(e0, e1 + resolution * 0.5, resolution)
    ns = np.arange(n0, n1 + resolution * 0.5, resolution)
    w0, s0 = (math.floor((v - DTM_PAD_M) / DTM_CELL_M) * DTM_CELL_M for v in (e0, n0))
    w1, s1 = (math.ceil((v + DTM_PAD_M) / DTM_CELL_M) * DTM_CELL_M for v in (es[-1], ns[-1]))
    cols, rows = int(round((w1 - w0) / DTM_CELL_M)), int(round((s1 - s0) / DTM_CELL_M))
    deadline.check()
    data = _export_image(DTM, (w0, s0, w1, s1), cols, rows, format="tiff", pixelType="F32",
                         interpolation="RSP_BilinearInterpolation")
    try:
        cells = np.asarray(Image.open(io.BytesIO(data)), dtype=np.float64)[::-1]  # south first
    except OSError as exc:
        raise ArchiError("The elevation service of Regione Lombardia sent no grid. Try again later.") from exc
    bad = ~np.isfinite(cells) | (cells < -100.0) | (cells > 5000.0) | (cells == 0.0)
    if bad.all():
        raise ArchiError("Regione Lombardia's elevation model has no heights for this area.")
    if bad.any():
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        cells = cells[tuple(idx)]
    centres_e = w0 + (np.arange(cols) + 0.5) * DTM_CELL_M
    centres_n = s0 + (np.arange(rows) + 0.5) * DTM_CELL_M
    at = RegularGridInterpolator((centres_n, centres_e), cells, bounds_error=False, fill_value=None)
    ee, nn = np.meshgrid(es, ns)
    return es, ns, at(np.column_stack([nn.ravel(), ee.ravel()])).reshape(len(ns), len(es))


ORTHO_PIXEL_M = 0.2


def orthophoto(bbox: tuple[float, float, float, float], deadline: Deadline, path: Path) -> dict[str, Any]:
    """The AGEA photo of the area as a JPEG at `path`, described as services.orthophoto describes GUGiK's."""
    e0, n0, e1, n1 = bbox
    pixel = ORTHO_PIXEL_M
    while ((e1 - e0) / pixel) * ((n1 - n0) / pixel) > services.ORTHO_MAX_PIXELS:
        pixel *= 1.25
    width, height = max(1, round((e1 - e0) / pixel)), max(1, round((n1 - n0) / pixel))
    image = Image.new("RGB", (width, height))
    side = services.ORTHO_TILE_PX
    jobs = [(x, y, min(side, width - x), min(side, height - y))
            for x in range(0, width, side) for y in range(0, height, side)]

    def tile(job: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], Image.Image]:
        x, y, w, h = job
        part = (e0 + (e1 - e0) * x / width, n1 - (n1 - n0) * (y + h) / height,
                e0 + (e1 - e0) * (x + w) / width, n1 - (n1 - n0) * y / height)
        data = _export_image(ORTHO, part, w, h, format="jpg")
        if not data.startswith(b"\xff\xd8"):
            raise ArchiError("The orthophoto service of Regione Lombardia did not return an image.")
        return job, Image.open(io.BytesIO(data)).convert("RGB")

    with ThreadPoolExecutor(services.ORTHO_WORKERS) as pool:
        for job, part in pool.map(tile, jobs):
            deadline.check()
            image.paste(part, (job[0], job[1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)
    return {"file": path.name, "bbox": [e0, n0, e1, n1], "pixel_m": round((e1 - e0) / width, 4),
            "size_px": [width, height], "year": ORTHO_YEAR, "sheet": "AGEA", "native_pixel_m": ORTHO_PIXEL_M}


# ----------------------------------------------------------------------------- cadastre

# the service refuses some boxes at one page size and answers them at another (seen December 2026)
PAGES = (500, 499, 1000, 100)
MAX_PAGES = 40
ROAD_NUMBERS = ("STRAD",)


def _parse_parcels(xml: bytes) -> tuple[list[services.LandParcel], int]:
    """Parcels of one answer and how many features it held. The WFS gives latitude first, in EPSG:6706, which is
    ETRS89 as EPSG:7791 is."""
    root = ET.fromstring(xml)
    if root.tag.endswith("ExceptionReport"):  # also ServiceExceptionReport
        text = " ".join(t.strip() for t in root.itertext() if t.strip())
        raise ArchiError(f"The cadastral service refused the request ({text[:200]}).")
    out, count = [], 0
    for el in root.iter():
        if not el.tag.endswith("}CadastralParcel"):
            continue
        count += 1
        ref = next((c.text or "" for c in el if c.tag.endswith("}INSPIREID_LOCALID")), "").strip()
        polygons = []
        for poly in el.iter():
            if not poly.tag.endswith("}Polygon"):
                continue
            rings = []
            for part in poly:
                for pl in part.iter():
                    if pl.tag.endswith("}posList") and pl.text:
                        ll = np.array(pl.text.split(), dtype=np.float64).reshape(-1, 2)
                        e, n = to_site(ll[:, 0], ll[:, 1])
                        rings.append(np.column_stack([e, n]))
            if rings:
                polygons.append(rings)
        if not polygons:
            continue
        code, sheet, number = _reference(ref)
        area = sum(abs(ring_area(p[0])) - sum(abs(ring_area(r)) for r in p[1:]) for p in polygons)
        out.append(services.LandParcel(
            id=ref, number=number, precinct=sheet, commune=code,
            uses=["dr"] if number.upper().startswith(ROAD_NUMBERS) else [], area_m2=round(area, 1),
            polygons=polygons))
    return out, count


def _reference(ref: str) -> tuple[str, str, str]:
    """(comune code, sheet, number) of a national reference such as IT.AGE.PLA.F205_039000.20: the sheet is the
    first four digits after the code."""
    m = re.match(r"(?:IT\.AGE\.PLA\.)?([A-Z]\d{3})[A-Z]?_?(\d{4})\w*\.(.+)$", ref)
    return (m[1], str(int(m[2])), m[3]) if m else ("", "", ref.rsplit(".", 1)[-1])


def _parcel_page(box_text: str, start: int, deadline: Deadline) -> tuple[list[services.LandParcel], int, int]:
    """One page of parcels: (parcels, features answered, the page size the service accepted)."""
    for k, size in enumerate(PAGES):
        deadline.check()
        q = {"language": "ita", "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature",
             "TYPENAMES": "CP:CadastralParcel", "SRSNAME": "urn:ogc:def:crs:EPSG::6706", "COUNT": str(size),
             "STARTINDEX": str(start), "BBOX": box_text}
        try:
            parcels, count = _parse_parcels(services._request(CADASTRE + "?" + urllib.parse.urlencode(q),
                                                              timeout=180))
            return parcels, count, size
        except ArchiError:
            if k == len(PAGES) - 1:
                raise
    raise AssertionError("unreachable")


def parcels_in(bbox: tuple[float, float, float, float], deadline: Deadline) -> list[services.LandParcel]:
    e0, n0, e1, n1 = bbox
    lat, lon = from_site(np.array([e0, e1, e0, e1]), np.array([n0, n0, n1, n1]))
    box_text = f"{lat.min():.7f},{lon.min():.7f},{lat.max():.7f},{lon.max():.7f}"
    found: dict[str, services.LandParcel] = {}
    start = 0
    for _ in range(MAX_PAGES):
        parcels, count, size = _parcel_page(box_text, start, deadline)
        for p in parcels:
            found.setdefault(p.id, p)
        start += count
        if count < size:
            break
    return list(found.values())


def parcel_at(east: float, north: float, deadline: Deadline, names: dict[str, str]) -> services.Parcel:
    at = Point(east, north)
    for p in parcels_in((east - 2, north - 2, east + 2, north + 2), deadline):
        if any(Polygon(rings[0], rings[1:]).buffer(0).covers(at) for rings in p.polygons):
            return services.Parcel(id=p.id, polygons=p.polygons, county="", commune=names.get(p.commune, p.commune),
                                   region=p.precinct, number=p.number)
    raise ArchiError(f"The cadastre has no parcel at {east:.1f}, {north:.1f}.")


# ----------------------------------------------------------------------------- zoning

# the zones of the PGT table, bottom first: layer, its colour
ZONES = ((19, (232, 240, 180)), (21, (186, 224, 176)), (20, (240, 176, 132)), (18, (150, 186, 232)),
         (12, (196, 132, 112)), (13, (224, 140, 224)), (14, (184, 150, 224)))
ZONE_NAMES = {19: "Aree agricole", 21: "Aree di valore paesaggistico-ambientale", 20: "Tessuto urbano consolidato",
              18: "Servizi e impianti", 12: "Nuclei di antica formazione", 13: "Ambiti di trasformazione",
              14: "Ambiti di rigenerazione"}
# designations that lie over a use zone: hatched, so the use under them still shows
OVERLAYS = (12, 13, 14)
# limits drawn as outlines over the zones
LIMITS = ((27, "Fascia di rispetto stradale"), (28, "Fascia di rispetto ferroviario"),
          (29, "Fascia di rispetto cimiteriale"), (31, "Fascia di rispetto da pozzi e sorgenti"))
CONSOLIDATED_COLOURS = {"RESIDENZIALE": (240, 176, 132), "TERZIARIO": (232, 128, 128),
                        "COMMERCIALE": (232, 128, 176), "PRODUTTIVA": (176, 160, 208), "PRODUTTIVO": (176, 160, 208)}
TRANSPORT_COLOUR = (210, 210, 210)
ZONE_PX = 3000


def _rings_shape(rings: list[list[list[float]]]) -> Any:
    """An Esri polygon's rings, outlines and holes alike, as one shape: inside an odd number of them is inside."""
    shape = Polygon()
    for ring in rings:
        if len(ring) >= 4:
            shape = shape.symmetric_difference(shapely.make_valid(Polygon([p[:2] for p in ring])))
    return shape


def _plan_features(layer: int, bbox: tuple[float, float, float, float], deadline: Deadline
                   ) -> list[tuple[dict[str, Any], Any]]:
    out: list[tuple[dict[str, Any], Any]] = []
    for _ in range(MAX_PAGES):
        deadline.check()
        data = _json(f"{PGT}/{layer}/query", {**_envelope(bbox), "outSR": ARC_SR, "outFields": "*",
                                              "returnGeometry": "true", "geometryPrecision": 2,
                                              "resultOffset": len(out)})
        batch = data.get("features", [])
        out += [(f["attributes"], _rings_shape(f.get("geometry", {}).get("rings", []))) for f in batch]
        if not (data.get("exceededTransferLimit") and batch):
            break
    return out


def _label(layer: int, a: dict[str, Any]) -> str:
    if layer == 20 and str(a.get("DCOD_DEST1") or "").strip():
        return f"{ZONE_NAMES[layer]}: {str(a['DCOD_DEST1']).strip().lower()}"
    if layer == 18 and str(a.get("DTIPO_SERV") or "").strip():
        return f"{ZONE_NAMES[layer]}: {str(a['DTIPO_SERV']).strip().lower()}"
    return ZONE_NAMES[layer]


def zoning_in(bbox: tuple[float, float, float, float], plot: list[Any] | None, out_dir: Path,
              deadline: Deadline) -> dict[str, Any]:
    """The municipal plans' zones over the area: an image in out_dir and what zoning.json records."""
    e0, n0, e1, n1 = bbox
    res = max(0.25, max(e1 - e0, n1 - n0) / ZONE_PX)
    width, height = max(1, round((e1 - e0) / res)), max(1, round((n1 - n0) / res))
    frame = box(*bbox)
    out_dir.mkdir(parents=True, exist_ok=True)
    zones: list[tuple[str, tuple[int, int, int], dict[str, Any], Any, int]] = []
    for layer, colour in ZONES:
        for a, shape in _plan_features(layer, bbox, deadline):
            shape = shape.intersection(frame)
            if shape.is_empty:
                continue
            if layer == 20:
                use = str(a.get("DCOD_DEST1") or "").strip().upper()
                colour_of = TRANSPORT_COLOUR if "TRASPORTO" in use else CONSOLIDATED_COLOURS.get(use, colour)
            else:
                colour_of = colour
            zones.append((_label(layer, a), colour_of, a, shape, layer))
    limits = [(name, a, shape.intersection(frame)) for layer, name in LIMITS
              for a, shape in _plan_features(layer, bbox, deadline)]
    at = "plot" if plot else "centre"
    meta: dict[str, Any] = {"bbox": list(bbox), "resolution_m": res, "layers": {}, "plans": [], at: {}}
    if not zones:
        return meta

    # which use zone each pixel is in (the upper layers cover the lower), and where each overlay lies
    labels = sorted({z[0] for z in zones})
    index = Image.new("L", (width, height), 0)
    picture = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw_index, draw = ImageDraw.Draw(index), ImageDraw.Draw(picture)

    def pixels(coords: Any) -> list[tuple[float, float]]:
        return [((x - e0) / res, (n1 - y) / res) for x, y in np.asarray(coords)[:, :2]]

    def mask_of(shape: Any) -> Image.Image:
        mask = Image.new("1", (width, height), 0)
        m = ImageDraw.Draw(mask)
        for poly in _parts(shape, "Polygon"):
            part = Image.new("1", (width, height), 0)
            d = ImageDraw.Draw(part)
            d.polygon(pixels(poly.exterior.coords), fill=1)
            for ring in poly.interiors:
                d.polygon(pixels(ring.coords), fill=0)
            m.bitmap((0, 0), part, fill=1)
        return mask

    colours: dict[str, tuple[int, int, int]] = {}
    hatched: dict[str, Image.Image] = {}
    step = max(8, round(3.0 / res))  # between hatch lines, 3 m on the ground
    for label, colour, _, shape, layer in zones:
        colours[label] = colour
        mask = mask_of(shape)
        if layer in OVERLAYS:
            hatched.setdefault(label, Image.new("1", (width, height), 0)).paste(1, (0, 0), mask)
            lines = Image.new("1", (width, height), 0)
            d = ImageDraw.Draw(lines)
            for k in range(-height + OVERLAYS.index(layer) * step // len(OVERLAYS), width, step):
                d.line([(k, height), (k + height, 0)], fill=1, width=max(2, step // 7))
            picture.paste((*colour, 255), (0, 0), ImageChops.logical_and(lines, mask))
        else:
            draw_index.bitmap((0, 0), mask, fill=labels.index(label) + 1)
            draw.bitmap((0, 0), mask, fill=(*colour, 255))
        edge = (*colour, 255) if layer in OVERLAYS else (90, 90, 90, 255)
        for poly in _parts(shape, "Polygon"):
            draw.line(pixels(poly.exterior.coords), fill=edge, width=1)
    for _, _, shape in limits:
        for poly in _parts(shape, "Polygon"):
            draw.line(pixels(poly.exterior.coords), fill=(200, 0, 0, 255), width=max(2, int(round(0.6 / res))))
    picture.save(out_dir / "pgt.png", optimize=True)
    grid = np.asarray(index)
    masks = {labels[i - 1]: grid == i for i in np.unique(grid) if i}
    masks.update({label: np.asarray(mask, dtype=bool) for label, mask in hatched.items()})
    covered = np.logical_or.reduce(list(masks.values())) if masks else grid > 0
    cover = float(covered.mean())
    shares = {label: round(float(mask.sum() / max(covered.sum(), 1)), 3) for label, mask in masks.items()}
    meta["layers"]["pgt"] = {"file": "pgt.png", "coverage": round(cover, 3),
                             "zones": dict(sorted(shares.items(), key=lambda kv: -kv[1])),
                             "colours": {k: list(colours[k]) for k in shares},
                             "hatched": sorted(hatched)}
    meta["plans"] = [{"name": f"PGT {name.title()}"} for name in
                     sorted({str(z[2].get("NOME_COM") or "").strip() for z in zones} - {""})]

    # the zones on the plot, or at the middle of the area
    target = shapely.union_all([shapely.make_valid(Polygon(rings[0], rings[1:])) for rings in plot]) if plot \
        else Point((e0 + e1) / 2, (n0 + n1) / 2).buffer(1.0)
    at_target: dict[str, dict[str, Any]] = {}
    for label, _, a, shape, _ in zones:
        share = shape.intersection(target).area / max(target.area, 1e-9)
        if share < 0.03:
            continue
        rec = at_target.setdefault(label, {"designation": label, "share_of_plot": 0.0})
        rec["share_of_plot"] = round(min(rec["share_of_plot"] + share, 1.0), 3)
        for key, column in (("plan_sheet", "SCHEDA_NEW"), ("note", "NOTE")):
            value = str(a.get(column) or "").strip()
            if value and not value.endswith("/"):
                rec.setdefault(key, value)
    near = [name for name, _, shape in limits if shape.intersects(target)]
    if at_target:
        meta[at]["pgt"] = sorted(at_target.values(), key=lambda z: -z["share_of_plot"])
    if near:
        meta[at]["limits"] = sorted(set(near))
    return meta


# ----------------------------------------------------------------------------- paint across the road

READ_PIXEL_M = 0.1  # the reader of paint takes pixels of this size: the 20 cm photo is enlarged to it
READ_MAX_M = 1000.0  # a wider area would take too long and too much memory enlarged
PLAIN_STANDS, PLAIN_UNSEEN, PLAIN_BRIGHT = 0.05, 0.2, 60.0  # next to nothing stands out, on ground well seen
SAME_M = 3.0  # two calculated crossings this near are one, mapped twice


def _plain(look: Any, crossing: dict[str, Any]) -> bool:
    """Whether the photo shows bare road where a calculated crossing is. zebras.Look.bare also asks that no zebra's
    beat is near, which on a junction full of zebras one always is."""
    shape = shapely.union_all([Polygon(s) for s in crossing["stripes"]]).convex_hull
    x0, y0, x1, y1 = shape.bounds
    j, i = np.flatnonzero((look.e >= x0) & (look.e <= x1)), np.flatnonzero((look.n >= y0) & (look.n <= y1))
    if not len(i) or not len(j):
        return False
    on = shapely.contains_xy(shape, *np.meshgrid(look.e[j], look.n[i]))
    window = np.ix_(i, j)
    return bool(on.any()) and float(look.above[window][on].mean()) < PLAIN_STANDS \
        and float(look.unseen[window][on].mean()) < PLAIN_UNSEEN \
        and float(np.median(look.bright[window][on])) >= PLAIN_BRIGHT


def painted_across(gis: Path, roads: list[dict[str, Any]], buildings: list[dict[str, Any]], deadline: Deadline,
                   warnings: list[str], sources: dict[str, Any], now: str) -> None:
    """Zebra crossings, cycle crossings and stop lines traced on the orthophoto, into lanes.json: they replace the
    calculated crossings they lie on. Lane lines stay the calculated ones, and arrows and signs are not read."""
    from . import lane_detect, lane_trace, lanes

    files = [gis / n for n in ("lanes.json", "orthophoto.json", "orthophoto.jpg", "street_land.json")]
    if not all(f.is_file() for f in files):
        return
    data, info, land = (json.loads(files[i].read_text(encoding="utf-8")) for i in (0, 1, 3))
    e0, n0, e1, n1 = info["bbox"]
    if max(e1 - e0, n1 - n0) > READ_MAX_M or float(info["pixel_m"]) > lane_detect.PIXEL_BARS_M:
        warnings.append(tr("site.it_paint_too_large"))
        return
    deadline.check()
    if (gis / "greenery.json").is_file():
        land.update(json.loads((gis / "greenery.json").read_text(encoding="utf-8")))
    size = [round((e1 - e0) / READ_PIXEL_M), round((n1 - n0) / READ_PIXEL_M)]
    enlarged = gis / "orthophoto-enlarged.jpg"
    try:
        with Image.open(files[2]) as photo:
            photo.convert("RGB").resize((size[0], size[1]), Image.LANCZOS).save(enlarged, quality=95)
        read = lane_trace.read_bars(
            lane_detect.Photo(enlarged, {**info, "size_px": size, "pixel_m": READ_PIXEL_M}), roads, buildings, land,
            data.get("crossing_points", []))
    except (OSError, ValueError) as exc:
        warnings.append(tr("site.lane_detect_failed", error=str(exc)))
        return
    finally:
        enlarged.unlink(missing_ok=True)
    kept = [c for c in data["crossings"] if c.get("edited")]
    crossings, _ = lane_detect.crossings_with_traced(read, [c for c in data["crossings"] if not c.get("edited")])
    out: list[dict[str, Any]] = list(kept)
    for c in crossings:
        if c.get("source") == "osm" and (read["look"] is not None and _plain(read["look"], c)
                                         or any(np.hypot(c["centre"][0] - o["centre"][0],
                                                         c["centre"][1] - o["centre"][1]) < SAME_M for o in out)):
            continue
        out.append(c)
    stops = read["traced_stops"]
    data["crossings"] = out
    data["lines"] = lanes.trim(data["lines"], out, roads) + stops
    files[0].write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    traced = sum(c.get("source") == "orthophoto" for c in out)
    sources["lanes_orthophoto"] = {**SOURCES["lanes_orthophoto"], "fetched": now, "crossings": traced,
                                   "stop_lines": len(stops)}
    warnings.append(tr("site.it_paint_read", crossings=traced, stops=len(stops), year=ORTHO_YEAR))


# ----------------------------------------------------------------------------- one fetch


def address_of_parcel(parcel_id: str) -> bool:
    """A Lombard cadastral reference, such as IT.AGE.PLA.F205_039000.20."""
    return bool(re.match(r"^(IT\.AGE\.PLA\.)?[A-M]\d{3}[A-Z]?_\d", parcel_id.strip(), re.IGNORECASE))


def gather(area: tuple[float, float, float, float], layers: list[str], gis: Path, cache: Path, deadline: Deadline,
           warnings: list[str], sources: dict[str, Any], now: str, parcel: services.Parcel | None,
           names: dict[str, str]) -> dict[str, Any]:
    """Downloads the layers asked for into the job's 00-gis folder, in the files a fetch in Poland writes. Returns
    what the fetch reports on. A layer that cannot be had is a warning, as in Poland."""
    from . import osm, roads as road_shapes

    def keep(name: str, default: Any) -> Any:
        path = gis / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    def save(name: str, value: Any) -> None:
        (gis / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def used(layer: str, **more: Any) -> None:
        sources[layer] = {**SOURCES[layer], "fetched": now, **more}

    side = max(area[2] - area[0], area[3] - area[1])
    resolution = 1.0 if side <= 400 else 2.0 if side <= 800 else 4.0
    if "terrain" in layers or not (gis / "terrain.npz").is_file():
        es, ns, grid = terrain_grid(area, resolution, deadline)
        np.savez_compressed(gis / "terrain.npz", es=es, ns=ns, heights=grid.astype(np.float32))
        used("terrain", resolution_m=resolution, source_cell_m=DTM_CELL_M, points_per_request=0)
        warnings.append(tr("site.it_dtm"))
    else:
        t = np.load(gis / "terrain.npz")
        es, ns, grid = t["es"], t["ns"], t["heights"]
        resolution = float(es[1] - es[0])

    def ground(pts: np.ndarray) -> np.ndarray:
        from scipy.interpolate import RegularGridInterpolator

        at = RegularGridInterpolator((np.asarray(ns, dtype=float), np.asarray(es, dtype=float)),
                                     np.asarray(grid, dtype=float), bounds_error=False, fill_value=None)
        return at(np.column_stack([pts[:, 1], pts[:, 0]]))

    comuni = comuni_in(area)
    databases: list[tuple[Comune, Path]] = []
    if {"terrain", "buildings", "roads", "greenery", "trees"} & set(layers):
        for comune in comuni:
            try:
                databases.append((comune, database(comune, cache / "dbgt", deadline)))
            except ArchiError as exc:
                warnings.append(tr("site.it_database_failed", name=comune.name.title(), error=str(exc)))
    paths = [path for _, path in databases]
    where = [c.name.title() for c, _ in databases]

    if "terrain" in layers and paths:
        save("slopes.json", slopes(paths, area))
        used("slopes", comuni=where)

    osm_data = None
    if {"roads", "landcover", "buildings"} & set(layers):
        try:
            osm_data = osm.osm_in(area, cache / "osm", deadline)
        except ArchiError as exc:
            warnings.append(tr("site.no_osm", error=str(exc)))

    built: list[dict[str, Any]] = keep("buildings.json", [])
    if "buildings" in layers:
        built = buildings(databases, area, ground, deadline)
        sources.pop("buildings_osm", None)
        if databases:
            used("buildings", comuni=where)
            years = ", ".join(f"{c.name.title()} {c.surveyed}" for c, _ in databases if c.surveyed)
            if years:
                warnings.append(tr("site.it_survey", years=years))
        if osm_data is not None:  # built since the comune's survey, or a comune whose database could not be had
            found = [{"id": f"osm-{i + 1}", "polygons": [b["rings"]], "floors": None, "height": b["height"]}
                     for i, b in enumerate(osm_data.buildings)
                     # OpenStreetMap's reach past the area, where the database was not asked
                     if shapely.make_valid(Polygon(b["rings"][0])).intersects(box(*area))]
            added = services.fill_missing(built, found, ground, "OpenStreetMap")
            if added:
                used("buildings_osm", added=len(added))
                built += added
        big = services.big_guessed(built)
        if big:
            warnings.append(tr("site.big_guessed", n=len(big), list=", ".join(
                f"{b['id']} ({b['area_m2']} m², {b['height_m']:g} m)" for b in big[:5])))
    save("buildings.json", built)

    roads: list[dict[str, Any]] = keep("roads.json", [])
    if "roads" in layers:
        measured = road_widths(paths, area, deadline) if paths else []
        if osm_data is not None and osm_data.roads:
            roads = road_shapes.from_osm(osm_data.roads, measured)
            used("roads", osm_tiles=osm_data.version, comuni=where)
        if paths:
            save("street_land.json", street_land(paths, area))
            used("street_land", comuni=where)
    save("roads.json", roads)

    green: dict[str, Any] = keep("greenery.json", {})
    if "greenery" in layers and paths:
        green = greenery(paths, area)
        used("greenery", comuni=where)
    save("greenery.json", green)

    tree_list: list[dict[str, Any]] = keep("trees.json", [])
    if "trees" in layers and paths:
        tree_list, crowns = trees(paths, area, ground)
        np.savez_compressed(gis / "trees.npz", **crowns)
        used("trees", comuni=where)
        if tree_list:
            warnings.append(tr("site.it_trees", n=len(tree_list), h=TREE_HEIGHT_M, w=2 * TREE_CROWN_M))
    save("trees.json", tree_list)

    if "landcover" in layers and osm_data is not None:
        save("osm.json", {
            "areas": [{**{k: a[k] for k in ("layer", "class", "subclass", "brunnel")},
                       "rings": [r.round(2).tolist() for r in a["rings"]]} for a in osm_data.areas],
            "waterways": [{"class": w["class"], "brunnel": w["brunnel"], "line": w["line"].round(2).tolist()}
                          for w in osm_data.waterways]})
        used("landcover", osm_tiles=osm_data.version)

    land: list[dict[str, Any]] = keep("parcels.json", [])
    if "parcels" in layers:
        try:
            found_parcels = parcels_in(area, deadline)
            land = [{"id": q.id, "number": q.number, "precinct": q.precinct,
                     "commune": names.get(q.commune, q.commune), "uses": q.uses, "area_m2": q.area_m2,
                     "polygons": [[ring.round(3).tolist() for ring in poly] for poly in q.polygons]}
                    for q in found_parcels]
            used("parcels")
            if not land:
                warnings.append(tr("site.no_parcels"))
        except ArchiError as exc:
            warnings.append(tr("site.parcels_failed", error=str(exc)))
    save("parcels.json", land)

    parcel_data = keep("parcel.json", None)
    if parcel is not None and ("parcel" in layers or parcel_data is None):
        parcel_data = {"id": parcel.id, "number": parcel.number, "region": parcel.region, "commune": parcel.commune,
                       "county": parcel.county,
                       "polygons": [[ring.round(3).tolist() for ring in poly] for poly in parcel.polygons]}
        used("parcel")
    save("parcel.json", parcel_data)

    if "orthophoto" in layers:
        try:
            info = orthophoto(area, deadline, gis / "orthophoto.jpg")
            warnings.append(tr("site.it_photo_rights"))
            save("orthophoto.json", info)
            used("orthophoto", year=info["year"], pixel_m=info["pixel_m"])
        except ArchiError as exc:
            warnings.append(tr("site.no_orthophoto", error=str(exc)))
    if "surface" in layers:
        warnings.append(tr("site.it_no_surface"))

    zoning_meta = keep("zoning/zoning.json", None)
    if "zoning" in layers:
        try:
            folder = gis / "zoning"
            folder.mkdir(parents=True, exist_ok=True)
            for old in folder.glob("*.png"):
                old.unlink()
            zoning_meta = zoning_in(area, parcel_data["polygons"] if parcel_data else None, folder, deadline)
            (folder / "zoning.json").write_text(json.dumps(zoning_meta, indent=1, ensure_ascii=False),
                                                encoding="utf-8")
            used("zoning")
        except ArchiError as exc:
            warnings.append(tr("site.zoning_failed", error=str(exc)))

    return {"grid": grid, "resolution": resolution, "buildings": built, "roads": roads, "land": land,
            "trees": tree_list, "green": green, "zoning": zoning_meta, "parcel": parcel_data}
