"""Roads for site models and maps: which lines are roads, how wide they are, and their outlines.

- Lines come from OpenStreetMap (osm.py): carriageways split per direction, junctions and roundabouts as drawn
  over aerial photos, paths, bridges and tunnels marked.
- Widths come from BDOT10k carriageways where one runs along the same line (measured surface width), otherwise
  from the road class.
- Street space comes from the land register: parcels used only as road ("dr") are the street between plots,
  with the real corner splays and turning heads.

Outlines are built in metres (EPSG:2180) with shapely; build.py and cad.py scale them.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Polygon, box

# OpenMapTiles road classes
CAR_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "minor", "service", "busway", "raceway")
PATH_CLASSES = ("path", "track", "pedestrian", "bridleway")
RAIL_CLASSES = ("rail", "transit")
WIDTH_M = {  # carriageway width for both directions; one direction of a split road gets ONEWAY_SHARE of it
    "motorway": 22.0, "trunk": 16.0, "primary": 12.0, "secondary": 9.0, "tertiary": 7.0, "minor": 6.0,
    "service": 4.0, "busway": 7.0, "raceway": 8.0, "track": 3.0, "path": 2.0, "pedestrian": 5.0, "bridleway": 2.0,
}
ONEWAY_SHARE = 0.5
MIN_ONEWAY_M = 3.5
RAMP_M = 5.0
# small service ways that cut across plots: drawn on the map, not engraved in the model
PRIVATE_SERVICE = ("driveway", "parking_aisle", "drive-through")
FILLET_M = 4.0  # kerb radius rounded into junction corners
JOIN_M = 0.5  # ways whose ends lie this close meet
MATCH_M = 8.0  # a BDOT10k carriageway this close and running the same way gives its measured width
MATCH_COS = 0.87  # within 30 degrees


def road_level(cls: str) -> str:
    if cls in CAR_CLASSES:
        return "road"
    if cls in PATH_CLASSES:
        return "path"
    if cls in RAIL_CLASSES:
        return "rail"
    return "other"


def _class_width(cls: str, oneway: bool, ramp: bool) -> float:
    w = WIDTH_M.get(cls, 4.0)
    if ramp:
        return RAMP_M
    if oneway and cls in CAR_CLASSES and cls != "service":
        return max(MIN_ONEWAY_M, w * ONEWAY_SHARE)
    return w


def _densify(line: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step` metres along a line, with the unit direction at each."""
    pts, dirs = [], []
    for p, q in zip(line[:-1], line[1:]):
        d = q - p
        length = float(np.hypot(*d))
        if length < 1e-6:
            continue
        n = max(1, int(np.ceil(length / step)))
        t = (np.arange(n) + 0.5) / n
        pts.append(p + np.outer(t, d))
        dirs.append(np.repeat((d / length)[None, :], n, axis=0))
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(pts), np.vstack(dirs)


def from_osm(osm_roads: list[dict[str, Any]], bdot: list[Any] | None = None) -> list[dict[str, Any]]:
    """roads.json entries from OpenStreetMap lines, with measured widths and street names from BDOT10k."""
    index = None
    if bdot:
        pts, dirs, width, names = [], [], [], []
        for r in bdot:
            p, d = _densify(np.asarray(r.line, dtype=np.float64), 2.0)
            pts.append(p)
            dirs.append(d)
            width.append(np.full(len(p), r.width_m if r.width_source == "measured" else np.nan))
            names += [r.name] * len(p)
        if pts and sum(len(p) for p in pts):
            index = (cKDTree(np.vstack(pts)), np.vstack(dirs), np.concatenate(width), names)
    out = []
    for i, r in enumerate(osm_roads):
        cls = str(r.get("class", ""))
        level = road_level(cls.removesuffix("_construction"))
        if level == "other" or cls.endswith("_construction"):
            continue
        line = np.asarray(r["line"], dtype=np.float64)
        oneway, ramp = bool(r.get("oneway")), bool(r.get("ramp"))
        width, source, name = _class_width(cls, oneway, ramp), "class default", ""
        if index is not None and level == "road":
            tree, bdirs, bwidth, bnames = index
            sp, sd = _densify(line, 3.0)
            if len(sp):
                dist, k = tree.query(sp, k=4, distance_upper_bound=MATCH_M)
                widths, matched, found_names = [], 0, []
                for row_d, row_k, d in zip(dist, k, sd):
                    for dd, kk in zip(row_d, row_k):
                        if np.isfinite(dd) and abs(float(bdirs[kk] @ d)) >= MATCH_COS:
                            matched += 1
                            if np.isfinite(bwidth[kk]):
                                widths.append(float(bwidth[kk]))
                            if bnames[kk]:
                                found_names.append(bnames[kk])
                            break
                if matched >= 0.5 * len(sp):
                    if widths:
                        width, source = round(float(np.median(widths)), 2), "measured"
                    if found_names:
                        name = max(set(found_names), key=found_names.count)
        out.append({"id": f"osm-{i}", "source": "osm", "kind": cls, "level": level,
                    "subclass": r.get("subclass", ""), "service": r.get("service", ""),
                    "brunnel": r.get("brunnel", ""), **({"layer": r["layer"]} if r.get("layer") else {}),
                    "oneway": oneway, "surface": r.get("surface", ""),
                    "name": name, "width_m": width, "width_source": source,
                    "line": np.round(line, 3).tolist()})
    return out


def on_ground(road: dict[str, Any]) -> bool:
    return road.get("brunnel", "") not in ("bridge", "tunnel")


def engraved(road: dict[str, Any]) -> bool:
    """A carriageway the model engraves: on the ground and not a small private way."""
    return road.get("level", "road") == "road" and on_ground(road) and road.get("service", "") not in PRIVATE_SERVICE


def _lines(roads: Iterable[dict[str, Any]], level: str, private: bool, bridges: bool = False
           ) -> list[tuple[np.ndarray, float]]:
    out = []
    for r in roads:
        if r.get("level", "road") != level or not r.get("line"):
            continue
        if r.get("brunnel", "") == "tunnel" or (r.get("brunnel", "") == "bridge" and not bridges):
            continue
        if not private and r.get("service", "") in PRIVATE_SERVICE:
            continue
        out.append((np.asarray(r["line"], dtype=np.float64), float(r["width_m"])))
    return out


def _union(polys: list) -> Any:
    if not polys:
        return Polygon()
    return shapely.union_all([p for p in polys if not p.is_empty])


def junctions(geoms: list[LineString], widths: list[float]) -> list[tuple[Any, float]]:
    """Where ways meet other than end to end, with the widest carriageway there: (point, width in metres).

    Two ways that only continue one another (a way split for a bridge, a change of name or a tile edge) make no
    junction, and parallel ways, such as the two carriageways of a dual carriageway, never meet at all.
    """
    if len(geoms) < 2:
        return []
    arr = np.array(geoms, dtype=object)
    tree = shapely.STRtree(arr)
    a, b = tree.query(arr, predicate="intersects")
    keep = a < b
    a, b = a[keep], b[keep]
    if not len(a):
        return []
    ends = [(np.asarray(g.coords[0]), np.asarray(g.coords[-1])) for g in geoms]

    def is_end(i: int, p: np.ndarray) -> bool:
        return min(np.hypot(*(ends[i][0] - p)), np.hypot(*(ends[i][1] - p))) < JOIN_M

    seen: dict[tuple[int, int], tuple[Any, float]] = {}
    for i, j, where in zip(a, b, shapely.intersection(arr[a], arr[b])):
        for g in getattr(where, "geoms", [where]):
            if g.is_empty:
                continue
            p = np.asarray(g.coords[0] if g.geom_type == "Point" else g.centroid.coords[0])
            key = (int(round(p[0] / JOIN_M)), int(round(p[1] / JOIN_M)))
            if key in seen:
                continue
            near = tree.query(shapely.points(p).buffer(JOIN_M), predicate="intersects")
            if len(near) == 2 and is_end(int(i), p) and is_end(int(j), p):
                continue  # one way continuing as the next
            seen[key] = (shapely.points(p), max(widths[int(k)] for k in near))
    return list(seen.values())


def carriageways(roads: list[dict[str, Any]], fillet_m: float = FILLET_M, private: bool = False,
                 bridges: bool = False) -> Any:
    """Carriageway outlines in metres: each line widened, joined, with kerb radii rounded into junction corners.

    The rounding stays at the junctions, so the strip between two carriageways (a dual carriageway's median, a
    ramp beside the road it leaves) is kept. Models leave out bridges (they would cut a groove across the river)
    and small private ways; maps keep both.
    """
    lines = [(LineString(line), w) for line, w in _lines(roads, "road", private, bridges) if len(line) >= 2]
    polys = [g.buffer(w / 2, quad_segs=6, cap_style="round", join_style="round") for g, w in lines]
    shape = _union(polys)
    if fillet_m > 0 and not shape.is_empty:
        meet = junctions([g for g, _ in lines], [w for _, w in lines])
        if meet:
            # a corner lies about 1.5 half-widths from where the ways meet, and its rounding spans the radius
            # along each kerb
            zone = _union([p.buffer(0.75 * w + 2 * fillet_m, quad_segs=8) for p, w in meet])
            closed = shape.buffer(fillet_m, quad_segs=6).buffer(-fillet_m, quad_segs=6)
            shape = _union([shape, closed.intersection(zone)])
    return shape


def path_lines(roads: list[dict[str, Any]], level: str = "path", bridges: bool = True) -> list[np.ndarray]:
    return [line for line, _ in _lines(roads, level, True, bridges)]


def paths(roads: list[dict[str, Any]]) -> Any:
    lines = _lines(roads, "path", True)
    return _union([LineString(line).buffer(w / 2, quad_segs=4) for line, w in lines if len(line) >= 2])


def is_road_parcel(uses: list[str]) -> bool:
    return bool(uses) and all(u == "dr" for u in uses)


def street_space(parcels: list[dict[str, Any]]) -> Any:
    """The street between plots: the union of parcels whose only land use is road ("dr")."""
    polys = []
    for p in parcels:
        if not is_road_parcel(p.get("uses", [])):
            continue
        for rings in p["polygons"]:
            if len(rings[0]) >= 4:
                polys.append(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]).buffer(0))
    return _union(polys)


def clip(shape: Any, bbox: tuple[float, float, float, float]) -> Any:
    return shape.intersection(box(*bbox)) if not shape.is_empty else shape


def rings(shape: Any) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Outer rings and holes of a (multi)polygon, as arrays; for the raster and for drawing."""
    outer, holes = [], []
    geoms = shape.geoms if isinstance(shape, MultiPolygon) or hasattr(shape, "geoms") else [shape]
    for g in geoms:
        if g.is_empty or not isinstance(g, Polygon):
            continue
        outer.append(np.asarray(g.exterior.coords))
        holes += [np.asarray(r.coords) for r in g.interiors]
    return outer, holes
