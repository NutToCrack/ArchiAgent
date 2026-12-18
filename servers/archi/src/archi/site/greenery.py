"""Greenery: trees, and the areas of high, medium and low greenery.

Trees come from GUGiK's 3D tree models ("Modele 3D drzew", LoD1, CC BY 4.0), made from the national laser scans:
every tree over 4 m, with the ground height under it, its height, and its crown as the hull of its scan points.
GUGiK's trunks are drawn in proportion to the height (a 3 m wide trunk for a 22 m tree), so Archi keeps the
crown and the height and gives the trunk an estimated width (TRUNK_PER_HEIGHT). The models come as one zip per
county (1-25 GB) holding one CityGML file per map sheet of about 1.1 by 1.2 km; only the sheets an area touches
are read, by HTTP range requests, and kept parsed in the cache.

Areas come from BDOT10k (1:10 000):
- high greenery (zieleń wysoka): woods and wooded land (OT_PTLZ_A);
- medium greenery (zieleń średnia): shrubland (OT_PTRK_A), and strips of shrubs, hedges and clumps of shrubs
  (OT_OIPR_L, OT_OIPR_P), widened to their usual size;
- low greenery: grass (OT_PTTR_A, the grass, not the fields).

A print gets a tree of its own (model_tree): a cluster of balls, like the trees of a hand-made city model, on a
trunk no printer loses, and with no overhang steeper than 45 degrees, so it prints without supports.
"""

from __future__ import annotations

import io
import json
import math
import re
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

import manifold3d as mf
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from ..model import mfx
from ..config import ArchiError, Deadline
from .geo import from_2180
from .roads import polygons_shape
from .services import CACHE_DAYS, USER_AGENT, RangeFile, bdot_features, bdot_layers, clipped

TREES_URL = "https://opendata.geoportal.gov.pl/InneDane/Drzewa3D/LOD1/2023/{voiv}/{teryt}.zip"
SHEET_SAMPLE_M = 200.0  # sheets are over 1 km a side: points this far apart find every sheet an area touches
PART_BYTES = 4 << 20  # a sheet is fetched in parts of this size, several at once (one stream gets about 1 MB/s)
WORKERS = 4
TRUNK_PER_HEIGHT = 0.025  # an estimated trunk width per metre of height: 0.25 m for a 10 m tree
MIN_TRUNK_M, MAX_TRUNK_M = 0.15, 1.0

HIGH_LAYERS = ("OT_PTLZ_A",)
MEDIUM_LAYERS = ("OT_PTRK_A",)
LOW_LAYERS = ("OT_PTTR_A",)
POINT_LAYERS = ("OT_OIPR_L", "OT_OIPR_P")
GREEN_LAYERS = HIGH_LAYERS + MEDIUM_LAYERS + LOW_LAYERS + POINT_LAYERS
HEDGE_M = 1.5  # a strip of shrubs or a hedge, as BDOT10k draws it (a line), is about this wide
SHRUB_CLUMP_M = 4.0  # a clump of shrubs (a point) is about this wide
GRASS = "roślinność trawiasta"


# ----------------------------------------------------------------------------- map sheets


def sheet_name(lat: float, lon: float) -> str:
    """The PL-1992 map sheet at a point, down to the sheets GUGiK's tree models come in (N-34-139-A-c-1-3-2):
    the 1:100 000 sheet of the international map, then four times halved both ways (A-D, a-d, 1-4, 1-4, 1-4),
    numbered from the north-west."""
    band = "ABCDEFGHIJKLMNOPQRSTUV"[int(lat // 4)]
    zone = int(lon // 6) + 31
    lat0, lon0 = (lat // 4) * 4, ((lon + 180) // 6) * 6 - 180
    row, col = int((lat0 + 4 - lat) / (4 / 12)), int((lon - lon0) / 0.5)
    top, left = lat0 + 4 - row * (4 / 12), lon0 + col * 0.5
    h, w = 4 / 12, 0.5
    parts = [f"{band}-{zone}-{row * 12 + col + 1}"]
    for labels in ("ABCD", "abcd", "1234", "1234", "1234"):
        h, w = h / 2, w / 2
        r, c = min(int((top - lat) / h), 1), min(int((lon - left) / w), 1)
        parts.append(labels[r * 2 + c])
        top, left = top - r * h, left + c * w
    return "-".join(parts)


def sheets_for(bbox: tuple[float, float, float, float]) -> list[str]:
    e0, n0, e1, n1 = bbox
    names = set()
    for e in np.r_[np.arange(e0, e1, SHEET_SAMPLE_M), e1]:
        for n in np.r_[np.arange(n0, n1, SHEET_SAMPLE_M), n1]:
            lat, lon = from_2180(float(e), float(n))
            names.add(sheet_name(float(lat), float(lon)))
    return sorted(names)


# ----------------------------------------------------------------------------- tree models: download and parse


def _county_index(cache: Path, teryt: str, deadline: Deadline) -> dict[str, list[int]] | None:
    """Where each sheet's file lies in the county's zip: {sheet: [data offset, compressed size, method]}, or None
    when GUGiK has no tree models for the county."""
    path = cache / f"{teryt}-index.json"
    if path.is_file() and time.time() - path.stat().st_mtime < CACHE_DAYS * 86400:
        return json.loads(path.read_text(encoding="utf-8"))
    deadline.check()
    url = TREES_URL.format(voiv=teryt[:2], teryt=teryt)
    try:
        remote = RangeFile(url)
    except ArchiError:
        return None
    index: dict[str, list[int]] = {}
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 20)) as z:
        for info in z.infolist():
            m = re.search(r"_([A-Z]-\d+-\d+(?:-[A-Za-z0-9])+)\.gml$", info.filename)
            if not m:
                continue
            remote.seek(info.header_offset)
            head = remote.read(30)
            data_at = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30],
                                                                                                       "little")
            index[m.group(1)] = [data_at, info.compress_size, info.compress_type]
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index), encoding="utf-8")
    return index


def _get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return b""


def _sheet_text(url: str, entry: list[int], deadline: Deadline) -> Iterator[bytes]:
    """The sheet's CityGML, inflated piece by piece from its compressed bytes, fetched in parallel parts."""
    start, size, method = entry
    bounds = list(range(start, start + size, PART_BYTES)) + [start + size]
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(_get, url, a, b) for a, b in zip(bounds[:-1], bounds[1:])]
        inflate = zlib.decompressobj(-15) if method == zipfile.ZIP_DEFLATED else None
        for fut in futures:
            deadline.check()
            try:
                part = fut.result()
            except (urllib.error.URLError, TimeoutError) as exc:
                raise ArchiError(f"Could not read GUGiK's tree models ({exc}). Try again later.") from exc
            yield inflate.decompress(part) if inflate else part
        if inflate:
            yield inflate.flush()


_OBJECT = re.compile(rb'<veg:SolitaryVegetationObject gml:id="[^"]*?_(\d+)(-1)?">(.*?)</veg:SolitaryVegetationObject>',
                     re.S)
_POS = re.compile(rb"<gml:posList>([^<]*)</gml:posList>")
_HEIGHT = re.compile(rb'<veg:height uom="m">([^<]*)<')
_GROUND = re.compile(rb'name="h_nmt">\s*<gen:value>([^<]*)<')
_DATE = re.compile(rb'name="aktZrodla">\s*<gen:value>(\d{4})-(\d\d)-(\d\d)')
_END = b"</veg:SolitaryVegetationObject>"


def parse_sheet(chunks: Iterator[bytes]) -> dict[str, np.ndarray]:
    """Every tree on a sheet whose trunk and crown are both there, as arrays: number, trunk centre (e, n), ground
    height, height, scan date (yyyymmdd), and the crown's points and triangles (crown_v, crown_f, with crown_at
    and face_at giving where each tree's start)."""
    trunks: dict[int, np.ndarray] = {}
    crowns: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    info: dict[int, tuple[float, float, int]] = {}
    rest = b""
    for chunk in chunks:
        rest += chunk
        cut = rest.rfind(_END)
        if cut < 0:
            continue
        cut += len(_END)
        for m in _OBJECT.finditer(rest, 0, cut):
            number, body = int(m.group(1)), m.group(3)
            rings = [np.array(r.split(), dtype=np.float64).reshape(-1, 3) for r in _POS.findall(body)]
            if not rings:
                continue
            h, g, d = _HEIGHT.search(body), _GROUND.search(body), _DATE.search(body)
            if h and g:
                info[number] = (float(h.group(1)), float(g.group(1)),
                                int(d.group(1) + d.group(2) + d.group(3)) if d else 0)
            if len(rings) > 20 and all(len(r) == 4 for r in rings):  # the crown: a hull of triangles
                pts = np.vstack([r[:3] for r in rings])
                verts, inverse = np.unique(np.round(pts, 3), axis=0, return_inverse=True)
                crowns[number] = (verts, inverse.reshape(-1, 3).astype(np.int32))
            else:  # the trunk: a prism standing on the ground
                pts = np.vstack(rings)
                base = pts[pts[:, 2] < pts[:, 2].min() + 1e-3]
                trunks[number] = base[:, :2].mean(axis=0)
        rest = rest[cut:]
    keys = sorted(k for k in trunks if k in crowns and k in info)
    out: dict[str, Any] = {
        "number": np.array(keys, dtype=np.int64),
        "e": np.array([trunks[k][0] for k in keys]), "n": np.array([trunks[k][1] for k in keys]),
        "height": np.array([info[k][0] for k in keys]), "ground": np.array([info[k][1] for k in keys]),
        "date": np.array([info[k][2] for k in keys], dtype=np.int64),
    }
    v_counts = [len(crowns[k][0]) for k in keys]
    f_counts = [len(crowns[k][1]) for k in keys]
    out["crown_at"] = np.r_[0, np.cumsum(v_counts)].astype(np.int64)
    out["face_at"] = np.r_[0, np.cumsum(f_counts)].astype(np.int64)
    out["crown_v"] = np.vstack([crowns[k][0] for k in keys]) if keys else np.zeros((0, 3))
    out["crown_f"] = np.vstack([crowns[k][1] for k in keys]) if keys else np.zeros((0, 3), np.int32)
    return out


def _sheet(cache: Path, teryt: str, sheet: str, index: dict[str, list[int]], deadline: Deadline
           ) -> dict[str, np.ndarray] | None:
    path = cache / f"{teryt}_{sheet}.npz"
    if path.is_file() and time.time() - path.stat().st_mtime < CACHE_DAYS * 86400:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    if sheet not in index:
        return None
    url = TREES_URL.format(voiv=teryt[:2], teryt=teryt)
    data = parse_sheet(_sheet_text(url, index[sheet], deadline))
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return data


def trees_in(bbox: tuple[float, float, float, float], counties: list[str], cache: Path, deadline: Deadline,
             progress: Callable[[str], None] | None = None
             ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[str]]:
    """The trees standing in the area: (records, crown meshes, counties GUGiK has no tree models for).

    A record: id, e, n (the trunk), ground, height (m above the ground), trunk_d (estimated), crown_e, crown_n,
    crown_r (the radius of a circle as big as the crown seen from above), crown_base, crown_top (heights), scanned
    (the scan date). The meshes hold every tree's crown in the order of the records: crown_v (points, EPSG:2180
    and heights), crown_f (triangles, indices into that tree's points), crown_at and face_at (where each starts).
    """
    e0, n0, e1, n1 = bbox
    names = sheets_for(bbox)
    records: list[dict[str, Any]] = []
    verts, faces, missing = [], [], []
    for teryt in counties:
        index = _county_index(cache, teryt, deadline)
        if index is None:
            missing.append(teryt)
            continue
        for sheet in names:
            if progress:
                progress(sheet)
            data = _sheet(cache, teryt, sheet, index, deadline)
            if data is None or not len(data["number"]):
                continue
            inside = np.flatnonzero((data["e"] >= e0) & (data["e"] <= e1) & (data["n"] >= n0) & (data["n"] <= n1))
            for i in inside:
                v = data["crown_v"][data["crown_at"][i]:data["crown_at"][i + 1]]
                f = data["crown_f"][data["face_at"][i]:data["face_at"][i + 1]]
                if len(v) < 4 or len(f) < 4:
                    continue
                hull = shapely.MultiPoint(v[:, :2]).convex_hull
                centre = np.asarray(hull.centroid.coords[0]) if hull.area > 0 else v[:, :2].mean(axis=0)
                height = float(data["height"][i])
                date = str(int(data["date"][i]))
                records.append({
                    "id": f"{teryt}-{sheet}-{int(data['number'][i])}",
                    "e": round(float(data["e"][i]), 2), "n": round(float(data["n"][i]), 2),
                    "ground": round(float(data["ground"][i]), 2), "height": round(height, 2),
                    "trunk_d": round(min(max(TRUNK_PER_HEIGHT * height, MIN_TRUNK_M), MAX_TRUNK_M), 2),
                    "crown_e": round(float(centre[0]), 2), "crown_n": round(float(centre[1]), 2),
                    "crown_r": round(math.sqrt(max(hull.area, 0.0) / math.pi), 2),
                    "crown_base": round(float(v[:, 2].min()), 2), "crown_top": round(float(v[:, 2].max()), 2),
                    "scanned": f"{date[:4]}-{date[4:6]}-{date[6:]}" if len(date) == 8 else "",
                })
                verts.append(v)
                faces.append(f)
    meshes = {
        "crown_at": np.r_[0, np.cumsum([len(v) for v in verts])].astype(np.int64),
        "face_at": np.r_[0, np.cumsum([len(f) for f in faces])].astype(np.int64),
        "crown_v": np.vstack(verts) if verts else np.zeros((0, 3)),
        "crown_f": np.vstack(faces).astype(np.int32) if faces else np.zeros((0, 3), np.int32),
    }
    return records, meshes, missing


def crown_mesh(meshes: dict[str, np.ndarray], i: int) -> tuple[np.ndarray, np.ndarray]:
    """Tree i's crown: (points, triangles)."""
    a, b = meshes["crown_at"][i], meshes["crown_at"][i + 1]
    fa, fb = meshes["face_at"][i], meshes["face_at"][i + 1]
    return meshes["crown_v"][a:b], meshes["crown_f"][fa:fb]


# ----------------------------------------------------------------------------- areas


def areas_in(bbox: tuple[float, float, float, float], counties: list[str], cache: Path, deadline: Deadline
             ) -> dict[str, list[list[list[list[float]]]]]:
    """Greenery areas reaching into the area, from BDOT10k: {"high", "medium", "low"}, each a list of polygons
    (rings of [e, n], the outline first). Lines and points of shrubs are widened to areas."""
    out: dict[str, list[Any]] = {"high": [], "medium": [], "low": []}
    for teryt in counties:
        paths = bdot_layers(cache, teryt, GREEN_LAYERS, deadline)
        for layer, path in paths.items():
            for props, kind, parts in bdot_features(path, layer, bbox):
                what = props.get("rodzaj", "")
                if layer in HIGH_LAYERS:
                    level = "high"
                elif layer in MEDIUM_LAYERS:
                    level = "medium"
                elif layer in LOW_LAYERS:
                    if what != GRASS:
                        continue
                    level = "low"
                elif "krzew" in what or "żywopłot" in what:
                    level = "medium"
                else:
                    continue  # trees and rows of trees come from the tree models; boulders and springs are no greenery
                if kind == "Polygon":
                    shapes = [Polygon(rings[0], rings[1:]) for rings in parts if len(rings[0]) >= 4]
                elif kind == "LineString":
                    shapes = [LineString(line).buffer(HEDGE_M / 2, quad_segs=4) for line in parts if len(line) >= 2]
                else:
                    shapes = [Point(p[0]).buffer(SHRUB_CLUMP_M / 2, quad_segs=4) for p in parts if len(p)]
                for s in shapes:
                    out[level] += clipped(s, bbox)
            deadline.check()
    return out


# OpenStreetMap land cover that is greenery, when BDOT10k has none or misses some: (layer, class) -> level
OSM_GREEN = {("landcover", "wood"): "high", ("landcover", "grass"): "low"}
OSM_MEDIUM = ("scrub", "heath")  # grass-class land cover that is shrubs


def green_areas(greenery: dict[str, Any] | None, cover: dict[str, Any] | None) -> dict[str, Any]:
    """Greenery as shapes in metres: {"high", "medium", "low"}, from BDOT10k (greenery.json) and OpenStreetMap
    land cover (osm.json). Each level keeps out of the ones above it, so they never overlap."""
    polys: dict[str, list[Any]] = {"high": [], "medium": [], "low": []}
    for level, items in (greenery or {}).items():
        if level in polys:
            polys[level] += items
    for a in (cover or {}).get("areas", []):
        level = OSM_GREEN.get((a.get("layer", ""), a.get("class", "")))
        if level is None or a.get("brunnel") == "tunnel":
            continue
        if a.get("subclass", "") in OSM_MEDIUM:
            level = "medium"
        polys[level].append(a["rings"])
    out: dict[str, Any] = {}
    above: Any = Polygon()
    for level in ("high", "medium", "low"):
        shape = polygons_shape(polys[level])
        out[level] = shape.difference(above) if not above.is_empty and not shape.is_empty else shape
        above = above.union(shape) if not shape.is_empty else above
    return out


# ----------------------------------------------------------------------------- the printed tree

TOP_BALL = 0.5  # the top ball's radius, as a share of the crown's
RING_BALLS = ((0.45, 0.62), (0.38, 0.25))  # two rings of balls around it: (radius share, height in the crown)
MIN_CLUSTER_MM = 1.6  # a smaller crown is one ball
BALL_FACET_MM = 0.35  # a ball's facets are about this long
TRUNK_SIDES = 12
TREE_ATTEMPTS = 4


def _ball(c: np.ndarray, r: float, apex_z: float, facet_mm: float = BALL_FACET_MM) -> mf.Manifold:
    """A ball with the cone that holds it up: the hull of the ball and a point on the tree's axis (x = y = 0) at
    apex_z, low enough that the cone's outer side is no steeper than 45 degrees."""
    segments = int(np.clip(round(2 * math.pi * r / facet_mm), 12, 36))
    ball = mf.Manifold.sphere(r, segments).translate(tuple(float(v) for v in c))
    pts = np.vstack([np.asarray(ball.to_mesh().vert_properties)[:, :3], [[0.0, 0.0, apex_z]]])
    return mf.Manifold.hull_points(pts)


def _apex_drop(d: float, r: float) -> float:
    """How far below a ball's centre, d off the axis, its cone's point on the axis must lie for the cone's outer
    side to be no steeper than 45 degrees."""
    drop = d + math.sqrt(2.0) * r
    for _ in range(40):
        length = math.hypot(d, drop)
        if math.degrees(math.atan2(d, drop) + math.asin(min(1.0, r / length))) <= 45.0:
            return drop
        drop *= 1.05
    return drop


def model_tree(crown_r: float, top: float, crown_base: float, trunk_r: float, seed: int, sink: float = 0.3,
               facet_mm: float = BALL_FACET_MM) -> mf.Manifold:
    """A tree for a print, in mm, standing on z = 0 at x = y = 0: a cloud of balls crown_r wide from about
    crown_base up to top, a big one on top and two rings of smaller ones around it, each held up by a cone, on a
    trunk trunk_r thick that reaches sink below z = 0 to fuse with the ground. Nothing overhangs more than 45
    degrees, so it prints without supports. A crown under MIN_CLUSTER_MM across is one ball.

    Now and then two cones just touch along an edge. The solid keeps them apart, but an STL can't: the edge
    becomes one with four faces, and the tile is no longer watertight. Such a tree is made again with its rings
    turned a little (1 in about 4,000 sizes needs it).
    """
    for attempt in range(TREE_ATTEMPTS):
        tree = _tree(crown_r, top, crown_base, trunk_r, seed, sink, facet_mm, 0.07 * attempt)
        v = np.asarray(tree.to_mesh().vert_properties)[:, :3].astype(np.float32)
        if len(np.unique(v, axis=0)) == len(v):
            break
    return tree


def _tree(crown_r: float, top: float, crown_base: float, trunk_r: float, seed: int, sink: float, facet_mm: float,
          spin: float) -> mf.Manifold:
    rng = np.random.default_rng(seed)
    if crown_r < MIN_CLUSTER_MM:
        balls = [(np.array([0.0, 0.0, top - crown_r]), crown_r)]
    else:
        a = TOP_BALL * crown_r
        balls = [(np.array([0.0, 0.0, top - a]), a)]
        low = max(min(crown_base, top - 2 * a), 0.0)
        turn = rng.uniform(0, 2 * math.pi) + spin
        for k, (share, at) in enumerate(RING_BALLS):
            b = share * crown_r
            n = (3 if crown_r < 3.0 else 4 if crown_r < 5.0 else 5) + k
            for i in range(n):
                ang = turn + 2 * math.pi * (i + 0.5 * k) / n + rng.uniform(-0.25, 0.25)
                d = (crown_r - b) * rng.uniform(0.85, 1.0)
                z = low + b + (top - a - low - b) * (at + rng.uniform(-0.08, 0.08))
                balls.append((np.array([d * math.cos(ang), d * math.sin(ang), min(z, top - b)]), b))
    # a cone meets the axis only at its point: the trunk reaches past the highest point, so every cone grows out
    # of it, not out of a single point of another
    parts, highest = [], -sink
    for c, r in balls:
        apex = float(c[2]) - _apex_drop(float(math.hypot(c[0], c[1])), r)
        highest = max(highest, apex)
        parts.append(_ball(c, r, apex, facet_mm))
    trunk_top = max(highest + trunk_r, 0.5)
    # turned by half a side, so no side runs along the lines of whole metres: scanned trunks often stand on them,
    # and so do the terrain raster's lines, and a side on a raster edge left open edges in the STL
    trunk = (mf.Manifold.cylinder(trunk_top + sink, trunk_r, trunk_r, TRUNK_SIDES)
             .rotate((0.0, 0.0, 180.0 / TRUNK_SIDES)).translate((0.0, 0.0, -sink)))
    tree = mf.Manifold.batch_boolean([trunk, *parts], mf.OpType.Add).trim_by_plane((0.0, 0.0, 1.0), -sink)
    pieces = mfx.shells(tree)  # cones meeting can close a pocket in between: a void, filled by keeping the body
    return max(pieces, key=lambda p: p.volume()) if len(pieces) > 1 else tree
