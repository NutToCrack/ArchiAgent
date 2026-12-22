"""OpenStreetMap data for a site, read from OpenFreeMap's vector tiles (OpenMapTiles schema, zoom 14).

The public Overpass servers are often at capacity and ask automated tools to use something else; the ohsome API
needs a key per user. OpenFreeMap serves the whole of OpenStreetMap as vector tiles, free, without a key. Zoom 14
is its most detailed level: one tile is about 1.5 km across in Poland and positions are kept to about 0.4 m.

Tiles are Mapbox Vector Tiles (protobuf); the small decoder below reads them without extra packages.
Data: (c) OpenStreetMap contributors, ODbL. Tiles: OpenFreeMap, (c) OpenMapTiles.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ArchiError, Deadline
from .geo import from_2180, to_2180

TILEJSON = "https://tiles.openfreemap.org/planet"
ZOOM = 14
CACHE_DAYS = 30
ATTRIBUTION = "(c) OpenStreetMap contributors (ODbL); tiles: OpenFreeMap, (c) OpenMapTiles"
AREA_LAYERS = ("landcover", "landuse", "park", "water")


# ----------------------------------------------------------------------------- protobuf


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b: bytes):
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 2:
            ln, i = _varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif wire == 5:
            v, i = b[i:i + 4], i + 4
        elif wire == 1:
            v, i = b[i:i + 8], i + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield num, v


def _packed(b: bytes) -> list[int]:
    out, i = [], 0
    while i < len(b):
        v, i = _varint(b, i)
        out.append(v)
    return out


def _value(b: bytes) -> Any:
    for num, v in _fields(b):
        if num == 1:
            return v.decode("utf-8")
        if num == 2:
            return struct.unpack("<f", v)[0]
        if num == 3:
            return struct.unpack("<d", v)[0]
        if num in (4, 5):
            return v
        if num == 6:
            return (v >> 1) ^ -(v & 1)
        if num == 7:
            return bool(v)
    return None


def _geometry(cmds: list[int]) -> list[list[tuple[int, int]]]:
    """Command stream to parts: lines for line features, rings (closed) for polygons."""
    x = y = i = 0
    parts: list[list[tuple[int, int]]] = []
    cur: list[tuple[int, int]] = []
    while i < len(cmds):
        op, count = cmds[i] & 7, cmds[i] >> 3
        i += 1
        if op in (1, 2):
            if op == 1 and cur:
                parts.append(cur)
                cur = []
            for _ in range(count):
                dx, dy = cmds[i], cmds[i + 1]
                i += 2
                x += (dx >> 1) ^ -(dx & 1)
                y += (dy >> 1) ^ -(dy & 1)
                cur.append((x, y))
        elif op == 7 and cur:
            cur.append(cur[0])
    if cur:
        parts.append(cur)
    return parts


def decode_tile(data: bytes) -> dict[str, tuple[int, list[tuple[int, dict[str, Any], list]]]]:
    """layer name -> (extent, [(geometry type, properties, parts in tile units)]). Types: 1 point, 2 line, 3 polygon."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    layers = {}
    for num, layer in _fields(data):
        if num != 3:
            continue
        name, keys, values, feats, extent = "", [], [], [], 4096
        for n, v in _fields(layer):
            if n == 1:
                name = v.decode("utf-8")
            elif n == 2:
                feats.append(v)
            elif n == 3:
                keys.append(v.decode("utf-8"))
            elif n == 4:
                values.append(_value(v))
            elif n == 5:
                extent = v
        out = []
        for fb in feats:
            tags: list[int] = []
            gtype, geom = 0, []
            for n, v in _fields(fb):
                if n == 2:
                    tags = _packed(v)
                elif n == 3:
                    gtype = v
                elif n == 4:
                    geom = _packed(v)
            props = {keys[tags[k]]: values[tags[k + 1]] for k in range(0, len(tags) - 1, 2)}
            out.append((gtype, props, _geometry(geom)))
        layers[name] = (extent, out)
    return layers


# ----------------------------------------------------------------------------- tiles and coordinates


def tile_of(lat: float, lon: float, z: int = ZOOM) -> tuple[float, float]:
    n = 2 ** z
    return (lon + 180.0) / 360.0 * n, (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n


def _to_2180(tx: int, ty: int, pts: list[tuple[int, int]], extent: int, z: int = ZOOM) -> np.ndarray:
    a = np.asarray(pts, dtype=np.float64)
    n = 2 ** z
    lon = (tx + a[:, 0] / extent) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (ty + a[:, 1] / extent) / n))))
    e, nn = to_2180(lat, lon)
    return np.column_stack([e, nn])


def tiles_for(bbox: tuple[float, float, float, float], z: int = ZOOM) -> list[tuple[int, int]]:
    e0, n0, e1, n1 = bbox
    corners = [from_2180(e, n) for e, n in ((e0, n0), (e0, n1), (e1, n0), (e1, n1))]
    xs, ys = zip(*(tile_of(float(lat), float(lon), z) for lat, lon in corners))
    return [(x, y) for x in range(int(min(xs)), int(max(xs)) + 1) for y in range(int(min(ys)), int(max(ys)) + 1)]


def _signed_area(ring: list[tuple[int, int]]) -> float:
    a = np.asarray(ring, dtype=np.float64)
    return 0.5 * float(np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1]))


def _polygons(parts: list[list[tuple[int, int]]]) -> list[list[list[tuple[int, int]]]]:
    """MVT rings to polygons: a ring with positive area in tile units starts a polygon, negative ones are holes."""
    polys: list[list[list[tuple[int, int]]]] = []
    for ring in parts:
        if len(ring) < 4:
            continue
        if _signed_area(ring) > 0 or not polys:
            polys.append([ring])
        else:
            polys[-1].append(ring)
    return polys


# ----------------------------------------------------------------------------- download


def _fetch(url: str, timeout: float = 60) -> bytes:
    import urllib.error
    import urllib.request

    from .services import USER_AGENT

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    last: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return b""  # no data in this tile
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        time.sleep(1.5 * (attempt + 1))
    raise ArchiError(f"OpenFreeMap did not answer ({last}). Try again later.")


def _tile_url(cache: Path) -> str:
    """The current planet tile URL template; OpenFreeMap publishes a new planet about weekly."""
    meta = cache / "tilejson.json"
    if meta.is_file() and time.time() - meta.stat().st_mtime < 86400:
        return json.loads(meta.read_text(encoding="utf-8"))["tiles"][0]
    try:
        tj = json.loads(_fetch(TILEJSON))
        url = tj["tiles"][0]
    except (ValueError, KeyError, IndexError) as exc:
        raise ArchiError(f"OpenFreeMap sent an unexpected tile index ({exc}).") from exc
    cache.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"tiles": [url]}), encoding="utf-8")
    return url


def _tile(cache: Path, template: str, x: int, y: int) -> bytes:
    version = template.rstrip("/").split("/")[-4] if template.count("/") >= 4 else "planet"
    path = cache / version / f"{ZOOM}_{x}_{y}.pbf"
    if path.is_file() and time.time() - path.stat().st_mtime < CACHE_DAYS * 86400:
        return path.read_bytes()
    data = _fetch(template.format(z=ZOOM, x=x, y=y))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


@dataclass
class OsmData:
    roads: list[dict[str, Any]] = field(default_factory=list)  # class, subclass, service, brunnel, ..., line
    areas: list[dict[str, Any]] = field(default_factory=list)  # layer, class, subclass, rings (outer first)
    waterways: list[dict[str, Any]] = field(default_factory=list)  # class, brunnel, line
    buildings: list[dict[str, Any]] = field(default_factory=list)  # rings (outer first), height (m or None)
    tiles: int = 0
    version: str = ""


def _near(pts: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    e0, n0, e1, n1 = box
    return not (pts[:, 0].max() < e0 or pts[:, 0].min() > e1 or pts[:, 1].max() < n0 or pts[:, 1].min() > n1)


def _own(x: int, y: int, extent: int = 4096) -> Any:
    """The tile's own square in EPSG:2180 (the corners do not depend on the extent)."""
    from shapely.geometry import Polygon

    return Polygon(_to_2180(x, y, [(0, 0), (extent, 0), (extent, extent), (0, extent)], extent))


def _cut(line: np.ndarray, own: Any, covered: Any) -> list[np.ndarray]:
    """A line cut to the part of the plane this tile answers for: its own square, plus whatever lies beyond
    every tile that was fetched, which only the tiles' edge buffers reach.

    Tiles repeat what lies near their edges, so without this a street along a tile boundary arrives from both
    tiles and everything drawn on it - every lane line, every crossing - is built twice, a little apart."""
    from shapely.geometry import LineString

    if len(line) < 2:
        return []
    import shapely

    g = LineString(line)
    if own.covers(g):
        return [np.asarray(line, dtype=np.float64)]  # wholly this tile's: left exactly as it came
    # line_merge puts back together what the two clips cut apart, so a way that lies in this tile's square and
    # runs on past the tiles that were fetched stays one way
    kept = shapely.line_merge(g.intersection(own).union(g.difference(covered)))
    out = []
    for part in getattr(kept, "geoms", [kept]):
        if part.geom_type == "LineString" and len(part.coords) >= 2 and part.length > 0:
            out.append(np.asarray(part.coords))
    return out


def _repeat(seen: dict[Any, list[np.ndarray]], key: Any, line: np.ndarray) -> bool:
    """True when this line is one already taken from another tile: a way that runs along a tile boundary is cut
    to the same piece by both of them.

    Keyed by the properties and the number of points, then by where the line starts, so a city's worth of ways
    with the same tags is not compared one against another.
    """
    bucket = (key, len(line))
    for other in seen.setdefault(bucket, []):
        if np.abs(other[0] - line[0]).max() > 0.5 and np.abs(other[-1] - line[0]).max() > 0.5:
            continue  # cheap: a repeat starts where this one starts, at one end or the other
        # rtol=0: the default relative tolerance on EPSG:2180 coordinates (~600 000) would be 6 m
        if np.allclose(other, line, rtol=0, atol=0.5) or np.allclose(other[::-1], line, rtol=0, atol=0.5):
            return True
    seen[bucket].append(line)
    return False


def read_tiles(tiles: list[tuple[int, int, bytes]], bbox: tuple[float, float, float, float], margin: float = 30.0
               ) -> OsmData:
    """Roads, land cover and water from decoded tiles, in EPSG:2180, kept where they reach the area."""
    e0, n0, e1, n1 = bbox
    box = (e0 - margin, n0 - margin, e1 + margin, n1 + margin)
    import shapely

    out = OsmData(tiles=len(tiles))
    seen_roads: dict[Any, list[np.ndarray]] = {}
    seen_water: dict[Any, list[np.ndarray]] = {}
    squares = {(x, y): _own(x, y) for x, y, data in tiles if data}
    covered = shapely.union_all(list(squares.values())) if squares else None
    for x, y, data in tiles:
        if not data:
            continue
        layers = decode_tile(data)
        own = squares[(x, y)]
        extent, feats = layers.get("transportation", (4096, []))
        for gtype, props, parts in feats:
            if gtype != 2:
                continue
            keep = {k: props[k] for k in ("class", "subclass", "service", "brunnel", "oneway", "ramp",
                                          "expressway", "layer", "surface", "level", "indoor")
                    if k in props}
            key = tuple(sorted((k, str(v)) for k, v in keep.items()))
            for part in parts:
                if len(part) < 2:
                    continue
                for line in _cut(_to_2180(x, y, part, extent), own, covered):
                    if _near(line, box) and not _repeat(seen_roads, key, line):
                        out.roads.append({**keep, "line": line})
        for lname in AREA_LAYERS:
            extent, feats = layers.get(lname, (4096, []))
            for gtype, props, parts in feats:
                if gtype != 3:
                    continue
                for poly in _polygons(parts):
                    rings = [_to_2180(x, y, ring, extent) for ring in poly]
                    if _near(rings[0], box):
                        out.areas.append({"layer": lname, "class": props.get("class", ""),
                                          "subclass": props.get("subclass", ""), "brunnel": props.get("brunnel", ""),
                                          "rings": rings})
        extent, feats = layers.get("waterway", (4096, []))
        for gtype, props, parts in feats:
            if gtype != 2:
                continue
            key = (props.get("class", ""), props.get("brunnel", ""))
            for part in parts:
                if len(part) < 2:
                    continue
                for line in _cut(_to_2180(x, y, part, extent), own, covered):
                    if _near(line, box) and not _repeat(seen_water, key, line):
                        out.waterways.append({"class": props.get("class", ""), "brunnel": props.get("brunnel", ""),
                                              "line": line})
        out.buildings += _buildings(x, y, layers.get("building", (4096, [])), box)
    return out


DEFAULT_RENDER_HEIGHT = 5  # what OpenMapTiles gives a building without height or levels: no height at all


def _buildings(x: int, y: int, layer: tuple[int, list], box: tuple[float, float, float, float]
               ) -> list[dict[str, Any]]:
    """A tile's buildings, each cut to the tile's own square: tiles repeat what lies near their edges, so a
    building across two tiles comes as two pieces that meet instead of two that overlap."""
    import shapely
    from shapely.geometry import Polygon

    extent, feats = layer
    own = Polygon(_to_2180(x, y, [(0, 0), (extent, 0), (extent, extent), (0, extent)], extent))
    out = []
    for gtype, props, parts in feats:
        if gtype != 3:
            continue
        h = props.get("render_height")
        height = float(h) if isinstance(h, (int, float)) and h != DEFAULT_RENDER_HEIGHT and h > 0 else None
        for poly in _polygons(parts):
            rings = [_to_2180(x, y, ring, extent) for ring in poly]
            if len(rings[0]) < 4 or not _near(rings[0], box):
                continue
            shape = shapely.make_valid(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4])).intersection(own)
            for g in getattr(shape, "geoms", [shape]):
                if g.geom_type == "Polygon" and g.area > 0:
                    out.append({"rings": [np.asarray(g.exterior.coords)] + [np.asarray(r.coords) for r in g.interiors],
                                "height": height})
    return out


def osm_in(bbox: tuple[float, float, float, float], cache: Path, deadline: Deadline) -> OsmData:
    template = _tile_url(cache)
    loaded = []
    for x, y in tiles_for(bbox):
        deadline.check()
        loaded.append((x, y, _tile(cache, template, x, y)))
    data = read_tiles(loaded, bbox)
    data.version = template.rstrip("/").split("/")[-4] if template.count("/") >= 4 else ""
    return data
