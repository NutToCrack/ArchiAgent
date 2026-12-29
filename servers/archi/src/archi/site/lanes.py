"""Lane markings: lane lines and zebra crossings from OpenStreetMap's lane tags (Overpass), and the file that holds
the final lines.

- The ways of the area come from Overpass with only the tags that matter; each is matched to a carriageway of
  roads.json (the lines there come from OpenFreeMap tiles, which have no lane tags).
- Each carriageway is split evenly by its lane count. Between lanes in one direction the line is dashed; between the
  two directions of a road without a central reservation it is continuous. Where a turn lane runs only
  TURN_RUN_M before the junction, the line beside it is drawn only that far. Edge lines are not drawn: whether a
  road has kerbs is not in the data. Every line made this way is marked source "osm", guessed true.
- Zebra crossings (highway=crossing with crossing=zebra or marked, or a footway=crossing way) become a band of
  stripes from kerb to kerb: each stripe runs along the road, STRIPE_M wide, GAP_M from the next (sign P-10).
- lanes.json holds the result. A person (or Claude, after looking at the orthophoto) may edit it; entries marked
  "edited": true survive a new fetch.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Point

from ..config import ArchiError, Deadline
from . import geo as grids
from . import roads as road_shapes

OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
TAGS = ("highway", "lanes", "lanes:forward", "lanes:backward", "oneway", "width", "placement", "name", "footway",
        "crossing", "crossing:markings", "divider", "dual_carriageway")
TAG_PREFIXES = ("turn:lanes", "cycleway", "busway", "placement")  # turn:lanes:forward, cycleway:left, ...
MATCH_M = 6.0  # a road of roads.json and the OpenStreetMap way beside it
MATCH_SHARE = 0.7  # of the road's sample points that must lie this close to the way
ATTEMPTS = 3
TURN_RUN_M = 30.0  # how far before the junction a turn lane's own line runs
EDGE_CLEAR_M = 0.3  # a calculated line this near a surveyed edge is not on the road
CROSSING_LENGTH_M = 4.0  # along the road
STRIPE_M, GAP_M = 0.5, 0.5
LANE_KINDS = ("road",)
MIN_LANE_M = 2.4  # lines are not drawn for lanes narrower than this (the tags and the width disagree)
LANE_LIMIT = 8
ZEBRA = ("zebra", "marked", "yes")
UNMARKED = ("no", "unmarked")

# Where lane lines stop. A way ends at the junction's centre node, so a line drawn along the whole way runs
# through the junction box; on the road the lines stop at the stop line, before the crossing carriageway.
RANK = {"motorway": 6, "trunk": 5, "primary": 4, "secondary": 3, "tertiary": 2, "busway": 2, "minor": 1}
JUNCTION_M = 1.0  # ways whose ends lie this close meet (the tiles keep positions to about 0.4 m)
CONTINUES_COS = 0.866  # an arm within 30 degrees of straight on is the same road going on, not a crossing one
BOX_M = 0.5  # lane lines stop this far before the edge of the crossing carriageway
CROSSING_GAP_M = 0.5  # and this far either side of a zebra
NEAR_JUNCTION_M = 12.0  # a zebra or a stop line this close to a junction belongs to it: no lines in between
MIN_PIECE_M = 2.0  # what is left of a line after trimming must be at least this long to be drawn (one dash)
PRIVATE_SERVICE = ("driveway", "parking_aisle", "drive-through")  # as roads.PRIVATE_SERVICE: no junction


def _tags(raw: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in raw.items() if k in TAGS or k.startswith(TAG_PREFIXES)}


def query(bbox: tuple[float, float, float, float]) -> str:
    """The Overpass query for an EPSG:2180 area: the road ways with their tags and geometry, crossing nodes and
    crossing ways, car parks and parking bays (parking.areas_of). Only the bbox is sent."""
    e0, n0, e1, n1 = bbox
    lat, lon = grids.from_site(np.array([e0, e1, e0, e1]), np.array([n0, n0, n1, n1]))
    box = f"{lat.min():.6f},{lon.min():.6f},{lat.max():.6f},{lon.max():.6f}"
    return ('[out:json][timeout:60];('
            f'way["highway"]["highway"!~"^(footway|path|steps|cycleway|pedestrian|track|bridleway|corridor|proposed|'
            f'construction|platform)$"]({box});'
            f'way["footway"="crossing"]({box});node["highway"="crossing"]({box});'
            f'way["amenity"~"^(parking|parking_space)$"]({box}););out geom tags;'
            f'relation["amenity"="parking"]({box});out geom;')  # "tags" alone leaves a relation without its outline


def fetch(bbox: tuple[float, float, float, float], deadline: Deadline, post: Any = None) -> list[dict[str, Any]]:
    """The Overpass elements of the area. Public servers are busy: each endpoint is tried ATTEMPTS times with a
    growing wait, and an automated client says what it is."""
    from .services import _request

    post = post or _request
    body = {"data": query(bbox)}
    last = ""
    for attempt in range(ATTEMPTS):
        for url in OVERPASS:
            deadline.check()
            try:
                raw = post(url, body, 90, 0)
            except ArchiError as exc:
                last = str(exc)
                continue
            try:
                return list(json.loads(raw)["elements"])
            except (ValueError, KeyError):  # a busy server answers with a page that says so
                text = " ".join(re.sub(r"<[^>]*>", " ", raw.decode("utf-8", "replace")).split())
                last = text[max(0, text.find("Error")):][:160]
        time.sleep(min(2.0 * (attempt + 1), 6.0))
    raise ArchiError(f"OpenStreetMap's Overpass servers gave no answer ({last}).")


def _xy(points: list[dict[str, float]]) -> np.ndarray:
    lat = np.array([p["lat"] for p in points])
    lon = np.array([p["lon"] for p in points])
    e, n = grids.to_site(lat, lon)
    return np.column_stack([e, n])


def match_ways(elements: list[dict[str, Any]], roads: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """roads.json id -> {"osm_way": id, "tags": {...}} for the roads that run along an Overpass way."""
    ways = [(e["id"], LineString(_xy(e["geometry"])), _tags(e.get("tags", {})))
            for e in elements if e.get("type") == "way" and len(e.get("geometry", [])) >= 2
            and "highway" in e.get("tags", {}) and e["tags"].get("footway") != "crossing"]
    out: dict[str, dict[str, Any]] = {}
    for r in roads:
        if r.get("level", "road") not in LANE_KINDS or len(r.get("line", [])) < 2:
            continue
        line = LineString(r["line"])
        samples = [line.interpolate(d) for d in np.linspace(0.0, line.length, max(3, int(line.length // 4) + 1))]
        best, best_d = None, MATCH_M
        for wid, way, tags in ways:
            if way.distance(line) > MATCH_M:
                continue
            d = [way.distance(p) for p in samples]
            if np.mean([x <= MATCH_M for x in d]) >= MATCH_SHARE and float(np.mean(d)) < best_d:
                best, best_d = (wid, tags), float(np.mean(d))
        if best:
            out[r["id"]] = {"osm_way": best[0], "tags": best[1]}
    return out


def crossing_points(elements: list[dict[str, Any]]) -> list[list[float]]:
    """Where people cross a road, [[e, n], ...] in EPSG:2180: every crossing node but those without markings, whatever
    kind they say they are (most of those with signals have a zebra too). What the photo is then asked about."""
    out = []
    for e in elements:
        tags = e.get("tags", {})
        if e.get("type") == "node" and tags.get("highway") == "crossing" \
                and (tags.get("crossing:markings") or tags.get("crossing", "")) not in UNMARKED:
            xy = _xy([{"lat": e["lat"], "lon": e["lon"]}])[0]
            out.append([round(float(xy[0]), 3), round(float(xy[1]), 3)])
    return out


def crossings_of(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Zebra and marked crossings: [{"id", "e", "n", "crossing"}] in EPSG:2180."""
    out = []
    for e in elements:
        tags = e.get("tags", {})
        kind = tags.get("crossing:markings") or tags.get("crossing", "")
        if kind not in ZEBRA and tags.get("crossing") not in ZEBRA:
            continue
        if e.get("type") == "node":
            xy = _xy([{"lat": e["lat"], "lon": e["lon"]}])[0]
        elif e.get("type") == "way" and len(e.get("geometry", [])) >= 2:
            pts = _xy(e["geometry"])
            xy = LineString(pts).interpolate(0.5, normalized=True).coords[0]
        else:
            continue
        out.append({"id": f"{e['type']}-{e['id']}", "e": round(float(xy[0]), 3), "n": round(float(xy[1]), 3),
                    "crossing": kind or tags.get("crossing", "")})
    return out


def _int(tags: dict[str, str], key: str) -> int | None:
    try:
        v = int(str(tags[key]).split(";")[0])
    except (KeyError, ValueError):
        return None
    return v if 0 < v <= LANE_LIMIT else None


def _turn_only(lane: str) -> bool:
    """A lane that only turns: every entry is a turn and none goes straight on."""
    parts = [p.strip() for p in lane.split(";") if p.strip()]
    return bool(parts) and all(("left" in p or "right" in p or p == "reverse") for p in parts)


def _lane_turns(tags: dict[str, str], keys: tuple[str, ...], count: int) -> list[bool] | None:
    for k in keys:
        if k in tags:
            lanes = tags[k].split("|")
            if len(lanes) == count:
                return [_turn_only(x) for x in lanes]
    return None


def _split(line: LineString, start: float, end: float) -> np.ndarray | None:
    """The part of a line between two distances along it, as (n, 2)."""
    from shapely.ops import substring

    if end - start < 1.0:
        return None
    part = substring(line, start, end)
    return np.asarray(part.coords) if part.geom_type == "LineString" and len(part.coords) >= 2 else None


def lane_lines(road: dict[str, Any], tags: dict[str, str]) -> list[dict[str, Any]]:
    """Lane lines of one carriageway: [{"id", "road", "type", "line", "source", "guessed"}], in EPSG:2180."""
    n = _int(tags, "lanes")
    if n is None or n < 2 or len(road.get("line", [])) < 2:
        return []
    width = float(road["width_m"])
    if width / n < MIN_LANE_M:
        return []
    oneway = bool(road.get("oneway")) or tags.get("oneway") in ("yes", "1", "true")
    fwd = n if oneway else _int(tags, "lanes:forward")
    bwd = 0 if oneway else _int(tags, "lanes:backward")
    if not oneway:
        if fwd is None and bwd is not None:
            fwd = n - bwd
        elif fwd is None:
            fwd = n // 2
        fwd = min(max(fwd, 0), n)
        bwd = n - fwd
    line = LineString(road["line"])
    if line.length < 2.0:
        return []
    f_turns = _lane_turns(tags, ("turn:lanes:forward", "turn:lanes"), fwd) if fwd else None
    b_turns = _lane_turns(tags, ("turn:lanes:backward",), bwd) if bwd else None
    out = []
    for k in range(1, n):  # boundary k counts lanes from the right edge, in the direction of the way
        offset = -width / 2 + k * width / n  # positive to the left of the way
        divider = (not oneway) and 0 < fwd == k and bwd > 0
        start, end = 0.0, line.length
        # the lanes either side of the boundary, from the right: forward lanes 0..fwd-1, then backward
        if k < fwd and f_turns:  # forward lanes from the left are fwd-1-i; boundary k lies between i = fwd-k-1, fwd-k
            left, right = f_turns[fwd - k - 1], f_turns[fwd - k]
            if left != right:
                start = max(0.0, line.length - TURN_RUN_M)
        elif k > fwd and b_turns:  # backward lanes run against the way: its start is their junction
            j = k - fwd  # the boundary between backward lanes j-1 and j, counted from the centre line
            if j < bwd and b_turns[j - 1] != b_turns[j]:
                end = min(line.length, TURN_RUN_M)
        if abs(offset) < 1e-9:
            pts = _split(line, start, end)
        else:
            try:
                shifted = line.offset_curve(offset)
            except Exception:  # noqa: BLE001 - shapely raises on degenerate geometry
                continue
            if shifted.is_empty or shifted.geom_type != "LineString":
                continue
            s = shifted.length / line.length
            pts = _split(shifted, start * s, end * s)
        if pts is None:
            continue
        out.append({"id": f"lane-{road['id']}-{k}", "road": road["id"], "type": "continuous" if divider else "dashed",
                    "line": np.round(pts, 3).tolist(), "source": "osm", "guessed": True,
                    "offset_m": round(offset, 3)})  # to the left of the way's line; the photo is matched on it
    return out


def zebra(road: dict[str, Any], e: float, n: float, cid: str, kind: str) -> dict[str, Any]:
    """A zebra crossing across a carriageway: stripes along the road, STRIPE_M wide and GAP_M apart, side by side
    from kerb to kerb, each CROSSING_LENGTH_M long (the standard's least; the photo, where it shows the crossing,
    gives the real length). Each stripe is a closed ring."""
    line = LineString(road["line"])
    at = line.project(Point(e, n))
    p = np.array(line.interpolate(at).coords[0])
    a = np.array(line.interpolate(max(0.0, at - 1.0)).coords[0])
    b = np.array(line.interpolate(min(line.length, at + 1.0)).coords[0])
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)  # along the road
    across = np.array([-d[1], d[0]])
    half = float(road["width_m"]) / 2
    count = max(1, int((2 * half + GAP_M + 1e-9) // (STRIPE_M + GAP_M)))
    y = -(count * STRIPE_M + (count - 1) * GAP_M) / 2  # the band of stripes centred on the carriageway
    p0, p1 = p - d * CROSSING_LENGTH_M / 2, p + d * CROSSING_LENGTH_M / 2
    stripes = []
    for _ in range(count):
        ring = [p0 + across * y, p1 + across * y, p1 + across * (y + STRIPE_M), p0 + across * (y + STRIPE_M)]
        stripes.append(np.round(np.array(ring + [ring[0]]), 3).tolist())
        y += STRIPE_M + GAP_M
    return {"id": f"crossing-{cid}", "road": road["id"], "centre": [round(float(p[0]), 3), round(float(p[1]), 3)],
            "length_m": CROSSING_LENGTH_M, "width_m": round(2 * half, 2), "kind": kind, "stripes": stripes,
            "source": "osm", "guessed": True}


def build(roads: list[dict[str, Any]], ways: dict[str, dict[str, Any]], crossings: list[dict[str, Any]]
          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(lane lines, crossings) for the roads with tags and the crossings that lie on a carriageway."""
    by_id = {r["id"]: r for r in roads}
    lines = []
    for rid, w in ways.items():
        if rid in by_id:
            lines += lane_lines(by_id[rid], w["tags"])
    cars = [r for r in roads if r.get("level", "road") == "road" and len(r.get("line", [])) >= 2
            and r.get("brunnel", "") != "tunnel"]
    stripes = []
    for c in crossings:
        best, best_d = None, 0.0
        for r in cars:
            d = LineString(r["line"]).distance(Point(c["e"], c["n"]))
            if d <= float(r["width_m"]) / 2 + 1.0 and (best is None or d < best_d):
                best, best_d = r, d
        if best is not None:
            stripes.append(zebra(best, c["e"], c["n"], c["id"], c["crossing"]))
    return lines, stripes


def _rank(road: dict[str, Any]) -> int:
    return RANK.get(str(road.get("kind", "")), 0)


def _same_level(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """On the ground together, or on the same bridge: a road passing over another does not meet it."""
    return a.get("brunnel", "") == b.get("brunnel", "") and a.get("layer") == b.get("layer")


def _junctions(roads: list[dict[str, Any]]) -> list[tuple[np.ndarray, list[tuple[str, np.ndarray, float]]]]:
    """Where carriageways meet: [(point, arms)], an arm being (road id, unit direction leaving the point,
    distance along the road at the point). A road that passes through the point rather than ending there
    gives two arms, one each way."""
    cars = {r["id"]: (r, LineString(r["line"])) for r in roads
            if r.get("level", "road") == "road" and len(r.get("line", [])) >= 2
            and r.get("brunnel", "") != "tunnel" and r.get("service", "") not in PRIVATE_SERVICE}
    nodes: list[tuple[np.ndarray, dict[str, Any]]] = []  # (point, the road whose end it is)
    for r, g in cars.values():
        for end in (np.asarray(g.coords[0]), np.asarray(g.coords[-1])):
            if not any(np.hypot(*(end - p)) <= JUNCTION_M for p, _ in nodes):
                nodes.append((end, r))
    out = []
    for p, owner in nodes:
        arms: list[tuple[str, np.ndarray, float]] = []
        for rid, (r, g) in cars.items():
            if g.distance(Point(p)) > JUNCTION_M or not _same_level(r, owner):
                continue
            pts = np.asarray(g.coords)
            at_start, at_end = np.hypot(*(pts[0] - p)) <= JUNCTION_M, np.hypot(*(pts[-1] - p)) <= JUNCTION_M
            if at_start:
                arms.append((rid, _unit(pts[1] - pts[0]), 0.0))
            if at_end:
                arms.append((rid, _unit(pts[-2] - pts[-1]), g.length))
            if not at_start and not at_end:  # passes through: the point lies on the way
                s = g.project(Point(p))
                a = np.asarray(g.interpolate(max(0.0, s - 1.0)).coords[0])
                b = np.asarray(g.interpolate(min(g.length, s + 1.0)).coords[0])
                arms += [(rid, _unit(b - a), s), (rid, _unit(a - b), s)]
        if len({rid for rid, _, _ in arms}) >= 2:
            out.append((p, arms))
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def _stretch(g: LineString, s0: float, s1: float, width: float) -> Any:
    """The carriageway between two distances along its centre line, as a polygon with square ends."""
    from shapely.ops import substring

    s0, s1 = max(0.0, min(s0, s1)), min(g.length, max(s0, s1))
    if s1 - s0 < 0.05:
        return None
    return substring(g, s0, s1).buffer(width / 2 + 1.0, cap_style="flat", join_style="round")


def trim(lines: list[dict[str, Any]], crossings: list[dict[str, Any]], roads: list[dict[str, Any]]
         ) -> list[dict[str, Any]]:
    """Lane lines cut where paint is not: inside a junction box, across a zebra crossing, and between a stop line
    and the junction it guards.

    - At a junction, an arm's lines stop BOX_M before the edge of the widest crossing carriageway of its own
      rank or higher. A main road keeps its lines past a side street; the side street's lines stop at the
      main road's edge. An arm that only continues the road (within 30 degrees of straight on) is not a
      crossing carriageway.
    - A zebra cuts the lines of its road for its length plus CROSSING_GAP_M either side, and, when it lies within
      NEAR_JUNCTION_M of a junction, all the way to that junction's box.
    - A stop line cuts the lines it spans (span_m, measured on the photo; else the approach side, which in
      right-hand traffic is the right half looking towards the junction) from itself to the junction.
    A line cut into pieces keeps its origin (part_of, from_m), so its dashes keep their rhythm."""
    by_id = {r["id"]: r for r in roads if len(r.get("line", [])) >= 2}
    geoms = {rid: LineString(r["line"]) for rid, r in by_id.items()}
    widths = {rid: float(r["width_m"]) for rid, r in by_id.items()}
    # cuts: road id -> [(polygon, lines it applies to: None for all, else a test on the entry)]
    cuts: dict[str, list[tuple[Any, Any]]] = {}
    nodes_on: dict[str, list[float]] = {}  # road id -> distances along it of its junctions

    for p, arms in _junctions(roads):
        for rid, direction, s in arms:
            nodes_on.setdefault(rid, []).append(s)
            others = [(oid, odir) for oid, odir, _ in arms
                      if oid != rid and float(direction @ odir) > -CONTINUES_COS]
            reach = max((widths[oid] / 2 for oid, _ in others if _rank(by_id[oid]) >= _rank(by_id[rid])),
                        default=0.0)
            if reach > 0:
                poly = _stretch(geoms[rid], s - reach - BOX_M, s + reach + BOX_M, widths[rid])
                if poly is not None:
                    cuts.setdefault(rid, []).append((poly, None))

    def to_junction(rid: str, s: float, reach: float) -> float | None:
        near = [n for n in nodes_on.get(rid, []) if abs(n - s) <= reach]
        return min(near, key=lambda n: abs(n - s)) if near else None

    for c in crossings:
        rid = c.get("road")
        if rid not in geoms or not c.get("centre"):
            continue
        g = geoms[rid]
        s = g.project(Point(c["centre"][0], c["centre"][1]))
        half = float(c.get("length_m", CROSSING_LENGTH_M)) / 2 + CROSSING_GAP_M
        s0, s1 = s - half, s + half
        n = to_junction(rid, s, half + NEAR_JUNCTION_M)
        if n is not None:
            s0, s1 = min(s0, n), max(s1, n)
        poly = _stretch(g, s0, s1, widths[rid])
        if poly is not None:
            cuts.setdefault(rid, []).append((poly, None))

    for x in lines:
        rid = x.get("road")
        if x.get("kind") != "stop_line" or rid not in geoms or len(x.get("line", [])) < 2:
            continue
        g = geoms[rid]
        mid = np.mean(np.asarray(x["line"], dtype=np.float64)[:, :2], axis=0)
        s = g.project(Point(mid))
        n = to_junction(rid, s, NEAR_JUNCTION_M + 4.0)
        if n is None:
            continue
        span = x.get("span_m")
        if span:
            d0, d1 = float(span[0]) - 0.3, float(span[1]) + 0.3
        else:  # right-hand traffic: the approach is the right half looking towards the junction
            d0, d1 = (-widths[rid], 0.3) if n > s else (-0.3, widths[rid])
        poly = _stretch(g, s, n, widths[rid])
        if poly is not None:
            cuts.setdefault(rid, []).append((poly, lambda e, d0=d0, d1=d1: "offset_m" not in e
                                             or d0 <= float(e["offset_m"]) <= d1))

    out = []
    for x in lines:
        rid = x.get("road")
        if x.get("kind") == "stop_line" or x.get("traced") or rid not in cuts or len(x.get("line", [])) < 2:
            out.append(x)  # a traced line is paint where it is, through the box or not
            continue
        polys = [poly for poly, test in cuts[rid] if test is None or test(x)]
        if not polys:
            out.append(x)
            continue
        g = LineString(np.asarray(x["line"], dtype=np.float64)[:, :2])
        left = g.difference(shapely.union_all(polys))
        pieces = [q for q in getattr(left, "geoms", [left]) if q.geom_type == "LineString" and q.length >= MIN_PIECE_M]
        if len(pieces) == 1 and abs(pieces[0].length - g.length) < 1e-6:
            out.append(x)
            continue
        origin = x.get("part_of", x["id"])
        base = float(x.get("from_m") or 0.0)
        for k, q in enumerate(pieces):
            start = g.project(Point(q.coords[0]))
            out.append({**x, "id": f"{x['id']}-t{k}", "line": np.round(np.asarray(q.coords), 3).tolist(),
                        "part_of": origin, "from_m": round(base + start, 2)})
    return out


def on_surface(lines: list[dict[str, Any]], crossings: list[dict[str, Any]], land: dict[str, Any] | None
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Calculated paint cut to the surveyed carriageways: lines stay clear of their edges, and a crossing keeps the
    stripes that lie on them. Without a survey, all of it."""
    surface = road_shapes.polygons_shape((land or {}).get("carriageways", []))
    if surface.is_empty:
        return lines, crossings
    inner = surface.buffer(-EDGE_CLEAR_M, quad_segs=2)
    kept = []
    for x in lines:
        cut = LineString(x["line"]).intersection(inner)
        parts = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "LineString" and g.length >= 2.0]
        kept += [dict(x, id=x["id"] if k == 0 else f"{x['id']}.{k}", line=np.round(np.asarray(g.coords), 3).tolist())
                 for k, g in enumerate(parts)]
    painted = []
    for c in crossings:
        stripes = [ring for ring in c["stripes"]
                   if shapely.Polygon(ring).intersection(surface).area >= 0.7 * shapely.Polygon(ring).area]
        if stripes:
            painted.append(dict(c, stripes=stripes))
    return kept, painted


def remembered(old: dict[str, Any] | None
               ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[list[float]]]:
    """(ways, crossings, crossing_points) as an earlier lanes.json had them from OpenStreetMap, for when Overpass does
    not answer. A file from before the points were kept has a crossing's centre for one."""
    if not old:
        return {}, [], []
    crossings = old.get("crossings", [])
    points = old.get("crossing_points") or [c["centre"] for c in crossings if c.get("centre")]
    return dict(old.get("ways") or {}), [c for c in crossings if c.get("source") == "osm"], points


def merge(old: dict[str, Any] | None, lines: list[dict[str, Any]], crossings: list[dict[str, Any]]
          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Entries a person edited ("edited": true) stay; a regenerated entry with the same id gives way to them."""
    if not old:
        return lines, crossings
    keep_lines = [x for x in old.get("lines", []) if x.get("edited")]
    keep_cross = [x for x in old.get("crossings", []) if x.get("edited")]
    ids = {x["id"] for x in keep_lines}
    cids = {x["id"] for x in keep_cross}
    return (keep_lines + [x for x in lines if x["id"] not in ids],
            keep_cross + [x for x in crossings if x["id"] not in cids])
