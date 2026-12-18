"""Lane markings: lane lines and zebra crossings from OpenStreetMap's lane tags (Overpass), and the file that holds
the final lines.

- The ways of the area come from Overpass with only the tags that matter; each is matched to a carriageway of
  roads.json (the lines there come from OpenFreeMap tiles, which have no lane tags).
- Each carriageway is split evenly by its lane count. Between lanes in one direction the line is dashed; between the
  two directions of a road without a central reservation it is continuous. Where a turn lane runs only
  TURN_RUN_M before the junction, the line beside it is drawn only that far. Edge lines are not drawn: whether a
  road has kerbs is not in the data. Every line made this way is marked source "osm", guessed true.
- Zebra crossings (highway=crossing with crossing=zebra or marked, or a footway=crossing way) become stripes across
  the carriageway.
- lanes.json holds the result. A person (or Claude, after looking at the orthophoto) may edit it; entries marked
  "edited": true survive a new fetch.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point

from ..config import ArchiError, Deadline
from . import geo as grids

OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
TAGS = ("highway", "lanes", "lanes:forward", "lanes:backward", "oneway", "width", "placement", "name", "footway",
        "crossing", "crossing:markings", "divider", "dual_carriageway")
TAG_PREFIXES = ("turn:lanes", "cycleway", "busway", "placement")  # turn:lanes:forward, cycleway:left, ...
MATCH_M = 6.0  # a road of roads.json and the OpenStreetMap way beside it
MATCH_SHARE = 0.7  # of the road's sample points that must lie this close to the way
ATTEMPTS = 3
TURN_RUN_M = 30.0  # how far before the junction a turn lane's own line runs
CROSSING_LENGTH_M = 4.0  # along the road
STRIPE_M, GAP_M = 0.5, 0.5
LANE_KINDS = ("road",)
MIN_LANE_M = 2.4  # lines are not drawn for lanes narrower than this (the tags and the width disagree)
LANE_LIMIT = 8
ZEBRA = ("zebra", "marked", "yes")


def _tags(raw: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in raw.items() if k in TAGS or k.startswith(TAG_PREFIXES)}


def query(bbox: tuple[float, float, float, float]) -> str:
    """The Overpass query for an EPSG:2180 area: the road ways with their tags and geometry, crossing nodes and
    crossing ways. Only the bbox is sent."""
    e0, n0, e1, n1 = bbox
    lat, lon = grids.from_2180(np.array([e0, e1, e0, e1]), np.array([n0, n0, n1, n1]))
    box = f"{lat.min():.6f},{lon.min():.6f},{lat.max():.6f},{lon.max():.6f}"
    return ('[out:json][timeout:60];('
            f'way["highway"]["highway"!~"^(footway|path|steps|cycleway|pedestrian|track|bridleway|corridor|proposed|'
            f'construction|platform)$"]({box});'
            f'way["footway"="crossing"]({box});node["highway"="crossing"]({box}););out geom tags;')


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
            except (ValueError, KeyError):
                last = raw[:120].decode("utf-8", "replace")
        time.sleep(min(2.0 * (attempt + 1), 6.0))
    raise ArchiError(f"OpenStreetMap's Overpass servers gave no answer ({last}).")


def _xy(points: list[dict[str, float]]) -> np.ndarray:
    lat = np.array([p["lat"] for p in points])
    lon = np.array([p["lon"] for p in points])
    e, n = grids.to_2180(lat, lon)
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
    """A zebra crossing across a carriageway: striped bars along the road, as closed rings, 4 m long."""
    line = LineString(road["line"])
    at = line.project(Point(e, n))
    p = np.array(line.interpolate(at).coords[0])
    a = np.array(line.interpolate(max(0.0, at - 1.0)).coords[0])
    b = np.array(line.interpolate(min(line.length, at + 1.0)).coords[0])
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)  # along the road
    across = np.array([-d[1], d[0]])
    half = float(road["width_m"]) / 2
    stripes, x = [], -CROSSING_LENGTH_M / 2
    while x + STRIPE_M <= CROSSING_LENGTH_M / 2 + 1e-9:  # bars run across the road, one after another along it
        c = p + d * x
        ring = [c - across * half, c + across * half, c + across * half + d * STRIPE_M,
                c - across * half + d * STRIPE_M]
        stripes.append(np.round(np.array(ring + [ring[0]]), 3).tolist())
        x += STRIPE_M + GAP_M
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
