"""Where each carriageway really ends, measured on the orthophoto.

OpenStreetMap gives a road's line and seldom its width, and the line is not always in the middle of the asphalt, so a
line widened to a class width is too narrow and off to one side. Here each way is walked a station at a time and, on
each side of the line, the distance to the edge of the asphalt is chosen: the region inside it should look like this
photo's road (road_surface's vote), the edge should fall on a change of brightness or colour, buildings and greenery
may not be crossed, and the edge runs smoothly along the road (dynamic programming over all stations at once, so a car
or a shadow at one station does not bend the kerb). Painted lines and arrows prove the road reaches at least to them.
At junctions the cross-section runs along the other road and says nothing: there the edge is carried across.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon

from . import lane_detect as LD
from . import road_surface
from . import roads as road_shapes

STATION_M = 1.0  # a cross-section this often along a way
STEP_M = 0.2  # the offsets tried across it
REACH_M = 16.0  # the farthest an edge may lie from the way's line
MIN_HALF_M = 1.75  # and the nearest: half a lane each side
ASPHALT_T = 0.55  # a step outwards gains over this share of the vote and loses under it
EDGE_W = 1.2  # what a full-strength edge is worth, in metres of sure asphalt
PRIOR_W = 0.04  # per metre beyond the width the way was given, per metre: decides only where the photo says little
SMOOTH_W = 0.8  # per metre the edge moves between two stations
JUMP_M = 0.8  # and no further than this
BARRIER = 50.0  # what a step into a building or greenery costs
PAINT_BEYOND_M = 0.3  # the road goes on at least this far past a lane line,
ARROW_BEYOND_M = 0.9  # and past the middle of an arrow or a word
PAINT_REACH_M = 12.0  # paint farther than this from the line says nothing about it
JUNCTION_M = 4.0  # a station this far beyond the other road's half width is in the junction
GROW_M = 9.0  # an edge lies at most this far beyond the way's given half width, unless paint shows the road there
KERB_M = 0.75  # and this far short of a footway running alongside
TRACK_M = 1.5  # and this far short of the middle of a track beside the street
ALONG_COS = 0.85  # "alongside": within about 30 degrees of the way's course
NET_T = 0.5  # the same for a network's share of road (measure's `road`), where one is given,
NET_CELL_M = 0.2  # looked at this finely
NET_CORE_M = 1.25  # it is believed where it sees road this near the way's line,
NET_SPAN = 15  # on the median of this many stations; elsewhere (cobbles, trees) the photo's own vote decides
NOT_MEASURED = {"service"}  # aisles of car parks and yards: no kerb to find, their class width stays


def _edge_strength(photo: LD.Photo) -> np.ndarray:
    """0..1 per pixel, as a gradient vector (d/drow, d/dcol) of the photo with the paint taken out."""
    n = max(3, int(round(road_surface.OPEN_M / photo.pixel)) | 1)
    grad = np.zeros(photo.rgb.shape[:2] + (2,), dtype=np.float32)
    for channel in (photo.rgb.max(axis=2), photo.rgb.astype(np.int16)[:, :, 0] - photo.rgb[:, :, 2] + 128):
        flat = ndimage.grey_opening(channel.astype(np.float32), size=(n, n))
        d = np.stack([ndimage.gaussian_filter(flat, 0.12 / photo.pixel, order=o) for o in ((1, 0), (0, 1))], axis=2)
        stronger = np.hypot(*np.moveaxis(d, 2, 0)) > np.hypot(*np.moveaxis(grad, 2, 0))
        grad[stronger] = d[stronger]
    full = np.quantile(np.hypot(*np.moveaxis(grad[::4, ::4], 2, 0)), 0.98) or 1.0
    return grad / full


def _paint_points(lines: list[dict[str, Any]], symbols: list[dict[str, Any]]) -> list[tuple[np.ndarray, float]]:
    """(points, how far the road goes on beyond them) of every painted line and symbol read from the photo."""
    out = []
    for x in lines:
        if x.get("traced") and x.get("kind") != "stop_line" and len(x.get("line", [])) >= 2:
            shape = LineString(x["line"])
            at = [shape.interpolate(d).coords[0] for d in np.arange(0.0, shape.length, STATION_M / 2)]
            out.append((np.asarray(at), PAINT_BEYOND_M))
    centres = [s["centre"] for s in symbols if s.get("centre")]
    if centres:
        out.append((np.asarray(centres, dtype=np.float64)[:, :2], ARROW_BEYOND_M))
    return out


def _footways(roads: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """(points, directions) along every footway and cycleway."""
    at, ahead = [], []
    for r in roads:
        if r.get("level") == "path" and r.get("brunnel", "") != "tunnel" and len(r.get("line", [])) >= 2:
            xy = np.asarray(r["line"], dtype=np.float64)[:, :2]
            for a, b in zip(xy[:-1], xy[1:]):
                length = float(np.hypot(*(b - a)))
                if length > 0.1:
                    t = np.linspace(0.0, 1.0, max(2, int(length / (STATION_M / 2)) + 1))
                    at.append(a + (b - a) * t[:, None])
                    ahead.append(np.tile((b - a) / length, (len(t), 1)))
    return (np.vstack(at), np.vstack(ahead)) if at else (np.zeros((0, 2)), np.zeros((0, 2)))


def _measured(way: dict[str, Any]) -> bool:
    return (way.get("level", "road") == "road" and len(way.get("line", [])) >= 2
            and way.get("brunnel", "") not in ("tunnel", "bridge")
            and way.get("service", "") not in road_shapes.PRIVATE_SERVICE
            and way.get("subclass", "") not in NOT_MEASURED and way.get("kind", "") not in NOT_MEASURED)


def _level(way: dict[str, Any]) -> int:
    """Above or under the ground: a way's layer, and 1 for a bridge without one."""
    return int(way.get("layer") or 0) or int(way.get("brunnel", "") == "bridge")


def _neighbours(roads: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(points, directions, half widths, level above the ground, which road) along every carriageway and track in sight."""
    at, ahead, half, high, which = [], [], [], [], []
    for k, r in enumerate(roads):
        level = r.get("level", "road")
        if level not in ("road", "rail") or r.get("brunnel", "") == "tunnel" or len(r.get("line", [])) < 2:
            continue
        if level == "road" and not _measured(r):  # its own edges are not looked for: what lies beyond it would be lost
            continue
        xy = np.asarray(r["line"], dtype=np.float64)[:, :2]
        for a, b in zip(xy[:-1], xy[1:]):
            length = float(np.hypot(*(b - a)))
            if length > 0.1:
                t = np.linspace(0.0, 1.0, max(2, int(length / (STATION_M / 2)) + 1))
                at.append(a + t[:, None] * (b - a))
                ahead.append(np.repeat([(b - a) / length], len(t), axis=0))
                half.append(np.full(len(t), TRACK_M if level == "rail" else float(r["width_m"]) / 2))
                high.append(np.full(len(t), _level(r)))
                which.append(np.full(len(t), k))
    if not at:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int)
    return np.vstack(at), np.vstack(ahead), np.concatenate(half), np.concatenate(high), np.concatenate(which)


def _stops(base: np.ndarray, tangent: np.ndarray, left: np.ndarray, own: int, half: float,
           high: int, beside: tuple[np.ndarray, ...]) -> np.ndarray:
    """(2, stations): how far the edge may go on the left and the right before the next road or track alongside. A
    road closer than the two half widths together is on the same asphalt still (a fork, a turning lane), and a track
    within the way's own width runs in the street: they stop nothing. What lies on another level (a
    tram viaduct beside a sunken road) always does."""
    points, heading, width, highs, which = beside
    out = np.full((2, len(base)), np.inf)
    close = (which != own) & (np.abs(points - base.mean(axis=0)).max(axis=1)
                              <= np.abs(base - base.mean(axis=0)).max() + REACH_M * 2)
    if not close.any():
        return out
    points, heading, width, other = points[close], heading[close], width[close], highs[close] != high
    rel = points[None, :, :] - base[:, None, :]
    along = np.einsum("ijk,ik->ij", rel, tangent)
    across = np.einsum("ijk,ik->ij", rel, left)
    level = (np.abs(along) <= STATION_M) & (np.abs(tangent @ heading.T) >= ALONG_COS)
    for side, sign in enumerate((1.0, -1.0)):
        d = sign * across
        limit = np.where(level & (d > np.where(other, MIN_HALF_M, half + width)), d - width, np.inf)
        out[side] = np.maximum(limit.min(axis=1), MIN_HALF_M)
    return out


def _best_path(score: np.ndarray) -> np.ndarray:
    """The offset at each station (rows) that gains the most, moving smoothly."""
    n, m = score.shape
    jump = int(round(JUMP_M / STEP_M))
    total, back = score[0].copy(), np.zeros((n, m), dtype=np.int16)
    for i in range(1, n):
        best, src = np.full(m, -np.inf), np.zeros(m, dtype=np.int16)
        for s in range(-jump, jump + 1):
            came = np.full(m, -np.inf)
            a, b = max(0, s), min(m, m + s)
            came[a:b] = total[a - s:b - s] - SMOOTH_W * abs(s) * STEP_M
            better = came > best
            best[better], src[better] = came[better], s
        total, back[i] = best + score[i], src
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(np.argmax(total))
    for i in range(n - 1, 0, -1):
        path[i - 1] = path[i] - back[i, path[i]]
    return path


def measure(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
            land: dict[str, Any] | None = None, lines: list[dict[str, Any]] | None = None,
            symbols: list[dict[str, Any]] | None = None, road: np.ndarray | None = None) -> list[dict[str, Any]]:
    """[{"id", "polygon", "width_m"}] for each carriageway way on the ground that is measured; an empty list where
    the photo cannot teach what its road looks like. `road`, when given, is a trained network's share of road (0..1)
    per pixel of the photo and takes the place of the photo's own vote wherever it sees the way at all."""
    found = road_surface.surface(photo, roads, buildings, land)
    if not found["voted"] and road is None:
        return []
    cell = found["cell"]
    own = found["p"] if found["voted"] else np.full((photo.h // cell, photo.w // cell), np.nan)
    p = np.where(np.isnan(own), ASPHALT_T, own).astype(np.float32)  # unseen: neither way
    if road is not None:
        fine = max(1, int(round(NET_CELL_M / photo.pixel)))
        net = road_surface._cells(np.asarray(road, dtype=np.float32), fine)
    ways = [r for r in roads if _measured(r)]
    if not ways:
        return []
    shapes = [LineString(r["line"]) for r in ways]
    meets = road_shapes.junctions(shapes, [float(r["width_m"]) for r in ways])
    hard = [Polygon(b["footprint"]) for b in buildings if len(b.get("footprint", [])) >= 3]
    wall = road_surface._mask_cells(hard, photo, cell) >= 0.5
    soft = road_surface._mask_cells(road_surface.greenery_of(land or {}, roads), photo, cell) >= 0.5
    wall |= soft
    grad = _edge_strength(photo)
    paint = _paint_points(lines or [], symbols or [])
    foot, heading = _footways(roads)
    beside_all = _neighbours(roads)
    index = {id(r): k for k, r in enumerate(roads)}
    offsets = np.arange(0.0, REACH_M + STEP_M / 2, STEP_M)
    out = []
    for way, shape in zip(ways, shapes):
        if shape.length < 2 * STATION_M:
            continue
        at = np.linspace(0.0, shape.length, max(2, int(round(shape.length / STATION_M)) + 1))
        base = np.array([shape.interpolate(d).coords[0] for d in at])
        ahead = np.array([shape.interpolate(min(d + 2.0, shape.length)).coords[0] for d in at])
        behind = np.array([shape.interpolate(max(d - 2.0, 0.0)).coords[0] for d in at])
        tangent = ahead - behind
        tangent /= np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
        left = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        crossing = np.zeros(len(at), dtype=bool)
        for point, width in meets:
            if shape.distance(point) < 1.0:
                crossing |= np.hypot(*(base - point.coords[0]).T) < width / 2 + JUNCTION_M
        least = np.full((2, len(at)), MIN_HALF_M)  # left, right: what the paint proves
        for points, beyond in paint:
            rel = points[None, :, :] - base[:, None, :]
            along = np.einsum("ijk,ik->ij", rel, tangent)
            across = np.einsum("ijk,ik->ij", rel, left)
            near = (np.abs(along) <= STATION_M) & (np.abs(across) <= PAINT_REACH_M)
            for side, sign in enumerate((1.0, -1.0)):
                reach = np.where(near, sign * across + beyond, -np.inf).max(axis=1)
                least[side] = np.maximum(least[side], reach)
        half = float(way["width_m"]) / 2
        stops = _stops(base, tangent, left, index[id(way)], half, _level(way), beside_all)
        least = np.minimum(least, stops)  # paint beyond the next road's edge is that road's
        most = np.minimum(np.full((2, len(at)), REACH_M), stops)
        if len(foot):
            rel = foot[None, :, :] - base[:, None, :]
            along = np.einsum("ijk,ik->ij", rel, tangent)
            across = np.einsum("ijk,ik->ij", rel, left)
            beside = (np.abs(along) <= STATION_M) & (np.abs(tangent @ heading.T) >= ALONG_COS)
            for side, sign in enumerate((1.0, -1.0)):
                off = np.where(beside & (sign * across > MIN_HALF_M + KERB_M), sign * across - KERB_M, np.inf)
                most[side] = np.minimum(most[side], off.min(axis=1))
        edges = []
        for side, sign in enumerate((1.0, -1.0)):
            normal = sign * left
            pts = base[:, None, :] + normal[:, None, :] * offsets[None, :, None]
            jj = (pts[:, :, 0] - photo.e0) / photo.px_e
            ii = (photo.n1 - pts[:, :, 1]) / photo.px_n
            inside = (ii >= 0) & (ii < photo.h) & (jj >= 0) & (jj < photo.w)
            ci = np.clip((ii / cell).astype(np.int64), 0, p.shape[0] - 1)
            cj = np.clip((jj / cell).astype(np.int64), 0, p.shape[1] - 1)
            pi = np.clip(ii.astype(np.int64), 0, photo.h - 1)
            pj = np.clip(jj.astype(np.int64), 0, photo.w - 1)
            gain = (p[ci, cj] - ASPHALT_T) * STEP_M
            if road is not None:
                share = net[np.clip((ii / fine).astype(np.int64), 0, net.shape[0] - 1),
                            np.clip((jj / fine).astype(np.int64), 0, net.shape[1] - 1)]
                core = np.median(share[:, offsets <= NET_CORE_M], axis=1)
                believed = ndimage.median_filter(core, size=NET_SPAN, mode="nearest") >= NET_T
                gain[believed] = ((share - NET_T) * STEP_M)[believed]
            gain[wall[ci, cj] & (offsets[None, :] > MIN_HALF_M)] = -BARRIER * STEP_M
            gain[~inside] = 0.0
            # across the edge: the gradient along the normal (rows grow southwards)
            step = grad[pi, pj]
            cross = np.abs(step[:, :, 1] * normal[:, None, 0] - step[:, :, 0] * normal[:, None, 1])
            score = np.cumsum(gain, axis=1) + EDGE_W * np.minimum(cross, 1.0) * inside
            score -= PRIOR_W * np.maximum(0.0, offsets - half - 1.0)[None, :] * STATION_M
            score[crossing] = 0.0
            need = np.minimum(least[side], REACH_M - STEP_M)
            score[offsets[None, :] < need[:, None] - 1e-9] -= BARRIER
            far = np.maximum(np.minimum(most[side], half + GROW_M), need + STEP_M)
            score[offsets[None, :] > far[:, None] + 1e-9] -= BARRIER
            chosen = offsets[_best_path(score)]
            chosen = ndimage.median_filter(chosen, size=5, mode="nearest")
            edges.append(base + normal * chosen[:, None])
        ring = np.vstack([edges[0], edges[1][::-1]])
        polygon = Polygon(ring).buffer(0)
        if not polygon.is_empty:
            width = float(np.median(np.hypot(*(edges[0] - edges[1]).T)))
            out.append({"id": way.get("id"), "polygon": polygon, "width_m": round(width, 1)})
    return out
