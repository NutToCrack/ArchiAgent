"""Directional arrows (P-8) read from the paint: the one marking that carries a signed direction.

A lane line says which way a lane runs but not which way the traffic goes; an arrow says both, and its head says
what the lane does at the junction. The arrows painted in Poland are thin: a 5 m arrow has a shaft about 0.25 m
wide, no wider than a lane line, and a head about 0.8 m wide, so the arrow is found in the whole paint, not in
its thick part. A candidate is a connected patch of paint of an arrow's size (ARROW_L_M, ARROW_W_M, ARROW_AREA_M2)
with a head (its widest point HEAD_DT_M half-width or more) and holes in its bounding box (a car or a zebra stripe
fills its box, an arrow does not). It is then taken apart: the heads are where the paint is wider than a shaft,
the shaft is the rest, and the shaft's tail half gives the axis of travel (the tail is straight even on a turn
arrow, whose bend carries the head). Each head is placed in that frame: a head on the axis past the shaft's far
end is a straight head, a head off to a side is a turn, and two heads make a combined arrow (P-8d to P-8f). The
direction of travel is from the tail to the straight head, or along the shaft's tail towards the bend.

Nothing is matched against a drawing of the sign: the proportions vary with the arrow's size and the paint's
wear, and the frame of shaft and heads is what a human reads too. What is deliberately left out: the U-turn
arrows (P-8c and its combinations), which have a hook instead of a bend, and the lane-change arrows (P-9).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString

ARROW_L_M = (3.0, 8.5)  # a candidate's extent along its axis: a 5 m arrow, or a 7.5 m one for faster roads
ARROW_W_M = (0.55, 2.0)  # and across it: the head, or the bend of a turn arrow
ARROW_AREA_M2 = (0.7, 4.5)  # paint area: a 5 m arrow is about 1.3 m2, a combined one 2.7
HEAD_DT_M = (0.24, 0.5)  # the widest point's half width: a head is 0.6 to 1 m wide, a car is wider still
FILL = (0.15, 0.65)  # paint area over the bounding box: a stripe or a car fills its box, an arrow does not
ON_ROAD = 0.8  # the share of the patch that must lie on the road surface
SHAFT_DT_M = 0.21  # paint with half width over this belongs to a head, under it to the shaft
HEAD_GROW_M = 0.3  # a head's core grown by this takes in the head's edges, where the half width is small too
HEAD_AREA_M2 = (0.2, 1.6)  # a head's paint area
SHAFT_LEN_M = 1.5  # the shaft must be at least this long
SHAFT_WIDTH_M = 0.5  # and its mean width at most this
TAIL_SHARE = 0.6  # the axis of travel comes from this share of the shaft, from the tail, where it is straight
ON_AXIS_M = 0.345  # a head whose centre lies within this of the axis is a straight head when it is in the
FRONT_SHARE = 0.4  # front of the arrow (past this share of the shaft's reach), or a bulge of the shaft otherwise
ASIDE_M = 0.345  # a head whose centre lies at least this far off the axis is a turn (a bent head's centre lies
# about 0.4 m off the shaft's axis, a straight head's within 0.26)
HEAD_BEHIND_M = 2.2  # a head's centre lies within this of the arrow's far end: a bulge halfway along a line is none
HEAD_WIDTH_M = 0.4  # a head is at least this wide across the axis: a shaft's bulge or a car's rim is not
TAPER = 1.5  # a head is a triangle: at its widest it is this many times wider than in its last half metre
BIN_M = 0.25  # the width profile of the head is read in bins this long
HEAD_WIDEST_M = 0.6  # a head is at least this wide at its widest: a lane line's bulge at a kerb is not
RING_M = 0.3  # the ground around the arrow, this far out, is road the photo shows (RING_SEEN of it): a line
RING_SEEN = 0.9  # along a kerb or an island's painted nose has the pavement or the island beside it instead
STRAIGHT_W_M = 1.2  # a straight arrow is at most this wide over all: a car's rim is wider
ROAD_REACH_M = 10.0  # the road an arrow belongs to lies within this
SIMPLIFY_M = 0.05
ISOLATION_M = 0.6  # no thick paint (NEIGHBOUR_DT_M half width or more) within this of an arrow: a zebra's stripe
NEIGHBOUR_DT_M = 0.19  # has the next stripe and a hatching's bar the next bar, while a lane line beside is thin
SPECK_M2 = 0.05  # paint smaller than this is a fleck and counts for nothing
TAIL_FREE_M = 1.5  # nothing is painted this far behind the tail, within TAIL_HALF_M of the axis: a lane line
TAIL_HALF_M = 0.2  # with a bulge goes on behind, an arrow does not

TYPES = {(True, ()): "straight", (False, ("L",)): "left", (False, ("R",)): "right",
         (True, ("L",)): "straight_left", (True, ("R",)): "straight_right", (False, ("L", "R")): "left_right"}


def candidates(paint: np.ndarray, looked: np.ndarray, pixel: float) -> list[dict[str, Any]]:
    """The patches of paint an arrow could be: [{"slice", "mask", "dt", "length_m", "width_m", "area_m2"}]."""
    labels, n = ndimage.label(paint, structure=np.ones((3, 3), dtype=int))
    if not n:
        return []
    dt = ndimage.distance_transform_edt(paint) * pixel
    out = []
    areas = ndimage.sum(paint, labels, index=np.arange(1, n + 1)) * pixel * pixel
    dmax = ndimage.maximum(dt, labels, index=np.arange(1, n + 1))
    big = np.concatenate([[False], areas >= SPECK_M2])[labels]  # paint of a component worth minding
    thick = np.concatenate([[False], (areas >= SPECK_M2) & (dmax >= NEIGHBOUR_DT_M)])[labels]
    pad = int(np.ceil(max(ISOLATION_M, TAIL_FREE_M) / pixel))
    ring_px = max(1, int(round(RING_M / pixel)))
    for k, sl in enumerate(ndimage.find_objects(labels), 1):
        area, d = float(areas[k - 1]), float(dmax[k - 1])
        if not (ARROW_AREA_M2[0] <= area <= ARROW_AREA_M2[1] and HEAD_DT_M[0] <= d <= HEAD_DT_M[1]):
            continue
        m = labels[sl] == k
        if looked[sl][m].mean() < ON_ROAD:
            continue
        ii, jj = np.nonzero(m)
        pts = np.column_stack([jj, ii]).astype(np.float64) * pixel
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        along = (pts - c) @ vt[0]
        across = (pts - c) @ vt[1]
        length = float(along.max() - along.min()) + pixel
        width = float(across.max() - across.min()) + pixel
        if not (ARROW_L_M[0] <= length <= ARROW_L_M[1] and ARROW_W_M[0] <= width <= ARROW_W_M[1]):
            continue
        if not (FILL[0] <= area / (length * width) <= FILL[1]):
            continue
        wide = (slice(max(0, sl[0].start - pad), sl[0].stop + pad), slice(max(0, sl[1].start - pad), sl[1].stop + pad))
        mine = labels[wide] == k
        ring = ndimage.binary_dilation(mine, iterations=ring_px) & ~mine
        seen = float(looked[wide][ring].mean()) if ring.any() else 1.0
        out.append({"slice": sl, "mask": m, "dt": dt[sl] * m, "length_m": length, "width_m": width, "area_m2": area,
                    "seen": seen, "other": big[wide] & ~mine, "thick": thick[wide] & ~mine,
                    "offset": np.array([sl[1].start - wide[1].start, sl[0].start - wide[0].start]) * pixel})
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def _axis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre, unit direction) of a point cloud by its principal axis."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def read(cand: dict[str, Any], pixel: float) -> dict[str, Any] | None:
    """What the candidate is: {"type", "direction": unit (x, y) in pixel axes (x right, y down), "centre_px",
    "heads": [...]} or None when its shaft and heads do not make an arrow."""
    found, _ = read_or_why(cand, pixel)
    return found


def read_or_why(cand: dict[str, Any], pixel: float) -> tuple[dict[str, Any] | None, str]:
    """read, and the reason when the candidate is not an arrow (for the development scripts)."""
    m, dt = cand["mask"], cand["dt"]
    if cand["seen"] < RING_SEEN:
        return None, f"only {cand['seen']:.2f} of the ground around it is road the photo shows"
    core = dt > SHAFT_DT_M
    if not core.any():
        return None, "no head core"
    grow = max(1, int(round(HEAD_GROW_M / pixel)))
    heads_mask = ndimage.binary_dilation(core, iterations=grow) & m
    shaft = m & ~heads_mask
    si, sj = np.nonzero(shaft)
    if len(si) < 4:
        return None, "no shaft"
    spts = np.column_stack([sj, si]).astype(np.float64) * pixel
    shaft_area = len(si) * pixel * pixel
    c, d = _axis(spts)
    s = (spts - c) @ d
    length = float(s.max() - s.min())
    if length < SHAFT_LEN_M or shaft_area / length > SHAFT_WIDTH_M:
        return None, f"shaft {length:.1f} m long, {shaft_area / length:.2f} m wide"
    # the heads, each placed along and across the preliminary axis
    hl, hn = ndimage.label(heads_mask, structure=np.ones((3, 3), dtype=int))
    heads = []
    for k, hs in enumerate(ndimage.find_objects(hl), 1):
        hm = hl[hs] == k
        area = float(hm.sum()) * pixel * pixel
        if not (HEAD_AREA_M2[0] <= area <= HEAD_AREA_M2[1]):
            continue
        hi, hj = np.nonzero(hm)
        hc = np.array([hj.mean() + hs[1].start, hi.mean() + hs[0].start]) * pixel
        heads.append({"centre": hc, "area_m2": area,
                      "pts": np.column_stack([hj + hs[1].start, hi + hs[0].start]).astype(np.float64) * pixel})
    if not heads or len(heads) > 2:
        return None, f"{len(heads)} heads of a usable size"
    # the tail is the end farthest from the heads; the axis of travel is the tail share of the shaft
    hmean = np.mean([h["centre"] for h in heads], axis=0)
    if (hmean - c) @ d < 0:
        d = -d
        s = -s
    tail = spts[s <= np.quantile(s, TAIL_SHARE)]
    c2, d2 = _axis(tail)
    if d2 @ d < 0:
        d2 = -d2
    d = d2
    s_all = (spts - c2) @ d
    far = float(s_all.max())
    left = np.array([d[1], -d[0]])  # with y down, this is the left of the direction of travel
    ai, aj = np.nonzero(m)
    apts = np.column_stack([aj, ai]).astype(np.float64) * pixel
    # the arrow stands alone, and nothing goes on behind its tail
    ti, tj = np.nonzero(cand["thick"])
    if len(ti):
        tpts = np.column_stack([tj, ti]).astype(np.float64) * pixel - cand["offset"]
        gap = float(shapely.MultiPoint(tpts[::5]).distance(shapely.MultiPoint(apts[::5])))
        if gap < ISOLATION_M:
            return None, f"thick paint {gap:.2f} m away"
    oi, oj = np.nonzero(cand["other"])
    if len(oi):
        opts = np.column_stack([oj, oi]).astype(np.float64) * pixel - cand["offset"]
        o_along, o_aside = (opts - c2) @ d, (opts - c2) @ left
        behind = (o_along < float(s_all.min())) & (o_along >= float(s_all.min()) - TAIL_FREE_M) & (np.abs(o_aside) <= TAIL_HALF_M)
        if behind.any():
            return None, f"paint {float(s_all.min()) - o_along[behind].max():.2f} m behind the tail"
    straight = False
    turns: list[str] = []
    for h in heads:
        rel = h["centre"] - c2
        along, aside = float(rel @ d), float(rel @ left)
        wide = float(np.ptp((h["pts"] - c2) @ left)) >= HEAD_WIDTH_M
        if abs(aside) <= ON_AXIS_M and along < FRONT_SHARE * far:
            continue  # a bulge of the shaft, not a head
        if not wide:
            return None, f"head only {np.ptp((h['pts'] - c2) @ left):.2f} m wide at along {along:.1f} aside {aside:.2f}"
        if along < far - HEAD_BEHIND_M:
            return None, f"head {far - along:.1f} m behind the far end"
        # a head is a triangle: the blob, from where the head core starts, is widest somewhere before its
        # last half metre and narrows to a tip (the tip is too thin for the core to hold it; a turn's head
        # is slanted, but it narrows along the shaft's axis all the same)
        ha = (apts - c2) @ d
        hb = (apts - c2) @ left
        start = float(((h["pts"] - c2) @ d).min())
        edges = np.arange(start, far + BIN_M, BIN_M)
        widths = [float(np.ptp(hb[(ha >= e0) & (ha < e0 + BIN_M)])) for e0 in edges[:-1]
                  if ((ha >= e0) & (ha < e0 + BIN_M)).sum() >= 3]
        if len(widths) < 3:
            return None, f"head only {len(widths)} bins long"
        widest, tip = (max(widths[:-2]), max(widths[-2:])) if len(widths) >= 5 else (max(widths[:-1]), widths[-1])
        if widest < TAPER * tip:
            return None, f"head does not taper: {widest:.2f} m at its widest, {tip:.2f} m at the tip"
        if widest < HEAD_WIDEST_M:
            return None, f"head only {widest:.2f} m wide at its widest"
        if abs(aside) <= ON_AXIS_M:
            straight = True
        elif abs(aside) >= ASIDE_M:
            turns.append("L" if aside > 0 else "R")
        else:
            return None, f"head neither on the axis nor aside: along {along:.1f} aside {aside:.2f}"
    kind = TYPES.get((straight, tuple(sorted(turns))))
    if kind is None:
        return None, f"no type for straight={straight} turns={turns}"
    if kind == "straight" and cand["width_m"] > STRAIGHT_W_M:
        return None, f"a straight arrow {cand['width_m']:.2f} m wide"
    return {"type": kind, "direction": d, "shaft_m": length,
            "centre_px": c2 / pixel + np.array([cand["slice"][1].start, cand["slice"][0].start]),

            "heads": [{"centre": h["centre"], "area_m2": h["area_m2"]} for h in heads]}, ""


def _outline(cand: dict[str, Any], photo: Any) -> list[list[float]]:
    """The patch's outline in the world, simplified."""
    sl, m = cand["slice"], cand["mask"]
    ii, jj = np.nonzero(m)
    pts = photo.world(ii + sl[0].start, jj + sl[1].start)
    hull = shapely.concave_hull(shapely.MultiPoint(pts), ratio=0.3) if len(pts) >= 4 else shapely.MultiPoint(pts).convex_hull
    if hull.geom_type != "Polygon":
        hull = hull.convex_hull
    ring = np.asarray(hull.exterior.simplify(SIMPLIFY_M).coords)
    return np.round(ring, 3).tolist()


def find(paint: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every arrow the paint shows: [{"id", "type", "centre": [e, n], "direction": [de, dn] (unit, the way the
    traffic goes), "bearing_deg" (compass, from north clockwise), "length_m", "area_m2", "road", "forward"
    (along the road's own direction, or None), "outline": [[e, n], ...]}], in EPSG:2180."""
    cand = [(c, read(c, photo.pixel)) for c in candidates(paint, looked, photo.pixel)]
    geoms = [(r, LineString(np.asarray(r["line"], dtype=np.float64)[:, :2])) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    tree = shapely.STRtree([g for _, g in geoms]) if geoms else None
    out = []
    for n, (c, a) in enumerate(x for x in cand if x[1] is not None):
        cx, cy = a["centre_px"]
        centre = photo.world(np.array([cy]), np.array([cx]))[0]
        dx, dy = a["direction"]
        direction = np.array([dx, -dy])  # pixel y runs south
        road, forward = None, None
        if tree is not None:
            p = shapely.Point(centre)
            k = int(tree.nearest(p))
            r, g = geoms[k]
            if g.distance(p) <= ROAD_REACH_M:
                road = r["id"]
                at = g.project(p)
                a0, a1 = g.interpolate(max(0.0, at - 1.0)), g.interpolate(min(g.length, at + 1.0))
                t = np.array([a1.x - a0.x, a1.y - a0.y])
                if np.linalg.norm(t) > 1e-9:
                    forward = bool(direction @ t > 0)
        out.append({"id": f"arrow-{n}", "type": a["type"], "centre": np.round(centre, 3).tolist(),
                    "direction": np.round(direction, 4).tolist(),
                    "bearing_deg": round(float(np.degrees(np.arctan2(direction[0], direction[1])) % 360.0), 1),
                    "length_m": round(c["length_m"], 2), "area_m2": round(c["area_m2"], 2), "road": road,
                    "forward": forward, "outline": _outline(c, photo)})
    return out
