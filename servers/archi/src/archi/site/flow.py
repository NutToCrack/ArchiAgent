"""The direction field of the carriageway: which way the lanes run at every point of the road, and which way the
traffic goes where anything says so.

A lane line gives the lanes' course where it is painted and nothing between its dashes or across a junction; an
arrow gives the course and, alone among the markings, the direction of travel; the OpenStreetMap way gives both
coarsely everywhere, since in Poland traffic keeps to the right of the way's line on a two-way street and runs the
way's own direction on a one-way one. The field is the three blended over a grid of CELL_M cells. The orientation
is the weighted mean of the sources' doubled angles (a line running east-west is the same line whichever end
comes first, so every angle is doubled before averaging and halved after), spread SPREAD_M around each source and
normalised; its coherence (the length of the mean vector, 0 to 1) says how far the sources agree, and it is low in
a junction box where two ways cross. The direction of travel is a signed weight along the orientation: the way
casts its sign by the right-hand rule, weakly, over its own carriageway; each arrow casts its sign along the field
forwards and backwards for CAST_M, a lane wide, since the lane it sits in keeps going where it points, and it
outweighs the way wherever it reaches. Between the two sides of a two-way street the signs cancel and the travel is
unknown, which is what a centre line looks like from the field.

What the field is for: a chain across a junction box follows the field rather than a straight line; a traced
line learns from the travel on its two sides whether it separates lanes going the same way or opposite ways (a
centre line), which decides its type; a lane gets a direction without a tag. What is deliberately left out: lane
counts and turn restrictions, which are the tags' business, and anything off the carriageway, where the field is
undefined.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString

CELL_M = 1.0  # the field's grid
SPREAD_M = 4.0  # each source spreads this far (one sigma): a lane's width and a dash's gap, so the field between
#                 two lines and between two dashes is theirs
SAMPLE_M = 0.5  # a line, an arrow or a way is read as samples this far apart along it
ARROW_W = 12.0  # an arrow's weight per sample against a stroke's 1: it is read once but says more
ARROW_M = 2.0  # and it is sampled along this much of its axis about its centre
WAY_W = 0.08  # a way's weight per sample: the prior where nothing is painted, and no more
WAY_ACROSS_M = 0.5  # a way is sampled this far apart across its carriageway
WAY_SIGN = 0.2  # a way's travel weight per sample: known on its own (SIGN_KNOWN) to the carriageway's edge, overruled by any arrow
CAST_M = 40.0  # an arrow's sign is carried this far along the field both ways (the lane it sits in)
CAST_STEP_M = 0.5
CAST_HALF_M = 1.6  # and this far to each side (a lane is 2.75 to 3.5 m wide)
CAST_SIGN = 1.0  # an arrow's travel weight per cell and step
CAST_COHERENCE = 0.3  # the cast stops where the field no longer knows its course
CAST_TURN_DEG = 35.0  # or turns more than this over one step: the lane bends gently, a junction box does not
TRAVEL_SPREAD_M = 1.0  # the travel spreads this far (one sigma): a cell the way's samples straddle is known too
SIGN_KNOWN = 0.25  # the travel is known where the signed weight reaches this
ROAD_SHARE = 0.5  # a cell is carriageway when this share of its pixels is
SIDE_M = 1.75  # a line's sides are read this far out, half a lane
SIDE_SHARE = 0.6  # and the side's travel is what this share of its samples say


class Field:
    """The direction field over the photo's extent, in cells of cell_px photo pixels: `o2` the doubled-angle unit
    vectors of the orientation, `coherence` 0 to 1, `travel` the weighted vectors of the direction of travel (their
    length the weight, their sign read against the orientation), and `on_road`, the cells that are carriageway."""

    def __init__(self, photo: Any, cell_px: int, o2: np.ndarray, coherence: np.ndarray, travel: np.ndarray,
                 on_road: np.ndarray):
        self.e0, self.n1 = photo.e0, photo.n1
        self.cell_e, self.cell_n = cell_px * photo.px_e, cell_px * photo.px_n
        self.cell = CELL_M
        self.o2, self.coherence, self.travel, self.on_road = o2, coherence, travel, on_road

    @property
    def shape(self) -> tuple[int, int]:
        return self.coherence.shape

    def cells_of(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, columns, inside) of the points, in EPSG:2180."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        jj = np.floor((pts[:, 0] - self.e0) / self.cell_e).astype(int)
        ii = np.floor((self.n1 - pts[:, 1]) / self.cell_n).astype(int)
        ok = (ii >= 0) & (ii < self.shape[0]) & (jj >= 0) & (jj < self.shape[1])
        return np.clip(ii, 0, self.shape[0] - 1), np.clip(jj, 0, self.shape[1] - 1), ok

    def centres(self, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
        """The world coordinates of the cells' centres."""
        return np.column_stack([self.e0 + (jj + 0.5) * self.cell_e, self.n1 - (ii + 0.5) * self.cell_n])

    def orientation_at(self, pts: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
        """Unit vectors along the lanes at the points (east, north), zero outside the photo or where nothing was
        read. The sign is the representative's, unless `like` gives a direction to agree with (one vector, or one
        per point)."""
        ii, jj, ok = self.cells_of(pts)
        a = np.arctan2(self.o2[1, ii, jj], self.o2[0, ii, jj]) / 2
        v = np.column_stack([np.cos(a), np.sin(a)])
        v[~ok | (np.abs(self.o2[:, ii, jj]).sum(axis=0) < 1e-9)] = 0.0
        if like is not None:
            like = np.broadcast_to(np.asarray(like, dtype=np.float64), v.shape)
            v[(v * like).sum(axis=1) < 0] *= -1
        return v

    def coherence_at(self, pts: np.ndarray) -> np.ndarray:
        ii, jj, ok = self.cells_of(pts)
        return np.where(ok, self.coherence[ii, jj], 0.0)

    def course_at(self, e: float, n: float, like: Any) -> tuple[float, float, float]:
        """(east, north, coherence) at one point: orientation_at and coherence_at without their arrays, for what
        follows a course and asks a step at a time."""
        i, j = math.floor((self.n1 - n) / self.cell_n), math.floor((e - self.e0) / self.cell_e)
        if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
            return 0.0, 0.0, 0.0
        x, y = self.o2[0, i, j], self.o2[1, i, j]
        coherence = float(self.coherence[i, j])
        if abs(x) + abs(y) < 1e-9:
            return 0.0, 0.0, coherence
        a = math.atan2(y, x) / 2
        x, y = math.cos(a), math.sin(a)
        return (-x, -y, coherence) if x * like[0] + y * like[1] < 0 else (x, y, coherence)

    def travel_at(self, pts: np.ndarray) -> np.ndarray:
        """The direction of travel at the points as signed unit vectors (east, north) along the orientation, zero
        where unknown."""
        ii, jj, ok = self.cells_of(pts)
        tv = np.where(ok[None, :], self.travel[:, ii, jj], 0.0).T
        v = self.orientation_at(pts)
        sign = np.sign((v * tv).sum(axis=1))
        sign[np.linalg.norm(tv, axis=1) < SIGN_KNOWN] = 0.0
        return v * sign[:, None]

    def known(self) -> np.ndarray:
        """The cells where the travel is known."""
        return np.linalg.norm(self.travel, axis=0) >= SIGN_KNOWN

    def summary(self) -> dict[str, Any]:
        """For lanes.json: how much of the carriageway the field knows."""
        on = self.on_road
        n = int(on.sum())
        return {"cell_m": round(float(self.cell_e), 3), "road_cells": n,
                "coherent": round(float((self.coherence[on] >= 0.5).mean()), 3) if n else 0.0,
                "travel_known": round(float(self.known()[on].mean()), 3) if n else 0.0}


def _samples_along(line: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """(points, unit tangents) every `step` along the polyline, its ends included."""
    g = LineString(line)
    if g.length < 1e-6:
        return np.zeros((0, 2)), np.zeros((0, 2))
    at = np.linspace(0.0, g.length, max(2, int(g.length / step) + 1))
    pts = np.array([g.interpolate(s).coords[0] for s in at])
    ahead = np.array([g.interpolate(min(g.length, s + step / 2)).coords[0] for s in at])
    back = np.array([g.interpolate(max(0.0, s - step / 2)).coords[0] for s in at])
    t = ahead - back
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    return pts, t


def _doubled(t: np.ndarray) -> np.ndarray:
    """Unit direction vectors as doubled-angle vectors: t and -t become the same."""
    a = 2 * np.arctan2(t[:, 1], t[:, 0])
    return np.column_stack([np.cos(a), np.sin(a)])


def build(photo: Any, on_road: np.ndarray, strokes: list[dict[str, Any]], arrows: list[dict[str, Any]],
          roads: list[dict[str, Any]]) -> Field:
    """The field from the traced strokes ({"pts": (n, 2) in EPSG:2180}), the arrows (arrows.find's entries) and
    the roads (the job's, with `line`, `width_m`, `oneway`), over the photo, known on the carriageway `on_road`
    (a pixel mask of the photo)."""
    cell_px = max(1, int(round(CELL_M / photo.pixel)))
    h, w = -(-photo.h // cell_px), -(-photo.w // cell_px)
    acc = np.zeros((2, h, w))  # weighted doubled-angle vectors
    wsum = np.zeros((h, w))
    pad = np.zeros((h * cell_px, w * cell_px), dtype=np.float32)
    pad[:photo.h, :photo.w] = on_road
    road_cells = pad.reshape(h, cell_px, w, cell_px).mean(axis=(1, 3)) >= ROAD_SHARE
    field = Field(photo, cell_px, np.zeros((2, h, w)), np.zeros((h, w)), np.zeros((2, h, w)), road_cells)

    def splat(pts: np.ndarray, t: np.ndarray, weight: float) -> None:
        ii, jj, ok = field.cells_of(pts)
        d2 = _doubled(t[ok]) * weight
        np.add.at(acc[0], (ii[ok], jj[ok]), d2[:, 0])
        np.add.at(acc[1], (ii[ok], jj[ok]), d2[:, 1])
        np.add.at(wsum, (ii[ok], jj[ok]), weight)

    for s in strokes:
        pts, t = _samples_along(np.asarray(s["pts"], dtype=np.float64), SAMPLE_M)
        splat(pts, t, 1.0)
    for a in arrows:
        c, d = np.asarray(a["centre"], dtype=np.float64), np.asarray(a["direction"], dtype=np.float64)
        along = np.linspace(-ARROW_M / 2, ARROW_M / 2, int(ARROW_M / SAMPLE_M) + 1)
        splat(c + along[:, None] * d, np.broadcast_to(d, (len(along), 2)), ARROW_W)
    prior = []  # (points, the way's tangents, +1 forward / -1 back) for the travel, once the field is known
    for r in roads:
        if r.get("level") != "road" or len(r.get("line", [])) < 2:
            continue
        pts, t = _samples_along(np.asarray(r["line"], dtype=np.float64)[:, :2], SAMPLE_M)
        half = float(r["width_m"]) / 2
        left = np.column_stack([-t[:, 1], t[:, 0]])
        n_off = max(1, int(half / WAY_ACROSS_M))
        for off in np.linspace(-half, half, 2 * n_off + 1):
            q = pts + off * left
            splat(q, t, WAY_W)
            if bool(r.get("oneway")):
                prior.append((q, t, 1.0))
            elif abs(off) > 1e-6:  # right of the way goes forward, left comes back
                prior.append((q, t, -float(np.sign(off))))

    sigma = SPREAD_M / float(field.cell_e)
    acc = np.stack([ndimage.gaussian_filter(acc[k], sigma, mode="constant") for k in (0, 1)])
    wsum = ndimage.gaussian_filter(wsum, sigma, mode="constant")
    norm = np.linalg.norm(acc, axis=0)
    field.o2[:] = np.where(norm > 1e-12, acc / np.maximum(norm, 1e-12), 0.0)
    field.coherence[:] = np.clip(np.where(wsum > 1e-9, norm / np.maximum(wsum, 1e-9), 0.0), 0.0, 1.0)

    for q, t, side in prior:
        _mark(field, q, t * side, WAY_SIGN)
    for a in arrows:
        _cast(field, np.asarray(a["centre"], dtype=np.float64), np.asarray(a["direction"], dtype=np.float64))
    sigma = TRAVEL_SPREAD_M / float(field.cell_e)
    field.travel[:] = np.stack([ndimage.gaussian_filter(field.travel[k], sigma, mode="constant") for k in (0, 1)])
    field.travel[:, ~road_cells] = 0.0
    return field


def _mark(field: Field, q: np.ndarray, travel: np.ndarray, weight: float) -> None:
    """The travel directions (unit vectors, one or one per point) written at the points with this weight, on the
    carriageway only."""
    ii, jj, ok = field.cells_of(q)
    on = ok & field.on_road[ii, jj]
    tv = np.broadcast_to(np.atleast_2d(travel), (len(q), 2))[on] * weight
    np.add.at(field.travel[0], (ii[on], jj[on]), tv[:, 0])
    np.add.at(field.travel[1], (ii[on], jj[on]), tv[:, 1])


def _cast(field: Field, centre: np.ndarray, direction: np.ndarray) -> None:
    """An arrow's direction of travel carried along the field from its centre, forwards and backwards, for
    CAST_M or until the field loses its course or the carriageway ends, written CAST_HALF_M to each side."""
    cos_turn = np.cos(np.radians(CAST_TURN_DEG))
    offs = np.arange(-CAST_HALF_M, CAST_HALF_M + 1e-6, field.cell / 2)
    for ahead in (1.0, -1.0):
        p, d, gone = centre.copy(), direction * ahead, 0.0
        while gone <= CAST_M:
            *v, coherence = field.course_at(p[0], p[1], d)
            v = np.array(v)
            if not v.any():
                break
            across = np.array([-v[1], v[0]])
            cells = p + offs[:, None] * across
            ii, jj, ok = field.cells_of(cells)
            keep = np.unique(np.stack([ii[ok], jj[ok]], axis=1), axis=0)  # each cell once per step
            if not len(keep):
                break
            _mark(field, field.centres(keep[:, 0], keep[:, 1]), d * ahead, CAST_SIGN)
            if coherence < CAST_COHERENCE or float(v @ d) < cos_turn:
                break
            d = v
            p = p + d * CAST_STEP_M
            gone += CAST_STEP_M
            ii, jj, ok = field.cells_of(p[None, :])
            if not ok[0] or not field.on_road[ii[0], jj[0]]:
                break


def sides_of_line(field: Field, line: np.ndarray) -> dict[str, Any]:
    """What travels on each side of a traced line, relative to the line's own course: {"left", "right"}: "with"
    (the traffic there goes the way the line's points run), "against", or None where the field does not know or
    the side is off the road; and "role": "lane" (the same way on both sides), "centre" (opposite ways), "edge"
    (one side known, the other off the road) or None."""
    pts, t = _samples_along(np.asarray(line, dtype=np.float64), 1.0)
    out: dict[str, Any] = {"left": None, "right": None, "role": None}
    if not len(pts):
        return out
    left = np.column_stack([-t[:, 1], t[:, 0]])
    off_road = {}
    for name, sgn in (("left", 1.0), ("right", -1.0)):
        q = pts + sgn * SIDE_M * left
        ii, jj, ok = field.cells_of(q)
        on = ok & field.on_road[ii, jj]
        off_road[name] = on.mean() < 0.5
        if off_road[name]:
            continue
        tv = field.travel_at(q[on])
        known = np.abs(tv).sum(axis=1) > 0
        if known.mean() < SIDE_SHARE:
            continue
        share = float(((tv[known] * t[on][known]).sum(axis=1) > 0).mean())
        out[name] = "with" if share >= SIDE_SHARE else "against" if share <= 1 - SIDE_SHARE else None
    l, r = out["left"], out["right"]
    if l is not None and r is not None:
        out["role"] = "lane" if l == r else "centre"
    elif (l is not None and off_road["right"]) or (r is not None and off_road["left"]):
        out["role"] = "edge"
    return out
