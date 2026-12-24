"""Hatched areas (P-21) read from the orthophoto: the ground no vehicle may enter, in front of an island, between two
lanes that part, in the corners of a car park. The traffic regulation (Dz.U. 2019 poz. 2311, annex 2, 5.2.7) draws it
as slanting stripes 0.24 m wide every 0.63 m, all one way or as chevrons that meet on an axis, inside a continuous
line as wide as the stripes, which is left out along a kerb.

As with the arrows and the crossings, the paint is not taken apart; the drawing is laid over it:
- the thinned paint gives rows of short parallel lines in step (_Row), each followed from stripe to stripe for as long
  as there is paint on the next line and none between the two;
- around each place the paint either agrees with a row, bright on its lines and dark between them, or does not; paint
  beside a row that agrees with none is searched for a row of its own: the other half of the chevrons;
- the outline is the polygon that explains the paint best (_outline): a stripe inside it counts for as much as it is
  painted and against as much as it is bare, a painted line along an edge counts for that edge, and every corner costs.
  What an outline is worth is the sum over its edges, so the best one is found exactly, by dynamic programming over
  places near the ground the rows agree with. Grass, a kerb, a parked car or a mast's shadow pull it nowhere;
- the stripes are then the lines of the rows between the edges, and the border is drawn where it is painted.

What may still be taken for hatching is anything striped, so `against` sets limits on what a hatched area looks like.
They were set on 324 places of 41 photos of 36 Polish towns, looked at one by one (2026-12-23): of the 200 that pass 196
are hatched areas. Of the 124 that do not 11 are: worn, in deep shade, or a narrow strip of short stripes along a kerb.
The others are railway sleepers, glass roofs, lettering, shadows of fences.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import substring

from . import lane_detect as LD

STRIPE_M = 0.24  # a stripe's width, and the border's (P-7b)
PITCH_M = (0.5, 0.9)  # from stripe to stripe across them: 0.63 in the regulation, up to 0.8 on real roads
BLUR_M = 0.03  # the photo is looked at through this much blur
STEP_M = 0.05  # along a stripe
PAINTED = 0.45  # a place this share as bright as the row's stripes is painted
APART = 0.3  # and part of a stripe if it is brighter than the ground beside it by this share too
STRAIGHT_M, PIECE_M = 0.12, 0.4  # a stroke is cut where it bends more than this, into pieces no shorter
SEED_DEG = 9.0  # two pieces within this of one direction, side by side over half of the shorter one,
SEED_M = (0.3, 1.95)  # this far apart, start a row; each runs on this far beyond its ends, into the border, where
SEED_END_M = 0.25  # the thinned line turns off
END_M = 0.1  # paint reads longer than it is by this at each end (the blur)
WIRE_M = 0.3  # a stripe runs on past a wire or a rail this wide
TILT_DEG, TILT_SHORT_DEG = 8.0, 12.0  # the most a stripe leans off the row's, more when shorter than a metre
SHORT_M = 0.35  # the shortest stripe
ROW_MIN, ROW_BARE = 4, 0.7  # a row has this many stripes at least, and this share of the ground between them is bare;
HALF_MIN = 3  # one half of a row of chevrons this many
SAME_DEG = 16.0  # rows closer in direction than this are one row, or none of them is right
CELL_M = 0.05  # the ground of an area is looked at in cells of this size
AROUND_M = 0.35  # how far around a place the paint there is compared with a row
AGREES = 0.3  # by how much more the row's lines must be painted than the gaps between them
SEARCH_M2, SEARCH_FIT = 0.5, 0.42  # paint no row explains is searched for one of its own when there is this much of it
PATCH_M = 0.25  # and it is wider than twice this,
ROWS_MORE = 4  # so many times over
AROUND_AREA_M = 3.0  # the ground is looked at up to this far around the rows
CHEVRON = (0.45, 0.7)  # a row's stripes turn into another's where, some way on from their ends, there is this much more
#                        paint than from midway between them, and this much of it at all
# the outline: what a cell or a metre of edge is worth, 1 being white paint all over
CORNER = 0.14  # what a corner costs, in square metres of paint
EDGE_PAINT = 0.5  # an edge is painted from this share of the stripes' brightness on
EDGE_GAIN = 1.6  # and counts for this much more than a stripe: it is in no other way the area's
GAP_BRIGHT, GAP_COST = 0.35, 0.6  # ground between the stripes brighter than this counts against the area by so much
GAP_BARE, HIDDEN, TAKEN = 0.03, 0.15, 0.8  # so do bare ground a little, ground the photo cannot see, another sign
NEAR_M = 1.1  # a painted edge counts within this of ground that agrees with the row
OUT_M, OUT_STEP_M = 1.0, 0.25  # the outline is looked for this far to each side of the ground that agrees, in steps,
ALONG_M, FAR_M = 0.7, 12.6  # with a corner possible every so often along it and edges up to this long
SAMPLE_M = 0.15
SLIVER_M = 0.16  # what is narrower than twice this is a line that touches the area, no part of it
TIP_M = 5.0  # a cut end is run out to a point up to this far where both borders are painted to there
LEAST_M2 = 0.8
CORNER_DEG = 35.0  # a turn sharper than this over 0.6 m is a corner; between two corners the outline is a smooth curve
OVER_SHARE = 0.1  # two areas that share this much of the smaller one are one
EVEN_MAX = 0.155  # the steps of a hatched area's stripes differ by no more than this share of the pitch,
WIDTH_M = (0.17, 0.35)  # the stripes look this wide,
FIT, RIM = 0.76, 0.6  # and the paint fits the drawing this well (how well it agrees with the rows, and how much
#                       brighter the stripes are than the ground between them), with a border along this much of it;
FIT_KERB, RIM_KERB, ROAD_KERB = 1.05, 0.25, 0.2  # or, where a kerb takes the border's place, this well, along this
#                                                  much, with this share of it on the road
RIM_FRAMED, ROAD_FRAMED = 0.8, 0.9  # on the road and with a border nearly all around, a hatched area may be a small
FEW_FRAMED, EVEN_FRAMED = 2, 0.2  # one: this many stripes, where it fits by FIT_KERB, and less even ones
ROAD_OFF, MANY, FIT_OFF = 0.3, 8, 1.2  # with less of it on the road, it has so many stripes or fits this well
AXIS_M = 0.35  # rows meet on an axis when their meeting line is this straight


def _parts(g: Any) -> list[Any]:
    return list(g.geoms) if hasattr(g, "geoms") else [] if g.is_empty else [g]


def _biggest(g: Any) -> Any:
    return max(_parts(g), key=lambda p: p.area, default=Polygon())


def _runs(on: np.ndarray, close: float = 0.0, least: float = 0.0) -> list[list[int]]:
    """The runs of true samples (STEP_M apart), nicks up to `close` metres filled, those under `least` left out."""
    out: list[list[int]] = []
    for a, b in LD._runs(on):
        if out and (a - out[-1][1]) * STEP_M <= close:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [r for r in out if (r[1] - r[0]) * STEP_M >= least]


def _meet(p: np.ndarray, u: np.ndarray, q: np.ndarray, v: np.ndarray) -> tuple[float, float] | None:
    """How far along u from p, and along v from q, the two lines cross; None where they hardly do."""
    d = u[0] * v[1] - u[1] * v[0]
    if abs(d) < 0.25:
        return None
    w = q - p
    return float((w[0] * v[1] - w[1] * v[0]) / d), float((w[0] * u[1] - w[1] * u[0]) / d)


class _Ground:
    """The paint: how far each place of the photo stands above the road beside it (EPSG:2180)."""

    def __init__(self, contrast: np.ndarray, photo: LD.Photo):
        self.value = ndimage.gaussian_filter(contrast.astype(np.float32), BLUR_M / photo.pixel)
        self.photo = photo

    def at(self, p: np.ndarray) -> np.ndarray:
        ph = self.photo
        rows, cols = (ph.n1 - p[..., 1]) / ph.px_n - 0.5, (p[..., 0] - ph.e0) / ph.px_e - 0.5
        return ndimage.map_coordinates(self.value, [rows, cols], order=1, mode="constant", cval=0.0)

    def line(self, p: np.ndarray, across: np.ndarray, reach: float = 0.06) -> np.ndarray:
        """The brightest within `reach` to each side of the places p along a line."""
        return np.max([self.at(p + s * across) for s in (-reach, 0.0, reach)], axis=0)


# ------------------------------------------------------------------------------------------------- rows of stripes


def _pieces(strokes: list[np.ndarray]) -> list[dict[str, Any]]:
    """The strokes cut into straight pieces: {"c": the middle, "u": the direction, "l": the length}."""
    out = []
    for line in strokes:
        stack = [np.asarray(line, dtype=np.float64)]
        while stack:
            s = stack.pop()
            d = s[-1] - s[0]
            length = float(np.hypot(*d))
            if length < PIECE_M:
                continue
            u = d / length
            off = np.abs((s - s[0]) @ np.array([-u[1], u[0]]))
            k = int(off.argmax())
            if off[k] > STRAIGHT_M and 2 < k < len(s) - 3:
                stack += [s[:k + 1], s[k:]]
                continue
            c = s.mean(axis=0)
            v = np.linalg.svd(s - c, full_matrices=False)[2][0]
            a = (s - c) @ v
            out.append({"c": c + v * (a.min() + a.max()) / 2, "u": v if (v[1], v[0]) > (0, 0) else -v,
                        "l": float(np.ptp(a))})
    return out


def _seeds(pieces: list[dict[str, Any]]) -> list[tuple[list[int], float]]:
    """[(pieces side by side and parallel, how far apart they are)], three at least."""
    if len(pieces) < 3:
        return []
    c, u = np.array([p["c"] for p in pieces]), np.array([p["u"] for p in pieces])
    half = np.array([p["l"] for p in pieces]) / 2 + SEED_END_M
    pairs = cKDTree(c).query_pairs(8.0, output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    dot = (u[i] * u[j]).sum(axis=1)
    ok = np.abs(dot) >= np.cos(np.radians(SEED_DEG))
    i, j, dot = i[ok], j[ok], dot[ok]
    v = u[i] + np.sign(dot)[:, None] * u[j]
    v /= np.hypot(*v.T)[:, None]
    d = c[j] - c[i]
    along, across = (d * v).sum(axis=1), np.abs(d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0])
    over = np.minimum(half[i], along + half[j]) - np.maximum(-half[i], along - half[j])
    ok = (across >= SEED_M[0]) & (across <= SEED_M[1]) & (over >= 0.5 * np.minimum(half[i], half[j]))
    i, j, across = i[ok], j[ok], across[ok]
    near = np.full(len(pieces), np.inf)
    np.minimum.at(near, i, across)
    np.minimum.at(near, j, across)
    ok = across <= 1.35 * np.minimum(near[i], near[j]) + 0.05  # the next one, not the one after
    parent = list(range(len(pieces)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in zip(i[ok], j[ok]):
        parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for k in np.unique(np.concatenate([i[ok], j[ok]])):
        groups.setdefault(root(k), []).append(int(k))
    return [(g, float(np.median(near[g]))) for g in groups.values() if len(g) >= 3]


class _Row:
    """Parallel stripes in step. In the row's own frame (`o`, `n` across the stripes, `u` along them) a stripe is the
    line x + t * y from y = a to y = b, with `level` its brightness and `share` how much of it is painted."""

    def __init__(self, ground: _Ground, pieces: list[dict[str, Any]], pitch: float):
        self.ground, self.pitch = ground, pitch
        w, u = np.array([p["l"] for p in pieces]), np.array([p["u"] for p in pieces])
        turn = np.angle((w * np.exp(2j * np.arctan2(u[:, 1], u[:, 0]))).sum()) / 2
        self.u = np.array([np.cos(turn), np.sin(turn)])
        self.n = np.array([self.u[1], -self.u[0]])
        c = np.array([p["c"] for p in pieces])
        self.o = c.mean(axis=0)
        self.stripes: list[dict[str, float]] = []
        x, y = (c - self.o) @ self.n, (c - self.o) @ self.u
        lines: list[list[int]] = []  # the pieces of one stripe
        for k in np.argsort(x):
            if lines and x[k] - np.mean(x[lines[-1]]) < 0.35 * pitch:
                lines[-1].append(k)
            else:
                lines.append([k])
        for g in lines:
            for part in (g, [max(g, key=lambda k: w[k])]):  # with a car on it, only the longest piece of it is a stripe
                s = self.follow(float(np.average(x[part], weights=w[part])), 0.0, float((y[part] - w[part] / 2).min()),
                                float((y[part] + w[part] / 2).max()))
                if s and s["share"] >= 0.5:
                    self.stripes.append(s)
                    break
        self.tidy()

    def x(self, s: dict[str, float], y: Any) -> Any:
        return s["x"] + s["t"] * y

    def world(self, x: Any, y: Any) -> np.ndarray:
        return self.o + np.multiply.outer(x, self.n) + np.multiply.outer(y, self.u)

    def ends(self, s: dict[str, float]) -> np.ndarray:
        return np.array([self.o + self.x(s, y) * self.n + y * self.u for y in (s["a"], s["b"])])

    def gap(self, s: dict[str, float], r: dict[str, float]) -> float:
        """How far r lies from s, halfway along what they share."""
        y = (max(s["a"], r["a"]) + min(s["b"], r["b"])) / 2
        return self.x(r, y) - self.x(s, y)

    def follow(self, x: float, t: float, a: float, b: float, reach: float = 12.0) -> dict[str, float] | None:
        """The stripe near the line x + t * y, a < y < b: set right by a little, then followed along its own paint both
        ways, past wires, for as long as the ground beside it is darker where it was looked for."""
        g, y = self.ground, np.linspace(a, b, max(5, int((b - a) / STEP_M)))
        mid, most = (a + b) / 2, min(0.15, 0.4 * self.pitch)
        dx = np.arange(-most, most + 0.001, 0.03)
        dt = np.tan(np.radians([-6, -4, -2, 0, 2, 4, 6])) if b - a >= 0.6 else np.zeros(1)
        off = x + t * y + dx[:, None, None] + dt[None, :, None] * (y - mid)
        fit = g.at(self.o + off[..., None] * self.n + y[:, None] * self.u).mean(axis=-1)
        i, j = np.unravel_index(fit.argmax(), fit.shape)
        t2, x2 = t + dt[j], x + dx[i] - dt[j] * mid
        y = np.arange(a - reach, b + reach, STEP_M)
        line = self.o + (x2 + t2 * y)[:, None] * self.n + y[:, None] * self.u
        on = ndimage.uniform_filter1d(g.line(line, self.n, 0.05), 3)
        beside = ndimage.uniform_filter1d(np.min([np.mean([g.at(line + (side * self.pitch / 2 + q) * self.n)
                                                           for q in (-0.06, 0.0, 0.06)], axis=0) for side in (-1, 1)],
                                                 axis=0), 5)
        here = (y >= a) & (y <= b)
        level = max(8.0, float(np.percentile(on[here], 70)))
        paint = on >= PAINTED * level
        apart = paint & (on - beside >= APART * level)
        lo, hi = np.flatnonzero(here)[[0, -1]]
        core = [r for r in _runs(apart, 0.12, 0.2) if min(r[1], hi + 1) > max(r[0], lo)]
        if not core:
            return None
        runs = _runs(paint, STEP_M, 0.15)
        own = [r for r in runs if min(r[1], core[-1][1]) > max(r[0], core[0][0])]
        if not own:
            return None
        first, last = own[0][0], own[-1][1]
        for r in runs:
            if r[0] >= last and (r[0] - last) * STEP_M <= WIRE_M and (r[1] - r[0]) * STEP_M >= 0.25:
                last = r[1]
        for r in reversed(runs):
            if r[1] <= first and (first - r[1]) * STEP_M <= WIRE_M and (r[1] - r[0]) * STEP_M >= 0.25:
                first = r[0]
        return {"x": x2, "t": t2, "a": float(y[first]) + END_M, "b": float(y[last - 1]) - END_M, "level": level,
                "share": float(apart[here].mean())}

    def bare(self, s: dict[str, float], r: dict[str, float]) -> float:
        """The share of the ground midway between two stripes that is not painted."""
        lo, hi = max(s["a"], r["a"]), min(s["b"], r["b"])
        if hi - lo < 0.2:
            return 1.0
        trim = min(0.25, (hi - lo) / 4)
        y = np.linspace(lo + trim, hi - trim, max(4, int((hi - lo - 2 * trim) / STEP_M)))
        p = self.o + ((self.x(s, y) + self.x(r, y)) / 2)[:, None] * self.n + y[:, None] * self.u
        return float((self.ground.at(p) < PAINTED * (s["level"] + r["level"]) / 2).mean())

    def tidy(self) -> None:
        """The stripes in order, the longer kept of two on one line, and the pitch theirs."""
        out: list[dict[str, float]] = []
        for s in sorted(self.stripes, key=lambda s: self.x(s, (s["a"] + s["b"]) / 2)):
            if out and self.gap(out[-1], s) < 0.55 * self.pitch:
                if s["b"] - s["a"] > out[-1]["b"] - out[-1]["a"]:
                    out[-1] = s
            else:
                out.append(s)
        self.stripes = out
        self.steps = np.array([self.gap(s, r) for s, r in zip(out, out[1:])])
        if len(self.steps):
            self.pitch = float(np.median(self.steps[self.steps <= 1.5 * np.median(self.steps)]))

    def _closed_off(self, s: dict[str, float], r: dict[str, float]) -> list[float | None]:
        """Where paint runs across the gap between two stripes, before and after its middle: that paint's own middle."""
        lo, hi = min(s["a"], r["a"]) - 0.6, max(s["b"], r["b"]) + 0.6
        mid = (max(s["a"], r["a"]) + min(s["b"], r["b"])) / 2
        y = np.arange(lo - 0.8, hi + 0.8, STEP_M)
        p = self.o + ((self.x(s, y) + self.x(r, y)) / 2)[:, None] * self.n + y[:, None] * self.u
        v = np.mean([self.ground.at(p + q * self.n) for q in (-0.04, 0.0, 0.04)], axis=0)
        runs = _runs(v >= PAINTED * (s["level"] + r["level"]) / 2, 0.08, 0.1)
        out: list[float | None] = []
        for side in (-1, 1):
            at = min((float(y[a] + y[b - 1]) / 2 for a, b in runs
                      if min(side * (y[a] - mid), side * (y[b - 1] - mid)) > 0.08), key=lambda z: side * z,
                     default=None)
            out.append(at if at is not None and lo <= at <= hi else None)
        return out

    def _end(self) -> None:
        """Each stripe ended on the border, or the other row's stripe, that closes off the gaps beside it, unless its
        own paint ends before: it may run on, into a lane line or a crossing's stripe."""
        closed = [self._closed_off(s, r) if 0.6 * self.pitch <= self.gap(s, r) <= 1.5 * self.pitch else [None, None]
                  for s, r in zip(self.stripes, self.stripes[1:])]
        for k, s in enumerate(self.stripes):
            for q, (key, side) in enumerate((("a", -1), ("b", 1))):
                near = [c[q] for c in closed[max(k - 1, 0):k + 1] if c[q] is not None]
                if near:
                    s[key] = side * min(side * s[key], side * float(np.mean(near)))
        self.stripes = [s for s in self.stripes if s["b"] - s["a"] >= SHORT_M]
        self.tidy()

    def grown(self) -> _Row:
        """The row with the stripes beyond its ends, and those missing within it."""
        for _ in range(3):
            had = len(self.stripes)
            if had < 3:
                break
            for step in (1, -1):
                while len(self.stripes) < 300:
                    s, before = (self.stripes[-1], self.stripes[-2]) if step > 0 else self.stripes[:2]
                    a, b = s["a"], s["b"]
                    if abs(self.gap(s, before)) < 1.6 * self.pitch:  # as much longer or shorter as the last one was
                        a, b = 2 * a - before["a"], 2 * b - before["b"]
                    if b - a < 0.4:
                        a, b = (a + b) / 2 - 0.25, (a + b) / 2 + 0.25
                    r = self.follow(s["x"] + step * self.pitch, s["t"], a, b)
                    if r is None or not self._next(s, r):
                        break
                    self.stripes = self.stripes + [r] if step > 0 else [r] + self.stripes
            out = [self.stripes[0]]
            for r in self.stripes[1:]:
                s, gaps = out[-1], int(round(self.gap(out[-1], r) / self.pitch))
                for k in range(1, gaps):
                    m = self.follow(*(s[q] + (r[q] - s[q]) * k / gaps for q in ("x", "t", "a", "b")))
                    if m and m["share"] >= 0.45:
                        out.append(m)
                out.append(r)
            self.stripes = out
            self.tidy()
            self._end()
            if len(self.stripes) <= had:
                break
        return self

    def _next(self, s: dict[str, float], r: dict[str, float]) -> bool:
        """Is r the stripe after s: painted, about as bright, one pitch on, bare ground between, side by side, and
        leaning no more than the others?"""
        long, short = r["b"] - r["a"], min(s["b"] - s["a"], r["b"] - r["a"])
        lean = abs(np.degrees(np.arctan(r["t"]) - np.arctan(np.median([z["t"] for z in self.stripes]))))
        return r["share"] >= 0.6 and long >= SHORT_M and 0.5 <= r["level"] / s["level"] <= 2.0 \
            and 0.75 * self.pitch <= abs(self.gap(s, r)) <= 1.3 * self.pitch and self.bare(s, r) >= 0.65 \
            and min(s["b"], r["b"]) - max(s["a"], r["a"]) >= 0.2 * short \
            and lean <= (TILT_DEG if long >= 1.0 else TILT_SHORT_DEG)

    def even(self) -> float:
        """How much the steps from stripe to stripe differ, as a share of the pitch; one missing stripe is no fault."""
        over = np.maximum(np.round(self.steps / self.pitch), 1)
        return float(np.std(self.steps / over) / self.pitch) if len(self.steps) else 9.0

    def between(self) -> float:
        """The share of the ground between the stripes that is bare."""
        return float(np.mean([self.bare(s, r) for s, r in zip(self.stripes, self.stripes[1:])])) \
            if len(self.stripes) > 1 else 0.0

    def width(self) -> float:
        """How wide the stripes look, from the mean brightness across them."""
        off = np.arange(-0.6 * self.pitch, 0.6 * self.pitch + 1e-6, 0.02)
        total = np.zeros(len(off))
        for s in self.stripes:
            y = np.linspace(s["a"] + 0.25 * (s["b"] - s["a"]), s["b"] - 0.25 * (s["b"] - s["a"]), 12)
            p = self.o + (self.x(s, y)[:, None] + off)[..., None] * self.n + y[:, None, None] * self.u
            total += self.ground.at(p).mean(axis=0) / s["level"]
        low = np.percentile(total, 10)
        return float((total >= (low + total.max()) / 2).sum() * 0.02)

    def partner(self, end: str) -> _Row | None:
        """The other half of chevrons: the row whose stripes start where these end, on the side "a" or "b". Some way on
        from the ends there is paint in its direction, and none from midway between them."""
        long = [s for s in self.stripes if s["b"] - s["a"] >= 0.45]
        if len(long) < 3:
            return None
        out = -1.0 if end == "a" else 1.0
        tips = np.array([self.o + self.x(s, s[end]) * self.n + s[end] * self.u for s in long])
        level = np.array([s["level"] for s in long])
        base = np.arctan2(out * self.u[1], out * self.u[0])
        ways = lambda turn: np.column_stack([np.cos(base + np.radians(turn)), np.sin(base + np.radians(turn))])

        def painted(p: np.ndarray, lit: np.ndarray, way: np.ndarray) -> np.ndarray:  # the share of each ray that is
            at = p[:, None, None, :] + np.arange(0.3, 0.81, 0.1)[None, None, :, None] * way[None, :, None, :]
            return (self.ground.at(at) >= PAINTED * lit[:, None, None]).mean(axis=-1)

        turn = np.arange(-144.0, 145.0, 4.0)
        turn = turn[np.abs(turn) >= 22]
        on = painted(tips, level, ways(turn)).mean(axis=0)
        off = painted((tips[1:] + tips[:-1]) / 2, (level[1:] + level[:-1]) / 2, ways(turn)).mean(axis=0)
        k = int((on - off).argmax())
        if on[k] - off[k] < CHEVRON[0] or on[k] < CHEVRON[1]:
            return None
        fine = ways(turn[k] + np.arange(-10.0, 10.1, 1.0))
        at = tips[:, None, None, :] + np.arange(0.2, 1.25, 0.1)[None, None, :, None] * fine[None, :, None, :]
        way = fine[int(np.minimum(self.ground.at(at) / level[:, None, None], 1.0).mean(axis=(0, 2)).argmax())]
        tips = tips[painted(tips, level, way[None])[:, 0] >= 0.5]
        if len(tips) < 3:
            return None
        pitch = float(np.median(np.diff(np.sort(tips @ np.array([way[1], -way[0]])))))
        if not 0.22 <= pitch <= 1.0:
            return None
        row = _Row(self.ground, [{"c": p + 0.5 * way, "u": way, "l": 0.7} for p in tips], pitch)
        return row.grown() if len(row.stripes) >= 3 else None

    def looks_right(self, least: int = ROW_MIN) -> bool:
        return len(self.stripes) >= least and PITCH_M[0] <= self.pitch <= PITCH_M[1] and self.even() <= 0.25 \
            and self.between() >= ROW_BARE

    def along(self, other: _Row, degrees: float = SAME_DEG) -> bool:
        return abs(float(self.u @ other.u)) >= np.cos(np.radians(degrees))

    def number(self, p: np.ndarray) -> np.ndarray:
        """Where each place stands in the row, counted in stripes from the first one."""
        q = p - self.o
        lean = float(np.median([s["t"] for s in self.stripes]))
        mid = np.array([(s["a"] + s["b"]) / 2 for s in self.stripes])
        at = np.array([self.x(s, y) for s, y in zip(self.stripes, mid)]) - lean * mid
        z = q @ self.n - lean * (q @ self.u)
        k = np.interp(z, at, np.arange(len(at)))
        k = np.where(z < at[0], (z - at[0]) / self.pitch, k)
        return np.where(z > at[-1], len(at) - 1 + (z - at[-1]) / self.pitch, k)

    def cover(self) -> Polygon:
        """The ground from the first stripe to the last; an end that is alone out of line with the ones beside it is
        set in line."""
        sides = []
        for key in ("a", "b"):
            y = np.array([s[key] for s in self.stripes])
            z = y.copy()
            for k in range(len(y)):
                near = [2 * y[k - 1] - y[k - 2]] if k >= 2 else []
                near += [(y[k - 1] + y[k + 1]) / 2] if 0 < k < len(y) - 1 else []
                near += [2 * y[k + 1] - y[k + 2]] if k < len(y) - 2 else []
                if near and abs(np.median(near) - y[k]) > 0.45:
                    z[k] = np.median(near)
            sides.append([self.o + self.x(s, v) * self.n + v * self.u for s, v in zip(self.stripes, z)])
        return Polygon(np.array(sides[0] + sides[1][::-1])).buffer(0.0)


def _rows(ground: _Ground, pieces: list[dict[str, Any]]) -> list[_Row]:
    """The rows the pieces are of, the one with the most paint first, none over the stripes of a surer one."""
    found = []
    for members, pitch in _seeds(pieces):
        row = _Row(ground, [pieces[k] for k in members], pitch)
        if len(row.stripes) >= HALF_MIN and row.grown().looks_right(HALF_MIN):
            others = [row.partner(end) for end in ("a", "b")]
            others += [other.partner(end) for other in others if other is not None for end in ("a", "b")]
            halves = [r for r in others if r is not None and r.looks_right(HALF_MIN)]
            found += [row, *halves] if halves or row.looks_right() else []
    found.sort(key=lambda r: -sum(s["b"] - s["a"] for s in r.stripes))
    kept: list[tuple[_Row, Any, Any]] = []
    for row in found:
        lines = [LineString(row.ends(s)) for s in row.stripes]
        whole = shapely.union_all(lines)
        if any(row.along(r, 14.0) and whole.intersection(cover).length >= 0.5 * whole.length for r, cover, _ in kept):
            continue
        # paint does not run through paint: stripes that cross those of a surer row are none
        cut = [min(0.6, g.length / 3) for g in lines]
        inner = [substring(g, c, g.length - c) for g, c in zip(lines, cut)]
        hit = [any(g.intersects(other) for r, _, other in kept if not row.along(r, 14.0)) for g in inner]
        if sum(hit) > max(1, 0.25 * len(hit)):
            continue
        if any(hit):
            row.stripes = [s for s, h in zip(row.stripes, hit) if not h]
            row.tidy()
            if len(row.stripes) < 3 or not row.looks_right():
                continue
        kept.append((row, shapely.union_all([g.buffer(0.2) for g in lines]),
                     shapely.union_all([g for g, h in zip(inner, hit) if not h])))
    return _together(ground, [row for row, _, _ in kept])


def _neighbours(a: _Row, b: _Row) -> int:
    """How many stripes of two rows of one direction stand side by side, or run on into each other."""
    n = 0
    for s in a.stripes:
        for r in b.stripes:
            q = b.ends(r) - a.o
            y, x = q @ a.u, q @ a.n
            if y[0] > y[1]:
                y, x = y[::-1], x[::-1]
            at = np.clip((max(s["a"], y[0]) + min(s["b"], y[1])) / 2, y[0], y[1])
            off = abs(float(np.interp(at, y, x)) - a.x(s, at))
            over = min(s["b"], y[1]) - max(s["a"], y[0])
            n += 0.6 * a.pitch <= off <= 1.5 * a.pitch and over >= 0.3 or off <= 0.3 * a.pitch and over >= -0.9
    return n


def _together(ground: _Ground, rows: list[_Row]) -> list[_Row]:
    """Rows of one direction whose stripes are neighbours made one."""
    again = True
    while again:
        again = False
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if not a.along(b) or not 0.8 <= a.pitch / b.pitch <= 1.25 or _neighbours(a, b) < 2:
                    continue
                main = max(a, b, key=lambda r: len(r.stripes))
                lines = [r.ends(s) for r in (a, b) for s in r.stripes]
                d = np.array([q[1] - q[0] for q in lines])
                long = np.hypot(*d.T)
                d *= np.sign(d @ main.u)[:, None] / long[:, None]
                one = _Row(ground, [{"c": q.mean(axis=0), "u": v, "l": m} for q, v, m in zip(lines, d, long)],
                           main.pitch).grown()
                if len(one.stripes) >= max(len(a.stripes), len(b.stripes)):
                    rows = [r for r in rows if r is not a and r is not b] + [one]
                    again = True
                    break
            if again:
                break
    return rows


def _row_in(ground: _Ground, p: np.ndarray, v: np.ndarray) -> _Row | None:
    """A row in a patch of paint: the direction, pitch and phase of the wave that fits the paint at the places p."""
    if len(p) > 5000:
        k = np.random.default_rng(0).choice(len(p), 5000, replace=False)
        p, v = p[k], v[k]
    o, z = p.mean(axis=0), v - v.mean()
    spread = float(z.std())
    if spread < 0.12:
        return None

    def fit(turn: np.ndarray, pitch: np.ndarray) -> np.ndarray:
        x = (p - o) @ np.stack([np.sin(turn), -np.cos(turn)])
        wave = np.exp(2j * np.pi * x[:, :, None] / pitch)
        return np.abs((z[:, None, None] * wave).mean(axis=0)) * np.sqrt(2) / spread

    turn, pitch = np.radians(np.arange(0, 180, 4.0)), np.arange(PITCH_M[0], 0.861, 0.03)
    i, j = np.unravel_index(fit(turn, pitch).argmax(), (len(turn), len(pitch)))
    turn, pitch = turn[i] + np.radians(np.arange(-4, 4.1, 0.5)), pitch[j] + np.arange(-0.03, 0.031, 0.01)
    fine = fit(turn, pitch)
    i, j = np.unravel_index(fine.argmax(), fine.shape)
    if fine[i, j] < SEARCH_FIT:
        return None
    u, step = np.array([np.cos(turn[i]), np.sin(turn[i])]), float(pitch[j])
    n = np.array([u[1], -u[0]])
    x, y = (p - o) @ n, (p - o) @ u
    first = np.angle(z @ np.exp(2j * np.pi * x / step)) / (2 * np.pi) * step
    line = np.round((x - first) / step)
    pieces = []
    for k in np.unique(line):
        on = (line == k) & (np.abs(x - first - k * step) < STRIPE_M / 2)
        if on.sum() >= 4:
            a, b = np.percentile(y[on], [5, 95])
            if b - a >= 0.25:
                pieces.append({"c": o + (first + k * step) * n + (a + b) / 2 * u, "u": u, "l": float(b - a)})
    if len(pieces) < 3:
        return None
    row = _Row(ground, pieces, step)
    return row if len(row.stripes) >= 3 else None


# ------------------------------------------------------------------------------------------------ the ground of an area


def _near(m: np.ndarray, reach: float) -> np.ndarray:
    """The cells within `reach` metres of a true one."""
    return ndimage.distance_transform_edt(~m) * CELL_M <= reach if m.any() else m


def _solid(m: np.ndarray, half: float) -> np.ndarray:
    """What of a mask is wider than twice `half`."""
    core = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * CELL_M > half
    return _near(core, half) & m


class _Area:
    """The ground around rows that lie together, in cells: `v` how painted each is (1 as the stripes beside it), `own`
    the row it belongs to and `best` how well it agrees with that one, `held` the ground the rows agree with."""

    def __init__(self, ground: _Ground, rows: list[_Row], unseen: np.ndarray, taken: list[Any]):
        self.ground, self.rows = ground, list(rows)
        self._lay(unseen, taken)
        for _ in range(ROWS_MORE):
            over, land = self._agree()
            row = self._another(over, land)
            if row is None:
                break
            self.rows.append(row)
            if not self.box.contains(row.cover().buffer(AROUND_AREA_M - 1.0)):
                self._lay(unseen, taken)
        else:
            over, land = self._agree()
        self._hold(over, land)

    def _lay(self, unseen: np.ndarray, taken: list[Any]) -> None:
        """The cells laid out around the rows, and what the photo shows in them."""
        ground, rows = self.ground, self.rows
        self.maps: dict[int, np.ndarray] = {}
        self.box = shapely.box(*shapely.union_all([r.cover() for r in rows]).bounds) \
            .buffer(AROUND_AREA_M, join_style="mitre")
        self.e0, n0, e1, self.n1 = self.box.bounds
        self.w, self.h = int((e1 - self.e0) / CELL_M) + 1, int((self.n1 - n0) / CELL_M) + 1
        e, n = np.meshgrid(self.e0 + (np.arange(self.w) + 0.5) * CELL_M, self.n1 - (np.arange(self.h) + 0.5) * CELL_M)
        self.p = np.stack([e, n], axis=-1)
        at, level = [], []
        for r in rows:
            for s in r.stripes:
                y = np.arange(s["a"], s["b"] + 1e-6, 0.3)
                at.append(r.o + r.x(s, y)[:, None] * r.n + y[:, None] * r.u)
                level += [s["level"]] * len(y)
        some = self.p[::10, ::10]  # how bright the stripes are changes slowly, but it does, from sun to shade
        near = cKDTree(np.vstack(at)).query(some.reshape(-1, 2))[1]
        some = np.array(level, dtype=np.float32)[near].reshape(some.shape[:2])
        some = np.kron(some, np.ones((10, 10), dtype=np.float32))[:self.h, :self.w]
        self.level = np.maximum(ndimage.gaussian_filter(some, 10), 8.0)
        self.v = np.clip(ground.at(self.p) / self.level / 0.9, 0.0, 1.0)
        ph = ground.photo
        i = np.clip(((ph.n1 - self.p[..., 1]) / ph.px_n).astype(int), 0, ph.h - 1)
        j = np.clip(((self.p[..., 0] - ph.e0) / ph.px_e).astype(int), 0, ph.w - 1)
        self.hidden = unseen[i, j]
        taken = [g for g in taken if g.intersects(self.box)]
        self.taken = self.inside(shapely.union_all(taken).buffer(0.1)) if taken else np.zeros_like(self.hidden)
        self.v[self.taken] = 0.0

    def inside(self, g: Any) -> np.ndarray:
        shapely.prepare(g)
        return shapely.contains_xy(g, self.p[..., 0], self.p[..., 1])

    def cell(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.clip(((self.n1 - p[..., 1]) / CELL_M).astype(int), 0, self.h - 1),
                np.clip(((p[..., 0] - self.e0) / CELL_M).astype(int), 0, self.w - 1))

    def polygon(self, m: np.ndarray) -> Any:
        """The outline of a mask of cells."""
        rows = []
        for i in np.flatnonzero(m.any(axis=1)):
            d = np.diff(np.concatenate([[0], m[i].astype(np.int8), [0]]))
            rows.append(shapely.box(np.flatnonzero(d == 1), i, np.flatnonzero(d == -1), i + 1))
        if not rows:
            return Polygon()
        return shapely.transform(shapely.union_all(np.concatenate(rows)),
                                 lambda q: np.column_stack([self.e0 + q[:, 0] * CELL_M, self.n1 - q[:, 1] * CELL_M]))

    def _agreement(self, row: _Row) -> np.ndarray:
        """How much more paint lies on the row's lines than midway between them, around each cell. In every other cell:
        the stripes are five cells wide."""
        k = row.number(self.p[::2, ::2])
        off, v = np.abs(k - np.round(k)), self.v[::2, ::2]
        blur = lambda m: ndimage.gaussian_filter(m.astype(np.float32), AROUND_M / (2 * CELL_M))
        on, mid = off < 0.16, off > 0.37
        a = blur(on * v) / (blur(on) + 1e-3) - blur(mid * v) / (blur(mid) + 1e-3)
        return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)[:self.h, :self.w]

    def _agree(self) -> tuple[np.ndarray, np.ndarray]:
        """Every cell given to the row it agrees with best. (The ground the rows cover, the same less its edge)."""
        covers = [self.inside(r.cover()) for r in self.rows]
        score = []
        for r, c in zip(self.rows, covers):
            if id(r) not in self.maps:
                self.maps[id(r)] = self._agreement(r)
            m = self.maps[id(r)]
            if any(r.along(o) for o in self.rows if o is not r):  # of two rows of one direction the nearer one
                m = m - 0.15 * np.minimum(ndimage.distance_transform_edt(~c) * CELL_M, 2.0)
            score.append(m)
        self.own, self.best = np.argmax(score, axis=0), np.max(score, axis=0)
        land = [self.inside(r.cover().buffer(-0.3)) for r in self.rows]
        return np.any(covers, axis=0) & ~self.taken, np.any(land, axis=0) & ~self.taken

    def _another(self, ground: np.ndarray, land: np.ndarray) -> _Row | None:
        """A row in the paint beside the others that none of them explains."""
        wide = self._kept(np.logical_or(*self._closed(_near(ground, 1.4), ground, land)), land)
        labels, n = ndimage.label(_solid(wide & (self.best < 0.25), PATCH_M))
        for k in (np.argsort(-np.bincount(labels.ravel())[1:]) + 1)[:4] if n else ():
            m = labels == k
            if m.sum() * CELL_M ** 2 < SEARCH_M2:
                break
            m = _near(m, 0.15) & wide
            row = _row_in(self.ground, self.p[m], self.v[m])
            if row is not None and len(row.grown().stripes) >= 3 and row.between() >= 0.65 \
                    and 0.45 <= row.pitch <= 0.95 and not any(row.along(r) for r in self.rows):
                return row
        return None

    def _hold(self, ground: np.ndarray, land: np.ndarray) -> None:
        """What is held to be the area: where the paint agrees with the rows, up to the paint that closes it off."""
        labels = ndimage.label(self.best >= AGREES)[0]
        sure = np.unique(labels[land])
        held = np.isin(labels, sure[sure > 0]) & _near(land, 4.0)
        shut, pockets = self._closed(_near(land | held, 0.45), ground, land)
        wide, more = self._closed(_near(ground | held, 3.0), ground, land)
        more &= ~pockets & ~shut
        self.held = self._kept(shut | pockets | more | (_near(more, 0.36) & wide), land)

    def _closed(self, region: np.ndarray, ground: np.ndarray, land: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What of a region belongs to the rows: the paint and the rows' own ground, with the gaps between the stripes
        closed; and the bare patches this encloses that are no island in the area."""
        region = region & ~self.taken
        reach = (max(r.pitch for r in self.rows) - STRIPE_M) / 2 + 0.06
        shut = ~_near(~_near(((self.v >= 0.5) & region) | land, reach), reach) & region
        labels, n = ndimage.label(~shut)
        pockets = np.zeros_like(shut)
        if n > 1:
            size = np.bincount(labels.ravel()) * CELL_M ** 2
            size[0] = size[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = np.inf
            for i in np.flatnonzero(size < 12.0):
                m = labels == i
                if size[i] < 0.6 or self._open(m, size[i], ground):
                    pockets |= m & ~self.taken
        return shut, pockets

    def _open(self, patch: np.ndarray, size: float, ground: np.ndarray) -> bool:
        """Do the gaps between the stripes open into this bare patch, or does only a last stripe part it from them?"""
        rim = _near(patch, 0.35) & ground & ~patch
        if rim.sum() < 8:
            return False
        p, own, paint = self.p[rim], self.own[rim], self.v[rim] >= 0.5
        bare: list[bool] = []
        for i, r in enumerate(self.rows):
            m = own == i
            if m.sum() >= 4:
                k = r.number(p[m])
                bare += (~paint[m][np.abs(k - np.round(k)) > 0.3]).tolist()
        if len(bare) >= 40:
            return float(np.mean(bare)) >= 0.5
        along = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)[2][0]
        return size <= 3.0 and abs(float(along @ self.rows[int(np.bincount(own).argmax())].u)) >= np.cos(np.radians(25))

    def _kept(self, m: np.ndarray, land: np.ndarray) -> np.ndarray:
        """The parts of a mask that are no slivers and lie on the rows' own ground."""
        m = _solid(m, 0.33)
        labels = ndimage.label(m)[0]
        on = np.unique(labels[land & m])
        return np.isin(labels, on[on > 0])


# --------------------------------------------------------------------------------------------------------- the outline


class _Worth:
    """What an edge of an outline is worth: its share of the ground it bounds, and the paint along it. The ground inside
    a closed polygon is a sum over its edges (Green's theorem) once the worth of the cells is summed along the rows."""

    def __init__(self, area: _Area):
        self.area = area
        own = np.where(area.held & (area.best >= 0.2), area.own, -1)
        nearest = ndimage.distance_transform_edt(own < 0, return_distances=False, return_indices=True)
        own = own[tuple(nearest)]
        on, mid = np.zeros(own.shape, dtype=bool), np.zeros(own.shape, dtype=bool)
        for k, row in enumerate(area.rows):
            m = own == k
            if m.any():
                n = row.number(area.p[m])
                off = np.abs(n - np.round(n)) * row.pitch
                half = float(np.clip(row.width() / 2 - 0.01, 0.07, STRIPE_M / 2))
                on[m], mid[m] = off <= half, off >= half + 0.06
        bright = np.clip((area.v - GAP_BRIGHT) / (1 - GAP_BRIGHT), 0.0, 1.0)
        gain = np.where(on, (area.v - PAINTED) / (1 - PAINTED), 0.0)
        gain[mid] = -GAP_BARE - GAP_COST * bright[mid]
        gain[area.hidden], gain[area.taken] = -HIDDEN, -TAKEN
        line = np.where(mid, (area.v - EDGE_PAINT) / (1 - EDGE_PAINT)
                        + np.where(area.v > EDGE_PAINT, 0.4 * bright, 0.0), 0.0)
        line[area.hidden | area.taken | ~_near((area.best >= AGREES) & area.held, NEAR_M)] = 0.0
        self.sums = np.pad(np.cumsum(gain, axis=1) * CELL_M, ((0, 0), (1, 0)))
        self.line = ndimage.uniform_filter(line, 3)

    def _to_left(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        """The worth of the row of cells through a place, up to that place."""
        a = self.area
        i = np.clip(((a.n1 - n) / CELL_M).astype(int), 0, a.h - 1)
        x = np.clip((e - a.e0) / CELL_M, 0.0, a.w - 1e-6)
        j = x.astype(int)
        return self.sums[i, j] + (x - j) * (self.sums[i, j + 1] - self.sums[i, j])

    def edges(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """What the edges from p to q are worth ((..., 2) each), with the area on their left."""
        d = q - p
        long = np.hypot(d[..., 0], d[..., 1])
        m = max(4, int(np.ceil(long.max() / SAMPLE_M)))
        t = (np.arange(m) + 0.5) / m
        e, n = p[..., 0, None] + d[..., 0, None] * t, p[..., 1, None] + d[..., 1, None] * t
        ground = self._to_left(e, n).mean(axis=-1) * d[..., 1]
        inward = np.stack([-d[..., 1], d[..., 0]], axis=-1) / np.maximum(long, 1e-9)[..., None]
        paint = np.mean([self.line[self.area.cell(np.stack([e + s * inward[..., 0, None],
                                                            n + s * inward[..., 1, None]], axis=-1))]
                         for s in (STRIPE_M / 3, 2 * STRIPE_M / 3)], axis=0)
        paint = ndimage.uniform_filter1d(paint, min(m, max(1, int(round(1.2 / max(long.max() / m, 1e-6))))), axis=-1,
                                         mode="nearest")
        return ground + np.maximum(paint, 0.0).mean(axis=-1) * long * STRIPE_M * EDGE_GAIN


def _outline(start: Polygon, worth: _Worth) -> np.ndarray:
    """The closed polygon worth most among those with corners near `start`, each at one of some places across its
    outline: the corners, the area on the left of the way round."""
    ring = orient(start, 1.0).exterior
    n = max(8, int(round(ring.length / ALONG_M)))
    s = np.arange(n) / n * ring.length
    at = lambda z: shapely.get_coordinates(shapely.line_interpolate_point(ring, np.mod(z, ring.length)))
    p, t = at(s), at(s + 0.6) - at(s - 0.6)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    off = np.arange(-OUT_M, OUT_M + 1e-6, OUT_STEP_M)
    k = len(off)
    places = p[:, None, :] + off[None, :, None] * np.column_stack([t[:, 1], -t[:, 0]])[:, None, :]
    # a place nearer to another part of the outline than to its own is on the wrong side of the area
    live = shapely.distance(ring, shapely.points(places)) >= np.where(off < 0, 0.85, 0.6) * np.abs(off) - 1e-6
    far = min(n - 2, int(FAR_M / ALONG_M))
    gain = np.full((far + 1, n, k, k), -np.inf, dtype=np.float32)
    for step in range(1, far + 1):
        j = (np.arange(n) + step) % n
        ok = np.nonzero(live[:, :, None] & live[j][:, None, :])
        if len(ok[0]):
            gain[step][ok] = worth.edges(places[ok[0], ok[1]], places[j[ok[0]], ok[2]]) - CORNER
    # round once from every place across the outline's sharpest corner back to itself
    ahead, back = at(s + 1.2) - p, p - at(s - 1.2)
    first = int(np.argmax(np.arctan2(back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0], (back * ahead).sum(axis=1))))
    order = (np.arange(n + 1) + first) % n
    best = np.full((n + 1, k, k), -np.inf)
    best[0][np.arange(k), np.arange(k)] = np.where(live[first], 0.0, -np.inf)
    came = np.zeros((n + 1, k, k, 2), dtype=np.int16)
    for i in range(1, n + 1):
        for step in range(1, min(far, i) + 1):
            c = best[i - step][:, None, :] + gain[step][order[i - step]][:, :, None]
            m = c.argmax(axis=0)
            v = np.take_along_axis(c, m[None], axis=0)[0]
            better = v > best[i]
            best[i][better] = v[better]
            came[i][better] = np.stack([np.full_like(m, step), m], axis=-1)[better]
    q0 = int(best[n][np.arange(k), np.arange(k)].argmax())
    i, q, path = n, q0, []
    while i > 0:
        step, m = came[i][q, q0]
        i, q = i - int(step), int(m)
        path.append(places[order[i], q])
        if step == 0:  # no way round at all
            return np.asarray(ring.coords)[:-1]
    return np.array(path[::-1])


def _settled(corners: np.ndarray, worth: _Worth) -> np.ndarray:
    """The corners moved a little at a time to where the outline is worth more, and left out where not worth their
    cost."""
    r = [np.asarray(p, dtype=np.float64) for p in corners]
    turn = np.arange(8) * np.pi / 4
    ways = np.column_stack([np.cos(turn), np.sin(turn)])
    for step in (0.2, 0.1, 0.05):
        for _ in range(4):
            moved, i = False, 0
            while i < len(r):
                a, b = r[i - 1], r[(i + 1) % len(r)]
                q = np.vstack([r[i], r[i] + step * ways])
                e = worth.edges(np.broadcast_to(a, q.shape), q) + worth.edges(q, np.broadcast_to(b, q.shape))
                if len(r) > 3 and float(worth.edges(a[None], b[None])[0]) >= e[0] - CORNER:
                    r.pop(i)
                    moved = True
                    continue
                k = int(e.argmax())
                if e[k] > e[0] + 1e-4:
                    r[i] = q[k]
                    moved = True
                i += 1
            if not moved:
                break
    return np.array(r)


def _without_slivers(corners: np.ndarray) -> Polygon:
    """The polygon without what is no wider than a line: a lane line that starts at a corner is no part of the area."""
    if len(corners) < 3:
        return Polygon()
    g = _biggest(Polygon(corners).buffer(0.0))
    g = _biggest(g.buffer(-SLIVER_M, join_style="mitre", mitre_limit=8).buffer(SLIVER_M, join_style="mitre",
                                                                               mitre_limit=12))
    return orient(Polygon(g.exterior), 1.0) if not g.is_empty else g


def _with_tips(g: Polygon, area: _Area) -> Polygon:
    """Cut ends run out to a point, where the paint of the two edges beside them goes on to where they meet."""
    r = list(np.asarray(g.exterior.coords)[:-1])
    k = 0
    while k < len(r) and len(r) > 3:
        p, q = r[k], r[(k + 1) % len(r)]
        u, w = p - r[k - 1], q - r[(k + 2) % len(r)]
        lu, lw = float(np.hypot(*u)), float(np.hypot(*w))
        if np.hypot(*(q - p)) <= 1.6 and min(lu, lw) >= 0.8 and float(u @ w) > 0.2 * lu * lw:
            u, w = u / lu, w / lw
            h = _meet(p, u, q, w)
            if h is not None and min(h) > -0.1 and max(h) <= TIP_M:
                tip = p + h[0] * u
                painted = [_painted(area, a, d, float((tip - a) @ d)) for a, d in ((p, u), (q, w))]
                if max(h) <= 0.5 or min(painted) >= 0.75:
                    r[k] = tip
                    r.pop((k + 1) % len(r))
                    k = max(0, k - 1)
                    continue
        k += 1
    out = Polygon(r)
    return out if out.is_valid else _biggest(out.buffer(0.0))


def _painted(area: _Area, p: np.ndarray, u: np.ndarray, length: float) -> float:
    """The share of a border along u from p that is painted, wherever across its width."""
    q = p + np.arange(0.0, max(length - 0.15, 0.05), STEP_M)[:, None] * u
    across = np.array([-u[1], u[0]])
    v = np.max([area.ground.at(q + s * across) for s in np.arange(-0.2, 0.201, 0.05)], axis=0)
    return float((v >= 0.6 * area.level[area.cell(q)]).mean())


def _side(q: np.ndarray, depth: int = 0) -> np.ndarray | None:
    """One side of an outline as a smooth curve, halved where one curve does not follow it; None when none does."""
    long = float(np.hypot(*(q[-1] - q[0])))
    if long < 1.0 or len(q) < 8:
        return None
    u = (q[-1] - q[0]) / long
    x, y = (q - q[0]) @ u, (q - q[0]) @ np.array([-u[1], u[0]])
    trim = min(0.3, 0.2 * long)
    core = (x > trim) & (x < long - trim)
    degree = 1 if long < 2.0 else 2 if long < 6.0 else 3
    off = None
    if (np.diff(x) < -0.02).mean() <= 0.1 and core.sum() >= degree + 3:
        at, weight = 2 * x / long - 1, core.astype(float)
        for _ in range(25):
            c = np.polynomial.legendre.legfit(at, y, degree, w=np.sqrt(weight))
            off = np.abs(y - np.polynomial.legendre.legval(at, c))
            weight = core / (1 + (off / 0.04) ** 2) ** 2
        if (off[core] <= 0.08).mean() >= 0.8:
            t = np.linspace(-1, 1, max(3, int(long / 0.4) + 1))
            return q[0] + np.outer((t + 1) / 2 * long, u) \
                + np.outer(np.polynomial.legendre.legval(t, c), np.array([-u[1], u[0]]))
    if depth >= 3 or long < 2.4:
        return None
    n = len(q)
    k = n // 2 if off is None else int(np.clip(np.where(core, off, 0.0).argmax(), n // 4, 3 * n // 4))
    a, b = _side(q[:k + 1], depth + 1), _side(q[k:], depth + 1)
    a, b = q[:k + 1] if a is None else a, q[k:] if b is None else b
    return np.vstack([a[:-1], (a[-1:] + b[:1]) / 2, b[1:]])


def _smooth(g: Polygon) -> Polygon:
    """The outline with each side, from corner to corner, a smooth curve: a rounded border is drawn as one."""
    ring = orient(g, 1.0).exterior
    n = max(int(ring.length / 0.1), 24)
    p = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) / n, normalized=True))
    back, ahead = p - np.roll(p, 6, axis=0), np.roll(p, -6, axis=0) - p
    turn = np.abs(np.degrees(np.arctan2(back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0],
                                        (back * ahead).sum(axis=1))))
    corners: list[int] = []
    for k in np.argsort(-turn):
        if turn[k] < CORNER_DEG:
            break
        if all(min(abs(k - c), n - abs(k - c)) >= 7 for c in corners):
            corners.append(int(k))
    if len(corners) < 2:
        return g
    corners.sort()
    raw = [p[np.arange(i, j + 1) % n] for i, j in zip(corners, corners[1:] + [corners[0] + n])]
    sides = [_side(q) for q in raw]
    unit = lambda v: v / max(float(np.hypot(*v)), 1e-9)
    at = []  # a corner is where the two sides beside it meet
    for k, q in enumerate(raw):
        a, b, x = sides[k - 1], sides[k], None
        if a is not None and b is not None:
            h = _meet(a[-1], unit(a[-1] - a[-2]), b[0], unit(b[1] - b[0]))
            x = a[-1] + h[0] * unit(a[-1] - a[-2]) if h is not None else (a[-1] + b[0]) / 2
        elif a is not None or b is not None:
            x = a[-1] if a is not None else b[0]
        at.append(x if x is not None and np.hypot(*(x - q[0])) <= 0.35 else q[0])
    out: list[np.ndarray] = []
    for k, (q, side) in enumerate(zip(raw, sides)):
        out.append(at[k])
        if side is None:
            out += list(q[1:-1])
        else:
            inner = side[1:-1]
            away = np.minimum(np.hypot(*(inner - at[k]).T), np.hypot(*(inner - at[(k + 1) % len(at)]).T)) > 0.35
            out += list(inner[away])
    r = _biggest(Polygon(out).buffer(0.0)).simplify(0.02)
    return r if not r.is_empty and r.symmetric_difference(g).area <= 0.12 * g.area + 0.4 else g


def _outlines(area: _Area) -> list[Polygon]:
    """The outlines of an area, one for each piece of ground its rows agree with."""
    worth, out = _Worth(area), []
    for g in _parts(area.polygon(area.held)):
        if g.area < LEAST_M2:
            continue
        r = _without_slivers(_settled(_outline(Polygon(g.exterior).simplify(0.05), worth), worth))
        if r.area >= LEAST_M2:
            r = _without_slivers(_settled(np.asarray(r.exterior.simplify(0.03).coords)[:-1], worth))
        if r.area >= LEAST_M2:
            out.append(_smooth(_with_tips(r, area)))
    return out


# --------------------------------------------------------------------------------------------------------- the drawing


def _axes(area: _Area) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """[(row, row, from, to)]: where two rows meet along a straight line, the axis of the chevrons; the cells beside it
    are dealt out by its sides, and specks of one row inside another are the other's."""
    own = np.where(area.best >= 0.2, area.own, -1)
    fill = lambda m: m[tuple(ndimage.distance_transform_edt(m < 0, return_distances=False, return_indices=True))]
    own = np.where(area.held, fill(own), -1) if (own >= 0).any() else own
    for k in range(len(area.rows)):
        labels, n = ndimage.label(own == k)
        if n > 1:
            for i in np.flatnonzero(np.bincount(labels.ravel())[1:] * CELL_M ** 2 < 0.4):
                own[labels == i + 1] = -2
    if (own == -2).any() and (own >= 0).any():
        own = np.where(area.held, fill(own), -1)
    out = []
    for i in range(len(area.rows)):
        for j in range(i + 1, len(area.rows)):
            a, b = own == i, own == j
            edge = np.zeros_like(a)
            edge[:, 1:] |= (a[:, 1:] & b[:, :-1]) | (b[:, 1:] & a[:, :-1])
            edge[1:] |= (a[1:] & b[:-1]) | (b[1:] & a[:-1])
            p = every = area.p[edge]
            if len(p) < 12:
                continue
            for _ in range(3):
                c = p.mean(axis=0)
                u = np.linalg.svd(p - c, full_matrices=False)[2][0]
                off = np.abs((p - c) @ np.array([u[1], -u[0]]))
                p = p[off <= max(0.2, 1.5 * np.median(off))]
            m = np.array([u[1], -u[0]])
            along = (p - c) @ u
            lo, hi = along.min(), along.max()
            if hi - lo < 0.6 or np.abs((p - c) @ m).mean() > 0.2 \
                    or (np.abs((every - c) @ m) <= AXIS_M).mean() < 0.85:
                continue
            x, y = (area.p - c) @ m, (area.p - c) @ u
            side = np.sign(np.median(x[a & (np.abs(x) < 2) & (y > lo) & (y < hi)]))
            beside = (a | b) & (np.abs(x) <= 0.7) & (y >= lo - 1.5) & (y <= hi + 1.5)
            own = np.where(beside, np.where(np.sign(x) == side, i, j), own)
            out.append((i, j, c + lo * u, c + hi * u))
    area.own = own
    return out


def _faintest(area: _Area) -> float:
    """How weak the paint of a border may be against that of the stripes: weak where the stripes are worn too."""
    v: list[float] = []
    for r in area.rows:
        for s in r.stripes:
            y = np.arange(s["a"] + 0.15, s["b"] - 0.15, STEP_M)
            v += (area.ground.line(r.o + r.x(s, y)[:, None] * r.n + y[:, None] * r.u, r.n, 0.04) / s["level"]).tolist()
    return float(np.clip(0.7 * np.percentile(v, 20), 0.22, 0.45)) if len(v) > 20 else 0.3


def _lines(area: _Area, outline: Any) -> list[dict[str, Any]]:
    """The lines of the rows inside the outline, each cut at the edge of its row's own ground: {"row", "k": its number
    in the row, "p": its two ends, "share": how much of it is painted}. A break stays a break only where the stripe
    beside it breaks too: there the paint goes around something, and elsewhere it is worn or hidden."""
    out = []
    full = area.inside(outline)
    if (area.own >= 0).any():
        near = ndimage.distance_transform_edt(area.own < 0, return_distances=False, return_indices=True)
        area.own = np.where(full, area.own[tuple(near)], -1)
    for i, r in enumerate(area.rows):
        m = area.own == i
        if not m.any():
            continue
        ground = area.polygon(_near(m, 0.04)).intersection(outline)
        k = r.number(area.p[m])
        mine = []
        for n in range(int(np.floor(k.min())), int(np.ceil(k.max())) + 1):
            e = min(max(n, 0), len(r.stripes) - 1)
            s = r.stripes[e]
            x = s["x"] + (n - e) * r.pitch
            line = LineString([r.o + (x + s["t"] * y) * r.n + y * r.u for y in (-60.0, 60.0)])
            for g in _parts(line.intersection(ground)):
                if g.geom_type != "LineString" or g.length < 0.25:
                    continue
                p = np.asarray(g.coords)[[0, -1]]
                p = p if float((p[1] - p[0]) @ r.u) > 0 else p[::-1]
                on = _on(area, p)
                breaks = []
                for a, b in _runs(~on, 0.1, 0.7):
                    q = p[0] + np.linspace(a, min(b, len(on) - 1), max(4, (b - a) // 2))[:, None] / (len(on) - 1) \
                        * (p[1] - p[0])
                    beside = np.mean([area.ground.at(q + side * r.pitch / 2 * r.n) for side in (-1, 1)])
                    if float(area.ground.at(q).mean() - beside) < 0.15 * float(area.level[area.cell(q)].mean()):
                        breaks.append((a / (len(on) - 1), min(b / (len(on) - 1), 1.0)))
                y = (p - r.o) @ r.u
                mine.append({"row": i, "k": n, "p": p, "share": float(on.mean()), "y": y,
                             "breaks": [(y[0] + a * (y[1] - y[0]), y[0] + b * (y[1] - y[0])) for a, b in breaks]})
        for s in mine:
            y0, y1 = s["y"]
            cut = [(y0, y0)]
            for a, b in s["breaks"]:
                too = any(min(b, d) - max(a, c) >= 0.4 * (b - a) for o in mine if abs(o["k"] - s["k"]) == 1
                          for c, d in o["breaks"])
                if too or b - a >= 0.75 * (y1 - y0):
                    cut.append((a, b))
            cut.append((y1, y1))
            for (_, a), (b, _) in zip(cut, cut[1:]):
                if b - a >= 0.3 and s["share"] >= 0.3:
                    at = (np.array([a, b]) - y0) / (y1 - y0)
                    out.append({"row": i, "k": s["k"], "p": s["p"][0] + at[:, None] * (s["p"][1] - s["p"][0]),
                                "share": s["share"]})
    return out


def _on(area: _Area, p: np.ndarray) -> np.ndarray:
    """Which places along a line, STEP_M apart, are painted."""
    d = p[1] - p[0]
    long = float(np.hypot(*d))
    q = p[0] + np.linspace(0.0, 1.0, max(4, int(long / STEP_M)))[:, None] * d
    return area.ground.line(q, np.array([d[1], -d[0]]) / max(long, 1e-9)) >= PAINTED * area.level[area.cell(q)]


def _joined(lines: list[dict[str, Any]], axes: list[Any]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """[((line, end), (line, end))]: the ends that meet on an axis, brought to one point: a chevron."""
    out = []
    for i, j, a, b in axes:
        near = LineString([a, b]).buffer(0.25)
        ends = [(k, e) for k, s in enumerate(lines) if s["row"] in (i, j) for e in (0, 1)
                if near.contains(Point(s["p"][e]))]
        pairs = sorted((float(np.hypot(*(lines[p[0]]["p"][p[1]] - lines[q[0]]["p"][q[1]]))), p, q)
                       for n, p in enumerate(ends) for q in ends[n + 1:] if lines[p[0]]["row"] != lines[q[0]]["row"])
        used: set[tuple[int, int]] = set()
        for d, p, q in pairs:
            if d > 0.3:
                break
            if p not in used and q not in used:
                lines[p[0]]["p"][p[1]] = lines[q[0]]["p"][q[1]] = \
                    (lines[p[0]]["p"][p[1]] + lines[q[0]]["p"][q[1]]) / 2
                used |= {p, q}
                out.append((p, q))
    return out


def _border(area: _Area, outline: Any, faint: float) -> tuple[list[np.ndarray], float]:
    """(the stretches of the outline that are painted, their share of it): where the paint runs on across the gaps
    between the stripes; worn breaks are closed."""
    out, whole = [], 0.0
    for g in _parts(outline):
        ring = orient(g, 1.0).exterior
        whole += ring.length
        n = max(int(ring.length / STEP_M), 20)
        q = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) / n, normalized=True))
        t = np.roll(q, -2, axis=0) - np.roll(q, 2, axis=0)
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        inward = np.column_stack([-t[:, 1], t[:, 0]])
        at = lambda s: area.ground.at(q + s * inward)
        mean = lambda v, k: ndimage.uniform_filter1d(v, k, mode="wrap")
        level = area.level[area.cell(q + 0.3 * inward)]
        paint = np.max([at(s) for s in (0.04, 0.08, 0.12, 0.16, 0.20)], axis=0)
        outside = np.min([mean(at(-s), 5) for s in (0.12, 0.18, 0.24, 0.30)], axis=0)
        paint = (paint >= PAINTED * level) | (mean(paint, 5) - outside >= faint * level)
        own, gap = area.own[area.cell(q + 0.45 * inward)], np.ones(n, dtype=bool)
        for i, r in enumerate(area.rows):  # along a stripe the paint on the stripes says nothing
            m = (own == i) & (np.abs(t @ r.u) < np.cos(np.radians(20)))
            if m.any():
                k = r.number(q[m] + 0.12 * inward[m])
                gap[m] = np.abs(k - np.round(k)) > 0.27
        weight = mean(gap.astype(float), 25)
        on = (mean((paint & gap).astype(float), 25) / np.maximum(weight, 1e-6) >= 0.6) & (weight > 0.05)
        if on.all():
            out.append(np.vstack([q, q[:1]]))
        elif on.any():
            # the ring opened at its longest break, so that none is split between its two ends
            first = max(_runs(np.concatenate([~on, ~on])), key=lambda r: r[1] - r[0])[0] % n
            on, q = np.roll(on, -first), np.roll(q, -first, axis=0)
            out += [q[a:b] for a, b in _runs(on, 1.5, 0.8)]
    painted = sum(float(np.hypot(*np.diff(b, axis=0).T).sum()) for b in out)
    return out, painted / max(whole, 1e-6)


def _drawn(area: _Area) -> dict[str, Any] | None:
    """The area as it is painted, or None: {"outline", "lines" and "joins" (_lines, _joined), "border", "rim": the share
    of the outline with a border, "agree": how well the paint inside agrees with the rows, "n": how many stripes}."""
    axes = _axes(area)
    parts = _outlines(area)
    if not parts:
        return None
    outline = shapely.union_all(parts)
    lines = _lines(area, outline)
    joins = _joined(lines, axes)
    border, rim = _border(area, outline, _faintest(area))
    edge = shapely.union_all([LineString(b).buffer(0.33, cap_style="flat") for b in border])
    near_axis = shapely.union_all([LineString([a, b]).buffer(0.2) for _, _, a, b in axes])
    met = {end for pair in joins for end in pair}
    drop = set()
    for k, s in enumerate(lines):
        on = _on(area, s["p"])
        runs = _runs(on, 0.6, 0.1)
        if runs:  # an end that meets nothing is where its paint ends
            d, first = s["p"][1] - s["p"][0], s["p"][0].copy()
            for e, at in ((0, runs[0][0] / (len(on) - 1)), (1, min(runs[-1][1] / (len(on) - 1), 1.0))):
                point = Point(s["p"][e])
                if (k, e) not in met and not edge.contains(point) and not near_axis.contains(point):
                    s["p"][e] = first + at * d
        g = LineString(s["p"])
        if g.length < 0.25 or g.intersection(edge).length >= 0.7 * g.length:  # the border itself, or next to nothing
            drop.add(k)
    now = {k: n for n, k in enumerate(k for k in range(len(lines)) if k not in drop)}
    joins = [((now[p[0]], p[1]), (now[q[0]], q[1])) for p, q in joins if p[0] in now and q[0] in now]
    lines = [s for k, s in enumerate(lines) if k in now]
    inside = area.inside(outline)
    return {"outline": outline, "lines": lines, "joins": joins, "border": border, "rim": rim,
            "agree": float(area.best[inside].mean()) if inside.any() else 0.0, "clear": _clear(area, outline),
            "n": len({(s["row"], s["k"]) for s in lines})}


def _clear(area: _Area, outline: Any) -> float:
    """By how much the stripes inside the outline are brighter than the ground between them, the border left out: 1 is
    white paint on bare ground."""
    inner = outline.buffer(-STRIPE_M - 0.1)
    on, mid = [], []
    for i, r in enumerate(area.rows):
        m = (area.own == i) & area.inside(inner) & ~area.hidden & ~area.taken if not inner.is_empty else None
        if m is not None and m.any():
            k = r.number(area.p[m])
            off, v = np.abs(k - np.round(k)), area.v[m]
            on.append(v[off < 0.12])
            mid.append(v[off > 0.37])
    if not on or not sum(map(len, on)) or not sum(map(len, mid)):
        return 0.0
    return float(np.concatenate(on).mean() - np.concatenate(mid).mean())


def _shape(a: dict[str, Any]) -> Any:
    """What is painted, as polygons."""
    ring = shapely.union_all([g.difference(g.buffer(-STRIPE_M, join_style="mitre")) for g in _parts(a["outline"])])
    out = [ring if np.hypot(*(b[0] - b[-1])) < 0.01 else
           ring.intersection(LineString(b).buffer(STRIPE_M + 0.08, cap_style="flat")) for b in a["border"]]
    lines, done = a["lines"], set()
    for (i, e), (j, f) in a["joins"]:
        if i not in done and j not in done:
            chevron = LineString([lines[i]["p"][1 - e], lines[i]["p"][e], lines[j]["p"][1 - f]])
            out.append(chevron.buffer(STRIPE_M / 2, cap_style="flat", join_style="mitre"))
            done |= {i, j}
    out += [LineString(s["p"]).buffer(STRIPE_M / 2, cap_style="flat") for k, s in enumerate(lines) if k not in done]
    return shapely.union_all(out).intersection(a["outline"])


def _apart(ground: _Ground, areas: list[tuple[_Area, Any]], unseen: np.ndarray, taken: list[Any]
           ) -> list[tuple[_Area, dict[str, Any]]]:
    """The areas with their drawings, those that lie over one another read again as one."""
    areas = [(area, a) for area, a in areas if a is not None and a["lines"]]
    for _ in range(len(areas)):
        pair = next(((i, j) for i in range(len(areas)) for j in range(i + 1, len(areas))
                     if areas[i][1]["outline"].intersection(areas[j][1]["outline"]).area
                     > OVER_SHARE * min(areas[i][1]["outline"].area, areas[j][1]["outline"].area)), None)
        if pair is None:
            break
        area = _Area(ground, _together(ground, areas[pair[0]][0].rows + areas[pair[1]][0].rows), unseen, taken)
        a = _drawn(area)
        areas = [x for k, x in enumerate(areas) if k not in pair]
        if a is not None and a["lines"]:
            areas.append((area, a))
    return areas


def against(z: dict[str, Any]) -> list[str]:
    """What speaks against striped ground being a hatched area; nothing for one that is. `z`: "n" stripes, and of its
    longest row "even" (how much the steps differ, as a share) and "width" (as the stripes show); "agree" and "clear"
    (how well the paint fits), "rim" (the share of the outline with a border) and "road" (that of it on the road)."""
    out, fit = [], z["agree"] + z["clear"]
    framed = z["rim"] >= RIM_FRAMED and z["road"] >= ROAD_FRAMED
    if z["n"] < (FEW_FRAMED if framed and fit >= FIT_KERB else ROW_MIN):
        out.append("few")
    if z["even"] > (EVEN_FRAMED if framed else EVEN_MAX):
        out.append("uneven")
    if not WIDTH_M[0] <= z["width"] <= WIDTH_M[1]:
        out.append("width")
    if z["road"] < ROAD_OFF and z["n"] < MANY and fit < FIT_OFF:
        out.append("road")
    if not (fit >= FIT and z["rim"] >= RIM or fit >= FIT_KERB and z["rim"] >= RIM_KERB
            and (z["road"] >= ROAD_KERB or z["n"] >= MANY and fit >= FIT_OFF)):
        out.append("fit")
    return out


def merge(old: dict[str, Any] | None, found: list[dict[str, Any]], key: str = "hatching") -> list[dict[str, Any]]:
    """The areas found, less those on the ground of one a person edited ("edited": true), which stays. `key` is where
    lanes.json has them: the "coloured" ground is kept in the same way."""
    kept = [h for h in (old or {}).get(key, []) if h.get("edited")]
    ground = shapely.union_all([_shape_of(h["outline"]) for h in kept]) if kept else Polygon()
    ids = {h["id"] for h in kept}
    new = [h for h in found if h["id"] not in ids and _shape_of(h["outline"]).intersection(ground).area
           <= OVER_SHARE * _shape_of(h["outline"]).area]
    return kept + new


def _shape_of(rings: list[Any]) -> Any:
    """An "outline" or a "shape" as an entry holds it, as polygons."""
    return shapely.union_all([Polygon(r[0], r[1:]).buffer(0.0) for r in rings if len(r[0]) >= 4])


def find(contrast: np.ndarray, unseen: np.ndarray, road: np.ndarray, strokes: list[np.ndarray], taken: list[Any],
         photo: LD.Photo, every: bool = False) -> list[dict[str, Any]]:
    """The hatched areas: [{"id", "type": "hatching", "sign": "P-21a", "outline": the rings of its polygons, "shape":
    the rings of what is painted ([[outer, hole, ...], ...]), "stripes": how many, "area_m2", "source", "guessed",
    "traced"}], in EPSG:2180.
    `contrast`, `unseen` and `road` as lane_trace.paint_mask gives them; `strokes`: the thinned paint, as lines of
    points; `taken`: the shapes of the signs read already, whose paint is theirs. With `every` those with something
    against them are there too, with "against" and the numbers it was judged by."""
    ground = _Ground(contrast, photo)
    rows = _rows(ground, _pieces(strokes))
    covers = [r.cover().buffer(0.5, join_style="mitre") for r in rows]
    areas = []
    for g in _parts(shapely.union_all(covers)) if covers else ():
        mine = [r for r, c in zip(rows, covers) if c.representative_point().within(g)]
        if mine:
            areas.append(_Area(ground, mine, unseen, taken))
    out: list[dict[str, Any]] = []
    for area, a in _apart(ground, [(area, _drawn(area)) for area in areas], unseen, taken):
        main = max(area.rows, key=lambda r: sum(s["b"] - s["a"] for s in r.stripes))
        inside = area.p[area.inside(a["outline"])]
        i = np.clip(((photo.n1 - inside[:, 1]) / photo.px_n).astype(int), 0, photo.h - 1)
        j = np.clip(((inside[:, 0] - photo.e0) / photo.px_e).astype(int), 0, photo.w - 1)
        z = {"n": a["n"], "even": main.even(), "width": main.width(), "agree": a["agree"], "clear": a["clear"],
             "rim": a["rim"], "road": float(road[i, j].mean()) if len(i) else 0.0}
        wrong = against(z)
        if wrong and not every:
            continue
        rings = lambda s: [[np.round(np.asarray(r.coords), 3).tolist() for r in (p.exterior, *p.interiors)]
                           for p in _parts(s) if p.geom_type == "Polygon" and p.area >= 0.01]
        entry = {"id": f"hatching-{len(out)}", "type": "hatching", "sign": "P-21a", "outline": rings(a["outline"]),
                 "shape": rings(_shape(a)), "stripes": a["n"], "area_m2": round(float(a["outline"].area), 1),
                 "source": "orthophoto", "guessed": False, "traced": True}
        if every:
            entry |= {"against": wrong, "numbers": z}
        out.append(entry)
    return out
