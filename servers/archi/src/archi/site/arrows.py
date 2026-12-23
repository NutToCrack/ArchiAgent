"""Directional arrows (P-8), lane-end arrows (P-9) and give-way triangles (P-15): the markings painted in a lane that
say which way its traffic goes.

Each has one drawing in the regulation (symbols.ARROWS), painted at that size or not at all, so each is read by
laying the drawing on the photo and asking how well the paint fills it and leaves the asphalt beside it bare. An
arrow taken apart into a shaft and heads, as it was read before, was easily turned round: a combined arrow's
branch sits near its tail, and once the shaft is worn it looks like a head pointing back. What the drawing is laid
on is not the paint mask but the contrast, how far each pixel stands above the road surface beside it: paint worn
to a third is under every threshold and still has the arrow's outline.

1. Spots. A head is the widest paint in its lane, so the contrast blurred by SPOT_M peaks in it, and a drawing
   blurred the same way peaks at the same places (`_Sign.anchors`). An arrow is looked for only at the photo's peaks
   on the carriageway where a disc is painted all over.
2. Courses. An arrow lies along its lane: the direction field's course there, and where the field is not sure the
   course of the roads near by, each way round and turned a little (TURNS).
3. Match. The ground about each spot is cut out along each course and compared with every drawing, every anchor on the
   spot, by their correlation over the drawing and RING_M of asphalt around it: one matrix product. Both are blurred
   by WIDE_M here, so that a start a hand's breadth off still counts.
   A lane-end arrow's head is so broad that its middle passes for road surface, so those signs are matched and fitted a
   second time, against the surface beside BROAD_M of paint.
4. Fit. The promising ones are moved and turned in shrinking steps to where they fit best. The fit is 1 when all of
   the drawing is painted and nothing beside it, less by what is bare in it (-1 when all of it is) and by what is
   painted around it, against the paint's own level under that drawing, so a pale arrow fits as well as a fresh one.
5. Choice. `certain` decides which fits are arrows: a zebra's stripe fills a shaft and paints the ground beside
   it, a dash fills a head's middle and not its corners, a car fits no head well. A drawing often fits as well a
   finger's breadth aside, where one of its corners looks quite different, so the clearest of such places speaks for
   it (WANDER_M). An arrow stands beside others and is repeated along its lane, so next to a certain one a weaker fit
   is enough, and one that stands alone has to lie on asphalt. Of two that overlap the one that explains more paint
   stays.

What is deliberately left out: the mini arrows of cycle tracks (P-8 at half size), whose shafts are under two pixels;
and any reading of what a worn-out branch may have been: the arrow the paint still shows is the one that is read.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import shapely
from scipy import ndimage

from . import symbols

STEP_M = 0.05  # the drawings are sampled this often
SPOT_M = 0.2  # the blur whose peaks are the heads
WIDE_M = 0.17  # the blur of the match and of the fit's first steps
FINE_M = 0.08  # the blur a sharp edge of paint has on a 5 cm photo
SHARP_M = 0.03  # which leaves this much to add to such a photo against its noise
RING_M = (0.12, 0.32)  # the asphalt beside a drawing is asked about this far out: nearer in the paint blurs
RING_WIDE_M = 0.4  # and up to here in the match
BROAD_M = 1.5  # a lane-end arrow's head is broader than what tells paint from road surface (lane_trace.OPEN_M), which
#                takes the middle of the head for road: those signs are read a second time, against the surface beside
#                this much
SPOT_LEVEL = 12.0  # a spot stands this far above the surface at least, blurred
SPOT_FULL = 0.35  # and is painted all over: the palest fifth of a 0.2 m disc has this share of its brightest tenth
LEVEL_MIN = 10.0  # paint is at least this much brighter than the asphalt about it
PATCH_M = (2.2, 7.6)  # what is cut out around a spot: this far across and along
PATCH_STEP_M = 0.2
TURNS = (-9.0, -4.5, 0.0, 4.5, 9.0)  # an arrow is tried this many degrees off its lane's course
FIELD_COHERENCE = 0.3  # the field's course is taken where it is this sure, and alone where it is
FIELD_SURE = 0.9  # this sure
ROAD_REACH_M = 9.0  # the roads whose course is tried lie within this, up to ROADS of them
ROADS = 2
SAME_DEG = 12.0  # two courses closer than this are one
MATCH = {"P-8a": 0.68, "P-8b": 0.68, "P-8d": 0.68, "P-8e": 0.68, "P-8f": 0.68, "P-15": 0.68}  # the least
MATCH_OTHER = 0.58  # correlation worth fitting; the bigger signs reach out of the patch or have thinner parts
MATCH_NEAR = 0.2  # and this close to the best one at the same spot: with a car on its shaft an arrow is as like itself
#                   turned round
# the fit's rounds: (wide blur, step, turn in degrees, points inside and beside, moves, the least fit that goes on)
ROUNDS = ((True, 0.15, 3.0, 90, 6, 0.0), (False, 0.08, 2.0, 120, 5, 0.2), (False, 0.04, 1.0, 300, 4, -9.0),
          (False, 0.02, 0.5, 300, 5, -9.0))
FIT_MIN = 0.3  # what is left under this is nothing
AGAINST = 0.75  # an arrow against the known traffic explains its paint this much worse
WANDER_M = (0.08, 0.04)  # a drawing may lie this far along and aside of where it settled, in steps of WANDER_STEP_M,
WANDER_STEP_M = 0.04
WANDER_DEG = 1.0  # and turned by this much,
WANDER_FIT = (0.003, 0.01)  # where it fits worse by no more than this: standing alone, beside a certain arrow
WANDER_SHAFT = 0.6  # and one that stands alone shows this much of its shaft for that;
ALONE_SHAFT = 0.15  # a straight one shows this much of it anyway: a triangle by itself is a patch of light
ON_GROUND = 0.5  # an arrow that stands alone lies on asphalt with this much of its drawing: a kerb, the cobbles of a
#                  median and the gap between two parked cars are as long and as pale. A lane-end arrow needs none: it
#                  is too big to be made of anything else, and the ground in deep shade is known for no ground
VOUCHED = 1.47  # a straight arrow that only its neighbours speak for has a clear head: its paint and that of its worse
#                 corner, less twice what is painted beside it. Dashes, hedges and patches of light reach 1.45
TAIL_EVEN = 0.65  # a long arrow's last part is painted this well against the part before it: a short arrow's shaft is
#                   often followed by a faint streak, an older arrow's or the wheels'
APART_M = 0.25  # two arrows lie at least this far apart
ON_STRIPES = 0.3  # and none has more than this share of its paint on a zebra's stripes
ROW_M = (1.6, 2.2, 8.0)  # arrows in a row across the lanes: their points level within this, this far from each other
LANE_M = (8.0, 45.0)  # arrows repeated along a lane: this far from each other,
LANE_ASIDE = (0.6, 0.03)  # aside by no more than this and this much per metre
LANE_DEG = 14.0  # and turned by no more than this


class _Sign:
    """One drawing as the matcher uses it: points inside it and in the asphalt around it, in random order so that the
    first few stand for all, and how strong the paint is there once blurred."""

    def __init__(self, code: str, size: str, rng: np.random.Generator):
        self.code, self.size, self.broad = code, size, code.startswith("P-9")
        geom = symbols.drawing(code, size).geoms[0]
        x0, y0, x1, y1 = self.box = geom.bounds
        self.area = float(geom.area)
        self.corner = (x0 - 0.7, y0 - 0.7)
        gx, gy = np.meshgrid(*(np.arange(lo - 0.7, hi + 0.7, STEP_M) + STEP_M / 2 for lo, hi in ((x0, x1), (y0, y1))))
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        p = shapely.points(pts)
        off, within = shapely.distance(p, geom.boundary), shapely.contains(geom, p)
        filled = within.reshape(gx.shape)

        def blurred(sigma: float) -> np.ndarray:
            return ndimage.gaussian_filter(filled.astype(np.float32), sigma / STEP_M)

        self.wide, self.covers = blurred(WIDE_M), (within | (off <= RING_WIDE_M)).reshape(gx.shape)
        a = rng.permutation(np.flatnonzero(within & (off >= 0.02)))
        b = rng.permutation(np.flatnonzero(~within & (off >= RING_M[0]) & (off <= RING_M[1])))
        self.inside, self.beside = pts[a].astype(np.float32), pts[b].astype(np.float32)
        self.level = {wide: (blurred(sigma).ravel()[a], blurred(sigma).ravel()[b])
                      for wide, sigma in ((False, FINE_M), (True, WIDE_M))}
        self.ring = len(b) * STEP_M ** 2 / self.area
        # the head: what is wider than a shaft; and of a straight head the two corners a lane line does not reach
        core = ndimage.distance_transform_edt(np.pad(filled, 1))[1:-1, 1:-1] * STEP_M > 0.12
        self.head = (ndimage.distance_transform_edt(~core) * STEP_M <= 0.18).ravel()[a]
        x, y = self.inside.T
        straight = code in ("P-8a", "P-8e", "P-8f", "P-8h", "P-8i")
        corner = (np.abs(x) >= 0.14) & (np.abs(x) <= 0.36) & (y >= y1 - 2.05) & (y <= y1 - 1.05)
        self.corners = (corner & (x < 0), corner & (x > 0)) if straight else ()
        # of a long arrow the shaft beyond the short one's tail, and the part before it
        self.tail = self.before = None
        if size == symbols.LONG and code != "P-15":
            end, shaft = y1 - symbols.drawing(code, symbols.SHORT).bounds[3], np.abs(x) <= 0.05
            self.tail, self.before = shaft & (y < end - 0.1), shaft & (y >= end + 0.1) & (y < end + 1.2)
        self.anchors = self._anchors(blurred(SPOT_M), gx, gy)

    @staticmethod
    def _anchors(blur: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        """Where the photo's peak may lie on the drawing: its own peaks, and beside them wherever it is nearly as
        strong, since a worn head peaks where its paint is left."""
        peak = (ndimage.maximum_filter(blur, int(round(0.35 / STEP_M)) | 1) == blur) & (blur > 0.42)
        order = lambda m: np.column_stack([gx[m], gy[m]])[np.argsort(-blur[m], kind="stable")]
        out = list(order(peak)[:6])
        for q in order(blur >= 0.75 * blur.max()):
            if len(out) < 9 and all(np.hypot(*(q - o)) >= 0.35 for o in out):
                out.append(q)
        return np.array(out)


@lru_cache(maxsize=1)
def _signs() -> list[_Sign]:
    rng = np.random.default_rng(1)
    return [_Sign(code, size, rng) for code, sizes in symbols.ARROWS.items() for size in sizes]


@lru_cache(maxsize=1)
def _patch() -> tuple[np.ndarray, np.ndarray]:
    """The points cut out around a spot: (across, along) the course."""
    half = [np.arange(-m, m + 0.01, PATCH_STEP_M) for m in PATCH_M]
    x, y = np.meshgrid(*half)
    return x.ravel(), y.ravel()


@lru_cache(maxsize=1)
def _bank() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every drawing on every anchor, each way round and in every turn, over the patch: (points x views) what it should
    look like, its mean taken away and its length 1; the points it says something about; and per view (sign, anchor x,
    anchor y, turn)."""
    q = np.stack(_patch())
    looks, covers, views = [], [], []
    for k, s in enumerate(_signs()):
        for ax, ay in s.anchors:
            for turn in [flip + t for flip in (0.0, 180.0) for t in TURNS]:
                a = np.radians(-turn)
                u = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ q + np.array([[ax], [ay]])
                j, i = (np.floor((u[c] - s.corner[c]) / STEP_M).astype(int) for c in (0, 1))
                ok = (i >= 0) & (j >= 0) & (i < s.covers.shape[0]) & (j < s.covers.shape[1])
                on = np.zeros(q.shape[1], dtype=bool)
                on[ok] = s.covers[i[ok], j[ok]]
                look = np.zeros(q.shape[1], dtype=np.float32)
                look[on] = s.wide[i[on], j[on]]
                look[on] -= look[on].mean()
                looks.append(look / np.sqrt((look * look).sum()))
                covers.append(on)
                views.append((k, ax, ay, turn))
    return np.array(looks, dtype=np.float32).T, np.array(covers, dtype=np.float32).T, np.array(views)


class Ground:
    """The photo's contrast, read at points of the world; nothing beyond its edge."""

    def __init__(self, contrast: np.ndarray, photo: Any, sigma: float):
        c = contrast.astype(np.float32)
        self.c = ndimage.gaussian_filter(c, sigma / photo.pixel) if sigma else c
        self.photo, (self.h, self.w) = photo, c.shape
        self.flat = np.append(self.c.ravel(), np.float32(0.0))

    def at(self, e: np.ndarray, n: np.ndarray) -> np.ndarray:
        p = self.photo
        j, i = ((e - p.e0) / p.px_e).astype(np.int32), ((p.n1 - n) / p.px_n).astype(np.int32)
        inside = (i >= 0) & (j >= 0) & (i < self.h) & (j < self.w)
        return self.flat.take(np.where(inside, i * self.w + j, len(self.flat) - 1))

    def under(self, pts: np.ndarray, origin: np.ndarray, deg: np.ndarray) -> np.ndarray:
        """(poses x points): a drawing's points laid with its origin at `origin` and its y along `deg` (from east)."""
        c, s = np.cos(np.radians(deg))[:, None], np.sin(np.radians(deg))[:, None]
        x, y = pts[None, :, 0], pts[None, :, 1]
        return self.at(origin[:, :1] + s * x + c * y, origin[:, 1:] - c * x + s * y)


def _fit(ground: Ground, s: _Sign, origin: np.ndarray, deg: np.ndarray, bare: np.ndarray, n: int, wide: bool = False
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """How well the sign laid in each pose explains the paint, from its first `n` points inside and beside: (the fit;
    the paint's level; per point inside -1 bare to 1 painted; what is painted beside it, as a share of its area)."""
    inside, beside = s.level[wide][0][:n], s.level[wide][1][:n]
    a = ground.under(s.inside[:n], origin, deg) - bare[:, None]
    b = ground.under(s.beside[:n], origin, deg) - bare[:, None]
    level = np.maximum((a * inside).sum(axis=1) / (inside * inside).sum(), LEVEL_MIN)
    # a third of the expected level counts as neither, two thirds as painted
    painted = np.clip(3 * a / (level[:, None] * inside) - 1, -1, 1)
    spill = np.clip(3 * (b / level[:, None] - beside) - 1, 0, 1).mean(axis=1) * s.ring
    return painted.mean(axis=1) - spill, level, painted, spill


def _spots(ground: Ground, looked: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(where the contrast peaks as it does in an arrow's head, its level there, the bare asphalt's about it)."""
    photo = ground.photo
    blur = ndimage.gaussian_filter(ground.c, SPOT_M / photo.pixel)
    peak = (ndimage.maximum_filter(blur, int(round(0.5 / photo.pixel)) | 1) == blur) & (blur >= SPOT_LEVEL) & looked
    p = photo.world(*np.nonzero(peak))
    if not len(p):
        return p, np.zeros(0), np.zeros(0)
    g = np.arange(-0.2, 0.21, 0.05)
    dx, dy = (v[np.hypot(*np.meshgrid(g, g)) <= 0.2025] for v in np.meshgrid(g, g))
    disc = ground.at(p[:, :1] + dx, p[:, 1:] + dy)
    level = np.percentile(disc, 60, axis=1)
    full = np.percentile(disc, 20, axis=1) >= SPOT_FULL * np.percentile(disc, 90, axis=1)
    a = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
    ring = np.concatenate([r * np.column_stack([np.cos(a), np.sin(a)]) for r in (1.2, 1.6, 2.0)])
    about = np.percentile(ground.at(p[:, :1] + ring[:, 0], p[:, 1:] + ring[:, 1]), 40, axis=1)
    bare = np.minimum(about, level / 2)
    keep = full & (level - bare >= LEVEL_MIN)
    return p[keep], level[keep], bare[keep]


def courses(spots: np.ndarray, field: Any, lines: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """(spot, degrees from east): the courses an arrow may lie along at each spot."""
    course, sure = field.orientation_at(spots), field.coherence_at(spots)
    known = (sure >= FIELD_COHERENCE) & course.any(axis=1)
    found = [[float(np.degrees(np.arctan2(v[1], v[0])))] if k else [] for v, k in zip(course, known)]
    ask = np.flatnonzero(sure < FIELD_SURE)
    if lines and len(ask):
        p = shapely.points(spots[ask])
        near, road = shapely.STRtree(lines).query(p, predicate="dwithin", distance=ROAD_REACH_M)
        road = np.asarray(lines, dtype=object)[road]
        at = shapely.line_locate_point(road, p[near])
        d = shapely.get_coordinates(shapely.line_interpolate_point(road, np.minimum(at + 2.0, shapely.length(road)))) \
            - shapely.get_coordinates(shapely.line_interpolate_point(road, np.maximum(at - 2.0, 0.0)))
        deg = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        taken = np.zeros(len(spots), dtype=int)
        for k in np.lexsort((shapely.distance(road, p[near]), near)):
            i = int(ask[near[k]])
            if taken[i] < ROADS and all(abs((deg[k] - o + 90) % 180 - 90) > SAME_DEG for o in found[i]):
                found[i].append(float(deg[k]))
                taken[i] += 1
    return np.repeat(np.arange(len(spots)), [len(f) for f in found]), np.array([d for f in found for d in f])


def _match(wide: Ground, spots: np.ndarray, level: np.ndarray, bare: np.ndarray, spot: np.ndarray, course: np.ndarray,
           signs: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The views worth fitting: (the course's row, the view of _bank, the correlation), the best view of each of the
    `signs` (their places in _signs) each way round at every course, where it correlates well enough and nearly as well
    as the best at that spot."""
    looks, covers, views = _bank()
    count = covers.sum(axis=0)
    x, y = _patch()
    kinds = [np.flatnonzero((views[:, 0] == k) & ((views[:, 3] > 90) == back))
             for k in signs for back in (False, True)]
    rows, picks, scores = [], [], []
    for start in range(0, len(spot), 1024):
        part = slice(start, start + 1024)
        i, a = spot[part], np.radians(course[part])
        dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
        v = wide.at(spots[i, :1] + dy * x + dx * y, spots[i, 1:] - dx * x + dy * y)
        v = np.clip((v - bare[i, None]) / (level[i] - bare[i])[:, None], 0.0, 1.3).astype(np.float32)
        total = v @ covers
        r = (v @ looks) / np.sqrt(np.maximum((v * v) @ covers - total * total / count, 1e-3))
        for kind in kinds:
            best = kind[r[:, kind].argmax(axis=1)]
            rows.append(np.arange(start, start + len(r)))
            picks.append(best)
            scores.append(r[np.arange(len(r)), best])
    row, pick, score = (np.concatenate(v) for v in (rows, picks, scores))
    least = np.array([MATCH.get(s.code, MATCH_OTHER) for s in _signs()])
    keep = score >= least[views[pick, 0].astype(int)]
    row, pick, score = row[keep], pick[keep], score[keep]
    top = np.zeros(len(spots))
    np.maximum.at(top, spot[row], score)
    keep = score >= top[spot[row]] - MATCH_NEAR
    return row[keep], pick[keep], score[keep]


def _settle(grounds: tuple[Ground, Ground], s: _Sign, origin: np.ndarray, deg: np.ndarray, bare: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The poses moved and turned, step by step while the fit grows, to where the sign fits best: (origins, degrees, the
    index each came from); poses that end up the same are one."""
    came = np.arange(len(deg))
    for wide, step, turn, n, moves, least in ROUNDS:
        ground = grounds[wide]
        fit = _fit(ground, s, origin, deg, bare[came], n, wide)[0]
        live = np.arange(len(deg))
        for _ in range(moves):
            if not len(live):
                break
            o, g = origin[live], deg[live]
            unit = lambda t: np.column_stack([np.cos(np.radians(t)), np.sin(np.radians(t))])
            d = unit(g)
            r = np.column_stack([d[:, 1], -d[:, 0]])
            half = s.box[3] / 2  # turned about its middle
            tries = [(o + step * r, g), (o - step * r, g), (o + step * d, g), (o - step * d, g)]
            tries += [(o + half * (d - unit(g + t)), g + t) for t in (turn, -turn)]
            f = np.stack([_fit(ground, s, to, tg, bare[came[live]], n, wide)[0] for to, tg in tries])
            best, k = f.argmax(axis=0), np.arange(len(live))
            better = f[best, k] > fit[live] + 1e-4
            live, best, k = live[better], best[better], k[better]
            origin[live] = np.stack([t[0] for t in tries])[best, k]
            deg[live] = np.stack([t[1] for t in tries])[best, k]
            fit[live] = f[best, k]
        keep = np.flatnonzero(fit >= least)
        if len(keep):
            same = np.column_stack([np.round(origin[keep] / 0.1), np.round(deg[keep] / 3)])
            keep = keep[np.unique(same, axis=0, return_index=True)[1]]
        origin, deg, came = origin[keep], deg[keep], came[keep]
    return origin, deg, came


def certain(a: dict[str, Any], near: bool = False) -> bool:
    """Whether a fit is a sign beyond doubt. `near`: a certain arrow stands beside it or in its lane. The limits were
    set on some 1500 finds of 36 Polish towns looked at one by one (2026-12-22), and leave about one wrong in a
    hundred."""
    fit, head, shaft, beside = a["fit"], a["head"], a["shaft"], a["beside"]
    corners, level, code = a["corners"], a["level"], a["sign"]
    if not near and (a["ground"] < ON_GROUND and not code.startswith("P-9") or code == "P-8a" and shaft < ALONE_SHAFT):
        return False
    share = level / max(a["surface"], 1.0)  # the paint's contrast against the asphalt's own brightness
    if code == "P-15":  # a triangle is thin all round, and many a corner of a shadow looks like one
        return fit >= 0.9 and beside <= 0.05 and not a["against"]
    if a["size"] == symbols.LONG:
        return fit >= 0.9 and beside <= 0.05
    if a["against"]:  # against the known traffic: a dash or a stripe, unless it is very like an arrow
        if fit >= 0.9:
            return beside <= 0.05
        if code == "P-8a":
            return beside <= 0.04 and head >= 0.9 and fit >= 0.66 and corners >= 0.6
        return code.startswith("P-8") and beside <= 0.04 and head >= 0.8 and fit >= 0.7
    if code.startswith("P-9"):
        return fit >= 0.8 or (fit >= 0.75 and beside <= 0.07) or (fit >= 0.6 and beside <= 0.04 and shaft >= 0.8) \
            or (near and fit >= 0.755 and beside <= 0.13)
    if fit >= 0.9 and beside <= 0.1:
        return True
    if code == "P-8a":
        if corners < 0.6:  # a dash of a lane line, unless nothing else is wrong with it
            return beside <= 0.02 and ((head >= 0.74 and shaft >= 0.85 and fit >= 0.8) or (head >= 0.86 and fit >= 0.7))
        if near and head >= 0.8 and beside <= 0.11 and fit >= 0.55 and share >= 0.2 and level >= 30 \
                and corners >= 0.65 and head + corners - 2 * beside >= VOUCHED:
            return True
        return (fit >= 0.8 and beside <= 0.02) or (fit >= 0.8 and beside <= 0.065 and level >= 40) \
            or (fit >= 0.75 and beside <= (0.06 if head >= 0.83 else 0.04) and share >= 0.2) \
            or (fit >= 0.5 and beside <= 0.05 and head >= 0.92 and share >= 0.2) \
            or (fit >= 0.85 and beside <= 0.08 and head >= 0.93 and corners >= 0.75 and level >= 25) \
            or (fit >= 0.6 and beside <= 0.15 and head >= 0.95 and share >= 0.25 and corners >= 0.85)
    if code == "P-8g":  # two turns are a car's bonnet
        return beside <= 0.05 and (fit >= 0.75 or (fit >= 0.68 and head >= 0.95))
    if near and ((fit >= 0.66 and head >= 0.77 and beside <= 0.13) or (fit >= 0.55 and head >= 0.6 and beside <= 0.03)
                 or (fit >= 0.53 and head >= 0.83 and beside <= 0.08 and shaft >= 0.1 and level >= 40)):
        return True
    return (fit >= 0.75 and beside <= 0.09) or (fit >= 0.62 and beside <= 0.05 and head >= 0.6) \
        or (fit >= 0.5 and beside <= 0.02 and head >= 0.8 and share >= 0.2 and level >= 30) \
        or (fit >= 0.58 and beside <= 0.11 and head >= 0.95 and shaft >= 0.1 and share >= 0.2)


def _unit(deg: float) -> np.ndarray:
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


def _near(finds: list[dict[str, Any]], good: list[dict[str, Any]]) -> None:
    """Marks the finds ("near") that one of the `good`, a certain arrow, stands beside, in a row across the lanes, or
    ahead or behind in the same lane."""
    good = [a for a in good if a["sign"] != "P-15"]
    tips = np.array([a["origin"] + a["length"] * _unit(a["deg"]) for a in good]).reshape(-1, 2)
    degs = np.array([a["deg"] for a in good])
    for a in finds:
        d = _unit(a["deg"])
        v = tips - (a["origin"] + a["length"] * d)
        along, aside = np.abs(v @ d), np.abs(v @ np.array([d[1], -d[0]]))
        same = np.abs((degs - a["deg"] + 180) % 360 - 180) <= LANE_DEG
        row = (along <= ROW_M[0]) & (aside >= ROW_M[1]) & (aside <= ROW_M[2])
        lane = (along >= LANE_M[0]) & (along <= LANE_M[1]) & (aside <= LANE_ASIDE[0] + LANE_ASIDE[1] * along)
        a["near"] = bool((same & (row | lane)).any())


class _Paint:
    """What a drawing laid on the photo is measured by: its contrast (`fine`: the photo's, and under True the one for
    broad signs), the brightness of the road surface and where there is `ground` like asphalt (None: everywhere)."""

    def __init__(self, fine: dict[bool, Ground], surface: np.ndarray, ground: np.ndarray | None):
        self.fine, self.photo, self.surface, self.ground = fine, fine[False].photo, surface, ground

    def _under(self, image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """The image's pixels under the points, the nearest one where a point lies off the photo."""
        jj = ((pts[..., 0] - self.photo.e0) / self.photo.px_e).astype(int).clip(0, self.photo.w - 1)
        ii = ((self.photo.n1 - pts[..., 1]) / self.photo.px_n).astype(int).clip(0, self.photo.h - 1)
        return image[ii, jj]

    def measure(self, s: _Sign, broad: bool, origin: np.ndarray, deg: np.ndarray, bare: np.ndarray, travel: np.ndarray
                ) -> list[dict[str, Any]]:
        """The sign laid at each pose, with all that `certain` asks about, but for those that fit nowhere near.
        `broad`: against which contrast."""
        fine = self.fine[broad]
        fit, level, painted, spill = _fit(fine, s, origin, deg, bare, max(len(s.inside), len(s.beside)))
        if s.tail is not None:
            under = fine.under(s.inside, origin, deg) - bare[:, None]
            fit = np.where(under[:, s.tail].mean(axis=1) < TAIL_EVEN * under[:, s.before].mean(axis=1), -9.0, fit)
        out = []
        for q in np.flatnonzero(fit >= FIT_MIN):
            d, p = _unit(deg[q]), painted[q]
            right = np.array([d[1], -d[0]])
            against = bool(travel[q] @ d < -0.5)
            on = 1.0
            if self.ground is not None:
                every = np.concatenate([s.inside, s.beside])
                on = float(self._under(self.ground, origin[q] + every[:, :1] * right + every[:, 1:2] * d).mean())
            out.append({
                "sign": s.code, "size": s.size, "broad": broad, "origin": origin[q], "deg": float(deg[q] % 360),
                "length": s.box[3],
                "fit": float(fit[q]), "head": float(p[s.head].mean()) if s.head.any() else 1.0,
                "shaft": float(p[~s.head].mean()) if (~s.head).any() else 1.0, "beside": float(spill[q]),
                "corners": float(min(p[m].mean() for m in s.corners)) if s.corners else 1.0, "level": float(level[q]),
                "surface": float(self._under(self.surface, origin[q] + d * (s.box[1] + s.box[3]) / 2)),
                "against": against, "ground": on, "bare": bare[q], "travel": travel[q],
                "explains": s.area * (float(fit[q]) - 0.25) * (AGAINST if against else 1.0)})
        return out

    def about(self, a: dict[str, Any]) -> list[dict[str, Any]]:
        """The same drawing a little along, aside and turned (WANDER_M, WANDER_DEG), wherever it fits nearly as well."""
        if "about" not in a:
            s = next(s for s in _signs() if (s.code, s.size) == (a["sign"], a["size"]))
            steps = [np.arange(-m, m + 1e-6, WANDER_STEP_M) for m in WANDER_M]
            moves = np.array([(u, v, t) for u in steps[0] for v in steps[1] for t in (-WANDER_DEG, 0.0, WANDER_DEG)
                              if abs(u) + abs(v) + abs(t) > 1e-6])
            d = _unit(a["deg"])
            deg = a["deg"] + moves[:, 2]
            turned = np.column_stack([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
            origin = a["origin"] + moves[:, :1] * d + moves[:, 1:2] * np.array([d[1], -d[0]]) \
                + a["length"] / 2 * (d - turned)  # turned about its middle
            n = len(deg)
            found = self.measure(s, a["broad"], origin, deg, np.full(n, a["bare"]), np.tile(a["travel"], (n, 1)))
            a["about"] = [b for b in found if b["fit"] >= a["fit"] - max(WANDER_FIT)]
        return a["about"]

    def clearest(self, a: dict[str, Any], near: bool) -> dict[str, Any] | None:
        """The find itself where it is certain, or else the best of the places about it that is; None where none is."""
        if certain(a, near):
            return a
        if not near and a["shaft"] < WANDER_SHAFT or not certain(_at_best(a), True):
            return None
        good = [b for b in self.about(a) if b["fit"] >= a["fit"] - WANDER_FIT[near] and certain(b, near)]
        return max(good, key=lambda b: b["fit"]) if good else None


def _at_best(a: dict[str, Any]) -> dict[str, Any]:
    """The most a find's measures can turn out to be a little aside of it: what is not certain even so needs no look."""
    return {**a, "head": min(1.0, a["head"] + 0.08), "shaft": a["shaft"] + 0.15, "corners": a["corners"] + 0.4,
            "beside": max(0.0, a["beside"] - 0.03), "level": a["level"] + 5.0}


def _choose(finds: list[dict[str, Any]], paint: _Paint) -> list[dict[str, Any]]:
    """The finds that overlap no better one, each marked whether it is certain, at the place where it is clearest:
    certain ones first, then those that explain the most paint."""
    ranked = []
    for a in finds:
        clear = paint.clearest(a, a["near"])
        ranked.append((clear is None, -a["explains"], len(ranked),
                       {**(clear or a), "certain": clear is not None, "near": a["near"]}))
    kept: list[dict[str, Any]] = []
    for *_, a in sorted(ranked, key=lambda r: r[:3]):
        a["geom"] = symbols.to_world(symbols.drawing(a["sign"], a["size"]), a["origin"], _unit(a["deg"]))
        close = (b for b in kept if np.abs(b["origin"] - a["origin"]).max() < 20.0)
        if not any(b["geom"].distance(a["geom"]) < APART_M for b in close):
            kept.append(a)
    return kept


def fits(contrast: np.ndarray, surface: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]],
         field: Any, ground: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Every place where a drawing fits the paint at all, the best one where several overlap, each with its measures
    and whether it is `certain`; `find` keeps those."""
    lines = [shapely.LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    broad = surface - ndimage.grey_opening(surface, size=(int(round(BROAD_M / photo.pixel)) | 1,) * 2)
    sharp = SHARP_M if photo.pixel < FINE_M else 0.0
    paint = _Paint({False: Ground(contrast, photo, sharp), True: Ground(contrast + broad, photo, sharp)}, surface,
                   ground)
    views = _bank()[2]
    out: list[dict[str, Any]] = []
    for kind, fine in paint.fine.items():
        wide = Ground(fine.c, photo, 0.15)
        spots, level, bare = _spots(fine, looked)
        if not len(spots):
            continue
        spot, course = courses(spots, field, lines)
        if not len(spot):
            continue
        signs = [k for k, s in enumerate(_signs()) if s.broad or not kind]
        row, pick, _ = _match(wide, spots, level, bare, spot, course, signs)
        for k in signs:
            mine = np.flatnonzero(views[pick, 0] == k)
            if not len(mine):
                continue
            i, (ax, ay), deg = spot[row[mine]], views[pick[mine], 1:3].T, course[row[mine]] + views[pick[mine], 3]
            c, sn = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            origin = spots[i] - np.column_stack([ax * sn + ay * c, ay * sn - ax * c])
            origin, deg, came = _settle((fine, wide), _signs()[k], origin, deg, bare[i])
            if len(came):
                out += paint.measure(_signs()[k], kind, origin, deg, bare[i[came]], field.travel_at(spots[i[came]]))
    for a in out:
        a["near"] = False
    _near(out, [a for a in _choose(out, paint) if a["certain"]])
    return _choose(out, paint)  # once more, now that the ones beside a certain arrow are known


def find(contrast: np.ndarray, surface: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]],
         field: Any, ground: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Every arrow and give-way triangle the photo shows: [{"id", "type" (symbols.TYPES), "sign", "size", "centre":
    [e, n], "direction": [de, dn] (unit, the way the traffic goes), "bearing_deg" (compass, from north clockwise),
    "length_m", "area_m2", "road", "forward" (along the road's own direction, or None), "fit", "outline": [[e, n],
    ...], "shape": [[outer, hole, ...]]}], in EPSG:2180, from west to east. `contrast` is how far each pixel stands
    above the road `surface` beside it, `looked` the carriageway the photo shows, `field` the direction field, read
    without the arrows, `ground` what looks like asphalt or paint on it."""
    found = [a for a in fits(contrast, surface, looked, photo, roads, field, ground) if a["certain"]]
    lines = [(r["id"], shapely.LineString(np.asarray(r["line"], dtype=np.float64)[:, :2])) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    tree = shapely.STRtree([g for _, g in lines]) if lines else None
    out = []
    for n, a in enumerate(sorted(found, key=lambda a: tuple(a["origin"]))):
        d = _unit(a["deg"])
        centre = a["origin"] + d * a["length"] / 2
        road, forward = None, None
        if tree is not None:
            p = shapely.Point(centre)
            name, g = lines[int(tree.nearest(p))]
            if g.distance(p) <= ROAD_REACH_M:
                at = g.project(p)
                back, ahead = g.interpolate(max(0.0, at - 1.0)), g.interpolate(min(g.length, at + 1.0))
                road, forward = name, bool(d @ np.array([ahead.x - back.x, ahead.y - back.y]) > 0)
        out.append({"id": f"arrow-{n}", "type": symbols.TYPES[a["sign"]], "sign": a["sign"], "size": a["size"],
                    "centre": np.round(centre, 3).tolist(), "direction": np.round(d, 4).tolist(),
                    "bearing_deg": round(float(np.degrees(np.arctan2(d[0], d[1])) % 360.0), 1),
                    "length_m": round(a["length"], 2), "area_m2": round(float(a["geom"].area), 2), "road": road,
                    "forward": forward, "fit": round(a["fit"], 2),
                    "outline": np.round(np.asarray(a["geom"].geoms[0].exterior.coords), 3).tolist(),
                    "shape": symbols.rings_of(a["geom"])})
    return out


def off_crossings(found: list[dict[str, Any]], crossings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The arrows found without those on a zebra's stripes. Nobody paints an arrow there, and a stripe that is half in
    the shade, or worn away at one end, may look like one."""
    if not (found and crossings):
        return found
    stripes = shapely.union_all([shapely.Polygon(r) for z in crossings for r in z["stripes"]])
    shapes = [symbols.shape_of(a["shape"]) for a in found]
    return [a for a, s in zip(found, shapes) if s.intersection(stripes).area <= ON_STRIPES * s.area]
