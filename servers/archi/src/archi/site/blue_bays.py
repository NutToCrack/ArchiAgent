"""Parking bays with a blue ground, the ones kept for the disabled, read from the orthophoto: their ground, their lines,
the cross of P-20 and the wheelchairs (P-24) on them.

A good deal is bluer than the road beside it: shade, roofs, cars, the bays of families. So a bay has to say whom it is
for, in one of three ways:

- **A wheelchair** stands on it, in the middle between its sides. Signs are read in the brightest channel
  (pictograms.py), where white hardly stands out from a light blue. On blue ground they are looked for once more in the
  red channel, in which that blue is dark.
- **A cross** runs over it from corner to corner. The shadow of a bare tree is blue as well and full of light strokes,
  so three of the four halves of the cross have to show, as white on blue paint does, and the sides of the bay too.
- **A bay beside it or at its end** has one of these, and the same paint. Where a car hides the bay, strips of it in the
  very colours of that paint are enough, if the ground beyond its flanks has not got them.

A bay is a parallelogram, laid where its four sides show best, each by the share of it where the blue begins or a white
line runs. Of several that fit about alike it is the one whose diagonals are painted, as they end in its corners, or
else the one with right angles. What a car hides is drawn as the bays beside it have it and marked guessed: a line, the
cross, the wheelchair.

On 36 photos, each of another Polish town, this reads 88 bays in 52 rows. Looked at one by one (2026-12-24), two of them
are kept for others: an ambulance, and a family whose sign a car hides. Twelve more can be made out and are not read.

What is deliberately left out: the blue square about the wheelchair of a grey bay, which is no ground of its own, and
the blue bays of families.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box

from . import coloured, lane_trace, masks, parking, pictograms, symbols
from . import lane_detect as LD
from .coloured import CELL_M

# where there may be one: ground bluer than the ground around it
LEVELS = (11.0, 16.0, 22.0, 31.0, 44.0, 62.0, 88.0)  # looked for at each of these: a bay may be faded or in the shade
REGION_CELL = 2  # in cells this many times as wide as those of the colours
MEND_M = 0.35  # gaps up to twice this wide are filled first: the lines on a bay, or what is worn off
REGION_M2 = 5.0  # half a small bay: less of it says nothing
BLUER, BESIDE_M = 10.0, (0.3, 0.7)  # it is so much bluer than the ground this far beside it

# the bay laid into it
WIDE_M, LONG_M = (2.2, 4.6), (4.0, 6.8)  # across, and along its sides
STEP_M, SIZE_M = 0.2, 0.4  # its place is tried in steps of this, and its size
TURNS, PAIRS = 5, 2  # directions of edges looked at in a region, and pairs of them tried
CROSS_MIN = 0.6  # the sine of the angle its sides and its front meet at
FIT_MIN = 0.45  # what it has to be worth
FITS_MOST = 12  # so many bays are laid into one place
OVER = 0.12  # two bays lie on one another by no more than this share of the smaller
LINE_M = 0.12
SIDE_M = 0.3  # the ground beside a line is looked at this far from it

# the bay about a wheelchair, which stands in the middle between its sides and along them
ABOUT_M = 7.5  # the ground is looked at this far around it
SYMBOL_M = 0.8  # its own ground is this far around its middle
LEANS = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0)  # degrees its course may be off that of the sides
MIDDLE = (0.36, 0.64)  # its place between the sides,
ALONG = (0.1, 0.9)  # and between the ends
TRIED = 6  # so many different ones are looked at more closely,
CROSS_ADDS = 0.2  # and one is worth so much more by the share of its diagonals that is painted: its corners are right,
SLANT_COSTS, SLANT_MOST = 0.1, 0.35  # or without a cross so much less by the cosine of its corners: most are rectangles

# what a bay shows of itself
PLAY = 3.0  # cells: a line may lie this far off where the fit has it, at either end
WHITE = 6.0  # a line is brighter in the red channel than the ground on both sides of it by this much
WHITE_FULL = 12.0  # and surely one by this much
CLEAR_M = 0.5  # a diagonal is looked at this far from the sides,
CROSSED = 1.7  # and the best two halves have a stroke over this much of 2
LESS_BLUE = 0.1  # white on blue paint is less blue than the paint by this share
CROSS_SURE, CROSS_WORTH = 2.3, 0.77  # so much of the best three tells a bay by its cross alone, if it is worth this:
# the shadow of a bare tree is blue and full of strokes
HUE_MIN = 7.0  # its paint is blue in the photo itself, whatever the road beside it is like
WHITE_SIDE, PAINTED_SIDE = 0.5, 0.6  # a side shows with a white line over this share, or as much blue along it
# the bay beside a sure one: painted with the same blue, in the same light
HUE_OFF, HUE_SHARE, LIGHT_OFF = 8.0, 0.35, 10.0
SHARED_M = 0.4  # corners this close are one
# and one that a car hides but for a strip or two: this share of it, looked at so far from the bay beside it, has the
# very colours of that one's paint, and the ground beyond its flanks (from, to) no more than the last of them
STRIPS, STRIPS_M, FLANK_M, FLANK_HAS = 0.15, 0.8, (0.4, 1.2), 0.05
TONE_NEAR, TONE_SHARE, TONE_BLUE = 9.0, 0.15, 20.0  # a colour of the paint: to within this in each channel over this
# share of a bay, and this much bluer than the road

# as lanes.json has them
BESIDE_STREET_M, PARK_M, ROOF_M = 14.0, 1.5, 0.3  # looked for so near a carriageway, a mapped car park, off a roof
PLACE_M = 0.3  # the ground a wheelchair is looked for on reaches this far around a blue place
WHEELCHAIR_LEAST = 0.81  # what its fit and its lead come to there (pictograms), whatever its blue: a car has 0.80
SEEN, CAR_LIGHT = 0.7, 25.0  # a car stands where less of the ground is blue, or half of it darker or brighter by this,
HIDDEN = 0.3  # and on a side with less blue than this along it
BESIDE = 0.7  # a bay lies beside another and not behind it: the most cosine of the way there to its wheelchair's course
MEET_M = 0.15  # the ground goes on over a gap twice this wide between two bays, under the line that lies there


def _pairs(q: np.ndarray) -> list[tuple[float, float]]:
    """The directions the edges in a picture have, two and two, in radians in its own axes (y down): the pairs with the
    most edges first. A direction pairs with the one square to it whether that has edges of its own or not."""
    gx, gy = (ndimage.gaussian_filter(q, 1.2, order=o) for o in ((0, 1), (1, 0)))
    size = np.hypot(gx, gy)
    deg = np.floor(np.degrees(np.arctan2(gx, -gy)) % 180.0).astype(int) % 180
    share = ndimage.gaussian_filter1d(np.bincount(deg.ravel(), (size * (size > 0.06)).ravel(), 180), 2.0, mode="wrap")
    out: list[int] = []
    for k in np.argsort(-share):
        if share[k] < 0.2 * share.max() or len(out) >= TURNS:
            break
        if share[k] >= max(share[(k + 1) % 180], share[k - 1]) \
                and all(min(abs(k - o), 180 - abs(k - o)) >= 7 for o in out):
            out.append(int(k))
    turns = {k: float(share[k]) for k in out}
    for k in out[:3]:
        across = (k + 90) % 180
        if all(min(abs(across - o), 180 - abs(across - o)) >= 7 for o in turns):
            turns[across] = float(share[across - 3:across + 4].max(initial=0.0)) + 0.1 * float(share.max())
    pairs = [(turns[a] * turns[b], a, b) for a in turns for b in turns
             if a < b and abs(np.sin(np.radians(a - b))) >= CROSS_MIN]
    return [(float(np.radians(a + 0.5)), float(np.radians(b + 0.5))) for _, a, b in sorted(pairs, reverse=True)[:PAIRS]]


def _unit(a: float) -> np.ndarray:
    return np.array([np.cos(a), np.sin(a)])


def _unit_of(v: np.ndarray) -> np.ndarray:
    return v / np.hypot(*v)


class _Ground:
    """A piece of the photo as bays are laid on it: `q`, how blue it is (1 as the bay's paint, 0 as the ground beside),
    and `red`, its red channel, in which the paint is dark and a white line on it bright. `box`: its cells (row, column,
    row, column); places in it are (column, row) from the first."""

    def __init__(self, t: coloured.Tones, box: tuple[int, int, int, int], blue: float, beside: float):
        h, w = t.blue.shape
        self.i0, self.j0 = max(0, box[0]), max(0, box[1])
        part = slice(self.i0, min(h, box[2])), slice(self.j0, min(w, box[3]))
        self.t, self.blue, self.beside = t, blue, beside
        self.q = np.clip((ndimage.gaussian_filter(t.blue[part], 0.6) - beside) / max(blue - beside, 1.0), 0.0, 1.15)
        self.red = ndimage.gaussian_filter(t.light[0][part], 0.5)

    def cell(self, xy: Any) -> np.ndarray:
        return self.t.cell(xy) - (self.j0, self.i0)

    def world(self, at: np.ndarray) -> np.ndarray:
        return self.t.world(at + (self.j0, self.i0))


def _begins(on: Any, by: Any) -> np.ndarray:
    """How clearly the blue begins between two places."""
    return np.clip((on - by - 0.25) / 0.5, 0.0, 1.0)


def _lined(on: Any, beside: Any) -> np.ndarray:
    """How clearly a white line shows, by its red channel and the brighter of the two sides of it."""
    return np.clip((on - beside - 4.0) / 8.0, 0.0, 1.0)


def _worth(sides: Any, weakest: Any, blue: Any) -> Any:
    """What a bay is worth: the mean of what its sides show, less where one of them shows little and where little of the
    ground between them is blue."""
    return sides * (0.6 + 0.4 * np.minimum(1.0, weakest / 0.4)) * (0.7 + 0.3 * np.minimum(1.0, blue / 0.6))


def _search(g: _Ground, side: float, front: float, about: np.ndarray | None = None) -> list[tuple[float, np.ndarray]]:
    """[(worth, its corners)]: where a bay with these two directions fits the ground. Each of its four sides counts by
    the share of it where the blue begins or a white line shows. With `about`, the middle of a wheelchair, only bays it
    stands in the middle of, the best of them."""
    da, db = _unit(side), _unit(front)
    s = abs(da[0] * db[1] - da[1] * db[0])
    h, w = g.q.shape
    frame = np.column_stack([db, da])
    corners = np.linalg.solve(frame, np.array([[0, w - 1, w - 1, 0], [0, 0, h - 1, h - 1]], dtype=float)).T
    (u0, v0), (u1, v1) = np.floor(corners.min(axis=0)), np.ceil(corners.max(axis=0))
    if about is not None:  # no further than the longest bay reaches
        (x, y), r = np.linalg.solve(frame, about), LONG_M[1] / CELL_M / s
        u0, v0, u1, v1 = max(u0, round(x - r)), max(v0, round(y - r)), min(u1, round(x + r)), min(v1, round(y + r))
    u, v = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
    if min(u.shape) < 12:
        return []
    at = [u * db[1] + v * da[1], u * db[0] + v * da[0]]
    q = ndimage.map_coordinates(g.q, at, order=1, mode="constant")
    red = ndimage.map_coordinates(g.red, at, order=1, mode="nearest")
    pad = 8

    def edges(a: np.ndarray) -> np.ndarray:
        """Along the second axis, forwards: blue SIDE_M on, and none here or just before."""
        n = a.shape[1]
        a = np.pad(a, ((0, 0), (pad, pad)))
        on = [a[:, pad + k:pad + k + n] for k in range(max(1, round(2 / s)), max(2, round(4 / s)) + 1)]
        by = [a[:, pad - k:pad - k + n] for k in range(0, max(2, round(3 / s)) + 1)]
        return _begins(np.mean(on, axis=0), np.min(by, axis=0))

    def halved(a: np.ndarray) -> np.ndarray:
        """The mean of two samples along the line, the more of two across it."""
        a = a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2].reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2)
        return a.mean(axis=1).max(axis=2)

    def painted(a: np.ndarray) -> np.ndarray:
        """Across the second axis: how clearly a line runs here."""
        k, n = max(2, round(SIDE_M / CELL_M / s)), a.shape[1]
        a = np.pad(a, ((0, 0), (k, k)), mode="edge")
        return _lined(a[:, k:k + n], np.maximum(a[:, :n], a[:, 2 * k:]))

    upright, level = painted(red), painted(red.T)
    left, right = (halved(np.maximum(a, upright)) for a in (edges(q), edges(q[:, ::-1])[:, ::-1]))
    near, far = (halved(np.maximum(a, level)).T for a in (edges(q.T), edges(q.T[:, ::-1])[:, ::-1]))

    def added(a: np.ndarray, axis: int) -> np.ndarray:
        return np.pad(np.cumsum(a, axis=axis), ((1, 0), (0, 0)) if axis == 0 else ((0, 0), (1, 0)))

    left, right, near, far = added(left, 0), added(right, 0), added(near, 1), added(far, 1)
    small = np.clip(q[:q.shape[0] // 2 * 2, :q.shape[1] // 2 * 2], 0, 1)
    small = small.reshape(small.shape[0] // 2, 2, small.shape[1] // 2, 2).mean(axis=(1, 3))
    blue = added(added(small, 0), 1)
    rows, cols = small.shape
    best = np.zeros((rows, cols), dtype=np.float32)
    size = np.zeros((rows, cols, 2), dtype=np.int16)
    if about is not None:
        x, y = (x - u0) / 2, (y - v0) / 2
    step = SIZE_M if about is None else STEP_M
    for long in np.arange(LONG_M[0], LONG_M[1] + 0.05, step):
        n = round(long / STEP_M)
        if n >= rows:
            break
        r = rows - n
        a, b = (left[n:n + r] - left[:r]) / n, (right[n:n + r] - right[:r]) / n
        c, d = near[:r], far[n:n + r]
        for wide in np.arange(WIDE_M[0], WIDE_M[1] + 0.05, step):
            m = round(wide / s / STEP_M)
            if m >= cols:
                break
            w = cols - m
            four = a[:, :w] + b[:, m:cols] + (c[:, m:cols] - c[:, :w] + d[:, m:cols] - d[:, :w]) / m
            if about is not None:
                stands = np.zeros_like(four, dtype=bool)
                across, along = (slice(*(max(0, int(np.ceil(v))) for v in (p - ends[1] * k, p - ends[0] * k + 1e-6)))
                                 for p, k, ends in ((x, m, MIDDLE), (y, n, ALONG)))
                stands[along, across] = True
                four = np.where(stands, four, 0.0)
            i, j = np.nonzero(four > 4 * np.maximum(best[:r, :w], FIT_MIN))
            if not len(i):
                continue
            weakest = np.minimum(np.minimum(a[i, j], b[i, j + m]),
                                 np.minimum(c[i, j + m] - c[i, j], d[i, j + m] - d[i, j]) / m)
            worth = _worth(four[i, j] / 4, weakest,
                           (blue[i + n, j + m] - blue[i, j + m] - blue[i + n, j] + blue[i, j]) / (n * m))
            better = worth > best[i, j]
            i, j = i[better], j[better]
            best[i, j] = worth[better]
            size[i, j] = (n, m)
    if about is None:
        at = np.argwhere((best >= FIT_MIN) & (best >= ndimage.maximum_filter(best, 5)))
    else:
        at = [np.unravel_index(np.argmax(best), best.shape)] if best.max(initial=0.0) >= FIT_MIN else []
    out = []
    for i, j in at:
        n, m = size[i, j]
        corner = np.array([(j, i), (j + m, i), (j + m, i + n), (j, i + n)], dtype=float) * 2 + (u0, v0) + 0.5
        out.append((float(best[i, j]), corner[:, :1] * db + corner[:, 1:] * da))
    return out


def _across(m: np.ndarray, a: np.ndarray, b: np.ndarray, off: np.ndarray) -> np.ndarray:
    """A picture along the line from a to b: a row for every cell of it, a column for each offset to its left."""
    d = (b - a) / np.hypot(*(b - a))
    p = a + np.arange(0.5, np.hypot(*(b - a)), 1.0)[:, None] * d
    return ndimage.map_coordinates(m, [p[:, 1:] + d[0] * off, p[:, :1] - d[1] * off], order=1, mode="nearest")


def _best_line(e: np.ndarray, off: np.ndarray, play: float, least_off: float = 0.0) -> tuple[float, float, float]:
    """(its mean, the offsets of its two ends): of the lines across a strip (rows along it, columns at the offsets
    `off`) whose ends lie within `play` of the middle, the one with the most of `e`."""
    k = np.flatnonzero(np.abs(off) <= play + 1e-6)
    a, b = np.meshgrid(k, k, indexing="ij")
    t = np.linspace(0.0, 1.0, len(e))
    at = np.rint(a[..., None] + (b - a)[..., None] * t).astype(int)
    mean = e[np.arange(len(e)), at].mean(axis=-1) - least_off * (np.abs(off[a]) + np.abs(off[b]))
    i, j = np.unravel_index(np.argmax(mean), mean.shape)
    return float(mean[i, j]), float(off[k[i]]), float(off[k[j]])


def _sides(xy: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The sides of a bay, each with its inside to the left."""
    c, out = xy.mean(axis=0), []
    for k in range(4):
        a, b = xy[k], xy[(k + 1) % 4]
        d = b - a
        out.append((a, b) if d[0] * (c - a)[1] - d[1] * (c - a)[0] > 0 else (b, a))
    return out


def _settled(g: _Ground, xy: np.ndarray, play: float = 5.0) -> np.ndarray | None:
    """The corners once each side is moved and turned a little to where the blue ends; the line lies just beyond."""
    lines = []
    off = np.arange(-7.0, 7.01, 0.5)
    for a, b in _sides(xy):
        d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]])
        p, r = (_across(m, a + 3 * d, b - 3 * d, off) for m in (g.q, g.red))
        if len(p) < 5:
            return None
        steps = np.zeros_like(p)
        steps[:, 2:-2] = p[:, 4:] - p[:, :-4]
        k = round(SIDE_M / CELL_M / 0.5)
        line = np.zeros_like(r)
        line[:, k:-k] = _lined(r[:, k:-k], np.maximum(r[:, :-2 * k], r[:, 2 * k:]))
        steps[:, 1:] = np.maximum(steps[:, 1:], line[:, :-1])  # the blue ends where the line begins
        _, x, y = _best_line(steps, off, play, 0.004)
        lean = (y - x) / max(np.hypot(*(b - a)) - 6, 1.0)
        back = LINE_M / 2 / CELL_M
        lines.append((a + n * (x - 3 * lean - back), b + n * (y + 3 * lean - back)))
    out = []
    for k in range(4):
        (p, p2), (r, r2) = lines[k - 1], lines[k]
        m = np.column_stack([p2 - p, r - r2])
        if abs(np.linalg.det(m)) < 1e-6:
            return None
        out.append(p + (p2 - p) * np.linalg.solve(m, r - p)[0])
    return np.array(out)


def _worth_at(g: _Ground, xy: np.ndarray) -> float:
    """What a bay is worth right where it lies."""
    sides, off = [], np.arange(-4.0, 4.01)
    for a, b in _sides(xy):
        q, r = (_across(m, a, b, off) for m in (g.q, g.red))
        line = np.max([_lined(r[:, 4 + k], np.maximum(r[:, 4 + k - 3], r[:, 4 + k + 3])) for k in (-1, 0, 1)], axis=0)
        sides.append(float(np.maximum(_begins(q[:, 6:].mean(axis=1), q[:, 1:5].min(axis=1)), line).mean()))
    x, y = np.meshgrid(*(np.arange(np.floor(xy[:, k].min()), np.ceil(xy[:, k].max()) + 1) for k in (0, 1)))
    within = shapely.contains_xy(Polygon(xy), x, y)
    blue = ndimage.map_coordinates(np.minimum(g.q, 1.0), [y[within], x[within]], order=1, mode="constant").mean()
    return float(_worth(np.mean(sides), np.min(sides), blue))


def _fits(xy: np.ndarray | None, rough: Any) -> Any:
    """The settled bay as a polygon, None where settling has made something else of it."""
    if xy is None:
        return None
    shape = Polygon(xy)
    return shape if shape.is_valid and 0.65 <= shape.area / rough.area <= 1.4 else None


def _laid(g: _Ground) -> list[tuple[float, np.ndarray]]:
    """The bays on the ground, the best first and none on another: [(worth, corners)]."""
    found = [h for a, b in _pairs(g.q) for sides in ((a, b), (b, a)) for h in _search(g, *sides)]
    out: list[tuple[float, np.ndarray, Any]] = []
    for worth, xy in sorted(found, key=lambda f: -f[0]):
        if len(out) >= FITS_MOST:
            break
        rough = Polygon(xy)
        if any(_over(rough, o) for _, _, o in out):
            continue
        xy = _settled(g, xy)
        shape = _fits(xy, rough)
        if shape is not None and not any(_over(shape, o) for _, _, o in out):
            out.append((worth, xy, shape))
    return [(worth, xy) for worth, xy, _ in out]


def _over(a: Any, b: Any) -> bool:
    return a.intersection(b).area > OVER * min(a.area, b.area)


def _coarse(a: np.ndarray, k: int) -> np.ndarray:
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3), dtype=np.float32)


def regions(t: coloured.Tones, allowed: np.ndarray) -> list[dict[str, Any]]:
    """Patches of ground bluer than the ground beside them, one for each place: [{"box": (row, column, row, column) of
    its cells, "hull": the corners of its hull, "blue" and "beside": how blue it and the ground beside it are}]."""
    k, cell = REGION_CELL, REGION_CELL * CELL_M
    raw = _coarse(t.blue, k)
    blue = ndimage.gaussian_filter(raw, 0.6)
    on = allowed[k // 2::k, k // 2::k][:blue.shape[0], :blue.shape[1]]
    found = []
    for level in LEVELS:
        m = coloured.closed((blue >= level) & on, MEND_M / cell)
        lab, n = ndimage.label(m)
        m2 = np.bincount(lab.ravel(), minlength=n + 1) * cell ** 2
        keep = m2 >= REGION_M2
        keep[0] = False
        if not keep.any():
            continue
        kept = np.where(keep[lab], lab, 0)
        beside = np.where(m | masks.within(kept > 0, BESIDE_M[0] / cell), 0, masks.spread(kept, BESIDE_M[1] / cell))
        core = np.where(masks.depth(kept > 0, 2.0) > 1.0, kept, 0)
        around, inside = (np.bincount(a.ravel(), minlength=n + 1) for a in (beside, core))
        ids = np.flatnonzero(keep & (around > 5) & (inside > 0))
        boxes = ndimage.find_objects(lab)
        for r, b, o in zip(ids, ndimage.mean(raw, core, ids), ndimage.mean(raw, beside, ids)):
            if b - o < BLUER:
                continue
            i, j = np.nonzero(lab[boxes[r - 1]] == r)
            hull = MultiPoint(np.column_stack([j, i])).convex_hull.buffer(0.5, cap_style="square", join_style="mitre")
            filled = m2[r] / cell ** 2 / hull.area
            i0, j0, i1, j1 = (boxes[r - 1][0].start, boxes[r - 1][1].start, boxes[r - 1][0].stop, boxes[r - 1][1].stop)
            worth = min(1.0, (b - o) / b) * filled * min(1.0, m2[r] / 9.0) * (0.6 + 0.4 * min(1.0, b / 30.0))
            hull = shapely.affinity.translate(hull, j0, i0)
            found.append((worth, hull, {"blue": float(b), "beside": float(o), "hull": np.asarray(hull.exterior.coords),
                                        "box": (i0 * k, j0 * k, i1 * k, j1 * k)}))
    found.sort(key=lambda f: -f[0])  # one region of those that lie in one another: the level that shows the bay best
    tree = STRtree([f[1] for f in found])
    out, dead = [], set()
    for n, (_, hull, region) in enumerate(found):
        if n in dead:
            continue
        out.append(dict(region, hull=t.world((region["hull"] + 0.5) * k - 0.5)))
        dead |= {int(m) for m in tree.query(hull) if m > n
                 and hull.intersection(found[m][1]).area >= 0.5 * min(hull.area, found[m][1].area)}
    return out


def bays_in(t: coloured.Tones, region: dict[str, Any]) -> list[dict[str, Any]]:
    """The bays laid into a region: [{"worth", "ring": its corners in the world, "ground": what it was laid on}]."""
    i0, j0, i1, j1 = region["box"]
    g = _Ground(t, (i0 - 12, j0 - 12, i1 + 12, j1 + 12), region["blue"], region["beside"])
    return [{"worth": worth, "ring": g.world(xy), "ground": g} for worth, xy in _laid(g)]


def bay_about(t: coloured.Tones, at: Any, course: float) -> dict[str, Any] | None:
    """The bay a wheelchair stands in, laid on ground as blue as its own, as bays_in's; `at` is its middle and `course`
    the direction from its foot to its top, in degrees from east."""
    j, i = (int(round(v)) for v in t.cell(at))
    r = round(ABOUT_M / CELL_M)
    box = (max(0, i - r), max(0, j - r), i + r, j + r)
    raw = t.blue[box[0]:box[2], box[1]:box[3]]
    if min(raw.shape) < r:
        return None
    y, x = np.ogrid[:raw.shape[0], :raw.shape[1]]
    here = np.hypot(y - (i - box[0]), x - (j - box[1])) <= SYMBOL_M / CELL_M
    blue = float(np.percentile(raw[here], 65))  # the white of the wheelchair is a third of it
    other = raw[raw < blue / 2]
    beside = float(np.median(other)) if other.size > 200 else 0.0
    if blue - beside < BLUER:
        return None
    g = _Ground(t, box, blue, beside)
    middle, turn = g.cell(at), -np.radians(course)  # rows run south
    fronts = {a for pair in _pairs(g.q) + _pairs(np.clip((g.red - np.median(g.red)) / 20.0, -1.0, 1.0)) for a in pair}
    found = []
    for lean in LEANS:
        side = turn + np.radians(lean)
        for front in [side + np.pi / 2] + [a for a in fronts if CROSS_MIN <= abs(np.sin(a - side)) < 0.99]:
            found += [(worth - abs(lean) / 200.0, worth, xy) for worth, xy in _search(g, side, front, middle)]
    tried: list[tuple[float, float, np.ndarray]] = []
    for _, _, xy in sorted(found, key=lambda f: -f[0]):
        if len(tried) >= TRIED:
            break
        rough, xy = Polygon(xy), _settled(g, xy, 3.0)
        if _fits(xy, rough) is None or any(np.abs(xy - o).max() < 2.0 for _, _, o in tried):
            continue
        worth, cross = _worth_at(g, xy), _halves(g, xy)
        slant = min(SLANT_MOST, abs(_unit_of(xy[1] - xy[0]) @ _unit_of(xy[3] - xy[0])))
        more = CROSS_ADDS * np.maximum(cross, 0.0).mean() if sum(cross[:2]) >= CROSSED else -SLANT_COSTS * slant
        tried.append((worth + more, worth, xy))
    if not tried:
        return None
    _, worth, xy = max(tried, key=lambda f: f[0])
    return {"worth": worth, "ring": g.world(xy), "ground": g}


def _line_on(red: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """The share of the way from a to b with a white line on it. It is looked for in the red channel, the one the blue
    paint is dark in."""
    off = np.arange(-10.0, 10.01, 0.5)
    p = _across(red, a, b, off)
    n = round(SIDE_M / CELL_M / 0.5)
    e = np.full_like(p, -99.0)
    e[:, n:-n] = np.minimum(p[:, n:-n] - p[:, :-2 * n], p[:, n:-n] - p[:, 2 * n:])
    _, x, y = _best_line(np.clip(e, -10.0, 25.0), off, PLAY)
    at = np.rint((x + (y - x) * np.linspace(0.0, 1.0, len(e)) - off[0]) / 0.5).astype(int)
    return float((e[np.arange(len(e)), at] >= WHITE).mean())


def _halves(g: _Ground, xy: np.ndarray, blue: bool = False) -> list[float]:
    """How much of a white stroke each half of the two diagonals of a bay has, 1 at most, the most first. They are
    looked at away from the corners, where the lines of its sides run beside them. With `blue` a stroke counts only
    where it is less blue than the ground on both sides of it, as white on blue paint is; the white of a hatched area
    in the shade is bluer than its asphalt."""
    d = [xy[k] - xy[0] for k in (1, 3)]
    wide = abs(d[0][0] * d[1][1] - d[0][1] * d[1][0]) / max(np.hypot(*d[0]), np.hypot(*d[1]))
    first = min(0.3, CLEAR_M / CELL_M / wide)
    off, n, out = np.arange(-10.0, 10.01, 0.5), round(SIDE_M / CELL_M / 0.5), []
    for i, j in ((0, 2), (1, 3)):
        for p, q in ((first, 0.45), (0.55, 1 - first)):
            a, b = xy[i] + (xy[j] - xy[i]) * p, xy[i] + (xy[j] - xy[i]) * q
            r = _across(g.red, a, b, off)
            white = np.clip((r[:, n:-n] - np.maximum(r[:, :-2 * n], r[:, 2 * n:])) / WHITE_FULL, -1.0, 1.0)
            if blue:
                r = _across(g.q, a, b, off)
                less = np.minimum(r[:, :-2 * n], r[:, 2 * n:]) - r[:, n:-n]
                white = np.where(less >= LESS_BLUE, white, np.minimum(white, less))
            e = np.full_like(r, -9.0)
            e[:, n:-n] = white
            out.append(_best_line(e, off, PLAY)[0])
    return sorted(out, reverse=True)


def shown(g: _Ground, xy: np.ndarray) -> dict[str, Any]:
    """What the photo shows of a bay laid on it: "white", the share of each side that has a white line; "painted", how
    much of the ground just within each side is blue; "crossed", whether its diagonals are painted; "colour", the one
    most of that ground has, as Tones.light; "beyond", how much brighter the ground beyond each side is than it in the
    blue channel."""
    white, painted, band, beyond = [], [], [], []
    lights = [ndimage.gaussian_filter(a[g.i0:g.i0 + g.q.shape[0], g.j0:g.j0 + g.q.shape[1]], 0.4) for a in g.t.light]
    inside, outside = np.arange(2.0, 5.01), np.arange(-6.0, -3.49, 0.5)
    for a, b in _sides(xy):
        d = (b - a) / np.hypot(*(b - a))
        a, b = a + 3 * d, b - 3 * d
        white.append(_line_on(g.red, a, b))
        painted.append(float((_across(g.q, a, b, inside) >= 0.5).mean()))
        band.append(np.stack([_across(m, a, b, inside).ravel() for m in lights], axis=-1))
        beyond.append(float(np.median(np.median(_across(lights[2], a, b, outside), axis=1)
                                      - np.median(_across(lights[2], a, b, inside), axis=1))))
    every = np.vstack(band)
    some = every[::max(1, len(every) // 250)]
    like = np.abs(some[:, None] - every[None]).max(axis=-1) <= 9.0
    k = int(np.argmax(like.sum(axis=1)))
    return {"white": white, "painted": painted, "crossed": sum(_halves(g, xy)[:2]) >= CROSSED,
            "colour": np.median(every[like[k]], axis=0), "even": float(like[k].mean()), "beyond": beyond}


def _hue(b: dict[str, Any]) -> float:
    """How blue the paint of a bay is as the photo has it, whatever its road is like."""
    return float(b["colour"][2] - b["colour"][0])


def _row_of(t: coloured.Tones, first: dict[str, Any], taken: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The bays that stand beside a sure one or at its ends, and beside those: of its size, on ground of its blue."""
    row, k = [first], 0
    while k < len(row):
        b = row[k]
        k += 1
        ring = np.asarray(b["ring"])
        for step, shared in ((ring[1] - ring[0], ((0, 1), (3, 2))), (ring[0] - ring[1], ((1, 0), (2, 3))),
                             (ring[3] - ring[0], ((0, 3), (1, 2))), (ring[0] - ring[3], ((3, 0), (2, 1)))):
            rough = ring + step
            shape = Polygon(rough)
            if any(_over(shape, Polygon(o["ring"])) for o in taken + row):
                continue
            at = t.cell(rough)
            (j0, i0), (j1, i1) = np.floor(at.min(axis=0)).astype(int) - 15, np.ceil(at.max(axis=0)).astype(int) + 16
            if min(i1, j1) < 20 or i0 > t.blue.shape[0] - 20 or j0 > t.blue.shape[1] - 20:
                continue
            g = _Ground(t, (i0, j0, i1, j1), b["ground"].blue, b["ground"].beside)
            xy = _settled(g, g.cell(rough), 6.0)
            if _fits(xy, Polygon(g.cell(rough))) is not None:
                for mine, its in shared:  # one line between the two
                    if np.hypot(*(xy[mine] - g.cell(ring[its]))) <= SHARED_M / CELL_M:
                        xy[mine] = g.cell(ring[its])
                new = {"worth": _worth_at(g, xy), "ring": g.world(xy), "ground": g, "by": "row", **shown(g, xy)}
                if new["worth"] >= FIT_MIN and _alike_paint(new, b) \
                        and not any(_over(Polygon(new["ring"]), Polygon(o["ring"])) for o in taken + row):
                    row.append(new)
                    continue
            if _around_a_car(t, rough, shared, b):
                xy = g.cell(rough)
                row.append({"worth": _worth_at(g, xy), "ring": rough, "ground": g, "by": "row", **shown(g, xy),
                            "colour": b["colour"], "paint": b["paint"]})
    return row[1:]


def _around_a_car(t: coloured.Tones, rough: np.ndarray, shared: Any, b: dict[str, Any]) -> bool:
    """Is the ground beside a bay painted as that bay is, though a car hides most of it? Strips of it have the colours
    of the paint, and the ground beyond its flanks has not: in the shade a road can be of nearly the same blue."""
    if "paint" not in b:
        b["paint"] = _paint_of(t, Polygon(b["ring"]))
    (p, q), (r, s) = shared  # the corners of one flank, and of the other
    u = (rough[r] - rough[p]) / np.hypot(*(rough[r] - rough[p]))
    near, far = FLANK_M
    beyond = [Polygon([rough[i] - near * u, rough[j] - near * u, rough[j] - far * u, rough[i] - far * u])
              for i, j, u in ((p, q, u), (r, s, -u))]
    return (_has(t, Polygon(rough).difference(Polygon(b["ring"]).buffer(STRIPS_M)), b["paint"]) >= STRIPS
            and max(_has(t, g, b["paint"]) for g in beyond) <= FLANK_HAS)


def _cells(t: coloured.Tones, shape: Any) -> tuple[np.ndarray, np.ndarray]:
    """The three channels of the cells in a shape, and how much bluer than the road they are."""
    at = t.cell(np.asarray(shape.exterior.coords))
    lo, hi = np.maximum(np.floor(at.min(axis=0)).astype(int), 0), np.ceil(at.max(axis=0)).astype(int) + 1
    x, y = np.meshgrid(np.arange(lo[0], min(hi[0], t.blue.shape[1])), np.arange(lo[1], min(hi[1], t.blue.shape[0])))
    on = shapely.contains_xy(Polygon(at), x, y)
    return np.stack([a[y[on], x[on]] for a in t.light], axis=-1), t.blue[y[on], x[on]]


def _paint_of(t: coloured.Tones, shape: Any) -> list[np.ndarray]:
    """The colours the paint of a bay has, the one of most of it first: in the sun it is another than in the shade."""
    cells, blue = _cells(t, shape.buffer(-0.25))
    left, out = np.arange(len(cells)), []
    while len(left) and len(left) >= TONE_SHARE * len(cells):
        some = left[::max(1, len(left) // 250)]
        like = np.abs(cells[some][:, None] - cells[left][None]).max(axis=-1) <= TONE_NEAR
        own = like[int(np.argmax(like.sum(axis=1)))]
        if own.sum() < TONE_SHARE * len(cells):
            break
        if np.median(blue[left[own]]) >= TONE_BLUE:
            out.append(np.median(cells[left[own]], axis=0))
        left = left[~own]
    return out


def _has(t: coloured.Tones, ground: Any, paint: list[np.ndarray]) -> float:
    """The share of a ground that has one of the colours of a bay's paint. The sky in the windows and on the roof of a
    car is blue as well, but hardly ever of quite that colour."""
    ground = max(getattr(ground, "geoms", [ground]), key=lambda g: g.area)
    cells, _ = _cells(t, ground)
    if not paint or not len(cells):
        return 0.0
    return float(np.any([np.abs(cells - c).max(axis=-1) <= TONE_NEAR for c in paint], axis=0).mean())


def _alike_paint(new: dict[str, Any], b: dict[str, Any]) -> bool:
    """Is the ground of a bay painted with the blue of the one beside it?"""
    return (abs(_hue(new) - _hue(b)) <= max(HUE_OFF, HUE_SHARE * _hue(b))
            and abs(new["colour"][1] - b["colour"][1]) <= LIGHT_OFF)


def find(t: coloured.Tones, places: list[dict[str, Any]], wheelchairs: list[tuple[Any, float]]) -> list[dict[str, Any]]:
    """The blue bays: [{"ring": the corners, "worth", "white", "painted", "crossed", "by": "wheelchair" | "cross" |
    "row", "wheelchairs": which of those given stand on it}]. `places` is regions' list, `wheelchairs` [(the middle,
    the course in degrees from east)]."""
    out: list[dict[str, Any]] = []
    sure = []
    for at, course in wheelchairs:
        b = bay_about(t, at, course)
        if b is None:
            continue
        b.update(shown(b["ground"], b["ground"].cell(b["ring"])), by="wheelchair")
        seen = sum(w >= WHITE_SIDE or p >= PAINTED_SIDE for w, p in zip(b["white"], b["painted"]))
        if b["worth"] >= FIT_MIN and _hue(b) >= HUE_MIN and seen >= 3:
            sure.append(b)
    free = lambda b: not any(_over(Polygon(b["ring"]), Polygon(o["ring"])) for o in out)  # noqa: E731
    for b in sorted(sure, key=lambda b: -b["worth"]):
        if free(b):
            out.append(b)
    for b in list(out):
        out.extend(_row_of(t, b, [o for o in out if o is not b]))
    for region in places:
        for b in bays_in(t, region):
            if b["worth"] < CROSS_WORTH or not free(b) \
                    or sum(_halves(b["ground"], b["ground"].cell(b["ring"]), blue=True)[:3]) < CROSS_SURE:
                continue
            b.update(shown(b["ground"], b["ground"].cell(b["ring"])), by="cross")
            out.append(b)
            out.extend(_row_of(t, b, [o for o in out if o is not b]))
    for b in out:
        shape = Polygon(b["ring"])
        b["wheelchairs"] = [k for k, (at, _) in enumerate(wheelchairs) if shape.contains(Point(at))]
    return out


# --------------------------------------------------------------------------------------------- as lanes.json has them


def _allowed(photo: Any, t: coloured.Tones, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
             mapped: list[dict[str, Any]]) -> np.ndarray:
    """Where bays are looked for: beside the streets and in the car parks the map has, not on roofs."""
    beside = [LineString(np.asarray(r["line"])[:, :2]).buffer(BESIDE_STREET_M + float(r["width_m"]) / 2) for r in roads
              if r.get("level", "road") == "road" and r.get("brunnel") != "tunnel" and len(r["line"]) >= 2]
    parks = [Polygon(a["ring"]).buffer(PARK_M) for a in mapped]
    roofs = [Polygon(b["footprint"]).buffer(ROOF_M) for b in buildings if len(b["footprint"]) >= 3]
    return t.mask(beside + parks) & ~t.mask(roofs + list(photo.coarse))


def _wheelchairs(photo: Any, surface: np.ndarray, road: np.ndarray, places: list[dict[str, Any]],
                 signs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The wheelchairs on blue ground that are not among the `signs` read before. In the brightest channel, which the
    other signs are read in, white hardly stands out from a light blue; in the red one that blue is dark."""
    if not places:
        return []
    red = photo.rgb[..., 0].astype(np.int16)
    contrast = np.clip(red - lane_trace.surface_of(red, photo.pixel), 0, lane_trace.CONTRAST_MAX).astype(np.uint8)
    looked = LD._mask([Polygon(r["hull"]).buffer(PLACE_M) for r in places], (0, 0, photo.w, photo.h), photo.to_px)
    taken = [symbols.shape_of(s["shape"]).convex_hull for s in signs]
    return pictograms.find(contrast, surface, road, looked, photo, taken, ("P-24",), WHEELCHAIR_LEAST,
                           sum(s["id"].startswith("symbol-") for s in signs))


def _rows(found: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The bays that stand side by side or end to end, together."""
    left, out = list(found), []
    while left:
        row, k = [left.pop(0)], 0
        while k < len(row):
            near = Polygon(row[k]["ring"]).buffer(SHARED_M)
            row += [b for b in left if near.intersection(Polygon(b["ring"])).area >= SHARED_M]
            left = [b for b in left if not any(b is o for o in row)]
            k += 1
        out.append(row)
    return out


def _covered(b: dict[str, Any], shape: Any) -> bool:
    """Does a car stand on this ground of a bay? Then little of it is blue, or most of it is far darker (the car's
    shadow) or brighter."""
    g = b["ground"]
    c = g.cell(np.asarray(shape.exterior.coords))
    x, y = np.meshgrid(*(np.arange(np.floor(c[:, k].min()), np.ceil(c[:, k].max()) + 1) for k in (0, 1)))
    within = shapely.contains_xy(Polygon(c), x, y)
    at = np.array([y[within], x[within]])
    blue = ndimage.map_coordinates(coloured.closed(g.q >= 0.5, 3.0).astype(np.float32), at, order=0)
    light = ndimage.map_coordinates(g.t.light[1], at + np.array([[g.i0], [g.j0]]), order=0, mode="nearest")
    return bool(blue.mean() < SEEN or (np.abs(light - b["colour"][1]) > CAR_LIGHT).mean() > 0.5)


def _wheelchair_under(b: dict[str, Any], row: list[dict[str, Any]], chairs: list[dict[str, Any]]
                      ) -> dict[str, Any] | None:
    """The wheelchair a car hides: where the nearest bay beside it has its own. In a bay at the end of another it may
    stand the other way round."""
    ring = np.asarray(b["ring"])
    away = [(np.mean(o["ring"], axis=0) - ring.mean(axis=0), o) for o in row if o["wheelchairs"]]
    beside = [(float(np.hypot(*d)), o) for d, o in away
              if abs(d @ np.asarray(chairs[o["wheelchairs"][0]]["direction"])) <= BESIDE * np.hypot(*d)]
    if not beside:
        return None
    _, o = min(beside, key=lambda x: x[0])
    its, own = np.asarray(o["ring"]), chairs[o["wheelchairs"][0]]
    at = np.linalg.solve(np.column_stack([its[1] - its[0], its[3] - its[0]]), np.asarray(own["centre"]) - its[0])
    step = ring[0] + at @ (ring[[1, 3]] - ring[0]) - own["centre"]
    if not _covered(b, shapely.affinity.translate(symbols.shape_of(own["shape"]).convex_hull, *step)):
        return None
    return {**own, "centre": np.round(np.asarray(own["centre"]) + step, 3).tolist(), "guessed": True, "traced": False,
            "shape": [[np.round(np.asarray(r) + step, 3).tolist() for r in rings] for rings in own["shape"]]}


def _lines_of(row: list[dict[str, Any]]) -> list[tuple[np.ndarray, str, bool]]:
    """[(two ends, part, guessed)]: the lines of a row of blue bays. A side is drawn where it is white, not where the
    blue simply ends; one a car hides is guessed where the bay has two others. What two bays share is drawn once."""
    lines = []
    for b in row:
        ring, white = np.asarray(b["ring"]), [w >= WHITE_SIDE for w in b["white"]]
        for k in range(4):
            hidden = not white[k] and b["painted"][k] < HIDDEN and sum(white) >= 2
            if white[k] or hidden:
                lines.append((ring[[k, (k + 1) % 4]], "side" if k % 2 else "along", hidden))
        # a car stands on the cross that all the others have
        under = not b["crossed"] and any(o["crossed"] for o in row) \
            and all(o["crossed"] or _covered(o, Polygon(o["ring"])) for o in row)
        if b["crossed"] or under:
            lines += [(ring[[i, j]], "cross", under) for i, j in ((0, 2), (1, 3))]
    out: list[tuple[np.ndarray, str, bool]] = []
    for pts, part, guessed in sorted(lines, key=lambda x: x[2]):
        if part == "cross" or not any(parking.one_line(pts, o) for o, p, _ in out if p != "cross"):
            out.append((pts, part, guessed))
    return out


def read(photo: Any, read_before: dict[str, Any], roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
         mapped: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """The blue bays of a site as lanes.json holds them: {"parking": a row of them an entry, "coloured": the ground of
    each row, "symbols": the wheelchairs on them that were not read before, one under a car guessed}. `read_before` is
    lane_trace.read_paint's reading, `mapped` parking.areas_of's list."""
    t, signs = read_before["tones"], read_before["symbols"]
    places = regions(t, _allowed(photo, t, roads, buildings, mapped))
    new = _wheelchairs(photo, read_before["surface"], read_before["road"], places, signs)
    chairs = [s for s in signs if s["sign"] == "P-24"] + new
    found = find(t, places, [(s["centre"], 90.0 - s["bearing_deg"]) for s in chairs])
    frame = box(photo.e0, photo.n0, photo.e1, photo.n1)
    out: dict[str, list[dict[str, Any]]] = {"parking": [], "coloured": [], "symbols": new}
    count = sum(s["id"].startswith("symbol-") for s in signs + new)
    for row in _rows(found):
        for b in row:
            under = None if b["wheelchairs"] else _wheelchair_under(b, row, chairs)
            if under is not None:
                out["symbols"].append({**under, "id": f"symbol-{count}"})
                count += 1
        ground = shapely.union_all([Polygon(b["ring"]) for b in row]).buffer(MEET_M, join_style="mitre")
        ground = shapely.set_precision(ground.buffer(-MEET_M, join_style="mitre"), 0.001).intersection(frame)
        middle, reserved = np.mean([np.mean(b["ring"], axis=0) for b in row], axis=0), sum(b["crossed"] for b in row)
        name = f"{middle[0]:.0f}-{middle[1]:.0f}"
        out["parking"].append({
            "id": f"bays-blue-{name}", "sign": "P-20" if reserved == len(row) else "P-18", "source": "orthophoto",
            "guessed": False, "bays": len(row), **({"reserved": reserved} if reserved else {}), "for": ["disabled"],
            "lines": parking.lines_in(_lines_of(row), frame)})
        out["coloured"].append({
            "id": f"blue-{name}", "colour": "blue", "of": "bays", "outline": symbols.rings_of(ground),
            "area_m2": round(ground.area, 1), "source": "orthophoto", "guessed": False, "traced": True})
    return out
