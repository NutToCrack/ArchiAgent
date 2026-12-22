"""Rows of parking bays (P-18, P-20) in one piece of an orthophoto.

A row of bays is three or more straight lines of one direction, evenly spaced as far apart as bays are wide. Bay lines
are thin, worn and half hidden by the cars that stand on them, so a line is not looked for on its own: the ground is
turned to the lines' direction, brightness is averaged along the lines, and what is looked for is the whole comb.

- **Directions**: those in which much of the ground lies on lines with others beside them, a bay's width off.
- **Combs**: at every place of a first line the best four evenly spaced lines from it on, the bays square to the row or
  aslant. From the comb the row is followed both ways, each next line looked for where the last ones say it should be.
- A line the photo hides between two it shows (a car, a tree) is still the row's, and guessed; where the ground plainly
  lies bare, none is drawn.
- What is painted along the row (its back, the spine between two rows, their front), the short ticks at the bays' open
  ends and the crosses of reserved bays are read off the row once it is found.

What else keeps such a rhythm: the light between parked cars, rows of trees, solar panels, stacked goods. `mark` tells
them from paint, fitted on rows judged by eye.

Left out: bays marked by pavers darker than the ground, which look like the strips of shadow between cars; and single
bays, which have no rhythm.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from shapely.geometry import MultiPoint, Point, Polygon

from .turned import COARSE_M, SAMPLE_M, SIDE_M, Frame, Ground, contrast_along, course_of, mean_known, off, polygons

ACROSS_DEG = 36.0  # beside a street only lines at least this far off its course: along it run its lane lines
OPEN_M = 5.0  # a car park's edge this long gives the bays along it a direction

# the directions lines run in
SCAN_DEG = 4  # directions tried,
SCAN_M = 2.5  # lines averaged over this length for it,
SCAN_ROWS = 2  # on every other row of samples
SCAN_ABOVE = 1.6  # a direction stands out from this many times the median one on
SCAN_MOST = 20.0  # and a few bright lines weigh no more than many worn ones: none counts as brighter than this
DIRECTIONS = 4

# a row
APART_M = (2.2, 3.8)  # bay to bay along the row: 2.3 m for a car, 3.6 for a disabled person's, more where aslant
APART_STEP_M = 0.1
CORE_M = 4.0  # brightness is averaged over this much of a line to find it: less than any bay is long
ALONG_M, ACROSS_M = 0.5, 0.1  # the grid the comb is moved over
TEETH = 4  # evenly spaced lines that start a row
SEED = 2.5  # the least score of such a comb
SEEN = (2.0, 0.35)  # a line of a row is seen from this contrast on, and this share of the row's own
HIDDEN_RUN = 4  # so many lines hidden one after another end a row, and so many missing from bare ground
BARE_RUN = 2
LONE = 4  # one line seen at the end of a row, so many places past the last one, is there by chance
BARE = (18.0, 0.6)  # bare: brightness within the first of the row's own ground, over the second share of the line
UNEVEN = 0.15  # cars stand beyond the ends of its lines where this share of the ground there is off its own median
COURSE = ((0.16, 0.02), (0.02, 0.005), (0.005, 0.001))  # slopes tried for a row's course: so far to both sides, in
COURSE_BETTER = 1.02  # such steps; and by how much the best must be better than the one it was found with
COURSE_FINE = 0.06  # a line along the row, where there is one, makes its course exact within this
LEAN_DEG = 8.0  # a row's lines run this far off the direction it was found in, at most
REACH_M = 8.0  # a line is followed this far beyond its core: two bays end to end,
GAP_M = 0.8  # and over holes this long
ROW_REACH_M = 40.0  # a row is followed this far beyond the piece of ground it was found in
SEEN_SHARE = 0.5  # and so many of a row's lines are seen
BETWEEN = 0.6  # nothing in most of its bays is this strong against its lines
MARK_FIRST = 0.7  # a row as first found, in the frame of its piece of ground, may miss the mark by this much
OVER = 0.3  # of two rows that share more ground than this, the weaker is the other one read again,
INTERLOCKED = (20.0, 10.0, 0.6)  # unless their lines run the first many degrees apart and the rows themselves side by
# side within the second: the bays of a herringbone reach into one another, up to the third share of their ground
DEPTH_M = 4.5  # no line between two bays is shorter than this: what cars hide of it is guessed,
SHORT_M = 0.3  # from this much on
SNAP_M = 0.65  # a line that ends this near the back of its row ends there
TWO_ROWS_M = 8.5  # lines this long part two rows of bays that stand back to back,
TWO_SIDES_M = 3.5  # and so do shorter ones, if this much is seen of them on both sides of a line along the row

# what is painted along a row and in its bays, against the contrast of the row's own lines
BACK = (0.5, 0.6)  # a line along the row: this much contrast, over this share of the bays
TICK = 0.45
TICK_M = 0.30  # a bay line's tick reaches this far to either side of it
CROSS = (0.4, 0.6)  # both diagonals of a reserved bay: this much contrast, over this share of their length,
CROSS_M = 0.5  # their ends within this of the ends of the row's lines


# --------------------------------------------------------------------------------------------- directions


def _edges(shape: Any, least: float = OPEN_M) -> list[float]:
    """The directions of a shape's long edges."""
    out = []
    for p in polygons(shape):
        c = np.asarray(p.simplify(0.5).exterior.coords)[:, :2]
        out += [course_of(a, b) for a, b in zip(c[:-1], c[1:]) if np.hypot(*(b - a)) >= least]
    return out


def _lined(g: Ground, shape: Any, deg: float) -> float:
    """How much of the ground lies on straight lines of one direction with others beside them on both sides, as far off
    as bays are wide. Those neighbours tell the lines of bays from a kerb, which is longer and stronger."""
    f = Frame(shape, deg, COARSE_M)
    m, o = f.matrix(g, g.k)
    y, x = np.arange(0, f.h, SCAN_ROWS, dtype=np.float32)[:, None], np.arange(f.w, dtype=np.float32)[None]
    i = (m[0, 0] * y + m[0, 1] * x + (o[0] + 0.5)).astype(np.int32)
    j = (m[1, 0] * y + m[1, 1] * x + (o[1] + 0.5)).astype(np.int32)
    h, w = g.coarse.shape
    ok = (i >= 0) & (j >= 0) & (i < h) & (j < w)
    at = np.clip(i, 0, h - 1) * w + np.clip(j, 0, w - 1)
    ok &= g.coarse_hidden.ravel()[at] < 0.3
    every = 3  # a length of line starts on every third row read
    n = round(SCAN_M / COARSE_M / SCAN_ROWS) // every * every
    if ok.shape[0] <= n + every or not ok.any():
        return 0.0
    light = g.coarse.ravel()[at]
    mean = float(light[ok].mean())
    light = np.where(ok, np.clip(light, mean - 70, mean + 70), 0.0)  # a white van is no more than a bright line
    total, count = (np.cumsum(a, axis=0, dtype=np.float64)[::every] for a in (light, ok))
    total, count = total[n // every:] - total[:-(n // every)], count[n // every:] - count[:-(n // every)]
    line = np.where(count > 0.8 * n, total / np.maximum(count, 1), np.nan).astype(np.float32)
    left, right = (line[:, :-8] + line[:, 1:-7]) / 2, (line[:, 8:] + line[:, 7:-1]) / 2
    with np.errstate(invalid="ignore"):
        above = line[:, 4:-4] - np.maximum(left, right)
    above = np.where(np.isfinite(above), above, 0.0).astype(np.float32)
    a, b = round(APART_M[0] / COARSE_M), round(APART_M[1] / COARSE_M)
    c = (a + b) // 2
    if above.shape[1] <= 2 * b:
        return 0.0
    near = ndimage.maximum_filter(above, size=(2 * round(2.4 / (COARSE_M * SCAN_ROWS * every)) + 1, b - a + 1))
    both = np.minimum(above[:, c:-c], np.minimum(near[:, 2 * c:], near[:, :-2 * c]))
    return float(np.sum(np.clip(both - 2.5, 0, SCAN_MOST) ** 2)) / max(1.0, float((count > 0.8 * n).sum()))


def _directions(g: Ground, shape: Any, street: float | None = None) -> list[float]:
    """The directions bay lines may run in on a piece of ground: those that stand out in the scan, the strongest first,
    and in a mapped car park the ones square to its long edges too. Beside a street (whose course is `street`) only
    those that lie across it. They are good to a few degrees; _trace_out finds the exact one from the row's lines."""
    tried = [d for d in range(0, 180, SCAN_DEG) if street is None or off(d, street) >= ACROSS_DEG]
    got = {d: _lined(g, shape, d) for d in tried}
    floor = SCAN_ABOVE * float(np.median(list(got.values()))) + 1e-6
    tops = [d for d, s in got.items()
            if s > floor and s >= max(got.get((d + k) % 180, 0.0) for k in (-SCAN_DEG, SCAN_DEG))]
    tops = sorted(tops, key=lambda d: -got[d])[:DIRECTIONS]
    out = [float(max((d + k for k in (-2, -1, 0, 1, 2)), key=lambda a: _lined(g, shape, a)) % 180) for d in tops]
    if street is None:
        for d in _edges(shape):
            if all(off(d + 90, k) > 4 for k in out):
                out.append((d + 90) % 180)
    return out


# --------------------------------------------------------------------------------------------- rows


def _ridge(light: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """How much brighter each sample is than the ground on both its sides, across the frame."""
    f = ndimage.uniform_filter1d(light, round(0.25 / SAMPLE_M), axis=0)
    own = ndimage.uniform_filter1d(f, round(0.15 / SAMPLE_M), axis=1)
    side = ndimage.uniform_filter1d(f, round(0.20 / SAMPLE_M), axis=1)
    k = round(SIDE_M / SAMPLE_M)
    e = np.clip(own - np.maximum(np.roll(side, k, 1), np.roll(side, -k, 1)), -15, 40)
    e[ndimage.maximum_filter1d(bad.astype(np.uint8), 2 * k + 1, axis=1) > 0] = 0
    e[:, :k + 3] = 0
    e[:, -k - 3:] = 0
    return e


def _cores(ridge: np.ndarray) -> np.ndarray:
    """The ridge averaged over CORE_M along the lines, from every ALONG_M on."""
    n, step = round(CORE_M / SAMPLE_M), round(ALONG_M / SAMPLE_M)
    total = np.cumsum(np.vstack([np.zeros((1, ridge.shape[1]), np.float32), ridge]), axis=0, dtype=np.float32)
    i = np.arange(0, max(1, ridge.shape[0] - n), step)
    return (total[np.minimum(i + n, ridge.shape[0])] - total[i]) / n


def _combs(cores: np.ndarray, slopes: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every place of a first line the best comb of TEETH lines from it on: (score, distance apart, slope). The
    score joins the lines' own contrast and how far it lies above the strongest line between them. The slope is how
    far along its lines a row moves from one line to the next, for bays aslant."""
    wide = cores.shape[1] // 2 * 2
    e = ndimage.maximum_filter1d(np.maximum(cores[:, :wide:2], cores[:, 1:wide:2]), 3, axis=1)
    h, w = e.shape
    best, apart, slope = (np.zeros((h, w), np.float32) for _ in range(3))
    near = round(0.35 / ACROSS_M)
    for s in slopes:
        for p in np.arange(APART_M[0], APART_M[1] + 0.001, APART_STEP_M):
            total, least = np.zeros((h, w), np.float32), np.full((h, w), 99.0, np.float32)
            for k in range(TEETH):
                dx, dy = round(k * p / ACROSS_M), round(k * p * s / ALONG_M)
                tooth = np.zeros((h, w), np.float32)
                if dx < w and abs(dy) < h:
                    tooth[max(0, -dy):h - max(0, dy), :w - dx] = e[max(0, dy):h + min(0, dy), dx:]
                total += tooth
                least = np.minimum(least, tooth)
            total /= TEETH
            size = round(p / 2 / ACROSS_M) - near + 1  # from `near` a line to halfway to the next
            top, c = ndimage.maximum_filter1d(total, size, axis=1), near + size // 2
            before, after = np.zeros_like(total), np.zeros_like(total)
            before[:, c:], after[:, :-c] = top[:, :-c], top[:, c:]
            above = total - np.maximum(before, after)
            score = np.where((least > 0.25 * total) & (above > 0), np.sqrt(np.maximum(total * above, 0)), 0)
            up = score > best
            best[up], apart[up], slope[up] = score[up], p, s
    return best, apart, slope


@dataclass
class Row:
    """Evenly spaced lines in a turned frame. Line k stands at x[k], from y(x[k]) + a to y(x[k]) + b, where
    y(x) = y0 + slope * (x - x0) is the row's own course. The rest is what mark() judges it by."""
    frame: Frame
    x: np.ndarray
    state: list[str]  # of each line: "seen", "hidden" (a car, a tree over it) or "open" (bare ground, no line)
    x0: float
    y0: float
    slope: float
    a: float
    b: float
    apart: float
    strength: float  # the lines' median contrast
    fill: float  # the share of a line's length that shows it
    clean: float  # the share where the ground is alike on both sides and the line brighter than it
    between: float  # the contrast of the strongest line in a bay, in the median one,
    folded: float  # and of the strongest with all the bays laid over one another
    uneven: float  # metres the lines stand off their even places
    low: float = 0.0  # metres the lines go on unseen before a,
    high: float = 0.0  # and after b
    along: tuple[float, ...] = ()  # where along its lines others run the whole row long: its back, its front, a spine
    ticks: tuple[float, ...] = ()  # where the lines carry the short strokes of a bay's open end
    crossed: tuple[tuple[int, float, float], ...] = ()  # the bays with a cross (P-20): (first line, its ends along it)

    @property
    def seen(self) -> np.ndarray:
        return np.array([s == "seen" for s in self.state])

    @property
    def length(self) -> float:
        return self.b - self.a

    @property
    def course(self) -> float:
        """The direction the row runs in, in degrees."""
        return course_of((0.0, 0.0), self.frame.u + self.slope * self.frame.v)

    def y(self, x: Any) -> Any:
        return self.y0 + self.slope * (x - self.x0)

    @property
    def worth(self) -> float:
        return float(self.seen.sum() * self.strength * self.fill)

    def lines(self) -> np.ndarray:
        """Both ends of every line in the world, (n, 2, 2)."""
        y = self.y(self.x)
        return np.stack([self.frame.world(self.x, y + self.a), self.frame.world(self.x, y + self.b)], axis=1)

    def hull(self) -> Any:
        return MultiPoint(self.lines().reshape(-1, 2)).convex_hull


def mark(row: Row) -> float:
    """How much a row looks like the lines of bays: above 0 more real than not, as fitted on 146 rows judged by eye in
    twelve towns, 84 of them real. What it has to tell apart is the strip of light between a parked car and the next
    one's shadow (one side dark), rows of trees and piles of material (uneven, with as much between the lines)."""
    n = int(row.seen.sum())
    return float(-4.2 + 3.7 * row.fill + 2.1 * row.clean - 10.0 * row.uneven
                 - 2.2 * np.clip(row.between / max(row.strength, 1.0), -0.2, 0.6) + 2.0 * min(n, 8) / 8)


def fits(row: Row) -> bool:
    """What every row of bays has: bare ground between its lines (a roof of solar panels has more lines there), lines
    of some length, and three of them seen, or half of them in a long one."""
    bare = row.folded <= 0.2 * row.strength + 0.5 and row.between <= BETWEEN * row.strength + 0.5
    return bare and row.length >= 2.4 and int(row.seen.sum()) >= max(3, SEEN_SHARE * len(row.x))


def even(row: Row) -> bool:
    """Does the row show that its lines are evenly spaced? Three do so only side by side: with a line missing among
    them, the edges of a few parked cars fit as well."""
    seen = np.flatnonzero(row.seen)
    return len(seen) > 3 or len(seen) == 3 and seen[-1] - seen[0] == 2


def _peak(cores: np.ndarray, j: int, x: float, reach: float) -> tuple[float, float]:
    """The strongest line within `reach` of x: (its place, its contrast)."""
    a, b = max(0, round((x - reach) / SAMPLE_M)), min(cores.shape[1], round((x + reach) / SAMPLE_M) + 1)
    if b <= a:
        return x, 0.0
    i = a + int(np.argmax(cores[j, a:b]))
    return i * SAMPLE_M, float(cores[j, i])


def _strip_of(light: np.ndarray, bad: np.ndarray, x: float, rows: tuple[int, int], lo: float, hi: float) -> np.ndarray:
    """The brightness from lo to hi metres beside a line, where there is any to read."""
    a, b = max(0, round((x + lo) / SAMPLE_M)), min(light.shape[1], round((x + hi) / SAMPLE_M) + 1)
    i0, i1 = max(0, rows[0]), min(light.shape[0], rows[1])
    return light[i0:i1, a:b][~bad[i0:i1, a:b]] if a < b and i0 < i1 else np.zeros(0)


def _follow(cores: np.ndarray, light: np.ndarray, bad: np.ndarray, j0: int, x0: float, apart: float, slope: float
            ) -> tuple[np.ndarray, list[str]] | None:
    """The lines of a row from the first line of a comb on, both ways: (their places, their states). Each next line is
    looked for where the last six say it should stand."""
    h, w = cores.shape
    n, step = round(CORE_M / SAMPLE_M), round(ALONG_M / SAMPLE_M)

    def at(x: float) -> int:
        return int(round(j0 + slope * (x - x0) / ALONG_M))

    def rows(x: float) -> tuple[int, int]:
        return at(x) * step, at(x) * step + n

    places = [(k, x0 + k * apart) for k in range(TEETH)]
    comb = {k: _peak(cores, at(x), x, 0.2) for k, x in places if 0 <= at(x) < h}
    least = max(SEEN[0], SEEN[1] * float(np.median([v for _, v in comb.values()]))) if comb else 0.0
    sure = [x for x, v in comb.values() if v >= least]
    if len(sure) < 2:
        return None
    beside = [_strip_of(light, bad, x, rows(x), lo, hi) for x in sure for lo, hi in ((-0.6, -0.3), (0.3, 0.6))]
    beside = [float(np.median(v)) for v in beside if len(v) > 50]
    ground = float(np.median(beside)) if beside else 0.0
    full = n * (2 * round(0.25 / SAMPLE_M) + 1)

    def state(x: float, contrast: float) -> str:
        if contrast >= least:
            return "seen"
        alike = np.abs(_strip_of(light, bad, x, rows(x), -0.25, 0.25) - ground) <= BARE[0]
        return "open" if alike.sum() >= BARE[1] * full else "hidden"

    row = {k: (x, state(x, v)) for k, (x, v) in comb.items()}
    for way in (1, -1):
        missing = bare = 0
        while missing < HIDDEN_RUN and bare < BARE_RUN:
            known = sorted(k for k, (_, s) in row.items() if s == "seen")
            near = known[-6:] if way > 0 else known[:6]
            if len(near) < 2:
                break
            k = (max(row) if way > 0 else min(row)) + way
            pace, start = np.polyfit(near, [row[t][0] for t in near], 1)
            x = float(np.clip(pace, APART_M[0] - 0.1, APART_M[1] + 0.1)) * k + float(start)
            if not (0 <= x < w * SAMPLE_M and 0 <= at(x) < h):
                break
            place, contrast = _peak(cores, at(x), x, 0.25)
            x = place if contrast >= least else x
            s = state(x, contrast)
            row[k] = (x, s)
            missing, bare = (0, 0) if s == "seen" else (missing + 1, bare + (s == "open"))
        known = [k for k, (_, s) in row.items() if s == "seen"]
        row = {k: v for k, v in row.items() if min(known) <= k <= max(known)}
    known = sorted(k for k, (_, s) in row.items() if s == "seen")
    while len(known) > 3 and known[-1] - known[-2] >= LONE:
        known.pop()
    while len(known) > 3 and known[1] - known[0] >= LONE:
        known.pop(0)
    keys = [k for k in sorted(row) if known[0] <= k <= known[-1]]
    return np.array([row[k][0] for k in keys]), [row[k][1] for k in keys]


def _measure(f: Frame, light: np.ndarray, ridge: np.ndarray, bad: np.ndarray, x: np.ndarray, state: list[str],
             x0: float, y0: float, slope: float) -> Row | None:
    """The row's lines from end to end, and what tells painted lines from the edges of cars, roofs and branches."""
    seen = np.array([s == "seen" for s in state])
    if seen.sum() < 3:
        return None
    m, c, (h, w) = round(REACH_M / SAMPLE_M), round(CORE_M / SAMPLE_M), ridge.shape
    r = ndimage.uniform_filter1d(ridge, 3, axis=1)
    top = np.round((y0 + slope * (x - x0)) / SAMPLE_M).astype(int)
    col = np.clip(np.round(x / SAMPLE_M).astype(int), 0, w - 1)
    rows = top[:, None] + np.arange(-m, c + m)[None]
    ok, rows = (rows >= 0) & (rows < h), np.clip(rows, 0, h - 1)
    along = np.where(ok & ~bad[rows, col[:, None]], r[rows, col[:, None]], np.nan)
    # the ends the lines share, from their mean contrast at each place along them
    known = np.isfinite(along[seen])
    mean = np.where(known, np.clip(np.nan_to_num(along[seen]), -5, 30), 0).sum(axis=0)
    mean = mean / np.maximum(known.sum(axis=0), 1)
    mean = ndimage.uniform_filter1d(mean, round(0.4 / SAMPLE_M))
    half = 0.5 * float(np.median(mean[m:m + c]))
    if half <= 0:
        return None
    on = ndimage.binary_closing(np.pad(mean > half, 30), np.ones(round(GAP_M / SAMPLE_M) + 1))[30:-30]
    runs, _ = ndimage.label(on)
    core = np.bincount(runs[m:m + c])
    core[0] = 0
    if core.max() == 0:
        return None
    run = np.flatnonzero(runs == int(np.argmax(core)))
    a, b = int(run[0]), int(run[-1]) + 1
    if b - a < round(1.0 / SAMPLE_M):
        return None
    own = along[:, a:b]
    known = np.isfinite(own)
    own = np.where(known, own, 0)
    contrast = own.sum(axis=1) / np.maximum(known.sum(axis=1), 1)
    strength = float(np.median(contrast[seen]))
    shown = (ndimage.uniform_filter1d(own, round(0.4 / SAMPLE_M), axis=1) > 0.35 * max(strength, 1)).mean(axis=1)
    k = np.arange(len(x))
    pace = np.polyfit(k[seen], x[seen], 1)
    uneven = float(np.sqrt(np.mean((np.polyval(pace, k[seen]) - x[seen]) ** 2)))
    # what stands between the lines
    between, folded, g = [], [], round(0.35 / SAMPLE_M)
    for i in range(len(x) - 1):
        lo, hi = round(x[i] / SAMPLE_M) + g, round(x[i + 1] / SAMPLE_M) - g
        mid = round((y0 + slope * ((x[i] + x[i + 1]) / 2 - x0)) / SAMPLE_M)
        i0, i1 = max(0, mid + a - m), min(h, mid + b - m)
        if i1 - i0 < 20 or hi - lo < 4:
            continue
        bay = r[i0:i1, lo:hi].mean(axis=0)
        between.append(float(bay.max()))
        folded.append(np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(bay)), bay))
    # ground alike on both sides, and a line brighter than it
    smooth = ndimage.uniform_filter1d(light, 5, axis=0)
    five, three = ndimage.uniform_filter1d(smooth, 5, axis=1), ndimage.uniform_filter1d(smooth, 3, axis=1)
    clean, q = np.zeros(len(x)), round(0.35 / SAMPLE_M)
    for t, (i, y) in enumerate(zip(col, top)):
        i0, i1 = max(0, y + a - m), min(h, y + b - m)
        if i1 - i0 < 10 or i < q + 3 or i + q + 3 >= w:
            continue
        left, right, line = five[i0:i1, i - q], five[i0:i1, i + q], three[i0:i1, i - 1:i + 2].max(axis=1)
        clean[t] = float(((np.abs(left - right) <= 12) & (line - np.maximum(left, right) >= 2)).mean())
    return Row(frame=f, x=x, state=state, x0=x0, y0=y0, slope=slope, a=(a - m) * SAMPLE_M, b=(b - m) * SAMPLE_M,
               apart=float(pace[0]), strength=strength, fill=float(np.median(shown[seen])),
               clean=float(np.mean(clean[seen])), between=float(np.median(between)) if between else 99.0,
               folded=float(np.max(np.mean(folded, axis=0))) if folded else 99.0, uneven=uneven)


def _rows_along(g: Ground, shape: Any, deg: float, slopes: list[float], most: int = 10) -> list[Row]:
    """The rows on a piece of ground whose lines run in one direction."""
    f = Frame(shape, deg)
    light, bad = f.ground(g, shape)
    ridge = _ridge(light, bad)
    cores = _cores(ridge)
    if cores.shape[1] * SAMPLE_M < APART_M[0] * TEETH:
        return []
    score, apart, slope = _combs(cores, slopes)
    out = []
    for _ in range(most):
        j, i = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[j, i] < SEED:
            break
        x0, p, s = i * ACROSS_M, float(apart[j, i]), float(slope[j, i])
        found = _follow(cores, light, bad, int(j), x0, p, s)
        first, last = (x0, x0 + (TEETH - 1) * p) if found is None else (found[0].min(), found[0].max())
        cols = np.arange(max(0, round((first - 0.8 * TEETH * p) / ACROSS_M)),
                         min(score.shape[1], round((last + 1.2) / ACROSS_M) + 1))
        js = np.round(j + s * (cols * ACROSS_M - x0) / ALONG_M).astype(int)
        for d in range(-round(3 / ALONG_M), round(3 / ALONG_M) + 1):  # the same row is not found again
            ok = (js + d >= 0) & (js + d < score.shape[0])
            score[(js + d)[ok], cols[ok]] = 0
        row = None if found is None else _measure(f, light, ridge, bad, *found, x0, j * ALONG_M, s)
        if row is not None:
            out.append(row)
    return out


def once(rows: list[Row], worth: Callable[[Row], float]) -> list[Row]:
    """Of rows that lie over one another the one worth most."""
    keep: list[Row] = []
    hulls: list[Any] = []

    def most(a: Row, b: Row) -> float:
        side_by_side = off(a.frame.deg, b.frame.deg) >= INTERLOCKED[0] and off(a.course, b.course) <= INTERLOCKED[1]
        return INTERLOCKED[2] if side_by_side else OVER

    for row in sorted(rows, key=lambda r: -worth(r)):
        own = row.hull()
        if all(own.intersection(o).area <= most(row, k) * min(own.area, o.area) for k, o in zip(keep, hulls)):
            keep.append(row)
            hulls.append(own)
    return keep


def _find(photo: Any, shape: Any, street: float | None = None) -> list[Row]:
    """Every row on a piece of ground, as first found."""
    g = Ground(photo, shape)
    found = []
    for deg in _directions(g, shape, street):
        slopes = [0.0]
        for e in _edges(shape) if street is None else [street]:  # a row runs along its car park's edge or its street,
            s = float(np.tan(np.radians((e - deg + 180.0) % 180.0 - 90.0)))  # whichever way its bays are turned
            if abs(s) < 1.8 and all(abs(s - t) > 0.12 for t in slopes):
                slopes.append(s)
        found += _rows_along(g, shape, deg, slopes[:5])
    return once(found, lambda r: float(r.seen.sum()) * max(0.0, r.strength - max(r.folded, 0.0)))


def _lean(ridge: np.ndarray, row: Row) -> float:
    """How many degrees the row's lines are off the frame's upright: the lean at which they are brightest from end to
    end, each taken where it stands best."""
    r = ndimage.uniform_filter1d(ridge, 3, axis=1)
    x, leans = row.x[row.seen], np.arange(-LEAN_DEG, LEAN_DEG + 0.1, 0.5)
    along = np.arange(row.a, row.b, 2 * SAMPLE_M)
    aside = np.tan(np.radians(leans))[:, None] * (along - (row.a + row.b) / 2)  # (lean, place along the line)
    i = np.round((row.y(x)[:, None] + along) / SAMPLE_M).astype(int)
    j = x[:, None, None, None] + np.arange(-5, 6)[:, None] * SAMPLE_M + aside[:, None]  # (line, lean, shift, place)
    j = np.round(j / SAMPLE_M).astype(int)
    ok = (i >= 0) & (i < r.shape[0])
    light = r[np.clip(i, 0, r.shape[0] - 1)[:, None, None], np.clip(j, 0, r.shape[1] - 1)] * ok[:, None, None]
    return float(leans[int(np.argmax(light.mean(axis=3).max(axis=2).sum(axis=0)))])


def _course(ridge: np.ndarray, x: np.ndarray, at: float, y: float, slope: float) -> float:
    """The slope of a row's course at which its lines, standing at x, begin and end together: there their mean contrast
    at each place along them is the most concentrated. The course goes through y at `at`."""
    r = np.clip(ndimage.uniform_filter1d(ridge, 3, axis=1), -5, 30)
    col = np.clip(np.round(x / SAMPLE_M).astype(int), 0, r.shape[1] - 1)[:, None]
    m = round(REACH_M / SAMPLE_M)
    places = np.arange(-m, round(CORE_M / SAMPLE_M) + m)

    def together(s: float) -> float:
        i = np.round((y + s * (x - at)) / SAMPLE_M).astype(int)[:, None] + places
        light = np.where((i >= 0) & (i < r.shape[0]), r[np.clip(i, 0, r.shape[0] - 1), col], 0.0).mean(axis=0)
        return float(np.sum(np.clip(ndimage.uniform_filter1d(light, 5), 0, None) ** 2))

    best = slope
    for reach, step in COURSE:
        best = max((best + k for k in np.arange(-reach, reach + step / 2, step)), key=together)
    return best if together(best) > COURSE_BETTER * together(slope) else slope


def _trace_out(photo: Any, whole: Any, row: Row, turn: bool) -> tuple[Row, np.ndarray, np.ndarray]:
    """The row read again in a frame of its own, first to get its course and (`turn`) the direction of its lines
    right, then along its whole course on the ground it belongs to: (the row, the brightness it was read from, where
    there was none)."""
    deg, settled = row.frame.deg, False
    read = None
    for reach in (3.0, 3.0, ROW_REACH_M):
        if reach == 3.0 and settled:
            continue
        mids = row.lines().mean(axis=1)
        w = (mids[-1] - mids[0]) / np.hypot(*(mids[-1] - mids[0]))
        v = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]) * (row.length / 2 + 2.5)
        p, q = mids[0] - w * reach, mids[-1] + w * reach
        ground = Polygon([p - v, q - v, q + v, p + v]).buffer(0)
        if reach > 3.0:
            parts = polygons(ground.intersection(whole), 5.0)
            if not parts:
                break
            ground = max(parts, key=lambda s: sum(s.distance(Point(c)) < 0.5 for c in mids))
        f = Frame(ground, deg)
        light, bad = f.ground(Ground(photo, ground), ground)
        ridge = _ridge(light, bad)
        cores = _cores(ridge)
        x, y = f.local(mids)
        slope = float(np.polyfit(x, y, 1)[0])
        starts = []
        for i in range(len(x)):  # from the strongest comb among the lines known
            js = np.round((y[i] - CORE_M / 2 + slope * np.arange(TEETH) * row.apart) / ALONG_M).astype(int)
            if js.min() >= 0 and js.max() < len(cores):
                starts.append((sum(_peak(cores, js[k], x[i] + k * row.apart, 0.25)[1] for k in range(TEETH)), i, js[0]))
        if not starts:
            break
        _, i, j = max(starts)
        found = _follow(cores, light, bad, int(j), float(x[i]), row.apart, slope)
        if found is None:
            break
        seen = found[0][[s == "seen" for s in found[1]]]
        middle = float(seen.mean())
        y0 = float(j * ALONG_M + slope * (middle - x[i]))
        again = _measure(f, light, ridge, bad, *found, middle, y0, _course(ridge, seen, middle, y0, slope))
        if again is None:
            break
        row, read = again, (light, bad)
        if reach == 3.0:
            lean = _lean(ridge, again) if turn else 0.0
            deg, settled = (deg - lean) % 180, abs(lean) <= 1.0
    if read is None:
        read = row.frame.ground(Ground(photo, row.hull()), row.hull().buffer(1.0))
    return row, *read


def _halves(row: Row, light: np.ndarray, bad: np.ndarray, along: list[float]) -> list[Row]:
    """A row whose lines part two rows of bays standing back to back as those two rows, cut at the line between them
    or halfway; any other row as it is."""
    middle = (row.a + row.b) / 2
    cut = min(along, key=lambda t: abs(t - middle), default=None)
    if row.length >= TWO_ROWS_M:
        cut = cut if cut is not None and abs(cut - middle) <= 1.0 else middle
        return [_half(row, light, bad, row.a, cut), _half(row, light, bad, cut, row.b)]
    # cars on one of two rows may leave little of its lines at any one place along them, and so end them early
    before, after = (_reach(row, light, bad, cut, way) for way in (-1, 1)) if cut is not None else (0.0, 0.0)
    if min(before, after) < TWO_SIDES_M:
        return [row]
    return [_half(row, light, bad, cut - before, cut), _half(row, light, bad, cut, cut + after)]


def _reach(row: Row, light: np.ndarray, bad: np.ndarray, cut: float, way: int) -> float:
    """How far a row's lines go to one side of a line along it, by those of them that are seen there."""
    p = np.column_stack([row.x, row.y(row.x) + cut])
    n, core = round(REACH_M / 0.1), round(CORE_M / 0.1)
    c = contrast_along(light, bad, p, p + [0.0, way * REACH_M], n)
    c = c[np.nan_to_num(mean_known(c[:, :core])) >= max(SEEN[0], SEEN[1] * row.strength)]
    if len(c) < 3:
        return 0.0
    known = np.isfinite(c)
    mean = np.where(known, np.clip(np.nan_to_num(c), -5, 30), 0.0).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    mean = ndimage.uniform_filter1d(mean, round(0.4 / 0.1))
    ends = np.flatnonzero(mean < 0.5 * np.median(mean[:core]))
    return float(ends[ends >= 5][0] if (ends >= 5).any() else n) * 0.1  # not at the line along the row itself


def _half(row: Row, light: np.ndarray, bad: np.ndarray, a: float, b: float) -> Row:
    """One of two rows back to back, from a to b along their common lines, with the lines that are seen there. The other
    row may be longer: several lines past the last one seen are its own, but a single one is where a kerb ends this
    row's last bay."""
    half = replace(row, a=a, b=b)
    p, q = (np.column_stack([row.x, row.y(row.x) + t]) for t in (a, b))
    seen = np.nan_to_num(mean_known(contrast_along(light, bad, p, q, 60))) >= max(SEEN[0], SEEN[1] * row.strength)
    if not seen.any():
        return half
    state = ["seen" if o else "open" if s == "open" else "hidden" for o, s in zip(seen, row.state)]
    first, last = int(np.argmax(seen)), len(seen) - 1 - int(np.argmax(seen[::-1]))
    first, last = 0 if first == 1 else first, len(seen) - 1 if last == len(seen) - 2 else last
    return replace(half, x=row.x[first:last + 1], state=state[first:last + 1])


def _lines_along(row: Row, light: np.ndarray, bad: np.ndarray) -> tuple[Row, list[float]]:
    """Where along its lines a line runs along the whole row (the back of its bays, the spine between two rows, their
    front), and the row with its course made exact by it: at the far end of a long row a tenth of a degree is a line's
    width."""
    k = np.array([k for k in range(len(row.x) - 1) if "open" not in row.state[k:k + 2]], dtype=int)
    if len(k) < 2:
        return row, []
    step = 0.08 / max(float(np.ptp(row.x)) / 2, 2.0)
    turns = sorted(np.arange(-int(COURSE_FINE / step), int(COURSE_FINE / step) + 1) * step, key=abs)
    tried = [replace(row, slope=row.slope + t) for t in turns]
    levels = [_level_along(r, light, bad, k, 0.1, 10)[1].max() for r in tried]
    row = tried[int(np.argmax(levels))]
    offs, level = _level_along(row, light, bad, k, 0.05, 24)
    out: list[float] = []
    while level.max() > 0 and len(out) < 3:
        best = int(np.argmax(level))
        out.append(float(offs[best]))
        level[max(0, best - 14):best + 15] = 0
    return row, sorted(out)


def _level_along(row: Row, light: np.ndarray, bad: np.ndarray, k: np.ndarray, step: float, n: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(places along the row's lines, from a - 0.6 m to b + 0.6 m; how much of a line runs along the row at each): in
    the bays k, each read at n points. 0 where too few of the bays have it."""
    y, offs = row.y(row.x), np.arange(row.a - 0.6, row.b + 0.61, step)
    at = np.column_stack([np.repeat(k, len(offs)), np.tile(offs, len(k))])
    i, t = at[:, 0].astype(int), at[:, 1]
    p, q = np.column_stack([row.x[i], y[i] + t]), np.column_stack([row.x[i + 1], y[i + 1] + t])
    c = mean_known(contrast_along(light, bad, p + 0.12 * (q - p), q - 0.12 * (q - p), n)).reshape(len(k), len(offs))
    known = np.isfinite(c).sum(axis=0)
    c = np.nan_to_num(c, nan=-99.0)
    share = (c >= BACK[0] * row.strength).sum(axis=0) / np.maximum(known, 1)
    return offs, np.where((known >= max(2, 0.4 * len(k))) & (share >= BACK[1]), np.clip(c, 0, 40).sum(axis=0), 0.0)


def _ticks_at(row: Row, light: np.ndarray, bad: np.ndarray, along: list[float]) -> list[float]:
    """Which ends of the row's lines carry the short cross strokes of a bay's open end, and where they are."""
    x, out = row.x[row.seen], []
    pace = np.array([1.0, row.slope]) / np.hypot(1.0, row.slope)
    near, far = 0.10 * pace, (TICK_M - 0.02) * pace
    for end in (row.a, row.b):
        best = (0.0, end)
        for t in np.arange(end - 0.4, end + 0.41, 0.05):
            at = np.column_stack([x, row.y(x) + t])
            left, right = (mean_known(contrast_along(light, bad, at + s * near, at + s * far, 6)) for s in (-1, 1))
            both = np.minimum(left, right)
            if np.isfinite(both).sum() >= max(2, 0.4 * len(x)):
                best = max(best, (float(np.nanmedian(both)), float(t)))
        if best[0] >= TICK * row.strength and all(abs(best[1] - t) > 0.35 for t in along):
            out.append(best[1])
    return out


def _to_ends(row: Row, light: np.ndarray, bad: np.ndarray, along: list[float], ticks: list[float]) -> Row:
    """The row with its lines ending where a line along it or their ticks stand, and, where cars leave less than a bay
    line's length to be seen, going on unseen to that length at the end where something stands on the ground."""
    def nearest(end: float) -> float:
        near = [t for t in along if abs(t - end) <= SNAP_M] or [t for t in ticks if abs(t - end) <= SNAP_M]
        return min(near, key=lambda t: abs(t - end), default=end)

    a, b = nearest(row.a), nearest(row.b)
    if b - a < 1.0:
        a, b = row.a, row.b
    row, short = replace(row, a=a, b=b), DEPTH_M - (b - a)
    if short < SHORT_M:
        return row
    x = row.x[row.seen]
    tops = np.round(row.y(x) / SAMPLE_M).astype(int)
    n = round(1.5 / SAMPLE_M)

    def uneven(end: float, first: int) -> float:
        """How much of the ground the lines would go on over is no even surface, for each line on its own, as between
        parked cars. Where a line has its end, or runs into a hedge, a lawn or the end of the photo, none is."""
        if any(abs(t - end) <= 0.1 for t in (*along, *ticks)):
            return 0.0
        got = [_strip_of(light, bad, at, (t + first, t + first + n), -0.25, 0.25) for at, t in zip(x, tops)]
        full = n * (2 * round(0.25 / SAMPLE_M) + 1)
        return float(np.mean([(np.abs(v - np.median(v)) > BARE[0]).sum() / full if len(v) else 0.0 for v in got]))

    low, high = uneven(a, round(a / SAMPLE_M) - n), uneven(b, round(b / SAMPLE_M))
    if max(low, high) < UNEVEN:
        return row  # these are short lines, not hidden ones
    return replace(row, low=short) if low >= high else replace(row, high=short)


def _crosses(row: Row, light: np.ndarray, bad: np.ndarray) -> list[tuple[int, float, float]]:
    """The bays kept for someone (P-20), those with both diagonals painted: (the number of the bay's first line, where
    along its lines the cross begins and where it ends)."""
    shifts = np.arange(-CROSS_M, CROSS_M + 0.01, 0.1)
    ends = np.array([(row.a - row.low + s, row.b + row.high + t) for s in shifts for t in shifts])
    k = np.arange(len(row.x) - 1)
    at, (lo, hi) = np.repeat(k, len(ends)), np.tile(ends, (len(k), 1)).T
    y, shares = row.y(row.x), []
    for a, b in ((lo, hi), (hi, lo)):
        p, q = np.column_stack([row.x[at], y[at] + a]), np.column_stack([row.x[at + 1], y[at + 1] + b])
        c = contrast_along(light, bad, p + 0.12 * (q - p), q - 0.12 * (q - p), 40)
        known = np.isfinite(c).sum(axis=1)
        bright = (np.nan_to_num(c, nan=-99.0) >= CROSS[0] * row.strength).sum(axis=1)
        shares.append(np.where(known >= 16, bright / np.maximum(known, 1), 0.0))
    both = np.minimum(*shares).reshape(len(k), len(ends))
    best = both.argmax(axis=1)
    return [(int(i), float(ends[j, 0]), float(ends[j, 1])) for i, j in enumerate(best) if both[i, j] >= CROSS[1]]


def rows_of(photo: Any, piece: Any, whole: Any, least: float, street: float | None = None) -> list[Row]:
    """The rows of bays on a piece of ground, each followed over the whole of the ground the piece was cut from, with
    what is painted along it. `least` is the mark a row needs there; `street`, for ground beside one, its course."""
    out = []
    for first in _find(photo, piece, street):
        if not fits(first) or mark(first) < least - MARK_FIRST:
            continue
        ways = [_trace_out(photo, whole, first, True), _trace_out(photo, whole, first, False)]
        ways = [w for w in ways if fits(w[0]) and even(w[0]) and mark(w[0]) >= least]
        if not ways:  # of worn lines among cars a small turn may show more or lose them
            continue
        row, light, bad = max(ways, key=lambda w: w[0].worth * w[0].length)  # the most paint
        row, spine = _lines_along(row, light, bad)
        for part in _halves(row, light, bad, spine):
            if not even(part):
                continue
            part, along = _lines_along(part, light, bad)
            ticks = _ticks_at(part, light, bad, along)
            part = _to_ends(part, light, bad, along, ticks)
            out.append(replace(part, along=tuple(along), ticks=tuple(ticks), crossed=tuple(_crosses(part, light, bad))))
    return out
