"""The edges of parking strips (P-19) on the orthophoto: lines of 0.5 m dashes 0.5 m apart, 0.24 m wide, along a street.

Such a dash is a dozen pixels, and cars stand over half of them, so lane_trace sees specks. What they have is a rhythm:
one dash a metre. The ground beside a street is turned to the street's course, and along every column of it the wave
with a period of a metre is summed over WINDOW_M; where it stands out, the line is looked at closely and followed both
ways from there, step by step. The wave's phase says where each dash lies, also those under a parked van, which are
drawn as guessed.

Much else beside a street repeats every metre. The closer look tells it apart (as fitted on 165 such lines in 36 Polish
towns, 44 of them P-19): the stripes of hatching and the bars of a railing keep their rhythm to the side of the line
too, the squares of a cycle crossing (P-11) are wider, and run across the street, solar panels stand on roofs, and the
posts of a bridge's parapet stand by a bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring

from . import lane_trace
from .turned import COARSE_M, SAMPLE_M, Frame, Ground, course_of, off

DASH_M = 0.5
REACH_M = 14.0  # how far off a street's centre line its strips are looked for
PIECE_M, OVER_M = 24.0, 4.0  # the street is read in straight pieces of this length, longer at both ends by this
WINDOW_M = 8.0  # the rhythm is summed over this length
STEP_M = 2.0
PERIODS = (0.96, 1.0, 1.04)
TILTS = tuple(range(-6, 7, 2))  # a strip runs along its street's centre line within this
FIRST = (4.0, 0.35, 0.2)  # where to look closely: the wave's height, the share of the brightness along the line it
# explains, and how far the line as a whole is brighter than its sides, against the wave's height
AMPLITUDE = 7.0  # the wave's height, looked at closely: paint some 15 % brighter than the gaps
LIKE = 0.7  # the line's brightness goes this closely with it
WIDE_M = 0.4  # and the line is no wider than this
BESIDE = 0.95  # the wave is lower beside the line than on it
ABOVE = 12.0  # the dashes are this much brighter than the ground beside them
ON_WINDOW_M = 6.0  # following it: a shorter window, so that it bends with the street,
ON = (0.35, 0.5)  # the wave this high against where it was found, and this like the line's brightness
TURN = (-3.0, -1.5, 0.0, 1.5, 3.0)
ASIDE_M = 0.35  # it steps no further aside
LOST = 6  # so many steps without the rhythm end the line: a van and its shadow
DASH_SEEN = 0.35  # a dash is seen from this share of the line's median dash's contrast on
DASHES, SEEN_SHARE = 8, 0.6  # a line has so many dashes seen, and this share of its dashes
VAN = 7  # so many dashes a parked van hides: past a longer gap a line goes on only where as many are seen again
ACROSS_DEG = 35.0  # a line that crosses a street at this angle or more is a cycle crossing's
ON_ROOF = 0.3
BRIDGE_M = 20.0
PRIVATE_SERVICE = ("driveway", "parking_aisle", "drive-through")  # as lanes.PRIVATE_SERVICE


@dataclass
class Beat:
    """The metre rhythm along one straight stretch, from the photo at SAMPLE_M."""
    height: float  # of the wave
    like: float  # how closely the brightness along the line goes with it (correlation)
    beside: float  # the wave's height half a metre to a metre to the side, against its own
    wide: float  # metres across over which it is at least half as high
    above: float  # how much brighter the dashes are than the ground beside them
    aside: float  # metres from the stretch's own line to where the wave is highest, to its right
    period: float
    first: float  # metres from the stretch's start to the middle of its first dash


def _beat(photo: Any, a: np.ndarray, b: np.ndarray, reach: float = 1.5, within: float = 0.25) -> Beat | None:
    """The metre rhythm from a to b, along the line at most `within` beside it that has the most of it."""
    d = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
    u = np.array([d[1], -d[0]]) * reach
    shape = Polygon([a + u, b + u, b - u, a - u])
    f = Frame(shape, float(np.degrees(np.arctan2(d[1], d[0]))), pad=0.0)
    g = Ground(photo, shape, 0.5)
    if min(g.light.shape) < 4:
        return None
    light = f.take(g, g.light)
    known = np.isfinite(light)
    if known.mean() < 0.6:
        return None
    light = np.where(known, light, np.median(light[known]))
    smooth = ndimage.uniform_filter1d(light, 5, axis=1)
    s = smooth - ndimage.uniform_filter1d(smooth, 41, axis=0, mode="nearest")  # without what changes over 2 m
    y, w = np.arange(s.shape[0]) * SAMPLE_M, s.shape[1]
    c, k = w // 2, round(within / SAMPLE_M)
    best = None
    for period in np.arange(0.94, 1.061, 0.01):
        wave = 2 * np.abs((s * np.exp(-2j * np.pi * y / period)[:, None]).mean(axis=0))
        i = c - k + int(np.argmax(wave[c - k:c + k + 1]))
        if best is None or wave[i] > best[0]:
            best = (float(wave[i]), float(period), i, wave)
    height, period, i, wave = best
    if height <= 0:
        return None
    turn = np.exp(-2j * np.pi * y / period)
    z = 2 * complex((s[:, i] * turn).mean())
    like = float(np.corrcoef(s[:, i], np.real(z * np.conj(turn)))[0, 1])
    away = (np.arange(w) - i) * SAMPLE_M
    side = (np.abs(away) >= 0.5) & (np.abs(away) <= 1.2)
    high = wave > 0.5 * height
    lo, hi = i, i
    while lo > 0 and high[lo - 1]:
        lo -= 1
    while hi < w - 1 and high[hi + 1]:
        hi += 1
    ground = float(np.median(np.concatenate([smooth[:, max(0, i - 9)], smooth[:, min(w - 1, i + 9)]])))
    return Beat(height=height, like=like, beside=float(wave[side].max(initial=0.0)) / height,
                wide=(hi - lo + 1) * SAMPLE_M, above=float(np.percentile(smooth[:, i], 85)) - ground,
                aside=(i * SAMPLE_M) - reach, period=period,
                first=float((-np.angle(z) * period / (2 * np.pi)) % period))


def _is_edge(beat: Beat | None) -> bool:
    return beat is not None and beat.height >= AMPLITUDE and beat.like >= LIKE and beat.wide <= WIDE_M \
        and beat.beside <= BESIDE and beat.above >= ABOVE


def pieces(roads: list[dict[str, Any]], frame: Any) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """The streets in straight pieces: [(middle, direction, half the length)]."""
    out = []
    for r in roads:
        if r.get("level", "road") != "road" or r.get("brunnel") == "tunnel" or len(r.get("line", [])) < 2:
            continue
        line = LineString(np.asarray(r["line"], dtype=np.float64)[:, :2])
        if line.length < 6.0:
            continue
        n = int(np.ceil(line.length / PIECE_M))
        at = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0.0, line.length, n + 1)))
        for a, b in zip(at[:-1], at[1:]):
            size = float(np.hypot(*(b - a)))
            if size > 1.0 and frame.intersects(LineString([a, b]).buffer(REACH_M)):
                out.append(((a + b) / 2, (b - a) / size, size / 2 + OVER_M))
    return out


def _waves(ridge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The metre wave along the columns of a ridge, in windows of WINDOW_M from every STEP_M on: (its height, the
    tangent of its line's tilt), by the column the line passes in the middle of the window. It is summed metre by
    metre, and the metres are then added up along the tilted line."""
    h, w = ridge.shape
    metre, n, step = round(1.0 / COARSE_M), round(WINDOW_M), round(STEP_M)
    full = h // metre
    count = (full - n) // step + 1
    if count < 1:
        return np.zeros((0, w), np.float32), np.zeros((0, w), np.float32)
    high, tilt = np.zeros((count, w), np.float32), np.zeros((count, w), np.float32)
    y = np.arange(full * metre) * COARSE_M
    for period in PERIODS:
        turn = np.exp(-2j * np.pi * y / period).astype(np.complex64)[:, None]
        sums = (ridge[:full * metre] * turn).reshape(full, metre, w).sum(axis=1)
        for deg in TILTS:
            t = float(np.tan(np.radians(deg)))
            total = np.zeros((count, w), np.complex64)
            for k in range(n):
                part, s = sums[k:k + (count - 1) * step + 1:step], round(t * (k - (n - 1) / 2) * metre)
                if s >= 0:
                    total[:, :w - s] += part[:, s:]
                else:
                    total[:, -s:] += part[:, :w + s]
            wave = np.abs(total) * 2 / (n * metre)
            up = wave > high
            high[up], tilt[up] = wave[up], t
    return high, tilt


def seeds(photo: Any, piece: tuple[np.ndarray, np.ndarray, float]) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """The stretches beside a piece of street that have the rhythm: [(how much of it, one end, the other end)]."""
    middle, d, half = piece
    u = np.array([d[1], -d[0]]) * REACH_M
    shape = Polygon([middle + d * half + u, middle - d * half + u, middle - d * half - u, middle + d * half - u])
    g, f = Ground(photo, shape, 0.5), Frame(shape, float(np.degrees(np.arctan2(d[1], d[0]))), COARSE_M, pad=0.0)
    if min(g.coarse.shape) < 4:
        return []
    light = f.take(g, g.coarse, g.k)
    bad = ~np.isfinite(light) | (f.take(g, g.coarse_hidden, g.k, empty=1.0) > 0.5)
    own = ndimage.uniform_filter1d(np.where(np.isfinite(light), light, 0.0), 2, axis=1)
    k = 4
    ridge = np.clip(own - np.maximum(np.roll(own, k, 1), np.roll(own, -k, 1)), -25, 45)
    ridge[ndimage.maximum_filter1d(bad.astype(np.uint8), 2 * k + 1, axis=1) > 0] = 0
    ridge[:, :k + 2] = 0
    ridge[:, -k - 2:] = 0
    high, tilt = _waves(ridge)
    if not high.size:
        return []
    out, left, rows = [], high.copy(), np.arange(round(WINDOW_M / COARSE_M))
    for _ in range(12):
        j, i = np.unravel_index(int(np.argmax(left)), left.shape)
        if left[j, i] < FIRST[0]:
            break
        left[max(0, j - 2):j + 3, max(0, i - 5):i + 6] = 0
        start, t = int(j) * round(STEP_M / COARSE_M), float(tilt[j, i])
        cols = np.clip(np.round(i + t * (rows - len(rows) // 2)).astype(int), 0, ridge.shape[1] - 1)
        along = ridge[start + rows, cols]
        share = float(high[j, i]) ** 2 / 2 / (float(along.var()) + 1e-6)
        if share >= FIRST[1] and along.mean() >= FIRST[2] * high[j, i]:
            x, y = i * COARSE_M, start * COARSE_M
            a, b = (f.world(x + e * t * WINDOW_M / 2, y + (1 + e) * WINDOW_M / 2)[0] for e in (-1, 1))
            out.append((share * float(high[j, i]), a, b))
    return out


def _turned(d: np.ndarray, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])


def _follow(photo: Any, a: np.ndarray, b: np.ndarray, start: Beat) -> list[tuple[np.ndarray, float, float]]:
    """The line from where it was found, both ways, as far as its rhythm goes: [(a point on it, metres from there to the
    nearest dash's middle, the period)], in the order they lie along it from a towards b."""
    d0 = (b - a) / np.hypot(*(b - a))
    half = ON_WINDOW_M / 2

    def look(at: np.ndarray, d: np.ndarray) -> tuple[Beat, np.ndarray] | None:
        got = []
        for deg in TURN:
            t = _turned(d, deg)
            beat = _beat(photo, at - t * half, at + t * half, 1.0, ASIDE_M)
            if beat is not None:
                got.append((beat.height * max(beat.like, 0.0), -abs(deg), beat, t))
        return max(got, key=lambda g: g[:2])[2:] if got else None

    def place(at: np.ndarray, d: np.ndarray, beat: Beat) -> tuple[np.ndarray, float]:
        to_dash = (beat.first - half) % beat.period
        to_dash = to_dash if to_dash <= beat.period / 2 else to_dash - beat.period
        return at + np.array([d[1], -d[0]]) * beat.aside, to_dash

    middle = (a + b) / 2
    found = look(middle, d0)
    if found is None:
        return []
    height = min(start.height, found[0].height)
    p0, dash = place(middle, found[1], found[0])
    line = [(p0, dash, found[0].period)]
    for way in (1, -1):
        p, d, lost, trail = p0, found[1] * way, 0, [p0]
        while lost <= LOST:
            q = p + d * STEP_M
            seen = look(q, d)
            if seen is None or seen[0].height < ON[0] * height or seen[0].like < ON[1]:
                p, lost = q, lost + 1
                continue
            (p, dash), lost = place(q, seen[1], seen[0]), 0
            line.append((p, dash * way, seen[0].period)) if way > 0 else line.insert(0, (p, -dash, seen[0].period))
            trail.append(p)
            back = trail[max(0, len(trail) - 4)]
            d = (p - back) / np.hypot(*(p - back)) if len(trail) >= 3 else seen[1]
    return line


def _dashes(photo: Any, found: list[tuple[np.ndarray, float, float]]
            ) -> tuple[np.ndarray, list[tuple[float, bool]]] | None:
    """(the line, [(where along it a dash's middle lies, whether the photo shows it)]). The dashes are numbered along
    the line from what each step of _follow says of the nearest one, those the photo hides between them."""
    pts = np.array([p for p, _, _ in found])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    at = [s[0] + found[0][1]]
    number = [0]
    for k in range(1, len(found)):
        here = s[k] + found[k][1]
        n = number[-1] + round(here - at[-1])
        if n > number[-1]:
            number.append(n)
            at.append(here)
    if len(at) < 2:
        return None
    ends = round(ON_WINDOW_M / 2)
    where = np.concatenate([at[0] + np.arange(-ends, 0) * found[0][2],
                            np.interp(np.arange(number[0], number[-1] + 1), number, at),
                            at[-1] + np.arange(1, ends + 1) * found[-1][2]])
    # the line itself, run on straight at both ends for the dashes that lie beyond its last steps
    out = [pts[0] + (pts[0] - pts[1]) / max(s[1], 1e-9) * (ends + 1), *pts,
           pts[-1] + (pts[-1] - pts[-2]) / max(s[-1] - s[-2], 1e-9) * (ends + 1)]
    line = LineString(out)
    where = where + ends + 1
    where = where[(where > 0.3) & (where < line.length - 0.3)]
    contrast = _contrast(photo, line, where)
    known = np.isfinite(contrast)
    if known.sum() < DASHES:
        return None
    seen = np.nan_to_num(contrast, nan=-99.0) >= DASH_SEEN * float(np.nanpercentile(contrast, 70))
    if seen.sum() < DASHES:
        return None
    first, last = _sure_part(seen)
    where, seen = where[first:last + 1], seen[first:last + 1]
    if seen.sum() < DASHES:
        return None
    curve = lane_trace.smooth(np.asarray(out), [[w - DASH_M / 2, w + DASH_M / 2] for w in where])
    smooth = LineString(curve)
    mids = shapely.line_interpolate_point(line, where)
    a, b = (smooth.project(Point(m.coords[0])) for m in (mids[0], mids[-1]))
    cut = substring(smooth, max(0.0, a - DASH_M / 2), min(smooth.length, b + DASH_M / 2))
    return np.asarray(cut.coords), [(float(cut.project(m)), bool(o)) for m, o in zip(mids, seen)]


def _sure_part(seen: np.ndarray) -> tuple[int, int]:
    """(first, last) dash of a line, without what hangs on at its ends over a gap by fewer dashes than the gap asks for:
    three past a parked car or a van, as many as are missing past anything longer."""
    at = np.flatnonzero(seen)
    groups = np.split(at, np.flatnonzero(np.diff(at) > 3) + 1)  # up to two dashes in a row are worn, not hidden
    best = max(range(len(groups)), key=lambda k: len(groups[k]))
    lo = hi = best
    for way in (-1, 1):
        k = best + way
        while 0 <= k < len(groups):
            near = groups[lo if way < 0 else hi]
            gap = near[0] - groups[k][-1] - 1 if way < 0 else groups[k][0] - near[-1] - 1
            if len(groups[k]) < (3 if gap <= VAN else gap):
                break
            lo, hi = (k, hi) if way < 0 else (lo, k)
            k += way
    return int(groups[lo][0]), int(groups[hi][-1])


def _contrast(photo: Any, line: LineString, where: np.ndarray) -> np.ndarray:
    """How much brighter each dash is than the ground to both its sides and the gaps before and after it."""
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, where))
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(where + 0.2, line.length)))
    o = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(where - 0.2, 0.0)))
    d = (q - o) / np.maximum(np.hypot(*(q - o).T), 1e-9)[:, None]
    u = np.column_stack([d[:, 1], -d[:, 0]])

    def light(along: float, across: float) -> np.ndarray:
        total = np.zeros(len(p))
        for a in (-0.12, 0.0, 0.12):
            for c in (-0.06, 0.0, 0.06):
                at = p + d * (along + a) + u * (across + c)
                i = ((photo.n1 - at[:, 1]) / photo.px_n).astype(int)
                j = ((at[:, 0] - photo.e0) / photo.px_e).astype(int)
                ok = (i >= 0) & (j >= 0) & (i < photo.h) & (j < photo.w)
                rgb = photo.rgb[np.clip(i, 0, photo.h - 1), np.clip(j, 0, photo.w - 1)].astype(np.float32)
                total += np.where(ok, 100 * np.log(rgb.mean(axis=1) + 10), np.nan)
        return total / 9

    own = light(0.0, 0.0)
    return own - np.maximum((light(0.0, -0.35) + light(0.0, 0.35)) / 2, (light(-0.5, 0.0) + light(0.5, 0.0)) / 2)


def _crosses_a_street(line: LineString, dashes: list[tuple[float, bool]], streets: list[LineString],
                      tree: STRtree) -> bool:
    """Do its dashes run on over a street's centre line, across it? A strip's edge stops for a side street."""
    for k in tree.query(line, predicate="intersects"):
        street = streets[int(k)]
        for p in shapely.get_parts(shapely.points(shapely.get_coordinates(line.intersection(street)))):
            t, s = street.project(p), line.project(p)
            a, b = (np.asarray(street.interpolate(np.clip(t + e, 0, street.length)).coords[0]) for e in (-1, 1))
            c, d = (np.asarray(line.interpolate(np.clip(s + e, 0, line.length)).coords[0]) for e in (-1, 1))
            before, after = (any(o and lo <= w - s <= hi for w, o in dashes) for lo, hi in ((-1.6, 0.0), (0.0, 1.6)))
            if before and after and off(course_of(a, b), course_of(c, d)) >= ACROSS_DEG:
                return True
    return False


def find(photo: Any, roads: list[dict[str, Any]], roofs: Any, frame: Any, run: Any = map) -> list[dict[str, Any]]:
    """The edges of parking strips along the streets: [{"line": (n, 2) in EPSG:2180, "dashes": [(where along the line
    the dash's middle lies, whether the photo shows it)], "like"}]. `roofs` are the buildings as one shape, `frame`
    the photo's, and `run` maps a function over many pieces of ground (a thread pool's map)."""
    cars = [r for r in roads if r.get("level", "road") == "road" and len(r.get("line", [])) >= 2]
    lines = {id(r): LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]) for r in cars}
    streets = [lines[id(r)] for r in cars
               if r.get("brunnel") != "tunnel" and r.get("service", "") not in PRIVATE_SERVICE]
    bridges = shapely.union_all([lines[id(r)] for r in cars if r.get("brunnel") == "bridge"])
    tree = STRtree(streets)
    starts = [s for got in run(lambda piece: seeds(photo, piece), pieces(roads, frame)) for s in got]
    starts.sort(key=lambda s: -s[0])
    looked = list(run(lambda s: _beat(photo, s[1], s[2]), starts))
    out: list[dict[str, Any]] = []
    done: list[Any] = []
    for (_, a, b), beat in zip(starts, looked):
        if not _is_edge(beat):
            continue
        here = LineString([a, b])
        if any(d.intersection(here).length > 0.5 * here.length for d in done):
            continue
        found = _follow(photo, a, b, beat)
        got = _dashes(photo, found) if len(found) >= 2 else None
        if got is None:
            continue
        line, dashes = LineString(got[0]), got[1]
        seen = sum(o for _, o in dashes)
        if seen < max(DASHES, SEEN_SHARE * len(dashes)) or _crosses_a_street(line, dashes, streets, tree):
            continue
        if roofs is not None and roofs.intersection(line).length > ON_ROOF * line.length:
            continue
        if not bridges.is_empty and bridges.distance(line) < BRIDGE_M:
            continue
        if any(d.intersection(line).length > 0.5 * line.length for d in done):
            continue
        done.append(line.buffer(0.6, cap_style="flat"))
        out.append({"line": got[0], "dashes": dashes, "like": beat.like, "height": beat.height})
    return out
