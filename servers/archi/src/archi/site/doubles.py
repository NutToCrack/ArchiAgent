"""Double lane lines, taken apart into the two lines they are.

Four signs are two lines of 0.12 m with 0.12 m between them (Załącznik 2 to the regulation on road signs, Dz.U. 2019
poz. 2311, rys. 2.2.1.8 to 2.2.1.11): P-4, both continuous; P-3a and P-3b, one continuous and one broken, 4 m of paint
and 2 m bare or 1 and 1; P-5, both broken. In a photo of 5 cm pixels the strip between the two is two pixels wide and
half filled by the blur of its sides, so to lane_trace they are one band of paint, and it draws one line down the
middle of it, or along the whole one where the other is broken.

Here the brightness across every traced line is compared with what can lie there, blurred as this photo is (`_blur_of`):
one line of any width, on even ground or with a step in it, as a kerb, a joint in the road and the edge of a shadow
have it, and two lines side by side. The two win where there are two, and tell how far apart they are, which in paint is
always close to 0.24 m from middle to middle: the bars of a solar roof, the sides of a car and a kerb beside a line are
not. It is done twice, first over WINDOW_M of the line at a time, which finds the pair and its course, then over FINE_M
with that course given, which finds where it begins and ends: a line can be single, double and broken by turns within a
few metres. Then the paint of the two is told apart, column by column, and each is read by itself
(`lane_trace.stretches`): it is continuous or a row of dashes, and anything else beside a line is none of a pair.

This comes after lane_check, which judges the line as it was traced.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import shapely
from scipy import ndimage
from scipy.special import erf
from shapely.geometry import LineString

from . import lane_detect as LD
from . import lane_trace, markings

HALF_M = markings.LINE_M  # each of the two is as wide as a narrow line,
APART_M = HALF_M + markings.DOUBLE_APART_M  # and from the middle of one to the middle of the other it is 0.24 m,
APART_OFF_M = 0.045  # give or take this much over a whole pair:
APART_TRY_M = (0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 0.34)  # in places it can be more,
BAND_M = (0.14, 0.16, 0.18)  # but two lines as close as this are the sides of a wide one
SINGLE_M = (0.12, 0.18, 0.24, 0.3, 0.36, 0.5)  # how wide one line can be: a wide one is often painted at 0.3 m
STEPS_AT_M = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4)  # and where the ground beside or under it has a step
BESIDE_M, BESIDE_STEP_M = 0.2, 0.02  # how far beside the traced line the middle of what is there may lie

ACROSS_M, ACROSS_STEP_M = 0.5, 0.025  # a line is looked at this far to both sides, this finely,
FAR_M, FAR_WEIGHT = 0.35, 0.35  # and what lies further off than this counts less and less, down to this at the end;
ALONG_M = 0.05  # and this finely along it
AHEAD_M = 0.5  # its direction at a place is taken from this far before it to this far after
WINDOW_M, WINDOW_STEP_M = 1.0, 0.5  # what lies across it is averaged over so much of the line at a time, first,
FINE_M, FINE_STEP_M = 0.5, 0.25  # and then over so much
BLURS = (0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5, 1.65, 1.8)  # a photo's blur, in its pixels,
BLUR_SAMPLE = 600  # is told by so many cross-sections

NOISE_V, NOISE_SHARE = 1.5, 0.01  # an error this small, in brightness and as a share of what is to explain, is none
SURE, SURE_NOT = 1.2, -1.0  # and more than this much better or worse (the errors' ratio, as a logarithm) says no more
UNLIKE = 0.03  # what leaves more than this share of a cross-section unexplained says less, and twice as much nothing
COST, TURN = 0.24, 1.6  # what a metre read as double costs, and each change between single and double,
BARE = 1.0  # and a metre of it where a broken line has no paint: no gap in a pair is as long as three metres
HIDDEN_M, HIDDEN = 8.0, -0.5  # between two stretches of a pair no further apart than this it goes on, hidden by a car
# or worn, where the paint there does not say on average by more than this that it is one line

COURSE_SMOOTH_M = 0.8  # a pair's course is a curve this stiff (`_course`) through where its middle was found:
COURSE_OFF_M, COURSE_ROUNDS = 0.04, 6  # a place this far off the curve has half its weight in it, found in so many
OFF_COURSE_M = 0.06  # rounds, and the second time the pair may lie this far beside the curve
APART_SMOOTH_M = 3.0  # how far apart the two are is averaged over about so much of them

COLUMN_M = 0.15  # the height of each of the two is read over so much
HALF_ON = 0.5  # one of the two is painted where it has this share of the height it usually has beside the other,
WORN = 0.55  # which is no less than this share of the other's: a shadow's edge, a car's or a kerb has less.
USUAL_M, LEAST = 5.0, 0.5  # Where the traced line has no paint the higher one is first compared with the paint this far
# around, and where the pair is clear all the same with this share of that, which tells where a dash ends
BARE_M, BARE_LEFT = 0.25, 0.3  # so much of a gap has no more than this left of the paint's height. Worn paint has more
GAP_LEAST, GAP_WORN_M = 0.4, 2.5  # P-3 has gaps half as long as its dashes, or as long: a gap under this share of them,
# and shorter than this, is something that hides the paint
BEATS_M = 1.5, 2.4  # P-3b is painted with gaps down to 0.4 m as well: one of BARE_M or more is a gap where the next
BEAT_COUNTS = 2.0  # follows so far on, as they do there, and it speaks twice against a continuous line
LONE = 0.6  # a single run that is under this share of the other line is a dash,
LEAD_M = 2.0  # and the pair begins and ends where both are, or this much further: the longest gap such a row has
IN_STEP = 0.8  # two rows are P-5 when they agree over this share of their length

CLEAR, CLEAR_LEAST = 0.3, 3  # a pair has so many cross-sections at least that speak for it clearly;
STEADY = 0.03  # how far apart they are changes by no more than this along it, m per m, as two that cross or part do;
STRONG, ROW = 0.6, 3  # and the best quarter of them says it this strongly, or one of the two is a row of so many dashes
PAIR_MIN_M = 1.8  # a pair is at least this long in all
SAME_M, SAME_DEG = 0.25, 20.0  # what is traced this close to the middle of a pair, in its course, is the pair's paint

AGAIN_M = 10.0  # what is left of a continuous line, if shorter than this, is read again: it may be a dash or two,
NEAR_M = 0.25  # and one run of paint further than this from both ends of it is a dash; nearer to one it reaches it
REST_SMOOTH_M = 1.2  # where its paint is, is averaged over about so much of it,
EASE_M = 5.0  # and over this much the rest of a line comes back from where its paint is to where it was traced
WIDE_FROM_M = 0.2  # the rest is a wide line from this width

_ACROSS = np.arange(-ACROSS_M, ACROSS_M + 1e-9, ACROSS_STEP_M)  # to the left of the line is more than 0
_WEIGHT = np.interp(np.abs(_ACROSS), (FAR_M, ACROSS_M), (1.0, FAR_WEIGHT))
_ROOT = np.sqrt(_WEIGHT)


class _Shapes(NamedTuple):
    """What can lie across a line: one or two lines on ground that slopes and may have one step in it, such as a kerb's,
    a joint's between two surfaces or the edge of a shadow. How high each part of it stands the photo says."""

    middle: np.ndarray  # of every shape, how far to the left of the traced line its middle is
    size: np.ndarray  # how wide its line is, or how far apart its two lines are
    base: np.ndarray  # an orthonormal base of its parts at the places _ACROSS, weighted: (places, shapes, parts)
    back: np.ndarray  # from the last of these parts, one for each of its lines, to the heights of the lines


class _Part(NamedTuple):
    """A stretch of one of the two lines of a pair, continuous or broken."""

    a: float  # from where along the traced line
    b: float  # to where
    runs: list[list[float]]  # its painted runs there
    solid: bool


class _Pair(NamedTuple):
    """A stretch of a traced line that is a double one."""

    line: int  # which of the lines
    a: float  # from where along it
    b: float  # to where
    at: np.ndarray  # places along it,
    middle: np.ndarray  # and how far to its left the pair's middle is there
    apart: np.ndarray  # and how far apart the two are
    halves: list[list[_Part]]  # what the left one is and what the right one


def split(photo: LD.Photo, lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The lane lines (lane_trace's, as lane_check left them) with every double stretch given as its two lines, each
    with its own dashes, both with the pair's sign. Where both had been traced, one by one, they are these two as well.
    What is left of a line stays the line it was."""
    if not lines:
        return []
    value = photo.rgb.max(axis=2)
    geoms = [LineString(x["line"]) for x in lines]
    pairs, singles = _pairs(photo, value, lines, geoms)
    if not pairs:
        return lines
    middles: list[LineString] = []
    own: list[list[_Pair]] = [[] for _ in lines]
    # the longest first, a continuous line's before a broken one's: what the others have of it is the same paint
    for p in sorted(pairs, key=lambda p: (lines[p.line]["type"] != "continuous", p.a - p.b)):
        g = geoms[p.line]
        for a, b in _free(g, p.a, p.b, middles, p):
            if b - a >= min(PAIR_MIN_M, p.b - p.a) - 1e-6:
                own[p.line].append(p._replace(a=a, b=b))
                s = _places(a, b)
                middles.append(LineString(_beside(g, s, np.interp(s, p.at, p.middle))))
    out: list[dict[str, Any]] = []
    for x, g, mine in zip(lines, geoms, own):
        if not mine and _free(g, 0.0, float(g.length), middles) == [(0.0, float(g.length))]:
            out.append(x)
            continue
        mine.sort(key=lambda p: p.a)
        parts = [e for p in mine for e in _halves_of(x, g, p)]
        ends = [0.0, *(v for p in mine for v in (p.a, p.b)), float(g.length)]
        for a, b in zip(ends[::2], ends[1::2]):
            for c, d in _free(g, a, b, middles):
                near = [e for p in mine for e in (p.a, p.b) if e in (c, d)]
                parts += _rest_of(photo, value, x, g, c, d, near, singles)
        out += [{**e, "id": f"{x['id']}-{k}"} for k, e in enumerate(parts)] if "id" in x and len(parts) > 1 else parts
    return out


# ------------------------------------------------------------------------------------- what lies across a line


def _frame(line: LineString, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of a line at the distances s along it, and the unit vectors to its left there."""
    def at(d: np.ndarray) -> np.ndarray:
        return shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(d, 0.0, line.length)))

    way = at(s + AHEAD_M) - at(s - AHEAD_M)
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    return at(s), np.column_stack([-way[:, 1], way[:, 0]])


def _beside(line: LineString, s: np.ndarray, off: np.ndarray) -> np.ndarray:
    """The points `off` metres to the left of a line at the distances s along it."""
    p, left = _frame(line, s)
    return p + off[:, None] * left


def _strip(line: LineString, s: np.ndarray, off: Any, value: np.ndarray, photo: LD.Photo) -> np.ndarray:
    """The brightness at every place of _ACROSS (the rows), counted from `off` metres to the left of the line, at the
    distances s along it (the columns)."""
    p, left = _frame(line, s)
    q = p[None] + (_ACROSS[:, None] + np.broadcast_to(off, s.shape)[None])[..., None] * left[None]
    at = [(photo.n1 - q[..., 1]) / photo.px_n - 0.5, (q[..., 0] - photo.e0) / photo.px_e - 0.5]
    return ndimage.map_coordinates(value, at, order=1, mode="nearest", output=np.float32)


def _columns(a: float, b: float) -> np.ndarray:
    """The places along a line, ALONG_M apart, that lie between a and b."""
    first = max(0, int(np.ceil(a / ALONG_M - 0.5)))
    return (np.arange(first, max(int(np.floor(b / ALONG_M + 0.5)), first + 1)) + 0.5) * ALONG_M


def _sections(strip: np.ndarray, painted: np.ndarray, size: float, step: float
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(at, sections, seen): the mean cross-section of every `size` metres of a strip, every `step` metres. `painted`:
    in which of its columns the traced line is; the mean is over these, or over all where there is none (not `seen`).
    `at`: where along the strip the middles are."""
    n, k = int(round(size / ALONG_M)), int(round(step / ALONG_M))
    a = np.arange(0, max(strip.shape[1] - n, 0) + 1, k)
    b = np.minimum(a + n, strip.shape[1])

    def mean(take: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = np.concatenate([np.zeros((len(strip), 1)), np.cumsum(strip * take, axis=1, dtype=np.float64)], axis=1)
        many = np.concatenate([[0], np.cumsum(take)])
        many = many[b] - many[a]
        return ((total[:, b] - total[:, a]) / np.maximum(many, 1)).T, many

    out, many = mean(painted)
    seen = many > 0
    return (a + b) / 2 * ALONG_M, np.where(seen[:, None], out, mean(np.ones(len(painted)))[0]), seen


def _line(at: np.ndarray, width: float, blur: float) -> np.ndarray:
    """How bright a line of that width is this far from its middle, blurred: 1 is as bright as it is painted."""
    k = np.sqrt(2) * blur
    return 0.5 * (erf((at + width / 2) / k) - erf((at - width / 2) / k))


def _shapes(middle: Any, size: Any, lines: list[np.ndarray], blur: float) -> _Shapes:
    """Shapes of the given `lines` (each an array of all shapes at the places _ACROSS), every one with the ground's step
    at each of STEPS_AT_M."""
    n, k = len(lines[0]), len(STEPS_AT_M)
    steps = np.stack([0.5 * (1 + erf((_ACROSS - e) / (np.sqrt(2) * blur))) for e in STEPS_AT_M])
    ground = [np.ones((n * k, len(_ACROSS))), np.tile(_ACROSS / ACROSS_M, (n * k, 1)), np.tile(steps, (n, 1))]
    parts = np.stack([*ground, *(np.repeat(x, k, axis=0) for x in lines)], axis=2) * _ROOT[:, None]
    base, r = np.linalg.qr(parts)
    back = np.linalg.inv(r[:, len(ground):, len(ground):])
    return _Shapes(np.repeat(middle, k), np.repeat(size, k), base.transpose(1, 0, 2).astype(np.float32),
                   back.astype(np.float32))


def _singles(blur: float) -> _Shapes:
    """One line, of every width of SINGLE_M, wherever it may lie."""
    m, w = (x.ravel() for x in np.meshgrid(np.arange(-BESIDE_M, BESIDE_M + 1e-9, BESIDE_STEP_M), SINGLE_M))
    return _shapes(m, w, [_line(_ACROSS - m[:, None], w[:, None], blur)], blur)


def _doubles(blur: float, middles: Any, aparts: Any) -> _Shapes:
    """Two lines of HALF_M, that far apart, about each of the middles, the left one first."""
    m, g = (x.ravel() for x in np.meshgrid(middles, aparts))
    return _shapes(m, g, [_line(_ACROSS - (m + side * g)[:, None], HALF_M, blur) for side in (0.5, -0.5)], blur)


def _fit(sections: np.ndarray, shapes: _Shapes, standing: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(error, which, heights) of the shape that explains each cross-section best: the squared error, the shape's index
    and how high its lines stand above the ground. `standing`: only of the shapes whose lines are brighter than the
    ground (the error is all there is to explain where none is)."""
    q = ((sections - sections.mean(axis=1, keepdims=True)) * _ROOT).astype(np.float32)
    places, shape, parts = shapes.base.shape
    base, lines = shapes.base.reshape(places, -1), shapes.back.shape[1]
    error, which, heights = np.zeros(len(q)), np.zeros(len(q), dtype=int), np.zeros((len(q), lines))
    for a in range(0, len(q), 256):  # so many at a time: every shape against every cross-section
        some = q[a:a + 256]
        c = (some @ base).reshape(len(some), shape, parts)
        high = np.einsum("nsp,slp->nsl", c[:, :, -lines:], shapes.back)
        told = np.einsum("nsp,nsp->ns", c, c)
        if standing:
            told[(high < 0).any(axis=2)] = 0.0
        k = told.argmax(axis=1)
        n = np.arange(len(some))
        error[a:a + 256], which[a:a + 256] = np.maximum((some ** 2).sum(axis=1) - told[n, k], 0.0), k
        heights[a:a + 256] = np.maximum(high[n, k], 0.0)
    return error, which, heights


def _unlike(sections: np.ndarray, others: tuple[_Shapes, _Shapes]) -> np.ndarray:
    """The error with which each cross-section is explained by anything but a double line."""
    return np.minimum(*(_fit(sections, shapes)[0] for shapes in others))


def _spread(sections: np.ndarray) -> np.ndarray:
    """How much there is to explain in each cross-section."""
    mean = sections @ _WEIGHT / _WEIGHT.sum()
    return ((sections - mean[:, None]) ** 2) @ _WEIGHT


def _better(sections: np.ndarray, one: np.ndarray, two: np.ndarray) -> np.ndarray:
    """How much better two lines explain each cross-section than the best single one: the ratio of their errors, `one`
    and `two`, as a logarithm. Where neither explains much it says nothing either way."""
    spread = _spread(sections)
    least = NOISE_SHARE * spread + NOISE_V ** 2 * _WEIGHT.sum()
    out = np.clip(np.log((one + least) / (two + least)), SURE_NOT, SURE)
    left = np.minimum(one, two) / np.maximum(spread, 1e-6)
    return out * np.interp(left, (UNLIKE, 2 * UNLIKE), (1.0, 0.0))


def _clear(better: np.ndarray, two: tuple[np.ndarray, np.ndarray, np.ndarray], twos: _Shapes) -> np.ndarray:
    """Which cross-sections are those of a double line beyond doubt, its lines as far apart as they are painted."""
    return (better > CLEAR) & (np.abs(twos.size[two[1]] - APART_M) <= APART_OFF_M)


def _reading(better: np.ndarray, seen: np.ndarray, broken: bool, step: float) -> np.ndarray:
    """Which cross-sections, `step` metres apart, are of a double line: the best reading of all in a row, where a metre
    of it costs COST and each change between single and double TURN. Where no paint was traced and nothing is clear
    (not `seen`) they say nothing, and in a `broken` line that is a gap."""
    single = double = 0.0
    came = []
    for gain in (np.where(seen, better, -BARE * step if broken else 0.0) - COST * step).tolist():
        from_double, from_single = double - TURN > single, single - TURN > double
        came.append((from_double, from_single))
        single, double = max(single, double - TURN), max(double, single - TURN) + gain
    state = double > single
    out = []
    for from_double, from_single in reversed(came):
        out.append(state)
        state = not from_single if state else from_double
    double = np.array(out[::-1], dtype=bool)
    for a, b in LD._runs(~double):
        here = seen[a:b]
        if 0 < a and b < len(double) and (b - a) * step <= HIDDEN_M and here.mean() >= (0.5 if broken else 0.0) and \
                (better[a:b] * here).sum() >= HIDDEN * max(here.sum(), 1):
            double[a:b] = True
    return double


def _blur_of(sections: np.ndarray, pixel: float) -> float:
    """The photo's blur, as the spread of a sharp edge in metres: the one with which its lines look most like lines."""
    sections = sections[np.random.default_rng(0).permutation(len(sections))[:BLUR_SAMPLE]]
    all_of_it = np.maximum(_spread(sections), 1e-6)

    def off(blur: float) -> float:
        two = _doubles(blur, np.arange(-BESIDE_M, BESIDE_M + 1e-9, 0.04), APART_TRY_M)
        return float(np.median(np.minimum(_fit(sections, _singles(blur))[0], _fit(sections, two)[0]) / all_of_it))

    return min((b * pixel for b in BLURS), key=off)


# ---------------------------------------------------------------------------------------------- the pairs


def _pairs(photo: LD.Photo, value: np.ndarray, lines: list[dict[str, Any]], geoms: list[LineString]
           ) -> tuple[list[_Pair], _Shapes | None]:
    """Every stretch of the lines that is a double line; and what a single one looks like in this photo."""
    at, sections, seen, of = [], [], [], []
    for n, (x, g) in enumerate(zip(lines, geoms)):
        s = _columns(0.0, g.length)
        found = _sections(_strip(g, s, 0.0, value, photo), _on(x["dashes"], s), WINDOW_M, WINDOW_STEP_M)
        for have, new in zip((at, sections, seen), found):
            have.append(new)
        of += [n] * len(found[0])
    at, sections, seen, of = np.concatenate(at), np.vstack(sections), np.concatenate(seen), np.array(of)
    if not seen.any():
        return [], None
    blur = _blur_of(sections[seen], photo.pixel)
    beside = np.arange(-BESIDE_M, BESIDE_M + 1e-9, BESIDE_STEP_M)
    twos, others = _doubles(blur, beside, APART_TRY_M), (_singles(blur), _doubles(blur, beside, BAND_M))
    two = _fit(sections, twos)
    better = _better(sections, _unlike(sections, others), two[0])
    seen |= _clear(better, two, twos)
    out = []
    for n, (x, g) in enumerate(zip(lines, geoms)):
        here = np.flatnonzero(of == n)
        for a, b in LD._runs(_reading(better[here], seen[here], x["type"] != "continuous", WINDOW_STEP_M)):
            k = here[a:b]
            weight = np.where(seen[k], np.maximum(better[k], 0.0), 0.0) + 1e-3
            middle, apart = twos.middle[two[1][k]], twos.size[two[1][k]]
            if abs(np.average(apart, weights=weight) - APART_M) > APART_OFF_M:
                continue
            s = _columns(at[k[0]] - WINDOW_M, min(at[k[-1]] + WINDOW_M, g.length))
            out += _exactly(n, x, g, s, _course(g, s, at[k], middle, weight),
                            _smoothed(s, at[k], apart, weight, APART_SMOOTH_M), blur, others, value, photo)
    return out, others[0]


def _course(g: LineString, s: np.ndarray, at: np.ndarray, off: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """How far to the left of the line, at the places s, the smooth curve lies that runs through what was measured at
    the places `at`, WINDOW_STEP_M apart. It is the curve that is smooth, whatever turns the traced line takes: another
    line that crosses the pair pulls that aside, and so does a shadow at its end."""
    more = int(np.ceil(max(at[0] - s[0], s[-1] - at[-1], 0.0) / WINDOW_STEP_M))  # it goes straight on at both ends
    around = at[0] + WINDOW_STEP_M * np.arange(-more, len(at) + more)
    weight = np.pad(weight, more, constant_values=1e-3)
    points = _beside(g, around, np.pad(off, more, mode="edge"))
    turns = np.diff(np.eye(len(around)), 2, axis=0)
    stiff = (COURSE_SMOOTH_M / WINDOW_STEP_M) ** 4 * turns.T @ turns
    curve, trust = points, weight
    for _ in range(COURSE_ROUNDS):  # what lies off the curve counts the less for it
        curve = np.linalg.solve(np.diag(trust) + stiff, trust[:, None] * points)
        trust = weight / (1.0 + (np.hypot(*(points - curve).T) / COURSE_OFF_M) ** 2)
    p, left = _frame(g, s)
    return ((np.column_stack([np.interp(s, around, c) for c in curve.T]) - p) * left).sum(axis=1)


def _smoothed(s: np.ndarray, at: np.ndarray, value: np.ndarray, weight: np.ndarray, over: float) -> np.ndarray:
    """What was measured at the places `at`, averaged about the places s over so much of the line."""
    far = ((s[:, None] - at[None]) / over) ** 2
    near = np.exp(-0.5 * (far - far.min(axis=1, keepdims=True))) * weight
    return near @ value / near.sum(axis=1)


def _on(runs: list[list[float]], s: np.ndarray) -> np.ndarray:
    """Which of the places s lie in one of the runs."""
    out = np.zeros(len(s), dtype=bool)
    for a, b in runs:
        out |= (s >= a) & (s <= b)
    return out


def _columns_of(strip: np.ndarray) -> np.ndarray:
    """The columns of a strip, each averaged over COLUMN_M of the line, as cross-sections."""
    return ndimage.uniform_filter1d(strip, int(round(COLUMN_M / ALONG_M)), axis=1, mode="nearest").T


def _ground(sections: np.ndarray) -> np.ndarray:
    """How bright the ground is in each cross-section."""
    return np.percentile(sections, 20, axis=1)


def _exactly(n: int, x: dict[str, Any], g: LineString, s: np.ndarray, middle: np.ndarray, apart: np.ndarray,
             blur: float, others: tuple[_Shapes, _Shapes], value: np.ndarray, photo: LD.Photo) -> list[_Pair]:
    """The pairs of that course (at the places s along the line, how far to its left their middle is and how far apart
    the two are), from where to where they are."""
    strip, there = _strip(g, s, middle, value, photo), _on(x["dashes"], s)
    at, sections, seen = _sections(strip, there, FINE_M, FINE_STEP_M)
    at += s[0] - ALONG_M / 2
    twos = _doubles(blur, np.arange(-OFF_COURSE_M, OFF_COURSE_M + 1e-9, BESIDE_STEP_M), APART_TRY_M)
    two = _fit(sections, twos)
    better = _better(sections, _unlike(sections, others), two[0])
    clear = _clear(better, two, twos)
    seen |= clear
    also = _on([[v - FINE_M / 2, v + FINE_M / 2] for v in at[clear]], s)
    double = _reading(better, seen, x["type"] != "continuous", FINE_STEP_M)
    columns = _columns_of(strip)
    heights = np.zeros((len(s), 2))
    size = np.round(apart / BESIDE_STEP_M)
    for u in np.unique(size):
        heights[size == u] = _fit(columns[size == u], _doubles(blur, 0.0, u * BESIDE_STEP_M), standing=False)[2]
    ground = _ground(columns)
    out = []
    for p, q in LD._runs(double):
        a = at[p] - FINE_STEP_M / 2 if p else s[0] - ALONG_M / 2
        b = at[q - 1] + FINE_STEP_M / 2 if q < len(double) else min(s[-1] + ALONG_M / 2, g.length)
        here = (s >= a) & (s <= b)
        halves = _halves(x, s[here], heights[here], ground[here], there[here], also[here])
        if halves is None:
            continue
        a, b = min(half[0].a for half in halves), max(half[-1].b for half in halves)
        here = (at >= a) & (at <= b) & seen
        row = max((len(part.runs) for half in halves for part in half if not part.solid), default=0)
        if b - a < PAIR_MIN_M or (here & clear).sum() < CLEAR_LEAST or \
                row < ROW and np.percentile(better[here], 75) < STRONG:
            continue
        here &= clear
        if abs(np.polyfit(at[here], twos.size[two[1][here]], 1)[0]) <= STEADY:
            out.append(_Pair(n, float(a), float(b), s, middle, apart, halves))
    return out


def _halves(x: dict[str, Any], s: np.ndarray, heights: np.ndarray, ground: np.ndarray, traced: np.ndarray,
            clear: np.ndarray) -> list[list[_Part]] | None:
    """What the left one and the right one of a pair are along s, or None where the two are no pair. `heights`: how high
    each of the two stands above the ground, `ground`: how bright that is, `traced`: where the traced line is painted,
    `clear`: where the pair is seen beyond doubt."""
    there = traced | clear
    if not there.any():
        return None
    top, ground = heights.max(axis=1), np.maximum(ground, 10.0)
    # how high paint usually stands about here
    k, reach = np.flatnonzero(there), int(USUAL_M / ALONG_M)
    some = np.arange(0, len(s), 20)
    usual = [np.median((top / ground)[k[(k >= i - reach) & (k <= i + reach)]]) if (abs(k - i) <= reach).any() else 0.0
             for i in some]
    usual = np.interp(np.arange(len(s)), some, usual) * ground
    own = np.percentile(heights[there] / np.maximum(top[there], 1.0)[:, None], 75, axis=0)
    if own.min() < WORN:
        return None
    full = np.maximum(top, usual * np.where(traced, 0.0, np.where(clear, LEAST, 1.0)))
    left = heights / (own * np.maximum(full, 1.0)[:, None])
    on = left >= HALF_ON
    runs = [[[float(s[a] - ALONG_M / 2), float(s[b - 1] + ALONG_M / 2)] for a, b in _joined(half)] for half in on.T]
    if not all(runs):
        return None
    starts, ends = [r[0][0] for r in runs], [r[-1][1] for r in runs]
    a = max(starts) if max(starts) - min(starts) > LEAD_M else min(starts)
    b = min(ends) if max(ends) - min(ends) > LEAD_M else max(ends)
    runs = [[[max(p, a), min(q, b)] for p, q in r if min(q, b) - max(p, a) >= lane_trace.RUN_MIN_M] for r in runs]
    if not all(runs):
        return None
    seen = on | (x["type"] != "continuous")
    out = [_parts(r, s, left[:, side], seen[:, 1 - side]) for side, r in enumerate(runs)]
    for half, other in (out, out[::-1]):
        if len(half) == 1 and len(half[0].runs) == 1 and half[0].b - half[0].a < LONE * (other[-1].b - other[0].a):
            half[0] = half[0]._replace(solid=False)
    if not any(q.solid for half in out for q in half) and (on[:, 0] == on[:, 1]).mean() < IN_STEP:
        return None
    return out


def _parts(runs: list[list[float]], s: np.ndarray, left: np.ndarray, seen: np.ndarray) -> list[_Part]:
    """The painted runs of one of the two lines read as continuous and broken stretches. `left`: how much of the paint's
    height it has at the places s, `seen`: where a gap in it is one, which is where the other line is painted, since
    what hides both is a car or a shadow."""
    level = ndimage.uniform_filter1d(left, int(round(BARE_M / ALONG_M)), mode="nearest")

    def bare(a: float, b: float) -> bool:
        return level[(s > a) & (s < b)].min() <= BARE_LEFT

    beat = _in_beat(s, left)
    dashes = []  # the runs, parted at the gaps too short to part them if they were not in a row's beat
    for a, b in runs:
        ends = [a, *(v for gap in beat if a < gap[0] and gap[1] < b for v in gap), b]
        dashes += [[p, q] for p, q in zip(ends[::2], ends[1::2]) if q - p >= lane_trace.RUN_MIN_M]
    dashes = dashes or runs
    cost, real = [], []
    for (p, a), (b, q) in zip(dashes, dashes[1:]):
        gap = float(seen[(s > a) & (s < b)].sum()) * ALONG_M
        inside = any(a <= c and d <= b for c, d in beat)
        real.append(bare(a, b) and (inside or gap >= max(lane_trace.DASH_JOIN_M, GAP_LEAST * min(a - p, q - b))))
        counts = max(gap, min(BEAT_COUNTS * gap, lane_trace.TURN_COST_M)) if inside else gap
        cost.append(counts if real[-1] or gap > GAP_WORN_M and bare(a, b) else 0.0)
    read = lane_trace.stretches([q - p for p, q in dashes], cost, real)
    out = []
    for n, (first, last, solid) in enumerate(read):
        # as in lane_trace, a broken stretch reaches the continuous one beside it: the gap between them is its own
        a = dashes[first][0] if solid or n == 0 else dashes[first - 1][1]
        b = dashes[last][1] if solid or n == len(read) - 1 else dashes[last + 1][0]
        some = dashes[first:last + 1]
        if solid:
            some = []
            for p, q in ([max(p, a), min(q, b)] for p, q in runs if p < b and q > a):
                if some and not bare(some[-1][1], p):  # it goes on where it is only worn
                    some[-1][1] = q
                else:
                    some.append([p, q])
        out.append(_Part(a, b, some, solid))
    return out


def _in_beat(s: np.ndarray, left: np.ndarray) -> list[tuple[float, float]]:
    """The gaps (from, to) that follow each other as those of a row of short dashes do."""
    gaps = [(float(s[a] - ALONG_M / 2), float(s[b - 1] + ALONG_M / 2)) for a, b in LD._runs(left < HALF_ON)
            if (b - a) * ALONG_M >= BARE_M - 1e-6]
    on = [BEATS_M[0] <= (c + d - a - b) / 2 <= BEATS_M[1] for (a, b), (c, d) in zip(gaps, gaps[1:])]
    return [gap for gap, before, after in zip(gaps, [False] + on, on + [False]) if before or after]


def _joined(on: np.ndarray) -> list[list[int]]:
    """The runs of a half's paint, nicks closed and specks left out, as lane_trace reads those of a line."""
    out: list[list[int]] = []
    for a, b in LD._runs(on):
        if out and (a - out[-1][1]) * ALONG_M < lane_trace.DASH_JOIN_M:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [r for r in out if (r[1] - r[0]) * ALONG_M >= lane_trace.RUN_MIN_M]


# --------------------------------------------------------------------------------------------- the new lines


def _places(a: float, b: float) -> np.ndarray:
    """Where between a and b along a line the points of a new one are taken."""
    return np.linspace(a, b, max(2, int((b - a) / lane_trace.CURVE_STEP_M) + 2))


def _free(g: LineString, a: float, b: float, middles: list[LineString], pair: _Pair | None = None
          ) -> list[tuple[float, float]]:
    """The stretches of a line between a and b whose paint (the `pair`'s, or the line's own) is not that of the pairs
    with those middles."""
    if b - a < 1e-6:
        return []
    near = [m for m in middles if m.distance(g) <= SAME_M + BESIDE_M]
    if not near:
        return [(a, b)]
    s = np.linspace(a, b, max(2, int((b - a) / 0.1) + 1))
    q = shapely.points(_beside(g, s, np.zeros(len(s)) if pair is None else np.interp(s, pair.at, pair.middle)))
    way = _frame(g, s)[1]
    free = np.ones(len(s), dtype=bool)
    for m in near:
        at = shapely.line_locate_point(m, q)
        beside = (at > 1e-6) & (at < m.length - 1e-6)  # not past its ends
        along = np.abs((_frame(m, at)[1] * way).sum(axis=1)) >= np.cos(np.radians(SAME_DEG))  # nor across it
        free &= ~((shapely.distance(m, q) <= SAME_M) & beside & along)
    # one step of the way is none: at the end of a pair the other line begins, or goes on
    return [(float(s[p]) if p > 1 else a, float(s[q - 1]) if q < len(s) - 1 else b)
            for p, q in LD._runs(free) if q - p > 1]


def _halves_of(x: dict[str, Any], g: LineString, p: _Pair) -> list[dict[str, Any]]:
    """The two lines of a pair, cut where one of them turns from continuous to broken, since the sign changes there."""
    cuts = {p.a, p.b}
    for half in p.halves:
        cuts |= {q.b if q.solid else r.a for q, r in zip(half, half[1:])}
    cuts = sorted(c for c in cuts if p.a <= c <= p.b)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        two = []
        for half in p.halves:
            q = max(half, key=lambda q: min(q.b, b) - max(q.a, a))
            runs = [[max(u, a), min(v, b)] for u, v in q.runs if min(v, b) - max(u, a) >= markings.MIN_RUN_M]
            two.append(_Part(max(q.a, a), min(q.b, b), runs, q.solid))
        sign = _sign([q for q in two if q.runs])
        for q, side in zip(two, (0.5, -0.5)):
            if q.runs:
                ends = (q.a, q.b) if q.solid else (q.runs[0][0], q.runs[-1][1])
                out.append({**_drawn(x, g, *ends, q.runs, p.at, p.middle + side * p.apart, q.solid),
                            "width_m": HALF_M, "sign": sign})
    return out


def _sign(two: list[_Part]) -> str:
    """The sign of a pair, by what its lines are."""
    broken = [q for q in two if not q.solid]
    if not broken:
        return "P-4"
    if len(broken) == len(two):
        return "P-5"
    return "P-3a" if np.median([v - u for u, v in broken[0].runs]) > 2.0 else "P-3b"


def _drawn(x: dict[str, Any], g: LineString, a: float, b: float, runs: list[list[float]], at: np.ndarray,
           off: np.ndarray, solid: bool) -> dict[str, Any]:
    """A line as lane_trace gives one, all else as x has it: from a to b along g, `off` metres to its left (at the
    places `at` along it), painted over those runs."""
    s = _places(a, b)
    line = _beside(g, s, np.interp(s, at, off))
    far = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    dashes = [[round(float(np.interp(v, s, far)), 2) for v in run] for run in runs]
    gaps = [round(q[0] - p[1], 2) for p, q in zip(dashes, dashes[1:])]
    return {**x, "line": np.round(line, 3).tolist(), "type": "continuous" if solid else "dashed",
            "length_m": round(float(far[-1]), 2), "painted_m": round(sum(v - u for u, v in dashes), 2),
            "strokes": len(dashes), "gaps_m": gaps, "dashes": dashes,
            "dash_m": None if solid else round(float(np.median([v - u for u, v in dashes])), 2),
            "gap_m": None if solid or not gaps else round(float(np.median(gaps)), 2)}


def _rest_of(photo: LD.Photo, value: np.ndarray, x: dict[str, Any], g: LineString, a: float, b: float,
             pairs_at: list[float], singles: _Shapes) -> list[dict[str, Any]]:
    """What is left of a line between a and b: the line it was, with the width it has here. The curve lane_trace laid
    through all of it is drawn towards the middle of a pair, so near one (`pairs_at`: its end, which is a or b) this
    lies where the paint is."""
    runs = [[max(u, a), min(v, b)] for u, v in x["dashes"] if min(v, b) - max(u, a) >= lane_trace.RUN_MIN_M]
    if not runs:
        return []
    s = _columns(a, b)
    at, sections, seen = _sections(_strip(g, s, 0.0, value, photo), _on(runs, s), FINE_M, FINE_STEP_M)
    at += s[0] - ALONG_M / 2
    which = _fit(sections, singles)[1]
    width, off = HALF_M, np.zeros(len(at))
    if seen.any():
        width = float(np.median(singles.size[which[seen]]))
        off = _smoothed(at, at[seen], singles.middle[which[seen]], np.ones(int(seen.sum())), REST_SMOOTH_M)
        far = np.min([np.abs(at - e) for e in pairs_at], axis=0) if pairs_at else np.full(len(at), np.inf)
        off = off * np.clip(2.0 - 2.0 * far / EASE_M, 0.0, 1.0)
    solid = x["type"] == "continuous"
    parts = [_Part(a, b, runs, True) if solid else _Part(runs[0][0], runs[-1][1], runs, False)]
    if solid and b - a < AGAIN_M and seen.any():
        columns = _columns_of(_strip(g, s, np.interp(s, at, off), value, photo))
        high = columns[:, np.abs(_ACROSS) < HALF_M / 2].mean(axis=1) - _ground(columns)
        left = high / max(np.percentile(high, 75), 1.0)
        runs = [[float(s[p] - ALONG_M / 2), float(s[q - 1] + ALONG_M / 2)] for p, q in _joined(left >= HALF_ON)]
        if runs:
            lone = len(runs) == 1 and runs[0][0] - a > NEAR_M and b - runs[0][1] > NEAR_M
            runs[0][0] = a if runs[0][0] - a <= NEAR_M else runs[0][0]
            runs[-1][1] = b if b - runs[-1][1] <= NEAR_M else runs[-1][1]
            parts = [q._replace(solid=q.solid and not lone) for q in _parts(runs, s, left, np.ones(len(s), dtype=bool))]
    out = []
    for q in parts:
        rest = {**_drawn(x, g, q.a, q.b, q.runs, at, off, q.solid), "width_m": round(width, 3)}
        if solid or len(q.runs) > 1:
            rest.update(lane_trace.sign_of(rest, WIDE_FROM_M))
        else:  # one dash of a broken line says nothing of its pattern
            rest.update({k: x[k] for k in ("sign", "dash_m", "gap_m") if k in x})
        out.append(rest)
    return out
