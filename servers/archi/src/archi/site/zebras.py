"""Zebra crossings (P-10), read by laying the regulation's comb on the photo.

A zebra is the one marking with a beat: stripes half a metre wide along the road, one every metre across it, all of
them ending on the same two lines. Read bar by bar out of the paint mask, as it was before, a crossing lost each stripe
that was worn under the paint's threshold, cut by a tram rail, half in the shade or half under a car, and what was left
was drawn as a crossing of three. Here the beat is found first and every stripe is then asked for where it must be.

1. Ground. How far a pixel stands above the ground beside it, as a share of what fresh paint does in the same light.
   The ground is the brightness opened by a square wider than a stripe, so it needs no idea of what asphalt looks
   like: a stripe on paving or between tram rails stands out as well as one on asphalt, and a stripe that runs from
   the sun into the shade stands out all along. Red surfacing is as bright as paint in its red alone, which therefore
   counts half.
2. Beat. That picture filtered with waves of a stripe's pitch, STRIDES long and turned every TURN_DEG, by its share in
   all that is painted there. A lane line answers too, so of each promising place the ground across it is looked at
   once: three stripes in four places next to each other, or it is dropped.
3. Reading. From there stripes are asked for one pitch after another, both ways, each with its own ends measured on all
   of the stripes together (a crossing may run askew to its stripes). A place with no paint is worn (the ground is as
   between the stripes), hidden (under a car) or bare (other ground: an island, a pavement); bare ground and a longer
   gap end the crossing, and what lies past it is read as a crossing of its own. A strip at an end that is no
   stripe is dropped: tactile paving is yellow, a kerb is faint, or cut up, or off the road, and neither ends where
   the stripes do. A stripe goes on under a car, and where one stands on most of them, those seen in full past it say
   how long all are.
4. Once more. A start at a crossing's edge sees a part of it, and one that is a few degrees off sees a long crossing
   far too short. So it is read again from its middle, turned the way its stripes turned out to run.
5. Choice. `against` says what speaks against a reading: a pitch that is no zebra's, ends that do not line up, stripes
   across the road's course, too few or too weak, arrows for stripes, a car. A crossing OpenStreetMap knows of within
   KNOWN_M needs less.

What is deliberately left out: crossings of cycle roads and pavements away from any carriageway or tram track which
OpenStreetMap does not have; the squares of a cycle crossing (P-11) beside a zebra.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.fft import irfft2, next_fast_len, rfft2
from shapely.geometry import LineString, Polygon

STRIPE_M = 0.5  # a stripe's width, and the gap's
PITCHES_M = (1.0, 1.4)  # from stripe to stripe: a metre by the regulation; some crossings are painted wider apart
OPEN_M = 0.8  # the ground beside a pixel: the brightness opened by a square this wide, wider than a stripe
FRESH = 0.3  # paint counts in full where it stands this share of the ground's brightness above it,
FRESH_V = (11.0, 40.0)  # within these limits: noise in the shade, glare in the sun
RED_FREE_V, RED_SHARE = 8, 0.5  # red may stand this much above green and blue, as in the sun's light; more counts half
CELL_M = 0.2  # the beat is looked for on cells of this size
TURN_DEG = 9.0  # with the comb turned every so much
BEAT_M = 1.45  # over this far each way along the stripes
STRIDES = 1.2  # and this many pitches across them (the bell's sigma)
BEAT_MIN = 0.24  # the least share of the beat in what is painted there
STEP_M = 0.1  # a crossing is cut out of the photo at this step
ACROSS_M, ALONG_M = 22.0, 11.0  # this far each way across the stripes and along them
SHARP_M = 0.05  # blurred by this against the noise
SKEW_MAX = 1.0  # the line of the stripes' ends runs at most 45 degrees askew
STRIPE_L_M = (1.6, 17.0)  # what a stripe's length may read as
LEVEL_MIN = 0.08  # a stripe stands at least this far above the gaps beside it (fresh paint 1)
LEVEL_SHARE = 0.12  # and this share of the stripes about the start: a worn one beside fresh ones
GAP_MAX = 4  # places in a row without paint at most, and more than two only on plain worn asphalt
SAME_GROUND_V = 14.0  # ground whose colour is within this of that between the stripes is the same road
CAR_V = 50.0  # a place whose brightness varies by more than this along the stripe lies under a car
YELLOW_V = 14.0  # tactile paving is this much yellower than the stripes
OFF_MAX, OFF_KNOWN = 0.22, 0.4  # the stripes' ends lie this far off a common line in the median, at most
ENDS_M = 0.45  # a stripe ends where the others do when it does within this
SHORT_M = 0.6  # a stripe this much shorter than the others at an end is a short stripe
# An outermost stripe is worth this much of one that is as strong as the others and ends where they do,
END_WORTH = 0.3, 0.5  # the second figure where it lies off the road or is wider than a stripe
PAST_M = 1.0  # stripes that go on this far past the others' end may show how long all are,
PAST_ONE_M = 2.5  # a single one only when it goes on no further than this
DARK = 0.78  # a car's shade, or a black one, is at most this light beside the ground a stripe is seen on
COVERED_MAX = 3  # stripes added past an end that a car or deep shade hides: a car hides two or three
ROW_M = 6.0  # their row must show road within this of their ends: a car at the kerb has some, a pavement none
# Past an end there may be stripes that a kerb running askew, or a car, cuts short. They are added one after another,
PIECES_MAX = 6  # this many at most, where they are
PIECE_M = 0.75  # this long (a square of a cycle crossing is shorter),
PIECE_ENDS_M = (0.25, 0.45)  # begin this near the line the others end on: the second figure is for those of
PIECE_LONG_M = 2.0  # this length, which on the crossing's own ground also vouch for a doubtful one before them,
PIECE_LEVEL, PIECE_OFF_ROAD = 0.75, 0.85  # stand out this much beside the others, the second where the map has no road,
PIECE_WIDTH_M = (0.35, 0.75)  # are as wide as a stripe may read,
PIECE_PAST, PIECE_GAP = 0.4, 0.6  # and end there: less paint than the first follows past that line, beside theirs, or,
# on the crossing's own ground, other paint after a gap where it falls below the second
BARE_BEAT, BARE_STANDS = 0.27, 0.18  # ground with less of a beat, and less that stands out, has no zebra on it,
BARE_V = 60  # where the photo is this bright: in deep shade a zebra may lie unseen
RED_V = 25  # red surfacing (a cycle path beside the zebra) is seen, though it is coloured,
SHADE_V, SHADE_RED = (25, 170), 0.4  # and so is what is only blue as the shade is: this bright, with this share of red
RAIL_M = 2.5  # a tram track's ground reaches this far from its line
ROAD_REACH_M = 12.0  # the road a crossing belongs to lies within this of its centre,
ROAD_DEG = 40.0  # its course within this of the stripes', if there is such a one
OFF_DEG, ROAD_MORE_M = 40.0, 1.5  # a mark lies across a road at least this far off its course, on its carriageway or
# no further beside it than this: at its mouth a side street is wider than its width says
ALONG_DEG = 25.0  # and along one whose course is within this of its own
TRIES = 2  # a place whose readings failed this often is left
LEAN_DEG = 3.0  # a reading that failed is tried again when its stripes run this much off the way it was read
KNOWN_M = 5.0  # OpenStreetMap's crossing is this one when it lies within this of its stripes
STRENGTH, STRENGTH_KNOWN = 2.4, 1.5  # clear, well-ended stripes there must be: a crossing nobody mapped needs more
ARROW_ON = 0.2  # a stripe with this much of an arrow on it is the arrow,
ARROWS_MAX = 1  # and more of them than this make a comb with the lane lines between them
FAINT = 0.4  # stripes that stand out less than this may be a car and its shade: the ground's brightness between them
SWINGS_MAX = 1.0  # goes up and down there, by more than this in all (as a logarithm)


def _standing(bright: np.ndarray, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """(how far each pixel stands above the ground beside it: 0 to 1, where fresh paint in the same light is 1; the
    ground's brightness)."""
    k = max(3, int(round(OPEN_M / pixel)) | 1)
    v = bright.astype(np.float32)
    if pixel < 0.075:
        v = ndimage.uniform_filter(v, 3)
    ground = ndimage.uniform_filter(ndimage.maximum_filter(ndimage.minimum_filter(v, k), k), k)
    return np.clip((v - ground) / np.clip(FRESH * ground, *FRESH_V), 0, 1), ground


def _beat(stands: np.ndarray, pixel: float, workers: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(share, turn, pitch, cell size): in every cell the comb that explains most of what stands there, its share in
    it, which way its stripes run (degrees from east) and its pitch."""
    k = max(1, int(round(CELL_M / pixel)))
    h, w = stands.shape[0] // k, stands.shape[1] // k
    cells = stands[:h * k, :w * k].reshape(h, k, w, k).mean(axis=(1, 3)).astype(np.float32)
    cell = k * pixel
    r = int(np.ceil(2.6 * max(PITCHES_M) / cell))
    y, x = np.mgrid[-r:r + 1, -r:r + 1] * cell
    shape = tuple(next_fast_len(n + 2 * r) for n in cells.shape)
    of_cells, of_squares = rfft2(cells, shape, workers=workers), rfft2(cells * cells, shape, workers=workers)

    def filtered(spectrum: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        turned = rfft2(kernel[::-1, ::-1].astype(np.float32), shape, workers=workers)
        return irfft2(spectrum * turned, shape, workers=workers)[r:r + h, r:r + w]

    share, turn, pitch = (np.zeros((h, w), dtype=np.float32) for _ in range(3))
    for deg in np.arange(0.0, 180.0, TURN_DEG):
        t = np.radians(deg)
        along, across = x * np.cos(t) - y * np.sin(t), x * np.sin(t) + y * np.cos(t)  # the rows run south
        for p in PITCHES_M:
            bell = np.exp(-0.5 * (across / (STRIDES * p)) ** 2) * np.clip((BEAT_M - np.abs(along)) / 0.3, 0, 1)
            bell /= bell.sum()
            waves = [bell * f(2 * np.pi * across / p) for f in (np.cos, np.sin)]
            height = np.hypot(*(filtered(of_cells, wave - bell * wave.sum()) for wave in waves))
            all_there = np.sqrt(np.maximum(filtered(of_squares, bell), 1e-4))
            s = np.where(height >= 0.03, height / np.maximum(all_there, 0.12), 0)
            better = s > share
            share[better], turn[better], pitch[better] = s[better], deg, p
    return share, turn, pitch, cell


def _frame(deg: Any) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors along the stripes and across them, to the right."""
    t = np.radians(deg)
    along = np.stack([np.cos(t), np.sin(t)], axis=-1)
    return along, np.stack([along[..., 1], -along[..., 0]], axis=-1)


def _only_tinted(rgb: np.ndarray) -> np.ndarray:
    """Where a colour hides nothing: red surfacing, and the blue light of the shade, which paint and asphalt take on."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    shade = (b >= g) & (g >= r) & (b >= SHADE_V[0]) & (b <= SHADE_V[1]) & (r >= SHADE_RED * b)
    return shade | (r - np.maximum(g, b) >= RED_V)


def _yellower(colour: np.ndarray, paint: np.ndarray, same_light: bool) -> float:
    """How much yellower a colour is than the stripes' paint: in the same light by their ratio, for the shade's is
    blue. In another light only by itself: beside paint in the shade all that lies in the sun is yellower."""
    if same_light:
        return float(colour[0] * (paint[2] + 8) / (paint[0] + 8) - colour[2])
    return float(colour[0] - colour[2] - max(paint[0] - paint[2], 0))


class _Ground:
    """The photo's layers, looked up anywhere in EPSG:2180."""

    def __init__(self, stands: np.ndarray, road: np.ndarray, unseen: np.ndarray, photo: Any):
        self.stands = ndimage.gaussian_filter(stands, SHARP_M / photo.pixel)
        self.road, self.unseen, self.photo = road, unseen, photo

    def pixels(self, e: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, columns, whether the photo reaches there)."""
        p, (h, w) = self.photo, self.stands.shape
        i = np.floor((p.n1 - n) / p.px_n).astype(np.int32)
        j = np.floor((e - p.e0) / p.px_e).astype(np.int32)
        inside = (i >= 0) & (j >= 0) & (i < h) & (j < w)
        return np.where(inside, i, 0), np.where(inside, j, 0), inside


def _starts(ground: _Ground, places: np.ndarray, turns: np.ndarray, pitches: np.ndarray, chunk: int = 400
            ) -> np.ndarray:
    """What the ground across each place shows of a comb: per place [turn, pitch, the nearest stripe's offset, how
    many of four neighbouring places have a stripe at best, how strongly the four best stand out]."""
    x = np.arange(-3.6, 3.61, STEP_M)
    y = np.arange(-1.2, 1.21, 0.2)
    bell = np.exp(-0.5 * (x / 1.7) ** 2)
    bell /= bell.sum()
    out = [np.zeros((0, 5))]
    for c in range(0, len(places), chunk):
        at, deg, pitch = places[c:c + chunk], turns[c:c + chunk], pitches[c:c + chunk]
        n = len(at)
        best, best_deg, best_pitch, first = np.full(n, -1.0), np.zeros(n), np.ones(n), np.zeros(n)
        profile = np.zeros((n, len(x)))
        for turn in (-6.0, -3.0, 0.0, 3.0, 6.0):
            u, v = _frame(deg + turn)
            en = at[:, None, None, :] + x[None, :, None, None] * v[:, None, None, :] \
                + y[None, None, :, None] * u[:, None, None, :]
            i, j, inside = ground.pixels(en[..., 0], en[..., 1])
            cut = np.where(inside, ground.stands[i, j], 0)
            mean = cut.mean(axis=2)
            swing = bell * mean
            swing = swing - bell * swing.sum(axis=1, keepdims=True)
            all_there = np.sqrt((bell * (cut * cut).mean(axis=2)).sum(axis=1) + 0.0144)
            for r in np.arange(0.88, 1.2, 0.03):
                z = (swing * np.exp(-2j * np.pi * x[None, :] / (pitch * r)[:, None])).sum(axis=1)
                s = np.abs(z) / all_there
                up = s > best
                best[up], profile[up], best_deg[up], best_pitch[up] = s[up], mean[up], (deg + turn)[up], (pitch * r)[up]
                first[up] = (-np.angle(z) * pitch * r / (2 * np.pi))[up]
        profile = ndimage.uniform_filter1d(profile, 3, axis=1)

        def value(q: np.ndarray) -> np.ndarray:
            k = np.clip(np.round((q + 3.6) / STEP_M), 0, len(x) - 1).astype(int)
            return np.take_along_axis(profile, k, axis=1)

        half = best_pitch[:, None] / 2
        q = first[:, None] + np.arange(-3, 4) * best_pitch[:, None]
        level = value(q) - (value(q - half) + value(q + half)) / 2
        level[np.abs(q) > 3.3] = -1
        ranked = np.sort(level, axis=1)
        there = level >= np.maximum(LEVEL_MIN, 0.35 * ranked[:, -2])[:, None]
        most = np.max([there[:, k:k + 4].sum(axis=1) for k in range(4)], axis=0)
        out.append(np.column_stack([best_deg, best_pitch, first, most, ranked[:, -4:].sum(axis=1)]))
    return np.vstack(out)


_X = np.arange(-ACROSS_M, ACROSS_M + STEP_M / 2, STEP_M)
_Y = np.arange(-ALONG_M, ALONG_M + STEP_M / 2, STEP_M)


def _smooth(v: np.ndarray) -> np.ndarray:
    return ndimage.uniform_filter1d(v, 5, mode="nearest")


def _stretch(profile: np.ndarray, level: float, hole_m: float, at: float) -> tuple[float, float] | None:
    """From where to where, about `at`, a profile along the stripes stays over half its level, short holes aside."""
    on = ndimage.binary_closing(np.pad(profile >= 0.5 * level, 9), np.ones(max(1, int(round(hole_m / STEP_M)))))[9:-9]
    i = int(np.clip(round((at + ALONG_M) / STEP_M), 0, len(_Y) - 1))
    if not on[i]:
        near = np.flatnonzero(on[max(0, i - 8):i + 9])
        if not len(near):
            return None
        i = max(0, i - 8) + int(near[np.abs(near - min(i, 8)).argmin()])
    labels, _ = ndimage.label(on)
    run = np.flatnonzero(labels == labels[i])
    return float(_Y[run[0]]) - STEP_M / 2, float(_Y[run[-1]]) + STEP_M / 2


class _Reading:
    """One crossing read from a start: the ground cut out in its own frame (x across the stripes, y along them), the
    stripes' common ends `near` and `far` with their `skew` (metres along per metre across), and its places, one per
    pitch: {"x", "level", "how": "paint", "worn", "hidden" or "bare", ...}. `reading()` is None for no crossing."""

    def __init__(self, ground: _Ground, at: np.ndarray, deg: float, pitch: float, first: float, lines: Roads):
        self.at, self.deg, self.pitch, self.first = at, deg, pitch, first
        self.along, self.across = _frame(deg)
        en = at + _X[None, :, None] * self.across + _Y[:, None, None] * self.along
        i, j, self.inside = ground.pixels(en[..., 0], en[..., 1])
        self.colour = ground.photo.rgb[i, j].astype(np.int16)
        self.hidden = np.where(self.inside, ground.unseen[i, j] & ~_only_tinted(self.colour), True)
        self.stands = np.where(self.inside, ground.stands[i, j], 0)
        road = self.inside & ground.road[i, j]
        self._sums = {name: np.cumsum(np.pad(layer.astype(np.float32), ((0, 0), (1, 0))), axis=1) for name, layer in
                      (("stands", self.stands), ("hidden", self.hidden), ("inside", self.inside), ("road", road),
                       ("seen road", road & ~self.hidden))}
        self.ways = lines.crossed(at, self.across)  # where the roads' lines cross the comb
        self.near = self.far = self.skew = self.level = 0.0
        self.squares = [False, False]  # whether a row of squares (P-11) runs along the near ends, the far ends

    def _mean(self, layer: str, x0: float, x1: float) -> np.ndarray:
        """A layer's mean from x0 to x1, for every y."""
        s = self._sums[layer]
        a = max(int(round((x0 + ACROSS_M) / STEP_M)), 0)
        b = min(int(round((x1 + ACROSS_M) / STEP_M)), s.shape[1] - 1)
        return (s[:, b] - s[:, a]) / max(b - a, 1)

    def _stripe_and_gaps(self, x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.pitch / 2
        return (self._mean("stands", x - 0.17, x + 0.17 + STEP_M),
                self._mean("stands", x - h - 0.09, x - h + 0.09 + STEP_M),
                self._mean("stands", x + h - 0.09, x + h + 0.09 + STEP_M))

    def _above(self, x: float) -> np.ndarray:
        """How far a stripe at x stands above the gaps either side of it, for every y."""
        stripe, left, right = self._stripe_and_gaps(x)
        return stripe - (left + right) / 2

    def _rows(self, x: float, in_m: float) -> np.ndarray:
        """The y of the stripe at x, but for this much at its ends."""
        s = self.skew * (x - self.first)
        return (_Y >= self.near + s + in_m) & (_Y <= self.far + s - in_m)

    def _place(self, x: float) -> dict[str, Any] | None:
        """What a stripe's place shows, looked for up to 0.15 m either side of x; None past the photo's edge."""
        rows = self._rows(x, 0.15)
        if rows.sum() < 8 or abs(x) > ACROSS_M - 1.2 \
                or self._mean("inside", x - STRIPE_M, x + STRIPE_M)[rows].mean() < 0.8:
            return None
        best: tuple[Any, ...] = (-9.0,)
        for dx in (0, -0.05, 0.05, -0.1, 0.1, -0.15, 0.15):
            stripe, left, right = self._stripe_and_gaps(x + dx)
            above = stripe - (left + right) / 2
            level = float(above[rows].mean()) - 0.4 * abs(dx)
            if level > best[0]:
                best = (level, x + dx, above, float(stripe[rows].mean() - max(left[rows].mean(), right[rows].mean())))
        level, x, above, clear = best
        thirds = np.add.reduceat(above[rows], np.arange(0, rows.sum(), 3)) / 3
        steady = float(above[rows].mean() / max(thirds.std() / np.sqrt(len(thirds)), 0.01))
        # its width at half its height, on the profile across it
        i = np.flatnonzero(np.abs(_X - x) <= self.pitch / 2 + 0.01)
        profile = np.median(self.stands[rows][:, i], axis=0)
        on = profile >= (profile.min() + profile[np.abs(_X[i] - x) <= 0.25].max()) / 2
        mid = int(np.abs(_X[i] - x).argmin())
        labels, _ = ndimage.label(on)
        width = float((labels == labels[mid]).sum() * STEP_M) if on[mid] else 0.0
        painted = level >= max(LEVEL_MIN, LEVEL_SHARE * self.level) and clear >= 0.03 and steady >= 3.0 \
            and width >= 0.25 and float((_smooth(above)[rows] >= 0.3 * self.level).mean()) >= 0.45
        return {"x": x, "level": level, "width": width, "paint": bool(painted),
                "hidden": float(self._mean("hidden", x - 0.25, x + 0.25)[rows].mean()),
                "road": float(self._mean("road", x - 0.5, x + 0.5)[rows].mean())}

    def _walk(self, way: int) -> list[dict[str, Any]]:
        """The places one way from the start up to the last painted one, each a pitch from the one before."""
        x, pitch, out, missed = self.first - (self.pitch if way < 0 else 0.0), self.pitch, [], 0
        while missed <= GAP_MAX:
            z = self._place(x)
            if z is None:
                break
            out.append(z)
            if z["paint"]:
                pitch = float(np.clip(pitch + 0.25 * way * (z["x"] - x), self.pitch - 0.05, self.pitch + 0.05))
                x, missed = z["x"], 0
            else:
                z["x"], missed = x, missed + 1
            x += way * pitch
        while out and not out[-1]["paint"]:
            out.pop()
        return out

    def _line_up(self, painted: list[dict[str, Any]]) -> bool:
        """The stripes' common ends, and the skew under which all of them line up best: the profile along the
        stripes, averaged over them shifted by the skew, is then the most of a box. False when there are none."""
        x = np.array([z["x"] - self.first for z in painted])
        sharp = np.clip([self._above(z["x"]) / max(z["level"], LEVEL_MIN) for z in painted], -0.2, 1.2)
        each = ndimage.uniform_filter1d(sharp, 5, axis=1, mode="nearest")
        unseen = np.array([self._mean("hidden", z["x"] - 0.25, z["x"] + 0.25) for z in painted]) >= 0.5
        if unseen.mean() <= 0.8:
            sharp[unseen] = each[unseen] = np.nan
        about = (_Y >= self.near - 3) & (_Y <= self.far + 3)

        def mean(of: np.ndarray, skew: float) -> np.ndarray:
            k = np.arange(len(_Y))[None, :] + np.round(skew * x / STEP_M).astype(int)[:, None]
            shifted = np.take_along_axis(of, np.clip(k, 0, len(_Y) - 1), axis=1)
            shifted[(k < 0) | (k >= len(_Y))] = np.nan
            seen = np.isfinite(shifted).sum(axis=0)
            return np.where(seen >= max(2, 0.5 * len(painted)), np.nansum(shifted, axis=0) / np.maximum(seen, 1), 0)

        skew = max((float(q) for q in np.arange(-SKEW_MAX, SKEW_MAX + 0.001, 0.04)),
                   key=lambda q: float((mean(each, q)[about] ** 2).sum()) - 0.3 * abs(q))
        profile, mid = mean(each, skew), (self.near + self.far) / 2
        level = max(float(np.median(profile[np.abs(_Y - mid) <= 0.6])), 0.3)
        ends = _stretch(_smooth(profile), level, 0.25, mid)
        if ends is None or not STRIPE_L_M[0] <= ends[1] - ends[0] <= STRIPE_L_M[1]:
            return False
        self.skew, (self.near, self.far) = skew, ends
        self._leave_squares(mean(sharp, skew) >= 0.5 * level, mid)
        return True

    def _leave_squares(self, on: np.ndarray, mid: float) -> None:
        """Takes the squares of a cycle crossing (P-11) that run along the stripes' ends off them. `on` is where the
        stripes together stand out: a square is a piece half a metre long past a gap, with nothing after it."""
        for side, (common, way) in enumerate(((self.near, -1), (self.far, 1))):
            self.squares[side], end = False, way * (common - mid)
            t = np.arange(0.0, end + 2.0, STEP_M)  # outwards from the middle
            there = on[np.clip(np.round((mid + way * t + ALONG_M) / STEP_M).astype(int), 0, len(on) - 1)]
            turns = np.flatnonzero(np.diff(there.astype(int))) + 1
            runs = [(t[a], t[b - 1] + STEP_M) for a, b in zip([0, *turns], [*turns, len(t)]) if there[a]]
            for (_, a), (b, c), after in zip(runs[:-1], runs[1:], [*(r[0] for r in runs[2:]), np.inf]):
                square = 0.2 <= b - a <= 0.8 and 0.3 <= c - b <= 0.75 and after - c >= 0.8
                if square and a >= 0.8 and abs(end - a) <= 1.6:
                    self.squares[side], end = True, a if end > a + 0.2 else end
            if side == 0:
                self.near = mid - end
            else:
                self.far = mid + end

    def _own_ends(self, z: dict[str, Any]) -> list[float] | None:
        """How far a stripe's own ends lie past the common ones (less than nothing: short of them), those the photo
        shows; None without a stripe."""
        s, z["own"] = self.skew * (z["x"] - self.first), [None, None]
        own = _stretch(_smooth(self._above(z["x"])), max(z["level"], 0.1), 0.4, (self.near + self.far) / 2 + s)
        if own is None:
            return None
        hidden = self._mean("hidden", z["x"] - 0.25, z["x"] + 0.25)
        for side, past in enumerate(((own[0] - 0.7, own[0] - 0.1), (own[1] + 0.1, own[1] + 0.7))):
            rows = (_Y >= past[0]) & (_Y <= past[1])
            if not rows.any() or float(hidden[rows].mean()) < 0.5:
                q = self.near - (own[0] - s) if side == 0 else own[1] - s - self.far
                z["own"][side] = 0.0 if self.squares[side] and ENDS_M < q < 1.6 else q
        return [q for q in z["own"] if q is not None]

    def _colour_at(self, x: float) -> np.ndarray:
        """The median colour of the ground at x along the stripe, of what is not hidden there."""
        rows, cols = self._rows(x, 0.2), np.abs(_X - x) <= 0.11
        c = self.colour[rows][:, cols].reshape(-1, 3)
        seen = (self.inside & ~self.hidden)[rows][:, cols].reshape(-1)
        if seen.sum() >= 10:
            c = c[seen]
        return np.median(c, axis=0) if len(c) else np.zeros(3)

    def _off(self, x: float, ground: np.ndarray) -> list[float]:
        """How far the colour of the ground on either side of a stripe at x is from this."""
        return [float(np.abs(self._colour_at(x + s * self.pitch / 2) - ground).max()) for s in (-1, 1)]

    def _colours(self, painted: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """The colour of the ground between the stripes, and of their paint: the warmer of what all of them show and
        those on such ground, for with half of a crossing in the blue shade the first is the colour of none. Paint
        in the sun is the brighter of the two as well; tactile paving is not."""
        gaps = [self._colour_at((a["x"] + b["x"]) / 2) for a, b in zip(painted[:-1], painted[1:])
                if b["x"] - a["x"] < 1.4 * self.pitch]
        ground = np.median(gaps or [self._colour_at(painted[0]["x"] + self.pitch / 2)], axis=0)
        on_it = [z for z in painted if max(self._off(z["x"], ground)) <= SAME_GROUND_V]
        paints = [np.median([self._colour_at(z["x"]) for z in some], axis=0) for some in (painted, on_it) if some]
        return ground, max((c for c in paints if c.max() >= paints[0].max()), key=lambda c: (c[0] + 8) / (c[2] + 8))

    def _tell(self, places: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each place told ("how") by the ground it shows, and the crossing cut where it ends: the part about the
        start."""
        road, paint = self._colours([z for z in places if z["paint"]])
        for z in places:
            c = self._colour_at(z["x"])
            off = self._off(z["x"], road)
            z["same ground"] = max(off) <= SAME_GROUND_V
            z["yellow"] = _yellower(c, paint, z["same ground"])
            line = self.colour[self._rows(z["x"], 0.2)][:, np.abs(_X - z["x"]) <= 0.2].mean(axis=(1, 2))
            varies = float(np.ptp(np.percentile(line, (10, 90)))) if len(line) else 0.0
            z["covered"] = z["hidden"] >= 0.4 or varies >= CAR_V
            if z["paint"] and z["yellow"] < YELLOW_V:
                z["how"] = "paint"
                continue
            if z["paint"]:  # tactile paving
                z["paint"], z["how"] = False, "bare"
                continue
            z["how"] = "hidden" if z["covered"] else "worn" if min(off) <= SAME_GROUND_V else "bare"
        parts: list[list[dict[str, Any]]] = [[]]
        k = 0
        while k < len(places):
            if places[k]["paint"]:
                parts[-1].append(places[k])
                k += 1
                continue
            j = k
            while j < len(places) and not places[j]["paint"]:
                j += 1
            gap = places[k:j]
            how, on_road = [z["how"] for z in gap], float(np.mean([z["road"] for z in gap]))
            bare = how.count("bare")
            # each carriageway of a divided road has a line of its own: a gap between two of them is an island
            divided = any(x < gap[0]["x"] for x in self.ways) and any(x > gap[-1]["x"] for x in self.ways) \
                and not any(gap[0]["x"] <= x <= gap[-1]["x"] for x in self.ways)
            # and two stripes gone side by side with no car there were never painted, where either side is a crossing
            both = min(sum(z["paint"] for z in side) for side in (parts[-1], places[j:])) >= 3
            ends = len(gap) > GAP_MAX or bare >= 2 \
                or (both and (len(gap) >= 2 and (divided or "hidden" not in how) or divided and bare > 0)) \
                or (len(gap) >= 2 and "hidden" not in how and on_road < 0.5) \
                or (len(gap) >= 3 and not (set(how) == {"worn"} and on_road >= 0.8)) \
                or any(z["how"] == "bare" and (z["yellow"] >= YELLOW_V or z["road"] < 0.5) for z in gap)
            if ends:
                parts.append([])
            else:
                parts[-1] += gap
            k = j
        return min((p for p in parts if p), key=lambda p: min(abs(z["x"]) for z in p))

    def _worth_most(self, places: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The run of places that is worth most as a crossing. A stripe is worth its strength beside the others' and
        its ends, in line with theirs or not; a place without paint costs, less when a car stands on it. So a
        kerb, a lone mark past a gap or the next crossing's stripes, which end elsewhere, are left out, and a stripe
        that a kerb cuts short, or that the squares of a cycle crossing touch, stays."""
        usual = float(np.median([z["level"] for z in places if z["paint"]]))
        worth = []
        for z in places:
            if not z["paint"]:
                off_road = 0.0 if z["road"] >= 0.7 else 1.0
                worth.append({"worn": -0.8, "bare": -1.0, "hidden": -0.3}[z["how"]] - off_road)
                continue
            self._own_ends(z)
            ends = [0.5 if q is None else 1.0 if abs(q) <= ENDS_M else 0.5 if -2.0 < q < 1.3 else 0.0 for q in z["own"]]
            z["worth"] = min(1.0, z["level"] / usual) * sum(ends) / 2
            worth.append(z["worth"] - (0.0 if z["road"] >= 0.7 else 0.1))
        total = np.concatenate([[0.0], np.cumsum(worth)])
        _, a, b = max(((total[b] - total[a], a, b) for a in range(len(places)) for b in range(a + 1, len(places) + 1)),
                      key=lambda q: (round(q[0], 6), q[2] - q[1]))
        return places[a:b]

    def _without_weak_ends(self, places: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The places from the first stripe to the last that is one. A kerb, a rail or paving past the end is worth
        little as a stripe, or stands out on less than half its length though no car is there and it lies on other
        ground, or off the road. What a kerb cuts short goes too, and is read again as a piece."""
        usual = float(np.median([z["level"] for z in places if z["paint"]]))

        def weak(z: dict[str, Any]) -> bool:
            long = float((_smooth(self._above(z["x"]))[self._rows(z["x"], 0.2)] >= 0.5 * usual).mean())
            odd = not z["covered"] and (z["road"] < 0.25 or z["width"] > PIECE_WIDTH_M[1])
            return z["worth"] < END_WORTH[odd] \
                or long < 0.5 and not z["covered"] and not (z["same ground"] and z["road"] >= 0.5)

        for end in (0, -1):
            while len(places) > 1 and (not places[end]["paint"] or weak(places[end])):
                places = places[1:] if end == 0 else places[:-1]
        return places

    def reading(self) -> dict[str, Any] | None:
        rows = np.abs(_Y) <= 0.8
        near = [_smooth(self._above(self.first + k * self.pitch)) for k in range(-3, 4)]
        level = np.array([p[rows].mean() for p in near])
        profile = np.mean([p for p, l_ in zip(near, level) if l_ >= 0.5 * np.sort(level)[-2]], axis=0)
        self.level = float(np.median(profile[rows]))
        ends = _stretch(profile, self.level, 0.6, 0.0) if self.level >= LEVEL_MIN else None
        if ends is None or not 1.2 <= ends[1] - ends[0] <= STRIPE_L_M[1] + 0.5:  # a lane line runs on and on
            return None
        self.near, self.far = ends
        places: list[dict[str, Any]] = []
        for _ in range(3):
            places = self._walk(-1)[::-1] + self._walk(1)
            was = (self.skew, self.near, self.far)
            if sum(z["paint"] for z in places) < 3 or not self._line_up([z for z in places if z["paint"]]):
                return None
            if abs(self.skew - was[0]) < 0.03 and max(abs(self.near - was[1]), abs(self.far - was[2])) < 0.12:
                break
        places = self._tell(places)
        return self._best(places)

    def _best(self, places: list[dict[str, Any]], again: int = 2) -> dict[str, Any] | None:
        """The reading of the crossing the start lies on, where these places hold more than it: a stray mark past its
        end, or the stripes of the next one, which end elsewhere, spoil the ends all of them are thought to have. So
        where the places do not line up they are tried without some at either end, and the reading that explains
        clearly more paint than all of them is taken."""
        whole = self._finished(places)
        if len(places) < 4 or not 0.88 <= self.pitch <= 1.17 \
                or whole is not None and whole["ends"] >= 0.6 and whole["off"] <= OFF_MAX:
            return whole
        start = min(range(len(places)), key=lambda k: abs(places[k]["x"]))
        most, best, its_places = 1.15 * _explained(whole), whole, places
        for some in [places[:k] for k in range(max(3, start + 1), len(places))] \
                + [places[k:] for k in range(1, min(start, len(places) - 3) + 1)]:
            z = self._finished(some)
            if _explained(z) > most:
                most, best, its_places = _explained(z), z, some
        return self._best(its_places, again - 1) if its_places is not places and again > 1 else best

    def _finished(self, places: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The reading of these places: lined up, without what is no stripe of the crossing, and measured."""
        for _ in range(2):
            painted = [z for z in places if z["paint"]]
            if len(painted) < 3 or not self._line_up(painted):
                return None
            places = self._worth_most(places)
        strong = self._without_weak_ends(places)
        painted = [z for z in strong if z["paint"]]
        if len(painted) < 3 or len(strong) < len(places) and not self._line_up(painted):
            return None
        places = strong
        self._as_long_as_seen(painted)

        def shown(z: dict[str, Any]) -> bool:
            on = self._rows(z["x"], 0.0)
            return bool(on.any()) and float(self._mean("inside", z["x"] - 0.25, z["x"] + 0.25)[on].mean()) >= 0.6

        while places and not shown(places[0]):
            places = places[1:]
        while places and not shown(places[-1]):
            places = places[:-1]
        painted = [z for z in places if z["paint"]]
        off = np.abs([q for z in painted for q in (self._own_ends(z) or [])], dtype=float)
        if len(painted) < 3 or len(off) < 3:
            return None
        return self._measured(places, painted, off)

    def _leans(self, places: list[dict[str, Any]]) -> float:
        """The degrees the stripes run off the way they were read, to the right: from row to row along them the beat
        moves aside. A start on two stripes that run askew reads the whole crossing askew, and far too short."""
        on = (_X >= places[0]["x"] - self.pitch / 2) & (_X <= places[-1]["x"] + self.pitch / 2)
        beat = ndimage.uniform_filter1d((self.stands[:, on] * np.exp(-2j * np.pi * _X[on] / self.pitch)).sum(axis=1), 3)
        mid = int(np.abs(_Y - (self.near + self.far) / 2).argmin())
        usual = float(np.median(np.abs(beat[max(mid - 6, 0):mid + 7])))
        parts, _ = ndimage.label(np.abs(beat) >= 0.4 * usual)
        rows = parts == parts[mid]
        if usual <= 0 or not parts[mid]:
            return 0.0
        strong, y, turn = np.abs(beat[rows]), _Y[rows], np.unwrap(np.angle(beat[rows]))
        y = y - np.average(y, weights=strong)
        slope = float((strong * y * turn).sum() / max((strong * y * y).sum(), 1e-9))
        return float(np.degrees(np.arctan(-slope * self.pitch / (2 * np.pi))))

    def _as_long_as_seen(self, painted: list[dict[str, Any]]) -> None:
        """Where a car stands on most of the stripes, their common end is where it begins. Those that go on past it to
        one line are seen in full, and the others end there too when no ground is seen of what they lack. A single one
        is believed only for a little way, and when most of the others clearly go on under a car."""
        ground = self._colours(painted)[0]
        for z in painted:
            self._own_ends(z)
        for side in (0, 1):
            past = [z["own"][side] for z in painted if (z["own"][side] or 0.0) >= PAST_M]
            by = float(np.median(past)) if past else 0.0
            if not past or max(abs(q - by) for q in past) > ENDS_M or self.far - self.near + by > STRIPE_L_M[1]:
                continue
            other, under = [], []
            for z in painted:
                if (z["own"][side] or 0.0) < PAST_M:
                    near, far = (y + self.skew * (z["x"] - self.first) for y in (self.near, self.far))
                    lacks = (_Y >= far + 0.2) & (_Y <= far + by) if side else (_Y >= near - by) & (_Y <= near - 0.2)
                    other.append(self._other(z["x"], lacks, ground))
                    under.append(self._under(z["x"], lacks, (_Y >= near + 0.1) & (_Y <= far - 0.1), 1.0))
            if all(other) and (len(past) > 1 or by <= PAST_ONE_M and np.mean(under) >= 0.5):
                self.near, self.far = (self.near, self.far + by) if side else (self.near - by, self.far)

    def _other(self, x: float, rows: np.ndarray, ground: np.ndarray) -> bool:
        """Whether most of these rows at x show something else than the ground between the stripes."""
        line = np.median(self.colour[rows][:, np.abs(_X - x) <= 0.2], axis=1)
        return bool(rows.any()) and bool((np.abs(line - ground).max(axis=1) > SAME_GROUND_V).mean() >= 0.5)

    def _ring(self, x: float, cut_near: float = 0.0, cut_far: float = 0.0) -> np.ndarray:
        """The stripe at x as a rectangle in EPSG:2180, this much shorter at its ends."""
        s, half = self.skew * (x - self.first), self.across * STRIPE_M / 2
        a, b = (self.at + self.across * x + self.along * (y + s) for y in (self.near + cut_near, self.far - cut_far))
        return np.array([a - half, b - half, b + half, a + half])

    def _under(self, x: float, rows: np.ndarray, seen: np.ndarray, side: float) -> bool:
        """Whether a stripe at x goes on under a car or a shade over these rows, told by where it is seen: most of them
        lie on the road and are as light as its paint there or much darker than the ground beside it, towards `side`.
        Paving past a kerb is neither, or no road."""
        if not rows.any() or not seen.any():
            return False
        paint, ground = (np.median(self.colour[seen][:, np.abs(_X - at) <= 0.11].reshape(-1, 3), axis=0)
                         for at in (x, x + side * self.pitch / 2))
        line = np.median(self.colour[rows][:, np.abs(_X - x) <= 0.2], axis=1)
        covered = (line.min(axis=1) >= paint.min()) | (line.max(axis=1) <= DARK * ground.max())
        road, hidden = (self._mean(q, x - 0.25, x + 0.25)[rows] >= 0.5 for q in ("road", "hidden"))
        return bool((hidden | covered & road).mean() >= 0.5)

    def _piece(self, x: float, inwards: float, usual: float, ground: np.ndarray, paint: np.ndarray
               ) -> dict[str, Any] | None:
        """The longest stretch of paint at x between the lines the stripes end on, measured beside theirs, which lie
        `inwards` (1 or -1): `usual` is how far they stand out, `ground` and `paint` the colours between them and of
        them. "against" says whether it is no stripe of theirs cut short, "vouches" whether it is one beyond doubt."""
        s = self.skew * (x - self.first)
        near, far = self.near + s, self.far + s
        rows = np.flatnonzero((_Y >= near - 0.1) & (_Y <= far + 0.1))
        if len(rows) < 8 or abs(x) > ACROSS_M - 1.2 or self._mean("inside", x - 0.25, x + 0.25)[rows].mean() < 0.8:
            return None
        above = ndimage.uniform_filter1d(self._above(x), 3) / usual
        on = ndimage.binary_closing(np.pad(above[rows] >= 0.5, 4), np.ones(4))[4:-4]
        labels, n = ndimage.label(on)
        if not n:
            return None
        run = rows[labels == 1 + int(np.argmax(ndimage.sum(on, labels, range(1, n + 1))))]
        a, b = float(_Y[run[0]]) - STEP_M / 2, float(_Y[run[-1]]) + STEP_M / 2
        if b - a < PIECE_M:
            return None
        cut, inner = (a - near, far - b), run[1:-1]
        side = int(abs(cut[1]) < abs(cut[0]))

        def colour_at(at: float) -> np.ndarray:
            return np.median(self.colour[inner][:, np.abs(_X - at) <= 0.11].reshape(-1, 3), axis=0)

        beside = min(float(np.abs(colour_at(x + s_ * self.pitch / 2) - ground).max()) for s_ in (-1, 1))
        own_ground = beside <= SAME_GROUND_V  # a pavement or an island has another colour
        past = (_Y - far) if side else (near - _Y)
        beyond = above[(past >= 0.35) & (past <= 0.85)]
        # what else is painted there leaves a gap, if only a short one
        goes_on = len(beyond) and beyond.mean() > PIECE_PAST and not self.squares[side] \
            and not (own_ground and above[(past > 0) & (past <= 0.85)].min() <= PIECE_GAP)
        i = np.flatnonzero(np.abs(_X - x) <= self.pitch / 2 + 0.01)
        profile = np.median(self.stands[inner][:, i], axis=0)
        wide = profile >= (profile.min() + profile[np.abs(_X[i] - x) <= 0.25].max()) / 2
        parts, mid = ndimage.label(wide)[0], int(np.abs(_X[i] - x).argmin())
        width = float((parts == parts[mid]).sum() * STEP_M) if wide[mid] else 0.0
        colour = colour_at(x)
        level, road = float(above[inner].mean()), self._mean("road", x - 0.5, x + 0.5)
        bad = abs(cut[side]) > PIECE_ENDS_M[b - a >= PIECE_LONG_M] or goes_on \
            or level < (PIECE_LEVEL if road[run].mean() >= 0.5 else PIECE_OFF_ROAD) \
            or not PIECE_WIDTH_M[0] <= width <= PIECE_WIDTH_M[1] \
            or _yellower(colour, paint, own_ground) >= YELLOW_V
        gone, seen = np.zeros((2, len(_Y)), dtype=bool)
        gone[np.setdiff1d(rows, np.arange(run[0] - 2, run[-1] + 3))], seen[inner] = True, True
        if self._under(x, gone, seen, inwards):
            cut = (0.0, 0.0)
        return {"x": x, "worth": level * (b - a), "cut": [q if q > PIECE_ENDS_M[0] else 0.0 for q in cut],
                "against": bool(bad), "vouches": bool(not bad and own_ground and b - a >= PIECE_LONG_M)}

    def _pieces(self, places: list[dict[str, Any]], step: float) -> list[dict[str, Any]]:
        """The stripes past an end one after another that are cut short there, by a kerb that runs askew or a car on the
        crossing, but begin on the line where the others do. A doubtful one counts when the next vouches for it."""
        painted = [z for z in places if z["paint"]]
        usual, colours = float(np.median([z["level"] for z in painted])), self._colours(painted)
        x, out, sure = places[0 if step < 0 else -1]["x"], [], 0
        while len(out) < PIECES_MAX:
            tried = [(z["worth"] - 0.4 * abs(d), z) for d in (0, -0.05, 0.05, -0.1, 0.1, -0.15, 0.15)
                     if (z := self._piece(x + step + d, -np.sign(step), usual, *colours)) is not None]
            z = max(tried, key=lambda q: q[0])[1] if tried else None
            if z is None or len(out) > sure and not z["vouches"]:
                break
            out.append(z)
            x, sure = z["x"], sure if z["against"] else len(out)
        return out[:sure]

    def _under_cover(self, x: float, step: float) -> list[np.ndarray]:
        """The stripes past an end one after another that the photo does not show, under a car or in deep shade, but
        the carriageway goes on to: road by the map, in a row with road past the stripe's ends."""
        out = []
        while len(out) < COVERED_MAX:
            x += step
            rows = self._rows(x, 0.15)
            if rows.sum() < 8 or abs(x) > ACROSS_M - 1.2:
                break
            hidden, road, inside = (float(self._mean(q, x - 0.25, x + 0.25)[rows].mean())
                                    for q in ("hidden", "road", "inside"))
            row = float(self._mean("seen road", x - 0.25, x + 0.25)[self._rows(x, -ROW_M)].mean())
            if inside < 0.95 or hidden < 0.6 or road < 0.7 or row < 0.3:
                break
            out.append(self._ring(x))
        return out

    def _cut(self, z: dict[str, Any], inwards: float) -> list[float]:
        """How much shorter than the others a stripe is at its ends, where it does not go on under a car."""
        cut, s = [0.0, 0.0], self.skew * (z["x"] - self.first)
        own = z.get("own", ()) if z["paint"] and z["hidden"] < 0.4 else ()
        ends = [(0.0 if q is None else -q) for q in own] or cut
        seen = (_Y >= self.near + s + ends[0] + 0.1) & (_Y <= self.far + s - ends[1] - 0.1)
        for side, short in enumerate(ends):
            if SHORT_M < short < self.far - self.near - 1:
                gone = (_Y >= self.far + s - short + 0.2) & (_Y <= self.far + s) if side else \
                    (_Y >= self.near + s) & (_Y <= self.near + s + short - 0.2)
                cut[side] = 0.0 if self._under(z["x"], gone, seen, inwards) else short
        return cut

    def _measured(self, places: list[dict[str, Any]], painted: list[dict[str, Any]], off: np.ndarray) -> dict[str, Any]:
        gaps = np.diff([z["x"] for z in painted])
        many = np.maximum(np.round(gaps / self.pitch), 1)
        past = []
        for end, lo, hi in ((self.near, -0.85, -0.35), (self.far, 0.35, 0.85)):  # does the paint go on past the ends?
            on = []
            for z in painted:
                y = end + self.skew * (z["x"] - self.first)
                rows = (_Y >= y + lo) & (_Y <= y + hi)
                above = float(self._above(z["x"])[rows].mean()) if rows.any() else 0.0
                on.append(max(0.0, above) / max(z["level"], 0.1))
            past.append(float(np.median(on)))
        pitch = float(np.median(gaps / many))
        pieces = [self._pieces(places, -self.pitch), self._pieces(places, self.pitch)]
        ends = [(p[-1] if p else z)["x"] for p, z in zip(pieces, (places[0], places[-1]))]
        # a kerb that runs askew cuts the outermost stripes short, and they are drawn so: none more than the one
        # further out, for what is missing there is worn away or lies under a car
        short, middle = np.zeros((len(places), 2)), (places[0]["x"] + places[-1]["x"]) / 2
        for past_it, order in zip(pieces, (range(len(places)), range(len(places) - 1, -1, -1))):
            most = np.full(2, np.inf)
            for z in past_it[::-1]:
                z["cut"] = most = np.minimum(z["cut"], most)
            for k in order:
                most = np.minimum(self._cut(places[k], 1 if places[k]["x"] < middle else -1), most)
                if not most.any():
                    break
                short[k] = np.maximum(short[k], most)
        rings = [self._ring(z["x"], *cut) for z, cut in zip(places, short)]
        return {"rings": rings, "pieces": [[self._ring(z["x"], *z["cut"]) for z in p] for p in pieces],
                "under_cover": [self._under_cover(ends[0], -pitch), self._under_cover(ends[1], pitch)],
                "how": [z["how"] for z in places], "at": self.at, "deg": self.deg, "axis": self.along,
                "leans": self._leans(places),
                "shape": shapely.convex_hull(shapely.multipoints(np.vstack(rings))),
                "painted": len(painted), "gone": sum(z["how"] in ("worn", "bare") for z in places),
                "pitch": pitch, "side_by_side": float((many == 1).mean()),
                "length": self.far - self.near, "skew": self.skew, "off": float(np.median(off)),
                "ends": float((off <= 0.35).mean()), "past": max(past), "worth": sum(z["worth"] for z in painted),
                "level": float(np.median([z["level"] for z in painted])), "weakest": min(z["level"] for z in painted),
                "width": float(np.median([z["width"] for z in painted])),
                "hidden": float(np.median([z["hidden"] for z in painted])),
                "road": float(np.mean([z["road"] for z in places])), "swings": self._swings(painted)}

    def _swings(self, painted: list[dict[str, Any]]) -> float:
        """How much the ground between the stripes goes up and down in brightness, as a logarithm: nothing for one light
        all over, or for a crossing that runs from the sun into the shade."""
        light = np.log([max(float(self._colour_at((a["x"] + b["x"]) / 2).max()), 1.0)
                        for a, b in zip(painted[:-1], painted[1:])])
        return float(np.abs(np.diff(light)).sum() - abs(light[-1] - light[0]))


def _explained(z: dict[str, Any] | None, of: str = "painted") -> float:
    """How much paint a reading explains: metres of stripes that end where they should, all alike or each for what it
    is worth beside the others."""
    return 0.0 if z is None else z[of] * z["length"] * z["ends"] * max(0.0, 1 - z["off"] / 0.6)


def strength(z: dict[str, Any]) -> float:
    """How many clear stripes with their ends in line a reading is worth."""
    return z["painted"] * z["ends"] * min(1.0, z["level"] / 0.5) * max(0.0, 1 - z["off"] / 0.6)


def against(z: dict[str, Any]) -> list[str]:
    """What speaks against a reading being a zebra; nothing for a crossing. `z` is a reading with "rail" (on a tram
    track), "turned" (degrees off the course of the nearest roads, None without one near), "arrows" (how many of its
    stripes are arrows), "known" (OpenStreetMap has a crossing there) and "beside" (it continues an accepted one)."""
    n, gone, length, beside = z["painted"], z["gone"], z["length"], z.get("beside", False)
    known = z["known"] or beside
    usual, places = (0.88 if known else 0.93) <= z["pitch"] <= 1.17, len(z["rings"])
    out = []
    if not usual:  # between lane lines there are arrows, and the two make a wide comb of their own
        least, longest, level = (3, 9.0, 0.5) if beside else (4, 6.5, 0.6)
        clear = (n >= 5 and z["off"] <= 0.15 and z["ends"] >= 0.7) \
            or (n >= least and z["off"] <= 0.1 and z["ends"] >= 0.9 and z["level"] >= level)
        if not (1.3 <= z["pitch"] <= 1.75 and 3 <= length <= longest and z["level"] >= 0.5
                and z["side_by_side"] >= 0.7 and clear and z["arrows"] <= ARROWS_MAX):
            out.append("pitch")
    if not known and z["level"] < FAINT and z["swings"] > SWINGS_MAX:
        out.append("light")
    good = z["level"] >= FAINT and z["ends"] >= 0.6
    enough = n - gone >= (2 if known else 3) if good else n - 1.5 * gone >= 2.5
    if n == 3 and not known:  # nothing else speaks for so few, so each has to be clear: a kerb in the shade is not
        enough = enough and z["weakest"] >= 0.4
    if not enough or z["side_by_side"] < (0.35 if good and n >= 6 else 0.5):
        out.append("worn")
    if z["off"] > (OFF_KNOWN if known else OFF_MAX) or z["ends"] < (0.45 if known else 0.5):
        out.append("ends")
    clear = z["level"] >= 0.6 and z["ends"] >= 0.9 and z["off"] <= 0.12
    if clear and z["known"]:  # OpenStreetMap has crossings of cycle paths too, which are no carriageway
        on_road = 0.0
    else:
        on_road = 0.25 if clear and n >= 6 else 0.3 if known else 0.45  # six wherever they lie: a car park
    if z["road"] < on_road and not z["rail"]:
        out.append("road")
    if not 0.3 <= z["width"] <= 0.78:
        out.append("width")
    if z["level"] < 0.15:
        out.append("level")
    many = n >= (5 if known else 8) and z["ends"] >= 0.8 and 0.95 <= z["pitch"] <= 1.06 \
        and (known or z["level"] >= 0.6)  # so many side by side are nothing else, if they are short
    if length < (2.4 if known else 2.5) and not many:
        out.append("short")
    if length > 9 and not (n >= 6 and z["level"] >= 0.5 and z["ends"] >= 0.7 and gone <= 1):
        out.append("long")
    if n <= 4 and (z["hidden"] >= 0.5 or z["level"] < (0.3 if known else 0.42) or length < 2.5):
        out.append("few")
    one_gone = known and places == 4 and z["level"] >= 0.6 and z["ends"] >= 0.9
    if n == 3 and (places > 3 and not one_gone or z["level"] < 0.5 or z["ends"] < 0.8 or (z["past"] > 0.4 and not known)
                   or length > (8.5 if beside or z["level"] >= 0.8 and z["off"] <= 0.1 else 6.5)):
        out.append("few")
    if z["turned"] is not None and z["turned"] > 50 and not z["rail"] \
            and not (z["level"] >= 0.6 and z["ends"] >= 0.8 and z["off"] <= 0.12):
        out.append("turned")
    if strength(z) < (STRENGTH_KNOWN if known else STRENGTH):
        out.append("weak")
    return out


def on_line(g: Any, reach: float, at: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per place whether it lies within `reach` of a line, and the cosine between that line's course there and `u`."""
    p = shapely.points(at)
    s = shapely.line_locate_point(g, p)
    d = shapely.get_coordinates(shapely.line_interpolate_point(g, np.minimum(s + 1.5, g.length))) \
        - shapely.get_coordinates(shapely.line_interpolate_point(g, np.maximum(s - 1.5, 0.0)))
    return shapely.distance(g, p) <= reach, np.abs(d @ u) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)


class Roads:
    """The carriageways' lines, for the course beside a crossing and the road it belongs to."""

    def __init__(self, roads: list[dict[str, Any]]):
        self.ids, self.lines, self.half = [], [], []
        for r in roads:
            if r.get("level") == "road" and len(r.get("line", [])) >= 2:
                self.ids.append(r["id"])
                self.half.append(float(r.get("width_m") or 6.0) / 2)
                self.lines.append(LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]))
        self.tree = shapely.STRtree(self.lines) if self.lines else None

    def turned(self, k: int, p: Any, axis: np.ndarray) -> float:
        """Degrees between the stripes and the road's course beside them."""
        g = self.lines[k]
        at = g.project(p)
        a, b = g.interpolate(max(0.0, at - 2.0)), g.interpolate(min(g.length, at + 2.0))
        t = np.array([b.x - a.x, b.y - a.y])
        return float(np.degrees(np.arccos(min(1.0, abs(float(t @ axis)) / max(float(np.linalg.norm(t)), 1e-9)))))

    def course(self, road: str | None, p: Any, like: np.ndarray) -> np.ndarray:
        """The unit course of a road beside a point, pointing the way `like` does, or `like` itself without a road."""
        if road is None:
            return like
        g = self.lines[self.ids.index(road)]
        at = g.project(p)
        a, b = g.interpolate(max(0.0, at - 2.0)), g.interpolate(min(g.length, at + 2.0))
        t = np.array([b.x - a.x, b.y - a.y])
        return t / max(float(np.linalg.norm(t)), 1e-9) * (1.0 if t @ like >= 0 else -1.0)

    def span(self, road: str | None, a: np.ndarray, b: np.ndarray) -> list[float] | None:
        """From where to where the line from a to b reaches across a road: offsets from the road's own line at the
        middle, left of its direction positive, as the lane lines carry theirs."""
        if road is None:
            return None
        g = self.lines[self.ids.index(road)]
        p = shapely.Point((np.asarray(a) + np.asarray(b)) / 2)
        foot = g.interpolate(g.project(p))
        at = g.project(p)
        q, r = g.interpolate(max(0.0, at - 1.0)), g.interpolate(min(g.length, at + 1.0))
        t = np.array([r.x - q.x, r.y - q.y]) / max(float(np.hypot(r.x - q.x, r.y - q.y)), 1e-9)
        left = np.array([-t[1], t[0]])
        return [round(v, 2) for v in sorted(float((np.asarray(c) - (foot.x, foot.y)) @ left) for c in (a, b))]

    def crossed(self, at: np.ndarray, across: np.ndarray) -> list[float]:
        """How far from a place, along a crossing's way, the roads' lines cross it."""
        way = LineString([at - ACROSS_M * across, at + ACROSS_M * across])
        points = [p for k in self.about(way, 0.0) for p in shapely.get_parts(self.lines[k].intersection(way))]
        return sorted(float((np.array(p.centroid.coords[0]) - at) @ across) for p in points)

    def across(self, at: np.ndarray, u: np.ndarray, rails: Any = ()) -> float:
        """The share of the places along a mark that runs the way of `u` which lie on a carriageway, or a tram track
        (`rails`, lines), that it runs across."""
        on, line = np.zeros(len(at), dtype=bool), LineString(at[[0, -1]])
        ways = [(self.lines[k], self.half[k] + ROAD_MORE_M) for k in self.about(line, ROAD_REACH_M)]
        for g, reach in ways + [(g, RAIL_M) for g in rails if g.distance(line) < RAIL_M]:
            near, cos = on_line(g, reach, at, u)
            on |= near & (cos <= np.cos(np.radians(OFF_DEG)))
        return float(on.mean())

    def within(self, at: np.ndarray, u: np.ndarray) -> float:
        """How far out a mark that runs the way of `u` lies on the carriageway it runs along: 0 in the middle, 1 at the
        edge, more beside it; the least of several, and infinite with none."""
        p = shapely.Point(at)
        return min((self.lines[k].distance(p) / self.half[k] for k in self.about(p, ROAD_REACH_M)
                    if self.turned(k, p, u) <= ALONG_DEG), default=float("inf"))

    def about(self, shape: Any, reach: float) -> list[int]:
        found = [] if self.tree is None else self.tree.query(shape, predicate="dwithin", distance=reach)
        return [int(k) for k in found]

    def owner(self, centre: Any, axis: np.ndarray) -> str | None:
        """The road a crossing belongs to: the nearest whose course is the stripes', else the nearest."""
        near = sorted((self.lines[k].distance(centre), k) for k in self.about(centre, ROAD_REACH_M))
        along = [k for _, k in near if self.turned(k, centre, axis) <= ROAD_DEG]
        return self.ids[along[0]] if along else self.ids[near[0][1]] if near else None


def _turn(a: float, b: float) -> float:
    """Degrees between two courses."""
    return abs((a - b + 90) % 180 - 90)


def _in_line(z: dict[str, Any], o: dict[str, Any]) -> bool:
    """Whether crossing z continues crossing o on the other side of an island."""
    if _turn(z["deg"], o["deg"]) > 8 or abs(z["length"] - o["length"]) > 1.5 \
            or not 0.5 <= shapely.distance(z["shape"], o["shape"]) <= 8:
        return False
    d = np.array([z["shape"].centroid.x - o["shape"].centroid.x, z["shape"].centroid.y - o["shape"].centroid.y])
    across = float(d @ np.array([o["axis"][1], -o["axis"][0]]))
    return abs(float(d @ o["axis"]) - o["skew"] * across) <= 1.5 and abs(across) >= 2


class Look:
    """One look at the photo for zebras: `bright` is its brightness, `road` the carriageways (what it shows of them,
    and by the map where shade or a car hides them), `unseen` what it does not show the ground of
    (lane_trace.paint_mask), `known` where OpenStreetMap has a crossing: [[e, n], ...], `arrows` the paint of the
    arrows already read, as shapes. `value` is that brightness with red counted half, `base` the ground's beside each
    pixel, for the readers of other blocks of paint."""

    def __init__(self, bright: np.ndarray, road: np.ndarray, unseen: np.ndarray, photo: Any,
                 roads: list[dict[str, Any]], known: Any = (), arrows: Any = ()):
        cool = np.maximum(photo.rgb[..., 1], photo.rgb[..., 2]).astype(np.float32)
        self.value = np.minimum(bright, cool + RED_FREE_V + RED_SHARE * np.maximum(bright - cool, 0))
        stands, self.base = _standing(self.value, photo.pixel)
        self.share, self.turn, self.pitch, cell = _beat(stands, photo.pixel)
        h, w = self.share.shape
        k = int(round(cell / photo.pixel))

        def cells(layer: np.ndarray) -> np.ndarray:
            return layer[:h * k, :w * k].reshape(h, k, w, k).mean(axis=(1, 3), dtype=np.float32)

        self.e = photo.e0 + (np.arange(w) + 0.5) * k * photo.px_e
        self.n = photo.n1 - (np.arange(h) + 0.5) * k * photo.px_n
        self.ground, self.lines = _Ground(stands, road, unseen, photo), Roads(roads)
        self.on_road, self.bright, self.above = cells(road), cells(self.value), cells(stands >= 0.35)
        self.unseen = cells(unseen)
        rails = [LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]).buffer(RAIL_M) for r in roads
                 if r.get("level") == "rail" and len(r.get("line", [])) >= 2]
        self.tracks = shapely.unary_union(rails) if rails else None
        self.points = shapely.points(np.asarray(known, dtype=np.float64).reshape(-1, 2))
        self.arrows = shapely.union_all(list(arrows))

    def _told(self, z: dict[str, Any]) -> dict[str, Any]:
        """The reading with what the site says of its place, and what speaks against it."""
        centre, near = z["shape"].centroid, self.lines.about(z["shape"], 6.0)
        rail = self.tracks is not None and z["shape"].intersection(self.tracks).area >= 0.3 * z["shape"].area
        stripes = [Polygon(r) for r in z["rings"]]
        z.update(rail=rail, arrows=sum(s.intersection(self.arrows).area >= ARROW_ON * s.area for s in stripes),
                 turned=min((self.lines.turned(m, centre, z["axis"]) for m in near), default=None),
                 known=bool(len(self.points)) and float(shapely.distance(self.points, z["shape"]).min()) <= KNOWN_M,
                 road_id=self.lines.owner(centre, z["axis"]) if rail or z["road"] >= 0.25 else None)
        z["against"] = against(z)
        return z

    def readings(self) -> list[dict[str, Any]]:
        """Every reading with what speaks against it ("against", see there), those with nothing against them first,
        the strongest first, none of them over another."""
        domain = ndimage.binary_dilation(self.on_road >= 0.5, iterations=int(1.2 / CELL_M))
        if self.tracks is not None:
            domain |= shapely.contains_xy(self.tracks, *np.meshgrid(self.e, self.n))
        for e, n in shapely.get_coordinates(self.points):  # crossings of cycle paths too, which are no carriageway
            domain[np.ix_(np.abs(self.n - n) <= KNOWN_M, np.abs(self.e - e) <= KNOWN_M)] = True
        share = np.where(domain, self.share, 0)
        i, j = np.nonzero((share >= BEAT_MIN) & (share >= ndimage.maximum_filter(share, 5)))
        places = np.column_stack([self.e[j], self.n[i]])
        starts = _starts(self.ground, places, self.turn[i, j].astype(float), self.pitch[i, j].astype(float))
        found: list[dict[str, Any]] = []
        left: list[dict[str, Any]] = []
        for q in np.argsort(-starts[:, 4] * np.where(starts[:, 1] < 1.2, 1.0, 0.6)):
            at, start = places[q], starts[q]
            if start[3] < 3 or any(shapely.dwithin(z["shape"], shapely.Point(at), 0.8) for z in found) \
                    or sum(np.hypot(*(z["at"] - at)) < 1.2 and _turn(z["deg"], start[0]) < 8 for z in left) >= TRIES:
                continue
            z = _Reading(self.ground, at, *start[:3], self.lines).reading()
            if z is None:
                continue
            z = self._again(self._told(z))
            (left if z["against"] else found).append(z)
        for z in left:  # a crossing goes on across an island or the tram tracks
            if any(_in_line(z, o) for o in found):
                z["beside"] = True
                z["against"] = against(z)
                if not z["against"]:
                    found.append(z)
        kept: list[dict[str, Any]] = []
        for z in sorted(found, key=lambda z: -strength(z)):
            if all(z["shape"].intersection(o["shape"]).area <= 0.25 * min(z["shape"].area, o["shape"].area)
                   for o in kept):
                kept.append(z)
        return kept + [z for z in left if z["against"]]

    def _again(self, z: dict[str, Any]) -> dict[str, Any]:
        """The crossing read once more from its middle, the way its stripes run or else as it was read, when that
        explains more of it: a start at its edge, or on two stripes that run askew, may have seen only a part."""
        if z["against"] and abs(z["leans"]) < LEAN_DEG:
            return z
        middle = z["rings"][len(z["rings"]) // 2].mean(axis=0)
        for deg, of, more in ((z["deg"] - z["leans"], "painted", 1.0), (z["deg"], "worth", 1.05)):
            other = _Reading(self.ground, middle, deg, z["pitch"], 0.0, self.lines).reading()
            if other is not None and not self._told(other)["against"] \
                    and (z["against"] or _explained(other, of) > more * _explained(z, of)):
                return other
        return z

    def find(self) -> list[dict[str, Any]]:
        """The zebras on the photo's carriageways and tram tracks, and where OpenStreetMap has a crossing, west to
        east: {"id", "road" (the nearest road running along the stripes; None on a cycle path), "centre", "length_m"
        (along the stripes), "width_m" (across them, from the first to the last), "kind": "zebra", "stripes": [ring,
        ...] (closed), "filled" (the stripes the photo shows no paint of: worn away, or under a car), "added" (how
        many those are), "axis": [de, dn] (along the stripes), "source": "orthophoto", "guessed": False, "traced":
        True}, in EPSG:2180."""
        read = sorted((z for z in self.readings() if not z["against"]), key=lambda z: float(z["shape"].centroid.x))
        out = []
        for z in read:
            others = [o["shape"] for o in read if o is not z]
            rings, how = z["rings"], z["how"]
            for told, past in (("paint", z["pieces"]), ("hidden", z["under_cover"])):
                before, after = ([r for r in side if not any(o.intersects(Polygon(r)) for o in others)]
                                 for side in past)
                rings = before[::-1] + rings + after
                how = [told] * len(before) + how + [told] * len(after)
            middles = np.array([r.mean(axis=0) for r in rings])
            filled = [k for k, q in enumerate(how) if q != "paint"]
            across = np.array([z["axis"][1], -z["axis"][0]])
            out.append({"id": f"crossing-trace-{len(out)}", "road": z["road_id"],
                        "centre": np.round(middles.mean(axis=0), 3).tolist(), "length_m": round(z["length"], 2),
                        "width_m": round(float(np.ptp(middles @ across)) + STRIPE_M, 2), "kind": "zebra",
                        "stripes": [np.round(np.vstack([r, r[:1]]), 3).tolist() for r in rings],
                        "filled": filled, "added": len(filled), "axis": np.round(z["axis"], 4).tolist(),
                        "source": "orthophoto", "guessed": False, "traced": True})
        return out

    def bare(self, shape: Any) -> bool:
        """Whether the photo shows plain ground where a crossing should be: road in good light, without a zebra's beat
        about it and with next to nothing that stands out on it."""
        x0, y0, x1, y1 = shape.bounds
        j = np.flatnonzero((self.e >= x0 - 3) & (self.e <= x1 + 3))
        i = np.flatnonzero((self.n >= y0 - 3) & (self.n <= y1 + 3))
        if x0 < self.e[0] or x1 > self.e[-1] or y0 < self.n[-1] or y1 > self.n[0]:
            return False
        window = np.ix_(i, j)
        on = shapely.contains_xy(shape, *np.meshgrid(self.e[j], self.n[i]))
        about = shapely.contains_xy(shape.buffer(3), *np.meshgrid(self.e[j], self.n[i]))
        return bool(on.any()) and float(self.share[window][about].max()) < BARE_BEAT \
            and float(self.above[window][on].mean()) < BARE_STANDS and float(self.unseen[window][on].mean()) < 0.2 \
            and float(self.on_road[window][on].mean()) >= 0.8 and float(np.median(self.bright[window][on])) >= BARE_V
