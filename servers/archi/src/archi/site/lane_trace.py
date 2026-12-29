"""Lane lines traced from the paint itself, as curves in the world, wherever the paint leads.

The road frame (lane_detect) reads a street as offsets from one OpenStreetMap centre line, which holds on a
straight street and fails where lanes fan out, bend or run on through a junction: no constant offset follows
them. Here the carriageways only say where to look, and loosely: the OpenStreetMap strips are the seed of the
road surface the photo shows (road_surface), so that a lane the way's width does not reach, and the box of a
junction between the ways, are looked at too. Inside it a pixel is paint when it is colourless and brighter than the asphalt
right beside it: the surface is a grey opening wider than any line, which follows the edge of a shadow
exactly, and the floor under paint sinks with the surface, so the dashes in a tower's shadow are read at
half the brightness of the ones in the sun. The paint is thinned to one-pixel ridges, the ridges walked into strokes
(a dash, a stretch of a continuous line), and the strokes chained end to end across the gaps of a broken
line into one curve each: a lane line is a sequence of strokes that continue each other, within DASH gap
and a small bend. The curve is a smooth one through the middles of the dashes (`smooth`), in EPSG:2180, and is
then laid back on the paint: the painted runs and gaps under it say where the line is broken and where
continuous (`stretches`), and it is cut where one turns into the other, as before most junctions.

What is deliberately left out: anything thicker than a lane line (zebra stripes, stop lines, arrows, cars) is
cut away before thinning, so the strokes are lines only. A stroke along no road, or in the midst of parallel ones, is
seldom a lane line; it is one where it carries a sure line on, as the lines of a turning lane do across a junction
(`_continued`). The ground of the hatched areas (hatched.find) is theirs: their border is drawn with them. Each line's
sign (`sign_of`) comes from its own dashes and gaps, its width and what the direction field found beside it. A double
line is one here, a band of paint, and is taken apart later (doubles.split).
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.interpolate import make_smoothing_spline
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import substring

from . import lane_detect as LD
from . import (arrows, bars, coloured, flow, hatched, lane_class, limits, markings, masks, pictograms, road_surface,
               rows, symbols, words, zebras)

MARGIN_M = 0.5  # the carriageway widened by this: the kerb line is the carriageway's own edge
GROW_MAX_M = 12.0  # and grown into contiguous asphalt up to this far beyond that (a lane the way's width misses, a
CELL_M = 1.0  # junction box), cell by cell: a cell is asphalt when ASPHALT_SHARE of its pixels are paint, or have the
ASPHALT_SHARE = 0.7  # road's own colour (off_tint, up to ASPHALT_TINT) and lie within ASPHALT_BELOW_V / ASPHALT_ABOVE_V
ASPHALT_TINT = 12  # of the seed's surface brightness: pavers are paler and warmer, and a zebra is paint and asphalt
ASPHALT_BELOW_V, ASPHALT_ABOVE_V = 35, 12
ASPHALT_SHARES = (0.25, 0.6)  # the seed's brightness is taken at these quantiles per block (shadow and sun),
SEED_BLOCK_SHARE = 0.25  # from the blocks the seed covers by this share at least
SHADOW_V = 70  # a surface darker than this is in shadow, where any dark ground up to ASPHALT_TINT_SHADOW off the
ASPHALT_TINT_SHADOW = 35  # road's colour counts as asphalt: the seed's brightness says nothing there
HOLE_MAX_M2 = 60.0  # an island of non-asphalt this small inside the grown corridor (a car, an arrow) is part of it
FOOTPRINT_M = 1.0  # buildings, widened by this, are never asphalt: a grey roof beside the street is one otherwise
SIDE_M = (0.4, 0.55, 0.7)  # a lane line has asphalt on both sides, sampled at these offsets; a kerb, a platform
SIDE_MIN = 0.5  # edge or a roof edge has pavement on one: a line with under this share of asphalt on a side goes,
EDGE_ABOVE_V = 40  # unless it is an edge line (P-7) beside the kerb: paint brighter than that side by this, with
EDGE_NEAR_M = 0.2  # asphalt still at this offset (the strip between the line and the kerb), where a kerb has its
# pavement. Judged per line, not per stroke: a parked car is beside one dash of a broken line, not beside the line
EDGE_STEP_M = (1.9, 2.15)  # a broken edge line (P-7a, P-7c: 1 m of paint and 1 m bare) runs where a bus bay or an
EDGE_STEPS, EDGE_DASHES = 0.08, 0.2  # entrance is paved otherwise. Dashes this far from one to the next, the steps
EDGE_DASH_M, EDGE_ROW = 1.3, 5  # and the lengths spread by no more than these shares, no longer than this on the
# average, are one from so many in a row on with asphalt on one side, and from one fewer with asphalt on both
OPEN_M = 0.8  # the road surface beside a pixel: a grey opening this wide, wider than a zebra stripe, so that it
#               holds every line and stripe above it, and still follows the edge of a shadow or a kerb exactly
SUNLIT_V = 105  # an asphalt surface this bright (as the opening sees it) is in full sun, where paint must reach
SHADOW_FLOOR_V = 70  # lane_detect.PAINT_MIN_V; darker surfaces lower that floor in proportion, never below this,
SHADE_V = 80  # and a surface up to this dark a little more: in the shade of a building fresh paint is this many times
SHADE_RATIO = 1.4  # as bright as the asphalt beside it, where in the sun it is twice as bright; but that holds only
EVEN_M, EVEN_SHARE = 4.0, 0.25  # where no more than this share of the ground around is so bright: the flecks of sun
#                                 under a tree would drown the dashes among them
SHADOW_ABOVE = 0.7  # and the margin above the surface shrinks in shadow to this share, since contrast shrinks too
WEAK = 0.6  # hysteresis in shadow (SHADOW_V): a pixel at this share of the margin (and WEAK_FLOOR_V under the floor)
WEAK_FLOOR_V = 15  # is paint when it touches paint that passes in full, so a dim dash keeps its whole length
MEND_PX = 3  # the paint closed by this many pixels: a worn or shadowed line reads as a chain of specks otherwise
CONTRAST_MAX = 120  # paint further above the surface than this is white all the same
HOLE_PX = 60  # and holes in it up to this many pixels filled: a hole makes the thinning draw a ring, not a line
HATCH_M = 2.2  # a stroke with parallel strokes (HATCH_DEG) beside it within this, on both sides or two on one side,
HATCH_DEG = 20.0  # is a stripe of a hatched area (P-21), not a lane line; lanes are wider apart
HATCH_NEAR_M = 0.3  # closer than this is a double line's other half, or the same line's continuation
HATCH_ALONG_DEG = 15.0  # a hatched stroke within this of the field's course, where the field is this sure
HATCH_ALONG_COHERENCE = 0.8  # (every source agrees), is a lane line between two others, not a stripe;
HATCH_LONG_M = 8.0  # and so is one this long wherever the field is sure at all: no stripe is
SURFACE_M = 10.0  # the road surface's brightness is taken per block this big (longer than any marking)
DEPTH_M = 1.0  # how deep in the paint a pixel lies is worked out no further than this
THICK_M = 0.26  # paint wider than twice this (zebra stripes and stop lines at 0.5 m, which blur to 0.6; arrows, cars)
THICK_CLEAR_M = 0.20  # is not a lane line, and the lane lines are kept clear of it by this much; a dash in shadow blurs to 0.4
WIDTH_MIN_M, WIDTH_MAX_M = 0.06, 0.50  # a stroke's mean width: a 0.12 m line blurs to about 0.2 m at 5 cm pixels
STROKE_MIN_M = 0.6  # a stroke shorter than this is a speck (a P-1 dash is at least 1 m)
SPUR_M = 0.5  # a side branch of a ridge shorter than this (a nick, a car's edge) is pruned
TANGENT_M = 1.0  # a stroke's direction at its end is taken from its last metre
GAP_MAX_M = 14.0  # the longest gap of a broken line that is still one line (lane_detect.DASH_MAX_GAP_M)
LONG_GAP_M = 6.0  # a gap longer than this is bridged only between strokes at least DASH_MIN_M long: a speck of a
DASH_MIN_M = 1.0  # worn line or a car's edge does not start a line across half a junction
BEND_DEG = 25.0  # the most the next stroke may turn from this one's end direction
ACROSS_M = 0.25  # how far beside this stroke's course the next may start, plus ACROSS_PER_M for every metre of gap
ACROSS_PER_M = 0.06  # (a curve: 0.06 m per metre is a 1 in 17 bend over the gap)
LINE_MIN_M = 3.0  # a chain this long, or of two strokes, is a lane line; a lone short dash is not
DASH_JOIN_M = 0.5  # painted runs closer than this along a line are one dash split by a nick, not a dash and a gap
SMOOTH = 0.5  # how stiff the curve through a line's dashes is (the smoothing spline's lam): stiffer cuts a bend's
#               corner by more than the paint is wide, softer follows the ridge from pixel to pixel
SMOOTH_STEP_M = 0.2  # the dashes are sampled this often, their ends left out by this much: the thinned ridge turns
SMOOTH_TRIM_M = 0.3  # towards a corner of the paint there
SMOOTH_OUT_M = 0.06  # a sample this far off the curve counts half in the next of SMOOTH_ROUNDS
SMOOTH_ROUNDS = 4
CURVE_STEP_M = 1.0  # the curve is written as points this far apart
UNDER_STEP_M = 0.05  # the paint under a line is read this often along it
RUN_MIN_M = 0.5  # a painted run shorter than this is a speck, not a dash
RUN_END_M = 0.1  # a dash reads longer than it is painted by this at each end (the blur)
DASH_LONG_M = 5.0  # the longest dash of the standard is 4 m: what a run has beyond this costs the reading as a
LONG_COST = 2.0  # broken line this much per metre, in metres of bare continuous line
GAP_REAL_M = 0.7  # the shortest gap of the standard is 1 m, less the blur: a shorter one, or one under GAP_REAL of the
GAP_REAL = 0.25  # dashes beside it (a P-6 line's 2 m between 4 m, blurred), is a worn patch, no part of a pattern,
WORN_COST_M = 1.0  # and costs that reading this much
TURN_COST_M = 2.0  # what a change from broken to continuous or back costs, or an opening in a continuous line
BEATS_M = (1.8, 1.9, 2.0, 2.1, 2.2)  # P-1d and P-1e have 1 m of paint and 1 m bare, often laid as 1.4 and 0.6: the
#                      paint mask closes gaps that short, but the brightness along the line beats with this period,
BEAT = 0.26  # by this share of the paint's contrast (0.3 to 0.55 on such lines, 0.12 at the most on continuous ones)
BEAT_WINDOW_M = 6.0  # over this much of the line
BEAT_COST = 2.0  # a gap in that rhythm counts this many times over against a continuous line
BESIDE_M = (0.45, 0.55, 0.65)  # the asphalt beside a line is taken this far off it, on the darker side of the two
WIDE_RATIO = 1.3  # a line this much wider than the site's 0.12 m lines (NARROW_SIGNS, known by their pattern), or else
WIDE_MIN_M = 0.26  # than its median line and than this, is a 0.24 m line: a 0.12 m line reads 0.15 to 0.25 m at 5 cm
NARROW_SIGNS = ("P-1a", "P-1b", "P-6")  # pixels, a 0.24 m one 0.3 to 0.35
FOLLOW_STEP_M = 0.5  # the field's course is followed from a stroke's end in steps this long
FOLLOW_SLACK = 1.3  # for up to this times the longest gap: a bend is longer than its chord
FOLLOW_COHERENCE = 0.5  # and only where the field knows its course this well: in a junction box it does not
OBLIQUE_DEG = 40.0  # a stroke this far off a course every source agrees on (OBLIQUE_COHERENCE) is not a lane
OBLIQUE_COHERENCE = 0.8  # line's end (a hatching bar, a stop line's piece); a turning lane's guide line through a
#                          junction box runs 25 to 30 degrees off the straight lanes' course and is one
ALONG_DEG = 30.0  # a stroke runs along its road when it is within this of the road's direction; a hatched area's
ALONG_LONG_DEG = 60.0  # strokes and a stop line do not. A long stroke (ALONG_LONG_M) may lean further: a guide
ALONG_LONG_M = 8.0  # line through a junction can be 40 degrees off the OpenStreetMap way it is nearest to
BAR_CLEAR_M = 0.1  # the paint of a zebra or a stop line reaches this far beyond its rectangle
MARKS_NEAR_M = 6.0  # a cycle path or a car park beside the road has bicycles, wheelchairs and hatched areas too, this
#                     far from it. The marks hatched areas are looked for in are the thin paint there: what
MARKS_THICK_M, MARKS_CLEAR_M = 0.42, 0.55  # is wider than twice this goes, with what lies this near its core; and
MARKS_SPUR_M, MARKS_MIN_M = 0.3, 0.2  # side branches and marks shorter than these
AREA_CLEAR_M = 0.25  # the border of a hatched area as the photo shows it lies within this of where it is drawn
ON_GAP_M, ON_SURE_M = 4.5, 4.0  # a doubtful stroke carries a line on that is this near and this long without it,
ROW_STROKES, ROW_SURE = 4, 2  # or belongs to a row of so many dashes, so many of them sure,
ROW_DASH_M, ROW_EVEN = 4.8, 0.4  # none longer than this, their lengths spread by no more than this share and each a
ROW_STEP = 0.25  # step from the last, or two where one is hidden, give or take this share of a step
CORNER_DEG, CORNER_M = 40.0, 0.4  # a stroke is cut where it turns by more than this over so much on each side
OUTLINE_M = 4.0  # and where no piece of it is this long it was the outline of a car, a tree or a sign, not lines
ALONG_REACH_M = 12.0  # the roads a stroke may run along: every one within this of its middle, since in a junction
#                       the nearest way is not the one a short dash follows
CLOSE_M, CLOSE_DEG, CLOSE_ACROSS_M = 4.0, 15.0, 0.5  # two continuous lines whose ends face each other over this much,
CLOSE_PAINT = 0.7  # in one course give or take this, are one where this share of the gap between them is painted
COURSE_M = 2.0  # a line keeps its course over a gap: from this far before the gap to as far after it, it turns by
COURSE_DEG, COURSE_R_M = 12.0, 22.0  # less than this, or in a bend no tighter than this. Only a row of so many dashes
COURSE_ROW = 3  # turns more, as the lines that lead a turning lane do; past any other sharp turn lies a car's edge, a
#                 mast, a kerb, or the end of another line
OFF_GAP, OFF_EVEN = 1.5, 0.25  # past a gap this many times the usual one, in a row whose steps differ by no more than
OFF_STEP, OFF_DEG = 0.2, 2.0  # this share, a last dash this share of a step off the beat that turns this much is none
SIMPLIFY_M = 0.06


def corridor(roads: list[dict[str, Any]]) -> list[Any]:
    """The carriageways to look in, widened by MARGIN_M."""
    out = []
    for r in roads:
        if r.get("level") != "road" or len(r.get("line", [])) < 2:
            continue
        out.append(LineString(np.asarray(r["line"], dtype=np.float64)[:, :2])
                   .buffer(float(r["width_m"]) / 2 + MARGIN_M, cap_style="flat"))
    return out


def _leaning(buildings: list[dict[str, Any]]) -> list[Any]:
    tall = []
    for b in buildings:
        h = float(b["top_h"]) - float(b["base_h"])
        if h >= LD.LEAN_MIN_HEIGHT_M and len(b["footprint"]) >= 3:
            tall.append(Polygon(b["footprint"]).buffer(min(LD.LEAN * h, LD.LEAN_MAX_M)))
    return tall


def _block_surface(value: np.ndarray, where: np.ndarray, block_px: int, share: float = LD.ROAD_V_SHARE,
                   min_px: int = 400) -> np.ndarray:
    """The road surface's brightness over the image: the `share` quantile of the pixels `where` in each block
    of block_px, spread back over the block; a block with under min_px such pixels takes the nearest value (a
    sliver of the carriageway at a block's edge is kerb and pavement as much as asphalt)."""
    h, w = value.shape
    nb_i, nb_j = -(-h // block_px), -(-w // block_px)
    out = np.full((nb_i, nb_j), np.nan)
    for bi in range(nb_i):
        for bj in range(nb_j):
            sl = (slice(bi * block_px, (bi + 1) * block_px), slice(bj * block_px, (bj + 1) * block_px))
            v = value[sl][where[sl]]
            if len(v) >= min_px:
                out[bi, bj] = np.quantile(v, share)
    if np.isnan(out).all():
        out[:] = float(np.median(value[where])) if where.any() else 0.0
    elif np.isnan(out).any():
        idx = ndimage.distance_transform_edt(np.isnan(out), return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    full = np.repeat(np.repeat(out, block_px, axis=0), block_px, axis=1)
    return full[:h, :w]


def _cells(mask: np.ndarray, cell: int) -> np.ndarray:
    """The share of true pixels in each cell x cell block of mask."""
    h, w = mask.shape
    nb_i, nb_j = -(-h // cell), -(-w // cell)
    pad = np.zeros((nb_i * cell, nb_j * cell), dtype=np.float32)
    pad[:h, :w] = mask
    return pad.reshape(nb_i, cell, nb_j, cell).mean(axis=(1, 3))


def grow(seed: np.ndarray, value: np.ndarray, tint: np.ndarray, unseen: np.ndarray, paint: np.ndarray,
         surface: np.ndarray, pixel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The seed corridor grown into the asphalt around it, cell by cell (CELL_M): a cell is asphalt when
    ASPHALT_SHARE of its pixels look like the seed's own surface (within ASPHALT_BELOW_V / ASPHALT_ABOVE_V of its
    brightness, up to ASPHALT_TINT off its colour) or are paint. Islands up to HOLE_MAX_M2 inside are filled, and only
    cells connected to the seed and within GROW_MAX_M of it are taken. In shadow (SHADOW_V) any dark ground is
    asphalt too. Returns (corridor, asphalt, bare): every sunlit asphalt cell whether taken or not, and the pixels
    that look like bare asphalt at all."""
    h, w = seed.shape
    cell = max(4, int(round(CELL_M / pixel)))
    block = max(20, int(round(SURFACE_M / pixel)))
    # two quantiles of the seed's brightness per block: where a block straddles a shadow's edge, the lower one
    # is the shadowed asphalt and the upper the sunlit, and asphalt is what lies near either
    like = np.zeros_like(seed)
    for share in ASPHALT_SHARES:
        ref = _block_surface(value, seed & ~unseen, block, share, int(block * block * SEED_BLOCK_SHARE))
        like |= (value >= ref - ASPHALT_BELOW_V) & (value <= ref + ASPHALT_ABOVE_V)
    bare = ~unseen & like & (tint <= ASPHALT_TINT)
    sun = bare | (paint & ~unseen)
    shadow = ~unseen & (surface <= SHADOW_V) & (value <= surface + ASPHALT_ABOVE_V) & (tint <= ASPHALT_TINT_SHADOW)
    sun_cells = _cells(sun, cell) >= ASPHALT_SHARE
    cells = sun_cells | (_cells(sun | shadow, cell) >= ASPHALT_SHARE)
    seeds = _cells(seed, cell) > 0
    region = cells | seeds
    holes, n = ndimage.label(~region)
    if n:
        area = np.bincount(holes.ravel())[1:] * CELL_M * CELL_M
        edge = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
        small = np.zeros(n + 1, dtype=bool)
        small[1:] = area <= HOLE_MAX_M2
        small[edge] = False
        region |= small[holes]
    labels, n = ndimage.label(region)
    touching = np.zeros(n + 1, dtype=bool)
    touching[np.unique(labels[seeds])] = True
    touching[0] = False
    region = touching[labels] & (ndimage.distance_transform_edt(~seeds) <= GROW_MAX_M / CELL_M)
    up = lambda m: np.repeat(np.repeat(m, cell, axis=0), cell, axis=1)[:h, :w]
    return seed | up(region), up(sun_cells), bare | shadow


def surface_of(value: np.ndarray, pixel: float) -> np.ndarray:
    """The road surface's brightness beside every pixel: a grey opening OPEN_M wide. It removes anything
    bright and narrower than OPEN_M (every line and stripe) and keeps everything wider (a car, a pavement, the
    sunlit side of a shadow's edge) as surface, so paint is what stands above it."""
    px = max(3, int(round(OPEN_M / pixel)) | 1)
    return ndimage.grey_opening(value.astype(np.uint8), size=(px, px)).astype(np.int16)


def paint_of(value: np.ndarray, surface: np.ndarray, pixel: float) -> np.ndarray:
    """Pixels above the surface beside them by lane_detect's margin, shrunk to SHADOW_ABOVE of it in shadow, and above
    a floor that is PAINT_MIN_V in full sun (SUNLIT_V) and sinks with the surface to SHADOW_FLOOR_V; in even shade
    (SHADE_V, EVEN_SHARE) only SHADE_RATIO of the surface is asked for. With hysteresis in shadow, where the pixels at
    WEAK of that around them count too (in the sun that would only widen every line towards the thick-paint cut)."""
    s = surface.astype(np.float32)
    above = LD.PAINT_ABOVE_ROAD * np.clip((255 - s) / (255 - LD.ROAD_DARK_V), 0.0, 1.0) \
        * np.clip(s / LD.ROAD_DARK_V, SHADOW_ABOVE, 1.0)

    def reading(times: Any, dark: float) -> np.ndarray:
        floor = np.clip(times * s, SHADOW_FLOOR_V, LD.PAINT_MIN_V)
        strong = (value >= s + above) & (value >= floor)
        weak = strong | ((s <= dark) & (value >= s + WEAK * above) & (value >= floor - WEAK_FLOOR_V))
        return ndimage.binary_propagation(strong, mask=weak)

    full = LD.PAINT_MIN_V / SUNLIT_V
    low = reading(np.interp(s, (SHADE_V, SUNLIT_V), (SHADE_RATIO, full)), SHADE_V)
    even = ndimage.uniform_filter(low.astype(np.float32), int(EVEN_M / pixel) | 1) <= EVEN_SHARE
    return np.where(even, low, reading(full, SHADOW_V))


def off_tint(rgb: np.ndarray, surface: np.ndarray, road: np.ndarray) -> np.ndarray:
    """How far each pixel's colour lies from the road's own: how far apart its channels are once the colour of the
    bare `road` at the same surface brightness is taken away (road_surface.tint_of)."""
    c = rgb.astype(np.int16)
    red, blue = c[:, :, 0] - c[:, :, 1], c[:, :, 2] - c[:, :, 1]
    for channel in (red, blue):
        own = road_surface.tint_of(channel, surface, road)
        channel -= np.rint(own).astype(np.int16)[surface // road_surface.TINT_V]
    return np.maximum(np.maximum(red, blue), 0) - np.minimum(np.minimum(red, blue), 0)


def paint_mask(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
               land: dict[str, Any] | None = None, lean_mask: bool = True, with_raw: bool = False) -> Any:
    """(paint, looked, ground): the paint pixels of the carriageways, the pixels the photo shows of those
    carriageways at all, and the ground a lane line may lie on (for the sides of a stroke): what looks like asphalt
    anywhere and, on the carriageways, the paint and what road_surface is sure of whatever its brightness (a patch, a
    paler lane). Off them what looks like paint is a pavement or a roof.
    With `with_raw`, three masks and three brightnesses more: the paint anywhere the photo shows it, carriageway or
    not, for what reaches off the road mask; the pixels the photo cannot see through (deep shade, colour, greenery, a
    building), for what may hide a mark; the contrast, how far each pixel stands above the road surface beside it (up
    to CONTRAST_MAX, none where nothing is seen), for paint too worn to be in any mask; that surface; the photo's
    brightness; and the carriageways with what the map has of them where the photo cannot see through.
    The carriageways are the road surface the photo shows (road_surface, from the strips and `land`: the job's
    street land and greenery), or the strips grown by the brightness rule where the photo cannot teach."""
    h, w = photo.h, photo.w
    shapes = corridor(roads)
    if not shapes:
        empty, dark = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=np.uint8)
        return (*(empty.copy() for _ in range(5)), dark, dark.copy(), dark.copy(), empty.copy()) if with_raw \
            else (empty, empty.copy(), empty.copy())
    seed = LD._mask(shapes, (0, 0, w, h), photo.to_px)
    mx = photo.rgb.max(axis=2).astype(np.int16)
    surface = surface_of(mx, photo.pixel)
    unseen = LD.hides(photo.rgb, surface)
    footprints = [Polygon(b["footprint"]).buffer(FOOTPRINT_M) for b in buildings if len(b.get("footprint", [])) >= 3]
    if footprints or photo.coarse:
        unseen |= LD._mask(footprints + photo.coarse, (0, 0, w, h), photo.to_px)
    paint = paint_of(mx, surface, photo.pixel)
    tint = off_tint(photo.rgb, surface, seed & ~unseen & ~paint)
    looked, asphalt, ground = grow(seed, mx, tint, unseen, paint, surface, photo.pixel)
    found = road_surface.surface(photo, roads, buildings, land)
    if found["voted"]:
        looked = found["road"]
    looked &= ~unseen
    if lean_mask:
        # a tall facade leaning over the street hides it, but only where the photo shows the facade and not the
        # asphalt of the carriageway (the strip itself, or sunlit asphalt: a dark roof in shadow looks like neither)
        lean = [g for g in _leaning(buildings) if any(g.intersects(s) for s in shapes)]
        if lean:
            looked &= ~(LD._mask(lean, (0, 0, w, h), photo.to_px) & ~asphalt & ~seed)
    raw = paint & ~unseen
    paint &= looked
    ground |= paint
    if found["voted"]:
        ground |= looked & found["sure"]
    paint = ndimage.binary_closing(paint, structure=np.ones((MEND_PX, MEND_PX), dtype=bool)) & looked
    if with_raw:
        raw = ndimage.binary_closing(raw, structure=np.ones((MEND_PX, MEND_PX), dtype=bool)) & ~unseen
        contrast = np.where(unseen, 0, np.clip(mx - surface, 0, CONTRAST_MAX)).astype(np.uint8)
        raw = _fill_small_holes(raw, HOLE_PX)
        return (_fill_small_holes(paint, HOLE_PX), looked, ground, raw, unseen, contrast, surface, mx,
                looked | (seed & unseen))
    return _fill_small_holes(paint, HOLE_PX), looked, ground


def _fill_small_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    holes, n = ndimage.label(~mask)
    if not n:
        return mask
    area = np.bincount(holes.ravel())
    small = area <= max_px
    small[0] = False
    small[np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))] = False
    return mask | small[holes]


def lines_only(paint: np.ndarray, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """The paint without its thick parts (stripes, stop lines, arrows, cars), and how deep in the paint each pixel lies
    (masks.depth), which gives every ridge pixel half the line's width."""
    dt = masks.depth(paint, DEPTH_M / pixel)
    core = dt > THICK_M / pixel
    if core.any():
        paint = paint & ~masks.within(core, (THICK_M + THICK_CLEAR_M) / pixel)
    return paint, dt


def thin(mask: np.ndarray) -> np.ndarray:
    """The mask reduced to its one-pixel ridges (8-connected), after Guo and Hall (1989). The better known way of Zhang
    and Suen wipes a line two pixels wide out where it runs at 45 degrees, as every turning lane somewhere does."""
    img = np.pad(mask, 1).astype(bool)
    flat, w = img.ravel(), img.shape[1]
    at = np.flatnonzero(flat)  # only the pixels still set are looked at: paint is a few in a hundred of a photo
    around = (-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1)  # from the pixel above, clockwise
    while True:
        changed = False
        for first in (True, False):
            p = np.stack([flat[at + d] for d in around])
            one, two = p | np.roll(p, 1, axis=0), p | np.roll(p, -1, axis=0)  # each with the one before it, the next
            groups = (~p[::2] & two[1::2]).sum(axis=0, dtype=np.uint8)
            beside = np.minimum(one[::2].sum(axis=0, dtype=np.uint8), two[::2].sum(axis=0, dtype=np.uint8))
            a = 0 if first else 4  # the right side's edge in one turn, the left side's in the other
            free = ~((p[a] | p[a + 1] | ~p[(a + 3) % 8]) & p[a + 2])
            kill = (groups == 1) & (beside >= 2) & (beside <= 3) & free
            if kill.any():
                flat[at[kill]] = False
                at = at[~kill]
                changed = True
        if not changed:
            break
    return _unclutter(img[1:-1, 1:-1])


def _ring_groups() -> np.ndarray:
    """For each of the 256 patterns of a pixel's eight neighbours, how many 8-connected groups they form (the
    diagonal neighbours of one another counted as touching, which a walk around the ring misses)."""
    at = [(0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0)]
    out = np.zeros(256, dtype=np.uint8)
    for code in range(256):
        m = np.zeros((3, 3), dtype=bool)
        for k, (i, j) in enumerate(at):
            if code >> k & 1:
                m[i, j] = True
        out[code] = ndimage.label(m, structure=_EIGHT)[1]
    return out


def _unclutter(skel: np.ndarray) -> np.ndarray:
    """Thinning leaves two-pixel-thick runs on diagonals and extra pixels at corners, which split a stroke for no
    reason: a pixel whose neighbours, two or more, stay one connected group without it is removed, one at a time,
    until only true junctions have three."""
    groups = _ring_groups()
    skel = np.pad(skel, 1).copy()
    flat, w = skel.ravel(), skel.shape[1]
    around = (-w, -w + 1, 1, w + 1, w, w - 1, -1, -w - 1)  # from the pixel above, clockwise, as in _ring_groups
    while True:
        at = np.flatnonzero(flat)
        ring = np.stack([flat[at + d] for d in around])
        many = ring.sum(axis=0, dtype=np.uint8) >= 2
        crowded = set(at[many].tolist())
        # one at a time, from the top: those free to go now, and the crowded ones a removal beside them may free
        todo = at[many][groups[(1 << np.arange(8)) @ ring[:, many]] == 1].tolist()
        removed, last = False, -1
        while todo:
            k = heappop(todo)
            if k == last:
                continue
            last = k
            beside = [flat[k + d] for d in around]
            if sum(beside) >= 2 and groups[sum(1 << b for b, on in enumerate(beside) if on)] == 1:
                flat[k] = False
                removed = True
                for d in around:
                    if d > 0 and k + d in crowded:
                        heappush(todo, k + d)
        if not removed:
            break
    return skel[1:-1, 1:-1]


_EIGHT = np.ones((3, 3), dtype=int)


def _degree(skel: np.ndarray) -> np.ndarray:
    return ndimage.convolve(skel.astype(np.uint8), _EIGHT, mode="constant") - skel.astype(np.uint8)


def _prune(skel: np.ndarray, spur_px: int) -> np.ndarray:
    """Side branches shorter than spur_px, ending free, removed: at a junction with a longer way on, every
    such branch; at the forked end of a stroke (nothing longer goes on), all but the longest, which is the
    stroke's own end. Twice, since removing one can free another."""
    skel = skel.copy()
    for _ in range(2):
        deg = _degree(skel)
        ends = np.argwhere(skel & (deg == 1))
        spurs: dict[tuple[int, int], list[list[tuple[int, int]]]] = {}
        specks = []
        for i, j in ends:
            path = [(i, j)]
            ci, cj = i, j
            junction = None
            while len(path) <= spur_px:
                nbrs = [(ci + di, cj + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                        if (di or dj) and 0 <= ci + di < skel.shape[0] and 0 <= cj + dj < skel.shape[1]
                        and skel[ci + di, cj + dj] and (ci + di, cj + dj) not in path]
                if not nbrs:  # an isolated short piece: a speck, gone
                    specks.append(path)
                    break
                ci, cj = nbrs[0]
                if _degree_at(skel, ci, cj) >= 3:  # reached a junction: the path was a side branch
                    junction = (ci, cj)
                    break
                path.append((ci, cj))
            if junction is not None:
                spurs.setdefault(junction, []).append(path)
        for path in specks:
            for q in path:
                skel[q] = False
        for (ci, cj), paths in spurs.items():
            branches = _degree_at(skel, ci, cj)
            if branches - len(paths) >= 1:  # a longer way goes on from here: every spur is a side branch
                drop = paths
            else:  # the stroke ends here in a fork: keep the longest tine
                drop = sorted(paths, key=len)[:-1]
            for path in drop:
                for q in path:
                    skel[q] = False
    return skel


def _degree_at(skel: np.ndarray, i: int, j: int) -> int:
    i0, i1 = max(0, i - 1), min(skel.shape[0], i + 2)
    j0, j1 = max(0, j - 1), min(skel.shape[1], j + 2)
    return int(skel[i0:i1, j0:j1].sum()) - 1


def strokes_of(skel: np.ndarray, dt: np.ndarray, pixel: float) -> list[dict[str, Any]]:
    """The skeleton split at its junctions and each piece walked end to end: [{"px": (n, 2) pixel coordinates
    in order, "width_m"}]."""
    deg = _degree(skel)
    pieces = skel & (deg <= 2)
    labels, n = ndimage.label(pieces, structure=_EIGHT)
    if not n:
        return []
    out = []
    where = ndimage.find_objects(labels)
    for k, sl in enumerate(where, start=1):
        if sl is None:
            continue
        sub = labels[sl] == k
        pts = np.argwhere(sub)
        if len(pts) < 2:
            continue
        pts += np.array([sl[0].start, sl[1].start])
        order = _walk(pts)
        if len(order) < 2:
            continue
        width = 2 * float(dt[order[:, 0], order[:, 1]].mean()) * pixel
        out.append({"px": order, "width_m": width})
    return out


def _walk(pts: np.ndarray) -> np.ndarray:
    """The pixels of one simple path in order, from an end; a ring starts anywhere."""
    cells = {(int(i), int(j)) for i, j in pts}
    nbrs = {c: [(c[0] + di, c[1] + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                if (di or dj) and (c[0] + di, c[1] + dj) in cells] for c in cells}
    ends = [c for c, nb in nbrs.items() if len(nb) == 1]
    start = ends[0] if ends else next(iter(cells))
    order = [start]
    seen = {start}
    cur = start
    while True:
        nxt = [c for c in nbrs[cur] if c not in seen]
        if not nxt:
            break
        # prefer a 4-neighbour so the walk does not cut corners and skip a pixel
        nxt.sort(key=lambda c: abs(c[0] - cur[0]) + abs(c[1] - cur[1]))
        cur = nxt[0]
        seen.add(cur)
        order.append(cur)
    return np.asarray(order, dtype=np.int64)


def _roads_index(roads: list[dict[str, Any]]) -> tuple[list[LineString], Any]:
    geoms = [LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    return geoms, (shapely.STRtree(geoms) if geoms else None)


def _road_bearings(geoms: list[LineString], tree: Any, p: np.ndarray, reach: float) -> list[np.ndarray]:
    """The unit directions of the roads within reach of the point, each where it is nearest to the point; the
    nearest road alone when none is within reach."""
    if tree is None:
        return []
    pt = shapely.Point(p)
    idx = list(tree.query(pt.buffer(reach)))
    if not idx:
        idx = [int(tree.nearest(pt))]
    out = []
    for i in idx:
        g = geoms[int(i)]
        s = g.project(pt)
        a = np.asarray(g.interpolate(max(0.0, s - 1.0)).coords[0])
        b = np.asarray(g.interpolate(min(g.length, s + 1.0)).coords[0])
        v = b - a
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            out.append(v / n)
    return out


def along_road(pts: np.ndarray, length: float, geoms: list[LineString], tree: Any) -> bool:
    """Does the stroke run along a road near it? Its chord against the direction of every road within
    ALONG_REACH_M of its middle."""
    v = pts[-1] - pts[0]
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return False
    mid = pts[len(pts) // 2]
    bearings = _road_bearings(geoms, tree, mid, ALONG_REACH_M)
    if not bearings:
        return True
    limit = np.cos(np.radians(ALONG_LONG_DEG if length >= ALONG_LONG_M else ALONG_DEG))
    return any(abs(float(v @ t)) / n >= limit for t in bearings)


def _world(photo: LD.Photo, px: np.ndarray) -> np.ndarray:
    return photo.world(px[:, 0], px[:, 1])


def _tangent(pts: np.ndarray, at_end: bool, reach: float) -> np.ndarray:
    """The unit direction pointing OUT of the polyline at its start (at_end False) or its end, averaged over
    the last `reach` metres."""
    seg = pts[::-1] if at_end else pts
    d = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    k = int(np.searchsorted(s, reach))
    k = max(1, min(k, len(seg) - 1))
    v = seg[0] - seg[k]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def chain(strokes: list[dict[str, Any]], field: Any = None) -> list[list[tuple[int, bool, np.ndarray | None]]]:
    """Strokes linked end to end into chains: [(stroke index, reversed, the bridge from the previous stroke's
    end to this one's start, or None when the two are joined straight)] in order along each chain.

    Two ends link when the gap between them is at most GAP_MAX_M, each stroke's outward direction points at
    the other's end within BEND_DEG, and the other end lies within ACROSS_M + ACROSS_PER_M per metre of gap
    beside this stroke's course. With a direction field (flow.Field) the course is first the field's: from this
    stroke's end the lanes are followed through the field (`_follow`), and where the other end lies that far
    beside the followed course the bridge is that course, which bends with the lane where a straight chord
    would not. Otherwise the chord is the course, as without a field, except for an end that runs across a
    course every source agrees on (OBLIQUE), which links to nothing. A "doubtful" stroke (_continued) is no lane of
    the field's, and its course is always the chord. The best links (shortest gap, straightest) are taken first, each
    end once."""
    if not strokes:  # a street with nothing on it but a crossing
        return []
    ends = []  # (stroke, at_end, point, outward tangent)
    for k, s in enumerate(strokes):
        pts = s["pts"]
        ends.append((k, False, pts[0], _tangent(pts, False, TANGENT_M)))
        ends.append((k, True, pts[-1], _tangent(pts, True, TANGENT_M)))
    cos_bend = np.cos(np.radians(BEND_DEG))
    cands = []
    bridges: dict[tuple[int, int], np.ndarray] = {}
    P = np.array([e[2] for e in ends])
    tree = cKDTree(P)
    paths = [None] * len(ends)
    if field is not None:
        paths = [None if strokes[k].get("doubtful") else _follow(field, p, t, GAP_MAX_M * FOLLOW_SLACK + 1.0)
                 for k, _, p, t in ends]
    for a, (ka, ea, pa, ta) in enumerate(ends):
        if paths[a] is OBLIQUE:
            continue
        for b in tree.query_ball_point(pa, GAP_MAX_M):
            kb, eb, pb, tb = ends[b]
            if kb == ka or b <= a or paths[b] is OBLIQUE:
                continue
            v = pb - pa
            gap = float(np.linalg.norm(v))
            if gap < 1e-6:
                continue
            if gap > LONG_GAP_M and min(strokes[ka]["length_m"], strokes[kb]["length_m"]) < DASH_MIN_M:
                continue
            placed = _place(paths[a], pb, gap) if paths[a] is not None else None
            if placed is not None:  # the course bends with the field: the gap is along it, the across beside it
                along, across, t_end, bridge = placed
                if float(tb @ -t_end) >= cos_bend and across <= ACROSS_M + ACROSS_PER_M * along:
                    bend = 1 - float(ta @ -tb)
                    cands.append((along + 20 * across + 10 * bend, a, b))
                    bridges[(a, b)] = bridge
                    bridges[(b, a)] = bridge[::-1]
                    continue
            # the chord: where the field has no course, or the strokes leave it (a turning lane's guide line
            # through a junction box runs across the straight lanes' course, which is the field's there)
            u = v / gap
            # a points along u, b points back along -u, and the two run nearly parallel
            if float(ta @ u) < cos_bend or float(tb @ -u) < cos_bend or float(ta @ -tb) < cos_bend:
                continue
            across = abs(float(ta[0] * v[1] - ta[1] * v[0]))
            if across > ACROSS_M + ACROSS_PER_M * gap:
                continue
            bend = 1 - float(ta @ -tb)
            cands.append((gap + 20 * across + 10 * bend, a, b))
    cands.sort()
    link: dict[int, int] = {}
    for _, a, b in cands:
        if a in link or b in link:
            continue
        link[a] = b
        link[b] = a
    # follow the links: stroke k has ends 2k (start) and 2k + 1 (end). A stroke walked reversed is entered by
    # its end and left by its start. Coming through a link to a stroke's start means walking it forward, to
    # its end means walking it reversed.
    def entry(k: int, rev: bool) -> int:
        return 2 * k + (1 if rev else 0)

    def exit_(k: int, rev: bool) -> int:
        return 2 * k + (0 if rev else 1)

    done = set()
    chains = []
    for k in range(len(strokes)):
        if k in done:
            continue
        cur, rev = k, False
        seen = {k}
        while entry(cur, rev) in link:  # back to the chain's first stroke
            other = link[entry(cur, rev)]
            nk = other // 2
            if nk in seen:
                break
            seen.add(nk)
            # we arrive at the previous stroke's exit: its end if `other` is odd (walked forward), else its start
            cur, rev = nk, other % 2 == 0
        out = []
        seen = set()
        bridge = None
        while cur not in seen:
            seen.add(cur)
            done.add(cur)
            out.append((cur, rev, bridge))
            if exit_(cur, rev) not in link:
                break
            other = link[exit_(cur, rev)]
            bridge = bridges.get((exit_(cur, rev), other))
            cur, rev = other // 2, other % 2 == 1
        chains.append(out)
    return chains


OBLIQUE = np.zeros((0, 2))  # _follow's answer for an end that runs across the field's course


def _follow(field: Any, p: np.ndarray, t: np.ndarray, length: float) -> np.ndarray | None:
    """The lanes' course from p along t through the field, FOLLOW_STEP_M at a time for up to `length`: (n, 2)
    points starting at p; None where the field has no course there (incoherent, or off the road) or t leaves its
    course by more than BEND_DEG; OBLIQUE where it leaves a course every source agrees on (OBLIQUE_COHERENCE) by
    more than OBLIQUE_DEG: a hatching bar, a stop line's piece, not the end of a lane line, and it links to nothing."""
    cos_bend, cos_oblique = np.cos(np.radians(BEND_DEG)), np.cos(np.radians(OBLIQUE_DEG))
    e, n = float(p[0]), float(p[1])
    de, dn, coherence = field.course_at(e, n, t)
    if not (de or dn) or coherence < FOLLOW_COHERENCE:
        return None
    along = de * t[0] + dn * t[1]
    if along < cos_bend:
        return OBLIQUE if coherence >= OBLIQUE_COHERENCE and along < cos_oblique else None
    pts = [(e, n)]
    gone = 0.0
    while gone < length:
        e, n = e + de * FOLLOW_STEP_M, n + dn * FOLLOW_STEP_M
        ve, vn, coherence = field.course_at(e, n, (de, dn))
        if not (ve or vn) or coherence < FOLLOW_COHERENCE:
            break
        pts.append((e, n))
        de, dn = ve, vn
        gone += FOLLOW_STEP_M
    return np.asarray(pts) if len(pts) > 1 else None


def _place(path: np.ndarray, pb: np.ndarray, gap: float
           ) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Where the other end lies against the followed course: (the length along the course to the point nearest
    it, its distance beside the course, the course's direction there, the course up to there as the bridge),
    or None when the course does not reach that far (then the chord decides)."""
    d = np.linalg.norm(path - pb, axis=1)
    k = int(np.argmin(d))
    along = k * FOLLOW_STEP_M
    if k == 0 or k == len(path) - 1 or along < gap / FOLLOW_SLACK:
        return None
    t = path[k] - path[k - 1]
    t /= max(float(np.linalg.norm(t)), 1e-9)
    rel = pb - path[k]
    across = abs(float(t[0] * rel[1] - t[1] * rel[0]))
    return along + float(rel @ t), across, t, path[1:k + 1]


def sides_of(pts: np.ndarray, ground: np.ndarray, value: np.ndarray, photo: LD.Photo) -> dict[str, Any]:
    """What lies beside the stroke: sampled every half metre along it, at SIDE_M across on each side (left, right
    of its course): {"hits": [asphalt samples per side], "total": [samples per side], "side_v": [the brightness
    of the samples off asphalt per side], "own_v": the brightness along the stroke itself}."""
    g = LineString(pts)
    n = max(2, int(g.length / 0.5) + 1)
    at = np.linspace(0.0, g.length, n)
    place = lambda s: shapely.get_coordinates(shapely.line_interpolate_point(g, s))
    mids = place(at)
    t = place(np.minimum(at + 0.25, g.length)) - place(np.maximum(at - 0.25, 0.0))
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    normal = np.column_stack([-t[:, 1], t[:, 0]])

    def px(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        jj = ((q[:, 0] - photo.e0) / photo.px_e).astype(int)
        ii = ((photo.n1 - q[:, 1]) / photo.px_n).astype(int)
        ok = (ii >= 0) & (ii < photo.h) & (jj >= 0) & (jj < photo.w)
        return ii[ok], jj[ok]

    out: dict[str, Any] = {"hits": [0, 0], "total": [0, 0], "near": [0, 0], "side_v": [[], []], "own_v": []}
    ii, jj = px(mids)
    out["own_v"] = value[ii, jj].tolist()
    for side, sign in enumerate((1.0, -1.0)):
        for d in SIDE_M:
            ii, jj = px(mids + sign * d * normal)
            on = ground[ii, jj]
            out["hits"][side] += int(on.sum())
            out["total"][side] += int(ii.size)
            out["side_v"][side].extend(value[ii[~on], jj[~on]].tolist())
        ii, jj = px(mids + sign * EDGE_NEAR_M * normal)
        out["near"][side] += int(ground[ii, jj].sum())
    return out


def _sides_of_chain(strokes: list[dict[str, Any]], members: list[tuple[int, bool]]) -> dict[str, Any]:
    """The sides of a chain, its members' sides summed in the chain's own direction (a reversed stroke's left
    is the chain's right)."""
    agg: dict[str, Any] = {"hits": [0, 0], "total": [0, 0], "near": [0, 0], "side_v": [[], []], "own_v": []}
    for k, rev in members:
        sd = strokes[k]["sides"]
        agg["own_v"].extend(sd["own_v"])
        for side in (0, 1):
            src = 1 - side if rev else side
            agg["hits"][side] += sd["hits"][src]
            agg["total"][side] += sd["total"][src]
            agg["near"][side] += sd["near"][src]
            agg["side_v"][side].extend(sd["side_v"][src])
    return agg


def asphalt_beside(sides: dict[str, Any]) -> bool:
    """Is this a line on the road: asphalt on both sides (SIDE_MIN of the samples), or an edge line beside the
    kerb, with a strip of asphalt (at EDGE_NEAR_M) between it and whatever lies on the side that is not asphalt,
    and brighter than that by EDGE_ABOVE_V? A kerb, a platform edge or a roof edge has its pavement right
    beside it."""
    own = float(np.median(sides["own_v"])) if sides["own_v"] else 0.0
    for side in (0, 1):
        total = sides["total"][side]
        if not total or sides["hits"][side] / total >= SIDE_MIN:
            continue
        if sides["near"][side] / (total / len(SIDE_M)) < SIDE_MIN:
            return False
        beside = sides["side_v"][side]
        if not beside or own - float(np.percentile(beside, 75)) < EDGE_ABOVE_V:
            return False
    return True


def _on_the_road(strokes: list[dict[str, Any]], chains: list[list[Any]]) -> list[list[Any]]:
    """The chains with asphalt beside them (asphalt_beside), and of the others the rows of dashes in them that only a
    broken edge line has: the ground beside that is often no asphalt, and a kerb or a car may go on from its end."""
    out = []
    for members in chains:
        turned = [(k, rev) for k, rev, _ in members]
        if asphalt_beside(_sides_of_chain(strokes, turned)):
            out.append(members)
            continue
        for a, b in _edge_rows([strokes[k] for k, _ in turned]):
            sides = _sides_of_chain(strokes, turned[a:b])
            most = max(hits / max(total, 1) for hits, total in zip(sides["hits"], sides["total"]))
            if asphalt_beside(sides) or (b - a >= EDGE_ROW and most >= SIDE_MIN):
                out.append(members[a:b])
    return out


def _edge_rows(line: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """The stretches of a chain's strokes that have the beat of a broken edge line, the longest first found."""
    mids = np.array([(s["pts"][0] + s["pts"][-1]) / 2 for s in line])
    long, steps = np.array([s["length_m"] for s in line]), np.hypot(*np.diff(mids, axis=0).T)

    def beats(a: int, b: int) -> bool:
        step, dash = steps[a:b - 1], long[a:b]
        return bool(EDGE_STEP_M[0] <= step.mean() <= EDGE_STEP_M[1] and step.std() <= EDGE_STEPS * step.mean()
                    and dash.mean() <= EDGE_DASH_M and dash.std() <= EDGE_DASHES * dash.mean())

    out, a = [], 0
    while a + EDGE_ROW - 1 <= len(line):
        b = next((b for b in range(len(line), a + EDGE_ROW - 2, -1) if beats(a, b)), None)
        if b is not None:
            out.append((a, b))
        a = b if b is not None else a + 1
    return out


def hatching(strokes: list[dict[str, Any]]) -> list[bool]:
    """Which strokes are stripes of a hatched area: for each, the parallel strokes (within HATCH_DEG) that lie
    beside it, overlapping it along its course, between HATCH_NEAR_M and HATCH_M across. One on each side, or two
    on one side at offsets at least HATCH_NEAR_M apart, is hatching; a lane line has at most one neighbour that
    close, on one side (the pieces of a broken line beside it lie at one offset and count once)."""
    n = len(strokes)
    if n < 3:
        return [False] * n
    mids = np.array([s["pts"].mean(axis=0) for s in strokes])
    dirs = np.array([s["pts"][-1] - s["pts"][0] for s in strokes])
    lens = np.linalg.norm(dirs, axis=1)
    dirs = dirs / np.maximum(lens, 1e-9)[:, None]
    half = np.array([s["length_m"] for s in strokes]) / 2
    tree = cKDTree(mids)
    cos_lim = np.cos(np.radians(HATCH_DEG))
    out = [False] * n
    for i in range(n):
        reach = half[i] + HATCH_M + half.max() if n < 2000 else half[i] + HATCH_M + 10.0
        left: list[float] = []
        right: list[float] = []
        for j in tree.query_ball_point(mids[i], reach):
            if j == i or abs(float(dirs[i] @ dirs[j])) < cos_lim:
                continue
            rel = mids[j] - mids[i]
            across = float(dirs[i][0] * rel[1] - dirs[i][1] * rel[0])
            along = float(rel @ dirs[i])
            if not (HATCH_NEAR_M < abs(across) <= HATCH_M) or abs(along) > half[i] + half[j]:
                continue
            (left if across > 0 else right).append(abs(across))
        distinct = lambda offs: len(offs) > 1 and max(offs) - min(offs) > HATCH_NEAR_M
        out[i] = (bool(left) and bool(right)) or distinct(left) or distinct(right)
    return out


def trace(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
          land: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every lane line the paint shows, one entry for each continuous or broken stretch of it: [{"line": [[e, n],
    ...], "type": "continuous" | "dashed", "width_m", "length_m", "painted_m", "strokes" (its painted runs), "gaps_m"
    (the gaps between them), "dashes" (where along the line each run is)}], in EPSG:2180, in the paint's own course.
    `land` as for paint_mask."""
    return read_paint(photo, roads, buildings, land)["lines"]


def read_paint(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
               land: dict[str, Any] | None = None, crossings: Any = ()) -> dict[str, Any]:
    """Everything one reading of the paint gives: {"lines": the lane lines as trace gives them, each with "flow"
    (what travels on its sides, flow.sides_of_line), its type and its sign (sign_of); "gaps": painted_gaps' between
    them, for close_gaps; "arrows": arrows.find's;
    "field": the direction field (flow.Field) or None; "zebras": zebras.Look.find's; "look": that look, which also
    says where there is none; "cycle_crossings" and "stop_lines": rows.find's, the second with bars.find's;
    "hatching": hatched.find's; "symbols": pictograms.find's, words.find's and limits.find's; "classifier": what
    lane_class dropped before the chaining; "tones": the colours of the ground (coloured.tones); "surface" and "road":
    paint_mask's}.
    `crossings` is where OpenStreetMap has a crossing: [[e, n], ...]."""
    paint, looked, ground, raw, unseen, contrast, surface, bright, road = \
        paint_mask(photo, roads, buildings, land, with_raw=True)
    colours = {"tones": coloured.tones(photo, road), "surface": surface, "road": road}
    if not paint.any():
        return {"lines": [], "gaps": [], "arrows": [], "field": None, "zebras": [], "look": None, "cycle_crossings": [],
                "stop_lines": [], "hatching": [], "classifier": None, "symbols": [], **colours}
    every = _strokes_of(paint, ground, photo, roads)
    strokes, striped = _apart(every)
    # an arrow lies along its lane, whose course the lines and the ways give; then it says which way the lane runs
    found_arrows = arrows.find(contrast, surface, looked, photo, roads,
                               flow.build(photo, looked, strokes, [], roads), ground)
    field = flow.build(photo, looked, strokes, found_arrows, roads)
    strokes, had = _along_after_all(strokes, striped, field)[0], len(strokes)
    if len(strokes) > had:
        field = flow.build(photo, looked, strokes, found_arrows, roads)
    look = zebras.Look(bright, road, unseen, photo, roads, crossings,
                       [symbols.shape_of(a["shape"]) for a in found_arrows])
    found_zebras = look.find()
    had, found_arrows = len(found_arrows), arrows.off_crossings(found_arrows, found_zebras)
    if len(found_arrows) < had:  # one that is none has pointed the traffic somewhere
        field = flow.build(photo, looked, strokes, found_arrows, roads)
    bands = bars.bands(paint, looked, bright, road, found_zebras, look.lines, photo)
    cycle_crossings, block_lines = rows.find(look, road, found_zebras, photo, roads, bands)
    crossed = found_zebras + cycle_crossings
    stops = block_lines + bars.find(bands, crossed, block_lines, lane_class.symbol_shapes(found_arrows, []), look.lines)
    shapes = lane_class.symbol_shapes(found_arrows, crossed, block_lines)
    areas = hatched.find(contrast, unseen, road, _marks(raw, looked, photo), shapes, photo)
    grounds = [Polygon(rings[0], rings[1:]) for a in areas for rings in a["outline"]]
    lettering: list[dict[str, Any]] = []
    for reader in (words, limits):
        found = reader.find(contrast, raw, looked, photo, roads, field, shapes + grounds)
        lettering += found
        shapes += [shapely.MultiPoint(np.vstack([rings[0] for rings in s["shape"] + s.get("red", [])])).convex_hull
                   for s in found]
    # sorted again now that the signs' own paint is known: beside a hatched area, a word or a crossing a lane line has
    # parallel strokes enough to look like a stripe itself
    in_area, in_sign = lane_class.inside(every, grounds), lane_class.inside(every, shapes)
    strokes, striped = _apart([s for s, a, b in zip(every, in_area, in_sign) if not (a or b)])
    strokes, striped = _along_after_all(strokes, striped, field)
    signs_own = [s for s, a, b in zip(every, in_area, in_sign) if s["along"] and b and not a]
    read = lane_class.classify(strokes + signs_own,
                               striped + _apart([s for s, a in zip(every, in_area) if a])[1], field,
                               chain(strokes, field), shapes)
    strokes = [s for s, keep in zip(strokes, read["keep"]) if keep]
    strokes += _continued(strokes, striped + [s for s, a, b in zip(every, in_area, in_sign)
                                              if not (s["along"] or a or b)], field)
    # a lane line is not painted on a crossing, a stop line or a hatched area, whose own paint would read as its piece
    closed = [shapely.MultiPoint(np.vstack(z["stripes"])).convex_hull.buffer(BAR_CLEAR_M) for z in crossed]
    closed += [g.buffer(AREA_CLEAR_M) for g in grounds]
    bars_at = closed + [LineString(s["line"]).buffer(max(s["width_m"], markings.STOP_LINE_M) / 2 + BAR_CLEAR_M)
                        for s in stops]
    lines = _lines_of(strokes, field, raw, unseen, shapely.unary_union(bars_at) if bars_at else None, photo)
    gaps = painted_gaps(lines, raw, shapely.unary_union(closed) if closed else None, photo)
    for x in lines:
        x["flow"] = flow.sides_of_line(field, np.asarray(x["line"]))
        x.update(sign_of(x))
    narrow = [x["width_m"] for x in lines if x["sign"] in NARROW_SIGNS]
    if narrow:
        wide_from = WIDE_RATIO * float(np.median(narrow))
    else:
        wide_from = max(WIDE_MIN_M, WIDE_RATIO * float(np.median([x["width_m"] for x in lines]))) if lines else WIDE_MIN_M
    for x in lines:
        x.update(sign_of(x, wide_from))
    signs = pictograms.find(contrast, surface, road, _beside(looked, MARKS_NEAR_M, photo), photo, shapes + grounds)
    return {"lines": lines, "gaps": gaps, "arrows": found_arrows, "field": field, "zebras": found_zebras, "look": look,
            "cycle_crossings": cycle_crossings, "stop_lines": stops, "hatching": areas, "classifier": read["summary"],
            "symbols": signs + lettering, **colours}


def read_bars(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
              land: dict[str, Any] | None = None, crossings: Any = ()) -> dict[str, Any]:
    """What lies across the road, and nothing else: {"traced_crossings": zebras and the squares of cycle crossings,
    "traced_stops": stop and give-way lines, "look": where the photo shows no zebra}. For a photo of a country whose
    lane paint and signs the rest of the reader does not know."""
    paint, looked, _, _, unseen, _, _, bright, road = paint_mask(photo, roads, buildings, land, with_raw=True)
    if not paint.any():
        return {"traced_crossings": [], "traced_stops": [], "look": None}
    look = zebras.Look(bright, road, unseen, photo, roads, crossings, [])
    found = look.find()
    bands = bars.bands(paint, looked, bright, road, found, look.lines, photo)
    cycle, blocks = rows.find(look, road, found, photo, roads, bands)
    stops = blocks + bars.find(bands, found + cycle, blocks, lane_class.symbol_shapes([], []), look.lines)
    return {"traced_crossings": found + cycle, "traced_stops": stops, "look": look}


def _apart(strokes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(the strokes that run along a road, those of them left out that look like stripes (`hatching`))."""
    along = [s for s in strokes if s["along"]]
    flags = hatching(along)
    return [s for s, f in zip(along, flags) if not f], [s for s, f in zip(along, flags) if f]


def _along_after_all(strokes: list[dict[str, Any]], striped: list[dict[str, Any]], field: Any
                     ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The two lists of `_apart`, set right by the field: three lane lines close together (about a tram track, a bus
    lane) look like stripes too, and a stroke that runs along a course the field is sure of is a lane line. So is one of
    HATCH_LONG_M along the field's course however sure it is: no stripe is that long."""
    if not striped or field is None:
        return strokes, striped
    mids = np.array([s["pts"][len(s["pts"]) // 2] for s in striped])
    known = (field.coherence_at(mids) >= HATCH_ALONG_COHERENCE) | \
        (np.array([s["length_m"] for s in striped]) >= HATCH_LONG_M)
    along = ~lane_class.off_course(striped, field, HATCH_ALONG_DEG) & known
    return strokes + [s for s, a in zip(striped, along) if a], [s for s, a in zip(striped, along) if not a]


def _continued(sure: list[dict[str, Any]], others: list[dict[str, Any]], field: Any) -> list[dict[str, Any]]:
    """Those of the `others` (strokes along no road, or that look like stripes) that are lane lines after all, marked
    "doubtful": a run of them that carries on a line of ON_SURE_M beyond doubt, not further than ON_GAP_M from it, or
    that belongs to one regular row of dashes with sure ones. Whatever only lies in a row by itself is no lane line: the
    arms of a signal's mast do, and the edges of cars. A piece of an outline has to be one of a row: a car stands on the
    line behind it."""
    strokes = sure + [dict(s, doubtful=True) for s in others]
    out = []
    for members in chain(strokes, field) if others else ():
        line = [strokes[k] for k, _, _ in members]
        doubt = np.array([k >= len(sure) for k, _, _ in members])
        if doubt.all() or not doubt.any():
            continue
        ends = np.array([(s["pts"][-1], s["pts"][0]) if back else (s["pts"][0], s["pts"][-1])
                         for s, (_, back, _) in zip(line, members)])
        gaps = np.hypot(*(ends[1:, 0] - ends[:-1, 1]).T)
        long = np.array([s["length_m"] for s in line])
        given = doubt.copy()
        for a, b in _dash_rows(ends.mean(axis=1), long, gaps):
            if (~doubt[a:b]).sum() >= ROW_SURE:
                doubt[a:b] = False

        def on(k: int, step: int) -> bool:  # is there a sure line from the k-th stroke on, that way?
            total = 0.0
            while 0 <= k < len(line) and not doubt[k]:
                total += long[k]
                k += step
            return total >= ON_SURE_M

        for a, b in LD._runs(doubt.copy()):
            if any(s.get("outline") for s in line[a:b]):
                continue
            if a > 0 and gaps[a - 1] <= ON_GAP_M and on(a - 1, -1) \
                    or b < len(line) and gaps[b - 1] <= ON_GAP_M and on(b, 1):
                doubt[a:b] = False
        out += [s for s, was, is_ in zip(line, given, doubt) if was and not is_]
    return out


def _dash_rows(mids: np.ndarray, long: np.ndarray, gaps: np.ndarray) -> list[tuple[int, int]]:
    """The stretches of a chain that are one regular row of ROW_STROKES dashes or more: about as long, and in step."""
    steps = np.hypot(*np.diff(mids, axis=0).T)

    def regular(a: int, b: int) -> bool:
        if long[a:b].max() > ROW_DASH_M or gaps[a:b - 1].max() > ON_GAP_M \
                or long[a:b].std() > ROW_EVEN * long[a:b].mean():
            return False
        step = float(np.median(steps[a:b - 1]))
        many = np.clip(np.round(steps[a:b - 1] / step), 1, 2)
        return bool((np.abs(steps[a:b - 1] / many - step) <= ROW_STEP * step).all())

    out, a = [], 0
    while a + ROW_STROKES <= len(long):
        b = next((b for b in range(len(long), a + ROW_STROKES - 1, -1) if regular(a, b)), None)
        if b is not None:
            out.append((a, b))
        a = b if b is not None else a + 1
    return out


def _marks(raw: np.ndarray, looked: np.ndarray, photo: LD.Photo) -> list[np.ndarray]:
    """The thin paint of the road and MARKS_NEAR_M around it (a car park beside it), as lines of points in the world:
    what hatched areas are looked for in."""
    paint = raw & _beside(looked, MARKS_NEAR_M, photo)
    depth = masks.depth(paint, MARKS_CLEAR_M / photo.pixel)
    core = depth > MARKS_THICK_M / photo.pixel
    if core.any():
        paint &= ~masks.within(core, MARKS_CLEAR_M / photo.pixel)
    skel = _prune(thin(paint), max(2, int(round(MARKS_SPUR_M / photo.pixel))))
    lines = [_world(photo, s["px"]) for s in strokes_of(skel, depth, photo.pixel)]
    return [p for p in lines if len(p) * photo.pixel >= MARKS_MIN_M]


def _beside(looked: np.ndarray, reach: float, photo: LD.Photo) -> np.ndarray:
    """The road the photo shows and the ground within `reach` metres of it."""
    h, w = looked.shape
    cell = 8  # near enough, and quick
    near = np.zeros((-(-h // cell) * cell, -(-w // cell) * cell), dtype=bool)
    near[:h, :w] = looked
    near = near.reshape(near.shape[0] // cell, cell, -1, cell).any(axis=(1, 3))
    near = ndimage.distance_transform_edt(~near) * cell * photo.pixel <= reach
    return np.repeat(np.repeat(near, cell, axis=0), cell, axis=1)[:h, :w]


def _strokes_of(paint: np.ndarray, ground: np.ndarray, photo: LD.Photo, roads: list[dict[str, Any]]
                ) -> list[dict[str, Any]]:
    """The strokes of the thin paint, thinned, pruned, walked and cut at their corners, each in the world: {"pts",
    "width_m", "length_m", "sides" (sides_of), "along": does it run along a road (along_road), "outline": is it a piece
    of a crooked stroke with no piece of OUTLINE_M, which is along nothing until it shows to be a dash (_continued)}."""
    value = photo.rgb.max(axis=2).astype(np.int16)
    paint, dt = lines_only(paint, photo.pixel)
    skel = thin(paint)
    skel = _prune(skel, max(2, int(round(SPUR_M / photo.pixel))))
    geoms, tree = _roads_index(roads)
    strokes = []
    pieces = []
    for s in strokes_of(skel, dt, photo.pixel):
        parts = _cut_at_corners(s["px"], photo.pixel)
        reach = max(float(np.hypot(*(p[-1] - p[0]))) for p in parts) * photo.pixel
        pieces += [(p, len(parts) > 1 and reach < OUTLINE_M) for p in parts]
    for px, outline in pieces:
        width = 2 * float(dt[px[:, 0], px[:, 1]].mean()) * photo.pixel
        if not (WIDTH_MIN_M <= width <= WIDTH_MAX_M):
            continue
        g = LineString(_world(photo, px)).simplify(SIMPLIFY_M)
        if g.length < STROKE_MIN_M:
            continue
        pts = np.asarray(g.coords)
        strokes.append({"pts": pts, "width_m": width, "length_m": float(g.length),
                        "sides": sides_of(pts, ground, value, photo), "outline": outline,
                        "along": not outline and along_road(pts, float(g.length), geoms, tree)})
    return strokes


def _cut_at_corners(px: np.ndarray, pixel: float) -> list[np.ndarray]:
    """A stroke's pixels cut where it turns by more than CORNER_DEG: no lane line does, but a dash that runs into the
    side of a car, or two lines that meet at their ends, are one stroke to the thinning."""
    k = max(2, int(round(CORNER_M / pixel)))
    if len(px) <= 2 * k + 1:
        return [px]
    before, after = px[k:-k] - px[:-2 * k], px[2 * k:] - px[k:-k]
    turn = np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(axis=1)))
    at = int(turn.argmax())
    if turn[at] <= np.radians(CORNER_DEG):
        return [px]
    return [q for part in (px[:at + k + 1], px[at + k:]) for q in _cut_at_corners(part, pixel)]


def smooth(line: np.ndarray, dashes: list[list[float]]) -> np.ndarray:
    """The line as it is painted: one smooth curve through the middles of its dashes ([from, to] along `line`), in
    place of the thinned paint's ridge, which steps from pixel to pixel and hooks at a dash's ends. A smoothing
    spline over the length, fitted again with what lies off it counted less, and run straight on to the line's two
    ends; a straight line through a dash or two too short for that."""
    g = LineString(line)
    at = []
    for a, b in dashes:
        t = min(SMOOTH_TRIM_M, (b - a) / 4)
        at.append(np.arange(a + t, b - t + 1e-6, SMOOTH_STEP_M) if b - a - 2 * t > SMOOTH_STEP_M else [(a + b) / 2])
    s = np.unique(np.round(np.concatenate(at), 3)) if at else np.zeros(0)
    if len(s) < 2:
        return np.asarray(line, dtype=np.float64)
    p = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
    ends = np.asarray([line[0], line[-1]], dtype=np.float64)
    if len(s) < 6:
        c = p.mean(axis=0)
        u = np.linalg.svd(p - c)[2][0]
        return c + np.outer((ends - c) @ u, u)
    u = np.concatenate([[0.0], np.cumsum(np.maximum(np.hypot(*np.diff(p, axis=0).T), 1e-3))])
    w = np.ones(len(u))
    for _ in range(SMOOTH_ROUNDS):
        fe, fn = (make_smoothing_spline(u, p[:, k], w=w, lam=SMOOTH) for k in (0, 1))
        w = 1 / (1 + (np.hypot(fe(u) - p[:, 0], fn(u) - p[:, 1]) / SMOOTH_OUT_M) ** 2)
    q = np.linspace(0.0, u[-1], max(3, int(u[-1] / CURVE_STEP_M) + 1))
    c = np.column_stack([fe(q), fn(q)])
    for k, inner in ((0, 1), (-1, -2)):
        d = c[k] - c[inner]
        d /= max(float(np.hypot(*d)), 1e-9)
        t = float((ends[k] - c[k]) @ d)
        if t > 0:
            c = np.vstack([c[k] + d * t, c]) if k == 0 else np.vstack([c, c[k] + d * t])
    return c


def beat(line: LineString, value: np.ndarray, photo: LD.Photo) -> tuple[np.ndarray, np.ndarray]:
    """(in rhythm, bare): every UNDER_STEP_M along the line, does the brightness beat there with the period of a
    broken line of 1 m dashes and 1 m gaps (BEATS_M), and is it on the dark half of the beat. The beat is a wave of that
    period fitted over BEAT_WINDOW_M, its height taken against the paint's contrast with the asphalt beside it."""
    s = np.arange(0.0, line.length, UNDER_STEP_M)
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    t = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(s + 0.25, line.length))) \
        - shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(s - 0.25, 0.0)))
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]

    def at(off: float) -> np.ndarray:  # the brightness that far to the left of the line
        e, n = q[:, 0] - off * t[:, 1], q[:, 1] + off * t[:, 0]
        return ndimage.map_coordinates(value, [(photo.n1 - n) / photo.px_n - 0.5, (e - photo.e0) / photo.px_e - 0.5],
                                       order=1, mode="nearest", output=np.float32)

    k = max(3, int(round(BEAT_WINDOW_M / UNDER_STEP_M)))
    beside = np.minimum(*(np.median([at(side * d) for d in BESIDE_M], axis=0) for side in (1, -1)))
    c = np.max([at(d) for d in (-0.05, 0.0, 0.05)], axis=0) - ndimage.median_filter(beside, k // 3, mode="nearest")
    top = np.maximum(ndimage.percentile_filter(c, 85, size=2 * k, mode="nearest"), 20.0)
    c = np.clip(c, 0.0, top)
    within = lambda v: ndimage.uniform_filter1d(v, k, mode="constant") / full  # its mean over what the window holds
    full = ndimage.uniform_filter1d(np.ones(len(s)), k, mode="constant")
    mean = within(c)
    height = np.zeros(len(s))
    for period in BEATS_M:
        w = 2 * np.pi * s / period
        height = np.maximum(height, 2 * np.hypot(within((c - mean) * np.cos(w)), within((c - mean) * np.sin(w))))
    return (height >= BEAT * top) & (line.length >= BEAT_WINDOW_M), c < mean


def _painted_at(q: np.ndarray, raw: np.ndarray, photo: LD.Photo) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points' pixels, their rows and columns, and which of them are paint or have paint beside them."""
    i = np.clip(((photo.n1 - q[:, 1]) / photo.px_n).astype(int), 1, photo.h - 2)
    j = np.clip(((q[:, 0] - photo.e0) / photo.px_e).astype(int), 1, photo.w - 2)
    return i, j, raw[i, j] | raw[i - 1, j] | raw[i + 1, j] | raw[i, j - 1] | raw[i, j + 1]


def _paint_under(line: LineString, raw: np.ndarray, unseen: np.ndarray, bars_at: Any, value: np.ndarray,
                 photo: LD.Photo) -> tuple[list[list[float]], list[float], list[bool]]:
    """The painted runs under the line, [from, to] in metres along it, nicks closed and specks left out; and for
    each gap between two of them what it costs a continuous line (the metres the photo shows bare, BEAT_COST times
    over in the rhythm of a broken line) and whether it can belong to a broken line's pattern. `raw`: the paint
    anywhere on the photo, thick paint too, since a line at the edge of a hatched area or half of a double line
    is thick there; but not the paint of the zebras and stop lines (`bars_at`) the line runs across."""
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0.0, line.length, UNDER_STEP_M)))
    i, j, on = _painted_at(q, raw, photo)
    if bars_at is not None:
        on &= ~shapely.contains_xy(bars_at, q[:, 0], q[:, 1])
    rhythm, bare = beat(line, value, photo)
    on &= ~(rhythm & bare)
    dark = unseen[i, j]
    runs: list[list[float]] = []
    for a, b in LD._runs(on):
        if runs and (a - runs[-1][1]) * UNDER_STEP_M < DASH_JOIN_M and not rhythm[runs[-1][1]:a].any():
            runs[-1][1] = b
        else:
            runs.append([a, b])
    runs = [r for r in runs if (r[1] - r[0]) * UNDER_STEP_M >= RUN_MIN_M]
    cost, real = [], []
    for (p, a), (b, r) in zip(runs, runs[1:]):
        gap, beats = float(b - a) * UNDER_STEP_M, bool(rhythm[a:b].mean() > 0.5)
        hidden = float(dark[a:b].mean())
        cost.append(gap * (1 - hidden) * (BEAT_COST if beats else 1.0))
        real.append(beats or hidden > 0.5
                    or gap >= max(GAP_REAL_M, GAP_REAL * float(min(a - p, r - b)) * UNDER_STEP_M))
    return [[float(a) * UNDER_STEP_M, min(float(b) * UNDER_STEP_M, float(line.length))] for a, b in runs], cost, real


def stretches(size: list[float], cost: list[float], real: list[bool]) -> list[tuple[int, int, bool]]:
    """The painted runs along a line, `size` metres each, read as stretches of continuous and of broken line,
    [(first run, last run, is it continuous)]: the cheapest reading, in metres that do not fit it. A continuous
    stretch pays for its gaps (`cost`); a broken one LONG_COST for each metre its dashes have beyond DASH_LONG_M, and
    WORN_COST_M for a gap that belongs to no pattern (`real`); and each change of reading costs TURN_COST_M, as does
    ending a continuous stretch at a gap and starting another after it (at a zebra, a side street). The gap where
    the reading changes belongs to the broken stretch."""
    long = [LONG_COST * max(0.0, x - DASH_LONG_M) for x in size]
    solid, broken = 0.0, long[0]
    came = []  # per run after the first: was the cheapest way into (continuous, broken) there from broken?
    for k in range(1, len(size)):
        to_solid = (solid + min(cost[k - 1], TURN_COST_M), broken + TURN_COST_M)
        to_broken = (solid + TURN_COST_M, broken + (0.0 if real[k - 1] else WORN_COST_M))
        came.append((to_solid[1] < to_solid[0], to_broken[1] <= to_broken[0]))
        solid, broken = min(to_solid), min(to_broken) + long[k]
    state = broken < solid
    states = [state]
    for from_broken in reversed(came):
        state = from_broken[int(state)]
        states.append(state)
    states.reverse()
    out: list[tuple[int, int, bool]] = []
    for k in range(len(size)):
        if out and states[k] == states[k - 1] and (states[k] or cost[k - 1] <= TURN_COST_M):
            out[-1] = (out[-1][0], k, out[-1][2])
        else:
            out.append((k, k, not states[k]))
    return out


def _lines_of(strokes: list[dict[str, Any]], field: Any, raw: np.ndarray, unseen: np.ndarray, bars_at: Any,
              photo: LD.Photo) -> list[dict[str, Any]]:
    """The strokes chained into lane lines, each gap bridged along the field's course, smoothed (`smooth`), parted where
    they do not keep their course (`broken_course`) and cut into their continuous and broken `stretches`: one entry
    each, as trace gives them, with its "type"."""
    out = []
    value = photo.rgb.max(axis=2)
    chains = _on_the_road(strokes, chain(strokes, field))
    for members in chains:  # one that does not keep its course is taken apart, and its parts come up in their turn
        if len(members) < 2 and strokes[members[0][0]]["length_m"] < LINE_MIN_M:
            continue
        pts_all: list[list[float]] = []
        ends = []
        for k, rev, bridge in members:
            pts = strokes[k]["pts"][::-1] if rev else strokes[k]["pts"]
            if pts_all and bridge is not None:
                pts_all.extend(bridge.tolist())
            pts_all.extend(pts.tolist())
            ends.append((pts[0], pts[-1]))
        ridge = LineString(pts_all).simplify(SIMPLIFY_M)
        dashes = [sorted(ridge.project(shapely.Point(p)) for p in pair) for pair in ends]
        line = LineString(smooth(np.asarray(ridge.coords), dashes))
        runs, cost, real = _paint_under(line, raw, unseen, bars_at, value, photo)
        if not runs or len(runs) == 1 and runs[0][1] - runs[0][0] < LINE_MIN_M:
            continue
        read = stretches([b - a for a, b in runs], cost, real)
        runs = [[a + RUN_END_M, b - RUN_END_M] for a, b in runs]
        off = broken_course(line, runs, read)
        if off is not None:
            after = [line.project(LineString(strokes[k]["pts"]).interpolate(0.5, normalized=True)) > off
                     for k, _, _ in members]
            parts = [[m for m, x in zip(members, after) if x == side] for side in (False, True)]
            if all(parts):
                chains += _on_the_road(strokes, parts)
                continue
        width = round(float(np.mean([strokes[k]["width_m"] for k, _, _ in members])), 3)
        for n, (first, last, solid) in enumerate(read):
            # a broken stretch reaches the continuous one beside it: the gap between them is its own
            a = runs[first][0] if solid or n == 0 else runs[read[n - 1][1]][1]
            b = runs[last][1] if solid or n == len(read) - 1 else runs[read[n + 1][0]][0]
            here = [[p - a, q - a] for p, q in runs[first:last + 1]]
            piece = substring(line, a, b)
            out.append({"line": np.round(np.asarray(piece.coords), 3).tolist(), "width_m": width,
                        "type": "continuous" if solid else "dashed", "length_m": round(b - a, 2),
                        "painted_m": round(sum(q - p for p, q in here), 2), "strokes": len(here),
                        "gaps_m": [round(q[0] - p[1], 2) for p, q in zip(here, here[1:])],
                        "dashes": [[round(p, 2), round(q, 2)] for p, q in here]})
    return out


def broken_course(line: LineString, runs: list[list[float]], read: list[tuple[int, int, bool]]) -> float | None:
    """Where along the line, in the middle of a gap between two of its painted `runs`, it goes on in something that is
    not its own, or None: past a turn too sharp for it (COURSE_DEG, COURSE_R_M), which only a row of dashes may make, or
    at either end in a dash off the beat of the row before it (OFF_GAP). `read`: what `stretches` makes of the runs."""
    def turn(k: int) -> tuple[float, float]:  # over the gap after the k-th run: by how much, and the radius that makes
        (a, b), (c, d) = runs[k], runs[k + 1]
        a, d = max(b - COURSE_M, runs[0][0]), min(c + COURSE_M, runs[-1][1])
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, [a, b, c, d]))
        u, v = p[1] - p[0], p[3] - p[2]
        by = abs(float(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)))
        return float(np.degrees(by)), (d + c - b - a) / 2 / max(by, 1e-9)

    middle = lambda k: (runs[k][1] + runs[k + 1][0]) / 2
    for first, last, solid in read:
        for k in range(first, last) if solid or last - first + 1 < COURSE_ROW else ():
            by, radius = turn(k)
            if by >= COURSE_DEG and radius < COURSE_R_M:
                return middle(k)
    for (first, last, solid), at_end in ((read[0], False), (read[-1], True)):
        if solid or last - first < COURSE_ROW:
            continue
        row = np.array(runs[first:last + 1])
        if not at_end:  # counted from the other end, so that the dash in question comes last
            row = -row[::-1, ::-1]
        steps, gaps = np.diff(row[:, 0]), row[1:, 0] - row[:-1, 1]
        step = float(np.median(steps[:-1]))
        beats, k = steps[-1] / step, last - 1 if at_end else first
        if gaps[-1] > OFF_GAP * np.median(gaps[:-1]) and np.abs(steps[:-1] - step).max() <= OFF_EVEN * step \
                and abs(beats - round(beats)) >= OFF_STEP and turn(k)[0] >= OFF_DEG:
            return middle(k)
    return None


def painted_gaps(lines: list[dict[str, Any]], raw: np.ndarray, closed: Any, photo: LD.Photo) -> list[list[list[float]]]:
    """Where one continuous line goes on in another: [the end of the one, the end of the other] of every two that point
    at each other (CLOSE_M, CLOSE_DEG, CLOSE_ACROSS_M) with paint between them (CLOSE_PAINT). Where a line forks or
    another one crosses it the chaining links each end once, and the others stay open. Not across `closed`, the
    crossings and hatched areas: that paint is their own."""
    ends = []  # (line, the point, the direction out of the line there)
    for n, x in enumerate(lines):
        if x["type"] == "continuous":
            pts = np.asarray(x["line"])
            ends += [(n, pts[-1 if at else 0], _tangent(pts, at, TANGENT_M)) for at in (False, True)]
    if not ends:
        return []
    pairs = []
    for a, b in cKDTree([p for _, p, _ in ends]).query_pairs(CLOSE_M):
        (na, pa, ta), (nb, pb, tb) = ends[a], ends[b]
        v = pb - pa
        across = max(abs(float(t[0] * v[1] - t[1] * v[0])) for t in (ta, tb))
        if na != nb and across <= CLOSE_ACROSS_M and min(float(ta @ v), float(tb @ -v)) > 0 \
                and float(ta @ -tb) >= np.cos(np.radians(CLOSE_DEG)):
            pairs.append((float(np.hypot(*v)), a, b))
    out, done = [], set()
    for gap, a, b in sorted(pairs):
        between = LineString([ends[a][1], ends[b][1]])
        q = shapely.get_coordinates(shapely.line_interpolate_point(between, np.arange(0.0, gap, UNDER_STEP_M)))
        if done & {a, b} or _painted_at(q, raw, photo)[2].mean() < CLOSE_PAINT \
                or closed is not None and closed.intersects(between):
            continue
        done |= {a, b}
        out.append([ends[a][1].tolist(), ends[b][1].tolist()])
    return out


def close_gaps(lines: list[dict[str, Any]], gaps: list[list[list[float]]]) -> None:
    """Draws the longer of two lines on to the other over each of the `gaps` (painted_gaps) both still reach. This comes
    after lane_check, which judges a line by its whole length and may have left one of them out, or cut it short."""
    at = {tuple(x["line"][k]): (x, k) for x in lines if x["type"] == "continuous" for k in (0, -1)}
    for ends in gaps:
        if not all(tuple(p) in at for p in ends):
            continue
        (x, k), to = max(((at[tuple(p)], q) for p, q in (ends, ends[::-1])), key=lambda e: e[0][0]["length_m"])
        gap = float(np.hypot(*np.subtract(*ends)))
        x["line"] = [*x["line"], to] if k else [to, *x["line"]]
        x["length_m"], x["painted_m"] = round(x["length_m"] + gap, 2), round(x["painted_m"] + gap, 2)
        shift = 0.0 if k else gap
        x["dashes"] = [[round(p + shift, 2), round(q + shift, 2)] for p, q in x["dashes"]]
        if k:
            x["dashes"][-1][1] = x["length_m"]
        else:
            x["dashes"][0][0] = 0.0


def sign_of(x: dict[str, Any], wide_from: float = WIDE_MIN_M) -> dict[str, Any]:
    """The line's sign, from its type and its own paint: {"sign", "dash_m", "gap_m"} (None for a continuous line).

    A broken line has the sign whose pattern (markings.SIGNS) lies nearest its dashes' and gaps' median lengths in
    proportion: the pattern reads more surely than the width, which only tells apart two signs of one pattern (P-1d
    and P-1e), wide from `wide_from`, which read_paint sets from the site's own lines. The edge signs P-7 go where
    the field found the pavement on one side (flow.role "edge"). A double line's sign comes from doubles.split."""
    wide = float(x.get("width_m") or 0.0) >= wide_from
    edge = (x.get("flow") or {}).get("role") == "edge"
    dashes = x.get("dashes") or []
    gaps = [b[0] - a[1] for a, b in zip(dashes, dashes[1:])]
    if x["type"] == "continuous":
        sign = ("P-7b" if wide else "P-7d") if edge else ("P-2b" if wide else "P-2a")
        return {"sign": sign, "dash_m": None, "gap_m": None}
    dash = float(np.median([b - a for a, b in dashes]))
    gap = float(np.median(gaps)) if gaps else max(float(x["length_m"]) - dash, 0.1)  # one dash and the gap beside it
    if edge:
        sign = "P-7a" if wide else "P-7c"
    else:
        others = markings.EDGE_SIGNS + markings.DOUBLE_SIGNS
        pool = {k: v for k, v in markings.SIGNS.items() if v[0] is not None and k not in others}
        sign = min(pool, key=lambda k: (abs(np.log(dash / pool[k][0])) + abs(np.log(gap / pool[k][1])),
                                        (pool[k][2] >= 0.2) != wide))
    return {"sign": sign, "dash_m": round(dash, 2), "gap_m": round(gap, 2)}


def attach(lines: list[dict[str, Any]], roads: list[dict[str, Any]]) -> None:
    """Each traced line gets the road it runs along: the one whose carriageway holds most of it, by the nearest
    centre line to its samples."""
    cand = [(r, LineString(np.asarray(r["line"], dtype=np.float64)[:, :2])) for r in roads
            if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    if not cand:
        return
    tree = shapely.STRtree([g for _, g in cand])
    for x in lines:
        g = LineString(x["line"])
        n = max(2, int(g.length / 2.0) + 1)
        votes: dict[str, int] = {}
        for s in np.linspace(0.0, g.length, n):
            p = g.interpolate(s)
            k = int(tree.nearest(p))
            votes[cand[k][0]["id"]] = votes.get(cand[k][0]["id"], 0) + 1
        x["road"] = max(votes, key=votes.get)
