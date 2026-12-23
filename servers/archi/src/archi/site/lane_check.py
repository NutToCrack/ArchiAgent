"""Which of the traced lane lines to believe: what the photo they were traced on cannot tell by itself.

A line traced on one photo (lane_trace) can be a kerb, a gutter, a roof's edge, a tram, a queue of cars or the arm of
a signal mast: all of them bright, straight and beside asphalt. Two other sources tell them from paint:

- the survey: the county's 1:500 base map (BDOT500) has the outline of every carriageway, and a line on the kerb or
  beyond it is no lane line. The map is only asked: the areas between its outlines that a traced line runs through
  are named by one question each, and neither the drawing nor the answers are kept. A third of the counties draw
  the map but answer no questions; there a line that runs along a drawn outline is taken for the kerb it is, unless
  it has the look of the paint on the rest of the photo: an edge line runs beside the kerb, closer to it than the map
  and the photo agree;
- the photos of other years, about a stroke that looks like an edge: paint has the same ground on both sides, a roof,
  a vehicle and a kerb have not. Where a car stood beside a line, or a tree's shade ended on it, another year shows
  it as paint; an edge is one in all of them, or gone. They are also asked about a line with little paint that is
  duller or broader than the paint of its photo, or of another colour, as the side of a car, a branch and a strip of
  sun are: with even ground on both sides these look like paint, but not at one place in two years. And they are asked
  about a stroke that runs steeply over the lane lines, as the arm of a signal mast does: it hangs above the road, so
  a photo taken from elsewhere shows it elsewhere. Not every photo is taken from elsewhere, though, so an unbroken
  line over the lane lines of a street is not believed whatever they show. A stroke that does look like paint needs no
  other photo, and would not always have it: streets are rebuilt and painted anew, and in many a photo one lies in the
  shade of its houses or behind their roofs. Nor does one with the very brightness, colour and width of the photo's
  paint: on pale concrete that is hardly brighter than its ground, and between two tracks of worn asphalt the ground
  is not the same.

A line is judged by its bits (a dash, or BIT_M of a continuous line), and the bits of a line vote along it, so that
one dash with a car beside it does not cut it in two. The survey is not believed where the streets
around do not run on carriageways of its own (a county without the map, a road newer than it), the other years not
where fewer than YEARS_MIN of them show the place, and neither against a regular row of dashes, which nothing but
paint makes. A line both let pass stays as it was; what they reject is returned beside it with the reason, so that a
person can put it back.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from typing import Any, NamedTuple

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import substring

from ..config import ArchiError, Deadline
from . import lane_trace, services
from .lane_detect import Photo, hides

BIT_M = 4.0  # a continuous line is judged in bits about this long, a broken one dash by dash
SAMPLE_M = 0.25  # and a bit by points this far apart along it
VOTE_M = 10.0  # the bits of one line within this distance along it decide together, by their length
BUDGET_S = 180.0  # a witness is asked nothing more after this long,
SPARE_S = 60.0  # nor this close to the end of the whole fetch,
GIVE_UP = 6  # nor once this many questions in a row have failed; what it was not asked about, it does not reject

GROUND_M = (0.3, 0.55)  # the ground beside a stroke is taken this far from its brightest line, looked for within
PEAK_M = 0.2  # PEAK_M of the traced one
PROFILE_M = 0.05
SAME_GROUND = 0.3  # it is the same on both sides when they differ by no more than this share of the stroke's height
STANDS_OUT = 0.15  # above the darker one, and paint when it is brighter than the brighter one by this share of that
LIKE_V = 0.93  # a stroke is like the paint of its photo from this share of the brightness that has,
LIKE_TINT = 10  # where red less blue is no further than this from what it is there, and no wider than an edge line of
LIKE_M = 0.3  # 0.24 m gets in a photo: a kerb of pale concrete is as bright and as grey, and broader
NEAR_TINT = 5  # one of a colour this near is paint with less: on the same ground when it is brighter by FAINT, and,
FAINT = 0.08  # where the survey tells the kerbs, on ground that differs by up to UNEVEN of its height, when it stands
UNEVEN = 0.45  # out as paint does; but only in a line with this much paint: the ridges of a pale roof, the bar of a
DOUBT_M = 6.0  # gate and the letters on a bus lane are shorter
ODD_V, ODD_TINT = 0.8, 15  # a stroke that has less than this share of that brightness, or is further than this from
ODD_M = 15.0  # that colour, is an odd one: in a line with less paint than this another year has to show it as paint too

OVER_M = 2.0  # a stroke at least this long lies over another line when it crosses it OVER_END_M or more from its own
OVER_END_M = 0.4  # ends and OVER_PAST_M from the other line's, at no less than OVER_DEG,
OVER_PAST_M = 1.0
OVER_DEG = 40.0
OVER_NEAR_M = 10.0  # and across the lanes when less of the paint this close by runs its way, within OVER_SAME_DEG, than
OVER_SAME_DEG = 15.0  # the other line's. The nearest street that close counts as so much paint running along it, but
OVER_STREET_M = 10.0  # not a service road: in a car park lines run along those and across them.
OVER_YEARS = 2  # Such a stroke stays where this many other years show it as paint, but not an unbroken one over a line
ARM_BESIDE_M = 1.0  # that runs along the street it is on, no further than this beside the carriageway
ARM_ON_M, ARM_ASIDE_M, ARM_M = 3.0, 0.5, 15.0  # A line in line with such an arm, that near its end and no further
# aside, is a piece of it: together they are no longer than this on either side

SURVEY_PIXEL_M = 0.1
SURVEY_BLOCK_M = 100.0  # the base map is read in blocks this wide, with SURVEY_MARGIN_M more on every side
SURVEY_MARGIN_M = 20.0
OUTLINE_JOIN_M = 0.3  # its outlines are widened by this, which joins the dashes of a dashed one
AREA_MIN_M2 = 1.5  # an area smaller than this is the inside of a letter or a symbol, not a surface
STRIP_MIN_M2 = 1.0  # what the outlines shut off beside it is a strip (a kerb drawn with both its edges) from this size
INSIDE_M = 0.3  # a lane line lies at least this far inside the carriageway's outline; a kerb and a gutter do not
ALONG_SHARE = 0.7  # a bit runs along an outline when this share of it is closer than that to one
AROUND_M = 30.0  # the survey is believed where it knows the streets of at least AROUND_SHARE of the paint within
AROUND_SHARE = 0.5  # this distance
SURVEY_BLOCKS, SURVEY_QUESTIONS = 3, 4  # blocks read, and questions asked, at once
CARRIAGEWAY = "OTKJ"
TRANSPORT = "OTK"  # the codes of every surface traffic uses begin so: carriageways, pavements, paved yards, tracks

YEARS = 3  # the photos of up to this many other years are read,
YEARS_MIN = 2  # at least this many must show a place before they can reject what looks like an edge there,
YEARS_BACK = 8  # none more than this many years older than the photo the lines were traced on
HIDDEN_SHARE = 0.5  # a year that shows nothing (greenery, deep shade, no photo) along this share of a bit has no vote
BLANK_V, BLANK_M = 253, 0.5  # where the service has no photo it is this bright in every channel, wider than BLANK_M
TILE_M = 60.0  # the other years are read in tiles this wide, only those with lines in them, TILE_MARGIN_M more on
TILE_MARGIN_M = 5.0  # every side for the bits that reach over the edge
YEAR_WORKERS = 6
EVEN_DASHES = 4  # this many dashes in a row, their lengths within EVEN_LENGTH of each other and their spacing within
EVEN_SPACING = 0.1  # EVEN_SPACING (standard deviation over mean), none longer than EVEN_MAX_M, are paint whatever a
EVEN_LENGTH = 0.2  # witness says: cars in a queue and the pieces of a tram's edge are nowhere near that regular
EVEN_MAX_M = 5.0

Bits = list[dict[str, Any]]
Box = tuple[float, float, float, float]


class Look(NamedTuple):
    """What a photo shows of the bits, each array with an entry a bit: on_even_ground."""

    even: np.ndarray  # does it look like paint by itself: brighter than the ground beside it, the same on both sides?
    apart: np.ndarray  # how far the ground differs between the sides, as a share of the bit's height above the darker
    above: np.ndarray  # how much brighter the bit is than the brighter side, as a share of that
    colour: np.ndarray  # its own colour, where it is brightest
    width: np.ndarray  # m, to where it is nearer to the ground than to its brightest


def bits_of(lines: list[dict[str, Any]]) -> Bits:
    """The paint of the lines cut into bits, in the lines' order: {"line": its index, "a", "b": where along it the bit
    is, "m": its length, "pts": points along it}."""
    out = []
    for k, x in enumerate(lines):
        g = LineString(x["line"])
        for a, b in x["dashes"]:
            n = max(1, int(round((b - a) / BIT_M)))
            for q in range(n):
                s, t = a + (b - a) * q / n, a + (b - a) * (q + 1) / n
                at = np.linspace(s, t, max(5, int((t - s) / SAMPLE_M) + 1))
                out.append({"line": k, "a": s, "b": t, "m": t - s,
                            "pts": shapely.get_coordinates(shapely.line_interpolate_point(g, at))})
    return out


def regular(lines: list[dict[str, Any]], bits: Bits) -> np.ndarray:
    """The bits that are dashes of a regular row of EVEN_DASHES or more."""
    rows: list[list[tuple[float, float]]] = [[] for _ in lines]
    for x, row in zip(lines, rows):
        d = np.asarray(x["dashes"], dtype=np.float64)
        if x["type"] != "dashed":
            continue
        size, mid = d[:, 1] - d[:, 0], d.mean(axis=1)
        for q in range(len(d) - EVEN_DASHES + 1):
            of, step = size[q:q + EVEN_DASHES], np.diff(mid[q:q + EVEN_DASHES])
            if (of.max() <= EVEN_MAX_M and of.std() <= EVEN_LENGTH * of.mean()
                    and step.std() <= EVEN_SPACING * step.mean()):
                row.append((d[q, 0] - 1e-6, d[q + EVEN_DASHES - 1, 1] + 1e-6))
    return np.array([any(a <= b["a"] and b["b"] <= z for a, z in rows[b["line"]]) for b in bits], dtype=bool)


def on_even_ground(bits: Bits, rgb: np.ndarray, bbox: Box) -> Look:
    """How the bits look in a photo. The edge of a roof, of a vehicle or of a kerb has something else on either side,
    paint the same ground. The sides are compared by each quartile along the bit, the closest counts: beside a hatched
    area's border, or beside the dashes of a double line, the ground shows only between the stripes."""
    off = np.arange(-PEAK_M - GROUND_M[1], PEAK_M + GROUND_M[1] + 1e-6, PROFILE_M)
    middle = np.flatnonzero(np.abs(off) <= PEAK_M + 1e-6)
    even, colour = np.zeros(len(bits), dtype=bool), np.zeros((len(bits), 3))
    apart, above, width = np.zeros((3, len(bits)))
    for k, b in enumerate(bits):
        course = np.gradient(b["pts"], axis=0)
        course /= np.maximum(np.linalg.norm(course, axis=1), 1e-9)[:, None]
        at = b["pts"][:, None] + off[None, :, None] * np.column_stack([-course[:, 1], course[:, 0]])[:, None]
        seen = rgb[_cells(at, bbox, rgb.shape)]
        across = np.percentile(seen.mean(axis=2), (25, 50, 75), axis=0)
        value = across[1]
        top = middle[np.argmax(value[middle])]
        colour[k] = np.median(seen[:, top], axis=0)
        far = off - off[top]
        beside = (np.abs(far) >= GROUND_M[0] - 1e-6) & (np.abs(far) <= GROUND_M[1] + 1e-6)
        left, right = np.median(across[:, beside & (far < 0)], axis=1), np.median(across[:, beside & (far > 0)], axis=1)
        dark, light = sorted((left[1], right[1]))
        even[k] = (np.abs(left - right).min() <= SAME_GROUND * (value[top] - dark)
                   and value[top] - light >= STANDS_OUT * light)
        low, high = np.minimum(left, right), np.maximum(left, right)
        differ = np.where(value[top] > low, (high - low) / np.maximum(value[top] - low, 1.0), np.inf)
        q = int(np.argmin(differ))
        apart[k], above[k] = differ[q], (value[top] - high[q]) / max(high[q], 1.0)
        dim = np.flatnonzero(value < (value[top] + light) / 2)
        width[k] = PROFILE_M * (dim[dim > top].min(initial=len(off)) - dim[dim < top].max(initial=-1) - 1)
    return Look(even, apart, above, colour, width)


def like_the_paint(look: Look, sure: np.ndarray, tints: float, share: float = LIKE_V) -> np.ndarray:
    """The bits as narrow as a line, with at least that share of the brightness of their photo's paint and within
    `tints` of its colour, which is that of the bits that are `sure`ly paint. A kerb is broader, duller or yellower, a
    barrier bluer."""
    if not sure.any():
        return sure
    value, tint = look.colour.mean(axis=1), look.colour[:, 0] - look.colour[:, 2]
    return ((look.width <= LIKE_M + 1e-6) & (value >= share * np.median(value[sure]))
            & (np.abs(tint - np.median(tint[sure])) <= tints))


def in_doubt(lines: list[dict[str, Any]], bits: Bits, look: Look, surveyed: bool) -> np.ndarray:
    """The bits whose ground speaks neither for paint nor against it: hardly darker than they are, or, where the town
    is `surveyed`, darker on one side than on the other. Elsewhere that is what the edge of a pavement looks like."""
    enough = np.array([lines[b["line"]]["painted_m"] >= DOUBT_M for b in bits])
    faint = (look.apart <= SAME_GROUND) & (look.above >= FAINT)
    return enough & (faint | (surveyed & (look.apart <= UNEVEN) & (look.above >= STANDS_OUT)))


def _course(g: LineString, s: float) -> np.ndarray:
    """The direction of a line at a place along it."""
    p = shapely.get_coordinates(shapely.line_interpolate_point(g, [max(s - 1.0, 0.0), s + 1.0]))
    return (p[1] - p[0]) / max(float(np.linalg.norm(p[1] - p[0])), 1e-9)


def across(lines: list[dict[str, Any]], bits: Bits, sure: np.ndarray, roads: list[dict[str, Any]]
           ) -> tuple[np.ndarray, np.ndarray]:
    """(the bits that lie across the lanes, those of them that no paint would be): those within VOTE_M of a place where
    a stroke of their line goes steeply over another line and more of the paint around, of the bits that are `sure`ly
    paint, runs the other line's way. Lane lines run side by side and along their street; what lies over them is the
    arm of a signal mast or a rail, or, in a car park, the line between two rows of bays. Unbroken and over the lane
    line of a street it is always one of the first two, and so is a line that goes on from it to the mast."""
    g = [LineString(x["line"]) for x in lines]
    streets = [(q, width / 2) for q, service, width in _centre_lines(roads) if not service]
    of, m, mid = np.array([b["line"] for b in bits]), np.array([b["m"] for b in bits]), _middles(bits)
    along = np.array([(b["a"] + b["b"]) / 2 for b in bits])
    way = np.array([_course(g[k], s) for k, s in zip(of, along)])
    out, arm = np.zeros((2, len(bits)), dtype=bool)
    for i, j in shapely.STRtree(g).query(g, predicate="crosses").T.tolist():
        strokes = [(a + OVER_END_M, b - OVER_END_M) for a, b in lines[i]["dashes"] if b - a >= OVER_M]
        for p in shapely.get_parts(shapely.intersection(g[i], g[j])):
            s, t = g[i].project(p), g[j].project(p)
            own, other = _course(g[i], s), _course(g[j], t)
            if (abs(own @ other) > np.cos(np.radians(OVER_DEG)) or not any(a <= s <= b for a, b in strokes)
                    or not OVER_PAST_M <= t <= g[j].length - OVER_PAST_M):
                continue
            near = sure & (of != i) & (of != j) & (np.linalg.norm(mid - (p.x, p.y), axis=1) <= OVER_NEAR_M)
            ways, metres = way[near], m[near]
            street, half = min(streets, key=lambda q: q[0].distance(p), default=(None, 0.0))
            on = None
            if street is not None and street.distance(p) <= OVER_NEAR_M:
                on = _course(street, street.project(p))
                ways, metres = np.vstack([ways, on]), np.append(metres, OVER_STREET_M)
            same = [metres[np.abs(ways @ c) >= np.cos(np.radians(OVER_SAME_DEG))].sum() for c in (own, other)]
            if same[0] < same[1]:
                out |= (of == i) & (np.abs(along - s) <= VOTE_M)
                if (on is not None and lines[i]["type"] == "continuous" and street.distance(p) <= half + ARM_BESIDE_M
                        and abs(on @ own) <= np.cos(np.radians(OVER_DEG))
                        and abs(on @ other) >= np.cos(np.radians(OVER_SAME_DEG))):
                    arm |= (of == i) & (np.abs(along - s) <= VOTE_M)
    tree = shapely.STRtree(g)
    for i in np.unique(of[arm]).tolist():
        own = [b for b, taken in zip(bits, arm & (of == i)) if taken]
        ends = shapely.line_interpolate_point(g[i], [min(b["a"] for b in own), max(b["b"] for b in own)])
        a, b = shapely.get_coordinates(ends)
        u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        beside = LineString([a - ARM_M * u, b + ARM_M * u]).buffer(ARM_ASIDE_M, cap_style="flat")
        arm |= np.isin(of, [j for j in tree.query(beside, predicate="contains").tolist()
                            if g[j].distance(LineString(ends)) <= ARM_ON_M])
    return out | arm, arm


def vote(bits: Bits, good: np.ndarray) -> np.ndarray:
    """For each bit, are at least half of the metres of its line within VOTE_M along it good?"""
    line = np.array([b["line"] for b in bits])
    mid = np.array([(b["a"] + b["b"]) / 2 for b in bits])
    m = np.array([b["m"] for b in bits])
    out = np.zeros(len(bits), dtype=bool)
    for k in range(len(bits)):
        near = (line == line[k]) & (np.abs(mid - mid[k]) <= VOTE_M)
        out[k] = m[near & good].sum() >= 0.5 * m[near].sum()
    return out


def around(bits: Bits, good: np.ndarray) -> np.ndarray:
    """For each bit, the share of the metres of paint within AROUND_M of it that are good."""
    mid = _middles(bits)
    m = np.array([b["m"] for b in bits])
    return np.array([(m[near] * good[near]).sum() / max(m[near].sum(), 1e-9)
                     for near in cKDTree(mid).query_ball_point(mid, AROUND_M)])


def _cells(pts: np.ndarray, bbox: Box, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(rows, columns) of points in a picture of `bbox`; one beyond it is put on its edge."""
    e0, n0, e1, n1 = bbox
    return (np.clip(((n1 - pts[..., 1]) / (n1 - n0) * shape[0]).astype(int), 0, shape[0] - 1),
            np.clip(((pts[..., 0] - e0) / (e1 - e0) * shape[1]).astype(int), 0, shape[1] - 1))


def _middles(bits: Bits) -> np.ndarray:
    return np.array([b["pts"].mean(axis=0) for b in bits])


def _squares(bits: Bits, of: np.ndarray, side: float) -> dict[tuple[float, float], list[int]]:
    """The indices of the bits `of`, by the south-west corner of the square of that side each lies in."""
    out: dict[tuple[float, float], list[int]] = {}
    corners = np.floor(_middles(bits) / side) * side
    for k in np.flatnonzero(of).tolist():
        out.setdefault((float(corners[k, 0]), float(corners[k, 1])), []).append(k)
    return out


def _centre_lines(roads: list[dict[str, Any]]) -> list[tuple[LineString, bool, float]]:
    """The centre line of every carriageway, whether it is a service road's, and its width."""
    return [(LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]), r.get("kind") == "service",
             float(r.get("width_m") or 6.0))
            for r in roads if r.get("level") == "road" and len(r.get("line", [])) >= 2]


def _streets(bits: Bits, roads: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """For each bit the nearest point of a carriageway's centre line (NaN without any), and whether that is a service
    road's."""
    lines = _centre_lines(roads)
    if not lines:
        return np.full((len(bits), 2), np.nan), np.zeros(len(bits), dtype=bool)
    mid = shapely.points(_middles(bits))
    geoms = np.array([g for g, *_ in lines])
    k = shapely.STRtree(geoms).nearest(mid)
    at = shapely.line_interpolate_point(geoms[k], shapely.line_locate_point(geoms[k], mid))
    return shapely.get_coordinates(at), np.array([lines[q][1] for q in k])


class _Asker:
    """Puts one witness's questions to a service, and answers None for it where it fails, where its time is up, and
    after GIVE_UP failures in a row: a witness that stays silent rejects nothing, and never stops the fetch."""

    def __init__(self, deadline: Deadline):
        self.end = min(time.monotonic() + BUDGET_S, deadline.end - SPARE_S)
        self.cancel = deadline.cancel
        self.failed = 0

    def __call__(self, ask: Callable[..., Any], *args: Any) -> Any:
        if self.failed >= GIVE_UP or time.monotonic() > self.end or (self.cancel is not None and self.cancel.is_set()):
            return None
        try:
            answer = ask(*args)
        except (ArchiError, HTTPException, OSError, ValueError):
            self.failed += 1
            return None
        self.failed = 0
        return answer


# ------------------------------------------------------------------------------------------------ the survey


def _areas(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(areas, core) of a drawing: the surfaces its outlines part, numbered from 1, up to the middle of the outlines,
    and each cell's distance inside one of them. What lies between two outlines too close together for a surface of
    its own is -1, neither side's; 0 everywhere where the drawing is empty or all outlines."""
    if not ink.any():
        return np.zeros(ink.shape, dtype=np.int32), np.zeros(ink.shape)
    join = max(1, int(round(OUTLINE_JOIN_M / SURVEY_PIXEL_M)))
    shut = ndimage.binary_dilation(ink, iterations=join)
    area, _ = ndimage.label(~shut)
    small = np.bincount(area.ravel()) * SURVEY_PIXEL_M ** 2 < AREA_MIN_M2
    area[small[area]] = 0
    core = ndimage.distance_transform_edt(area > 0)
    if not area.any():
        return area, core
    for _ in range(join + 1):  # back to the outline the area was cut away from
        bare = (area == 0) & ~ink
        area[bare] = ndimage.maximum_filter(area, size=3)[bare]
    strip, _ = ndimage.label((area == 0) & ~ink)
    wide = np.bincount(strip.ravel()) * SURVEY_PIXEL_M ** 2 >= STRIP_MIN_M2
    wide[0] = False
    area[wide[strip]] = -1
    i, j = ndimage.distance_transform_edt(area == 0, return_distances=False, return_indices=True)
    return area[i, j], core


def _clear_of(drawn: np.ndarray, at: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """For each bit, given as the cells of its points: does it keep clear of what is drawn? One that runs along it has
    ALONG_SHARE of its points closer than INSIDE_M."""
    if not drawn.any():
        return np.ones(len(at), dtype=bool)
    beside = ndimage.distance_transform_edt(~drawn) * SURVEY_PIXEL_M < INSIDE_M
    return np.array([beside[c].mean() < ALONG_SHARE for c in at])


def _read_block(corner: tuple[float, float], bits: Bits, street: np.ndarray, service: np.ndarray, ask: _Asker,
                pool: ThreadPoolExecutor) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    """(on, known, clear, how) for the bits of one block of the base map: may the bit be on a carriageway, does its
    street run on a surface that suits it, does the bit keep clear of every outline; and what the map has here: named
    "areas", "outlines" alone, or nothing (None). A bit is off the carriageway when it lies in a surface of another
    name or less than INSIDE_M from one, or runs along the border of a surface without a name: counties leave some
    out, whole carriageways among them, so there only the border says something."""
    e0, n0 = corner[0] - SURVEY_MARGIN_M, corner[1] - SURVEY_MARGIN_M
    side = SURVEY_BLOCK_M + 2 * SURVEY_MARGIN_M
    bbox = (e0, n0, e0 + side, n0 + side)
    on, known = np.ones(len(bits), dtype=bool), np.zeros(len(bits), dtype=bool)
    ink = ask(services.survey_outlines, bbox, SURVEY_PIXEL_M)
    if ink is not None and not ink.any():  # no map here, or a county's server too busy to draw it: once more
        ink = ask(services.survey_outlines, bbox, SURVEY_PIXEL_M)
    if ink is None:
        return on, known, on, None
    area, core = _areas(ink)
    if not area.any():
        return on, known, on, None

    at = [_cells(b["pts"], bbox, area.shape) for b in bits]
    clear = _clear_of(ink, at)
    here = ((street > (e0, n0)) & (street < (e0 + side, n0 + side))).all(axis=1)  # NaN is nowhere
    under = np.where(here, area[_cells(np.nan_to_num(street), bbox, area.shape)], 0)
    wanted = np.unique(np.concatenate([area[c] for c in at] + [under]))
    wanted = wanted[wanted > 0]
    deepest = ndimage.maximum_position(core, np.where(core > 0, area, 0), wanted) if len(wanted) else []
    points = [(e0 + (j + 0.5) * SURVEY_PIXEL_M, n0 + side - (i + 0.5) * SURVEY_PIXEL_M) for i, j in deepest]
    names = dict(zip(wanted.tolist(), pool.map(lambda p: ask(services.survey_codes, *p), points)))
    nameless = np.isin(area, [a for a, codes in names.items() if not codes])
    road = nameless | np.isin(area, [a for a, codes in names.items() if codes and CARRIAGEWAY in codes])
    inside = ndimage.distance_transform_edt(road) * SURVEY_PIXEL_M
    border = (ndimage.maximum_filter(area, size=3) != ndimage.minimum_filter(area, size=3)) \
        & ndimage.binary_dilation(nameless)  # where it meets any other, one without a name too
    on = np.array([np.median(inside[c]) >= INSIDE_M for c in at]) & _clear_of(border, at)
    for k, a in enumerate(under.tolist()):
        codes = names.get(a) or set()
        known[k] = CARRIAGEWAY in codes or (bool(service[k]) and any(c.startswith(TRANSPORT) for c in codes))
    return on, known, clear, "areas" if any(names.values()) else "outlines"


def on_carriageway(lines: list[dict[str, Any]], bits: Bits, roads: list[dict[str, Any]], look: Look, deadline: Deadline
                   ) -> tuple[np.ndarray, str | None]:
    """(good, how): for each bit, does the survey let it pass, and what it was judged by: the "areas" the base map
    names, its "outlines" alone where it names none, or None where it has nothing to say."""
    street, service = _streets(bits, roads)
    everything = np.ones(len(bits), dtype=bool)
    on, known, clear = everything.copy(), np.zeros(len(bits), dtype=bool), everything.copy()
    has = set()
    ask = _Asker(deadline)
    with ThreadPoolExecutor(SURVEY_BLOCKS) as blocks, ThreadPoolExecutor(SURVEY_QUESTIONS) as questions:
        jobs = {blocks.submit(_read_block, corner, [bits[k] for k in ks], street[ks], service[ks], ask, questions): ks
                for corner, ks in _squares(bits, everything, SURVEY_BLOCK_M).items()}
        for job, ks in jobs.items():
            deadline.check()
            on[ks], known[ks], clear[ks], how = job.result()
            has.add(how)
    row = regular(lines, bits)
    if "areas" not in has and "outlines" in has:
        # an outline may be that of a paved bay with a broken line along it, whose rhythm nothing drawn has, or of
        # the kerb an edge line runs beside
        return vote(bits, clear | (look.even & like_the_paint(look, look.even & clear, LIKE_TINT))) | row, "outlines"
    if not known.any():
        return everything, None
    known &= on | ~row  # a regular row of dashes beside the survey's carriageway: the street is not as it was surveyed
    return vote(bits, on) | (around(bits, known) < AROUND_SHARE) | row, "areas"


# ------------------------------------------------------------------------------------------------ the other years


def _read_tile(bits: Bits, corner: tuple[float, float], year: int, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """(painted, shown): the bits that look like paint in that year's photo, and those it shows at all."""
    e0, n0 = corner[0] - TILE_MARGIN_M, corner[1] - TILE_MARGIN_M
    side = TILE_M + 2 * TILE_MARGIN_M
    bbox = (e0, n0, e0 + side, n0 + side)
    rgb = services.orthophoto_part(bbox, pixel, year)
    unseen = hides(rgb, lane_trace.surface_of(rgb.max(axis=2), pixel))
    unseen |= ndimage.binary_opening((rgb >= BLANK_V).all(axis=2), iterations=max(1, int(round(BLANK_M / pixel))))
    shown = np.array([unseen[_cells(b["pts"], bbox, unseen.shape)].mean() < HIDDEN_SHARE for b in bits])
    return shown & on_even_ground(bits, rgb, bbox).even, shown


def in_other_years(bits: Bits, info: dict[str, Any], need: np.ndarray, deadline: Deadline
                   ) -> tuple[np.ndarray, list[int]]:
    """(good, years): for each bit, do the photos of the other years let it pass, and which years were read. It has to
    be paint in `need` of them, and a year is asked only about the bits that the newer ones left in need."""
    ask = _Asker(deadline)
    sheets = None
    if info.get("year"):
        sheets = ask(services.orthophoto_years, tuple(info["bbox"]), int(info["year"]), YEARS, YEARS_BACK, deadline)
    if not sheets or len(sheets) < YEARS_MIN:
        return np.ones(len(bits), dtype=bool), []
    painted, shown = np.zeros((2, len(bits)), dtype=int)
    with ThreadPoolExecutor(YEAR_WORKERS) as pool:
        for sheet in sheets:
            jobs = {pool.submit(ask, _read_tile, [bits[k] for k in ks], corner, sheet["year"], sheet["pixel_m"]): ks
                    for corner, ks in _squares(bits, painted < need, TILE_M).items()}
            for job, ks in jobs.items():
                deadline.check()
                answer = job.result()
                if answer is not None:
                    painted[ks] += answer[0]
                    shown[ks] += answer[1]
    return (painted >= need) | (shown < YEARS_MIN), [s["year"] for s in sheets]


# ------------------------------------------------------------------------------------------------ both


def _pieces(x: dict[str, Any], bits: Bits, why: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One line cut into the stretches its bits let stand (`why` is empty) and those they do not: (kept, left out),
    each a line of its own. What lies between a good bit and a bad one goes with the bad one."""
    if not any(why):
        return [x], []
    g = LineString(x["line"])
    runs: list[list[int]] = []
    for k in range(len(bits)):
        if runs and why[runs[-1][-1]] == why[k]:
            runs[-1].append(k)
        else:
            runs.append([k])
    kept: list[dict[str, Any]] = []
    left_out: list[dict[str, Any]] = []
    for n, run in enumerate(runs):
        reason = why[run[0]]
        a, b = bits[run[0]]["a"], bits[run[-1]]["b"]
        if n == 0:
            a = 0.0
        elif reason and not why[runs[n - 1][0]]:
            a = bits[runs[n - 1][-1]]["b"]
        if n == len(runs) - 1:
            b = float(g.length)
        elif reason:
            b = bits[runs[n + 1][0]]["a"]
        dashes: list[list[float]] = []
        for k in run:  # the bits of one dash joined again
            p, q = bits[k]["a"] - a, bits[k]["b"] - a
            if dashes and p - dashes[-1][1] < 1e-6:
                dashes[-1][1] = q
            else:
                dashes.append([p, q])
        if not reason and len(dashes) < 2 and b - a < lane_trace.LINE_MIN_M:  # too little left to be a line
            reason = why[runs[n - 1][0]] if n else why[runs[1][0]]
        piece = {**x, "id": x["id"] if len(runs) == 1 else f"{x['id']}-{n}", "length_m": round(b - a, 2),
                 "line": np.round(shapely.get_coordinates(substring(g, a, b)), 3).tolist(), "strokes": len(dashes),
                 "painted_m": round(sum(q - p for p, q in dashes), 2),
                 "gaps_m": [round(q[0] - p[1], 2) for p, q in zip(dashes, dashes[1:])],
                 "dashes": [[round(p, 2), round(q, 2)] for p, q in dashes]}
        if reason:
            left_out.append({**piece, "why": reason})
        else:
            kept.append(piece)
    return kept, left_out


def check(path: Any, info: dict[str, Any], lines: list[dict[str, Any]], roads: list[dict[str, Any]], deadline: Deadline
          ) -> dict[str, Any]:
    """The lines traced on the photo at `path` (`info` is its orthophoto.json) that both witnesses let pass, cut where
    they end: {"lines", "left_out": what they rejected, as lines with their "why", "survey" or "edge", "survey": what
    the base map judged by (on_carriageway), "years": the other years read, None when no stroke needed them}. A line's
    "id" is its place among the traced ones, with a number after it for each piece of one that was cut, so that
    leaving a line out changes no other's."""
    lines = [{**x, "id": str(n)} for n, x in enumerate(lines)]
    bits = bits_of(lines)
    if not bits:
        return {"lines": lines, "left_out": [], "survey": None, "years": None}
    look = on_even_ground(bits, Photo(path, info).rgb, tuple(info["bbox"]))
    surveyed, how = on_carriageway(lines, bits, roads, look, deadline)
    row = regular(lines, bits)
    sure = surveyed & (row | look.even)
    over, arm = (q & ~row for q in across(lines, bits, sure, roads))
    known = in_doubt(lines, bits, look, how is not None) & like_the_paint(look, sure, NEAR_TINT)
    little = np.array([lines[b["line"]]["painted_m"] < ODD_M for b in bits])
    odd = little & ~like_the_paint(look, sure, ODD_TINT, ODD_V)
    paint = row | ((look.even | known) & ~over & ~odd)
    years: list[int] | None = None
    doubt = surveyed & ~paint & ~arm
    if doubt.any():
        elsewhen, years = in_other_years(bits, info, doubt * np.where(over, OVER_YEARS, 1), deadline)
        paint |= elsewhen & ~arm
    paint = vote(bits, paint)
    why = ["survey" if not s else "edge" if not p else "" for s, p in zip(surveyed.tolist(), paint.tolist())]
    first = np.searchsorted([b["line"] for b in bits], np.arange(len(lines) + 1)).tolist()
    kept: list[dict[str, Any]] = []
    left_out: list[dict[str, Any]] = []
    for x, a, b in zip(lines, first, first[1:]):
        stay, gone = _pieces(x, bits[a:b], why[a:b])
        kept += stay
        left_out += gone
    return {"lines": kept, "left_out": left_out, "survey": how, "years": years}
