"""What the tracer stands on: thinning a line to its middle, distances in big masks, the brightness that counts as
paint in the sun and in the shade, the course at one point; and which strokes of paint are lane lines after all."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import shapely.affinity
from scipy import ndimage
from shapely.ops import substring

from archi.site import arrows, flow, lane_detect, lane_trace, masks, road_surface, symbols
from fixtures.paint import E0, N0, Street, box, lay, zebra

PIXEL = 0.05


class _Photo:
    e0, n1, px_e, px_n, pixel = 500000.0, 400050.0, PIXEL, PIXEL, PIXEL
    w = h = 1000


def _line(deg, wide=0.12, long=8.0, off=0.0, side=200, finer=6):
    """The pixels at least 0.45 covered by a line `off` metres east of the middle, as the paint mask has them."""
    g = ((np.arange(side * finer) + 0.5) / finer - side / 2) * PIXEL
    x, y = np.meshgrid(g - off, -g)
    a = np.radians(deg)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    on = ((np.abs(u) <= long / 2) & (np.abs(v) <= wide / 2)).astype(np.float32)
    share = on.reshape(side, finer, side, finer).mean(axis=(1, 3))
    return ndimage.gaussian_filter(share, 0.7) > 0.45


def _strokes(mask):
    skel = lane_trace._prune(lane_trace.thin(mask), 4)
    return [np.asarray(s["px"], dtype=np.float64) for s in lane_trace.strokes_of(skel, masks.depth(mask, 20.0), PIXEL)]


@pytest.mark.parametrize("wide", [0.12, 0.24])
def test_a_line_is_thinned_to_one_piece_whichever_way_it_runs(wide):
    """The slanting ones broke at every corner of the thinned line, and those at 45 degrees could vanish altogether: the
    turning lanes of a junction."""
    runs = [(d, 0.0) for d in np.arange(0.0, 180.0, 7.5)] + [(d, k) for d in (45.0, 135.0) for k in (0.013, 0.025)]
    for deg, off in runs:
        mask = _line(deg, wide, off=off)
        found = _strokes(mask)
        assert len(found) == 1, f"{deg}, {off}: {len(found)} pieces"
        assert shapely.LineString(found[0]).length * PIXEL > 8.0 - wide - 0.25, f"{deg}: cut short"
        a = np.radians(deg)
        d = (found[0] - np.argwhere(mask).mean(axis=0)) * PIXEL  # rows run south, columns east
        along, aside = d @ [-np.sin(a), np.cos(a)], d @ [np.cos(a), np.sin(a)]
        assert np.abs(aside[np.abs(along) < 3.7]).max() < 0.05, f"{deg}: off its middle"


def test_lines_that_cross_are_cut_where_they_cross():
    found = _strokes(_line(10.0) | _line(75.0))
    assert len(found) == 4
    assert sum(shapely.LineString(p).length for p in found) * PIXEL == pytest.approx(16.0, abs=0.9)


def test_distances_taken_tile_by_tile_are_those_of_the_whole_picture():
    rng = np.random.default_rng(3)
    mask = ndimage.gaussian_filter(rng.normal(0, 1, (600, 700)), 6.0) > 0.06
    mask[300:, 350:] = False  # a tile with nothing in it, and one full of it
    mask[:260, :260] = True
    whole, reach = ndimage.distance_transform_edt(mask), 12.0
    found = masks.depth(mask, reach)
    assert np.allclose(np.minimum(found, reach), np.minimum(whole, reach)) and (found[whole > reach] >= reach).all()
    assert (masks.within(mask, reach) == (ndimage.distance_transform_edt(~mask) <= reach)).all()
    labels = np.where(rng.random(mask.shape) > 0.9995, rng.integers(1, 99, mask.shape), 0)
    d, (i, j) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    found = masks.spread(labels, reach)
    assert ((found > 0) == (d <= reach)).all()
    # two labels may be as far as each other: then either will do
    other = (found > 0) & (found != labels[i, j])
    assert other.mean() < 0.02


@pytest.mark.parametrize("surface, seen, unseen", [
    (72, (105, 119), 90),  # a carriageway in the shade of a building in Warszawa, and its dashes
    (50, (83, 95), 75),
    (125, (178, 230), 165),  # in the sun: what is only a little paler is a patch or a wheel track
    (105, (176,), 150),
])
def test_what_counts_as_paint_beside_the_road_it_lies_on(surface, seen, unseen):
    ground = np.full((9, 9), surface, dtype=np.int16)
    for value, paint in [(v, True) for v in seen] + [(unseen, False)]:
        look = ground.copy()
        look[4, 2:7] = value
        found = lane_trace.paint_of(look, ground, PIXEL)
        assert found[4, 2:7].all() == paint and not found[0].any(), (surface, value)


def test_the_course_at_one_point_is_that_of_the_whole_field():
    t = np.arange(0.0, 40.0, 0.5)
    bend = np.column_stack([500005.0 + t, 400005.0 + t ** 2 / 60])
    field = flow.build(_Photo(), np.ones((1000, 1000), dtype=bool), [{"pts": bend}], [], [])
    rng = np.random.default_rng(5)
    pts = np.column_stack([rng.uniform(499995, 500055, 300), rng.uniform(399995, 400055, 300)])  # some off the photo
    like = rng.normal(0, 1, (300, 2))
    course, sure = field.orientation_at(pts, like), field.coherence_at(pts)
    for p, v, c, one in zip(pts, course, sure, like):
        assert field.course_at(*p, one) == pytest.approx((*v, c), abs=1e-9)


def test_flecks_of_sun_under_a_tree_are_no_paint():
    """In the even shade of a building paint is 1.4 times as bright as the asphalt; under a tree so is much of it."""
    ground = np.full((161, 161), 72, dtype=np.int16)
    look = ground.copy()
    look[78:83, 40:121] = 108
    assert lane_trace.paint_of(look, ground, PIXEL)[78:83, 40:121].all()
    i, j = np.mgrid[0:161, 0:161]
    look[(i % 8 < 5) & (j % 8 < 5)] = 108
    assert not lane_trace.paint_of(look, ground, PIXEL)[40:121, 40:121].any()
    look[78:83, 40:121] = 130  # but what stands out among them is
    assert lane_trace.paint_of(look, ground, PIXEL)[78:83, 40:121].all()


def test_what_hides_the_road_is_coloured_and_open_shade_is_not():
    ground = np.array([[(120, 120, 124), (40, 55, 75), (60, 80, 110), (200, 200, 196),  # asphalt, the same in the shade
                        (90, 130, 80), (10, 12, 14), (30, 80, 190), (170, 60, 50), (120, 140, 200)]], dtype=np.uint8)
    surface = np.array([[122, 75, 75, 122, 122, 60, 100, 122, 180]], dtype=np.int16)
    # greenery, deep dark, a blue sign in the shade, a red roof, a blue bay in the sun
    assert lane_detect.hides(ground, surface)[0].tolist() == [False] * 4 + [True] * 5


def test_the_roads_own_colour_is_read_for_every_brightness_of_it():
    """What the sky lights is bluer than what the sun does; a kerb's shadow, a tenth as common, says nothing."""
    surface = np.concatenate([np.full(500, 120), np.full(480, 60), np.full(20, 30)]).reshape(100, 10)
    blue = np.where(surface == 120, 2, np.where(surface == 60, 18, 90))
    road = np.ones(surface.shape, dtype=bool)
    road[0] = False
    own = road_surface.tint_of(blue, surface, road)
    level = lambda v: own[v // road_surface.TINT_V]
    assert (level(120), level(60), level(30), level(250)) == (2, 18, 18, 2) and 2 < level(90) < 18
    assert not road_surface.tint_of(blue, surface, np.zeros(surface.shape, dtype=bool)).any()


# ------------------------------------------------------------------------------------------- strokes and what they are


def _pixels(*corners):
    """A stroke's pixels from corner to corner."""
    out = [np.array([corners[0]], dtype=np.float64)]
    for a, b in zip(np.array(corners, dtype=np.float64), np.array(corners[1:], dtype=np.float64)):
        n = int(np.abs(b - a).max())
        out.append(a + (b - a) * np.arange(1, n + 1)[:, None] / n)
    return np.round(np.vstack(out)).astype(int)


def test_a_stroke_is_cut_at_its_corners_and_not_in_a_bend():
    corner = _pixels((0, 0), (0, 100), (60, 100))
    first, second = lane_trace._cut_at_corners(corner, PIXEL)
    assert np.hypot(*(first[-1] - (0, 100))) <= 2 and (second[0] == first[-1]).all()
    assert len(lane_trace._cut_at_corners(_pixels((0, 0), (0, 90), (36, 90), (36, 0)), PIXEL)) == 3
    t = np.linspace(0, np.pi / 2, 600)
    bend = np.unique(np.round(np.column_stack([120 * np.sin(t), 120 * (1 - np.cos(t))])).astype(int), axis=0)
    assert len(lane_trace._cut_at_corners(bend, PIXEL)) == 1  # a radius of six metres
    assert len(lane_trace._cut_at_corners(corner[90:104], PIXEL)) == 1  # too short to tell


def _strokes_on(street):
    photo, roads = street.look()["photo"], street.roads()
    paint, _, ground, *_ = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    return lane_trace._strokes_of(paint, ground, photo, roads)


def test_the_outline_of_a_car_is_no_line_along_the_road():
    car = box(-1.9, -0.9, 1.9, 0.9).difference(box(-1.75, -0.75, 1.75, 1.0))  # its side in the sun, and both ends
    strokes = _strokes_on(Street().paint(car))
    assert len(strokes) == 3 and all(s["outline"] and not s["along"] for s in strokes)
    # a lane line that ends in something across it is one all the same
    strokes = _strokes_on(Street().paint(box(-6, -0.06, 1, 0.06), box(0.88, -0.06, 1, 1.4)))
    (line,) = [s for s in strokes if s["along"]]
    assert line["length_m"] == pytest.approx(7.0, abs=0.4) and not line["outline"]


def _dashes(*ends):
    a = np.array(ends, dtype=np.float64)
    return np.column_stack([a.mean(axis=1), np.zeros(len(a))]), a[:, 1] - a[:, 0], a[1:, 0] - a[:-1, 1]


def test_a_regular_row_of_dashes():
    row = [(4.0 * k, 4.0 * k + 2.0) for k in range(5)]
    assert lane_trace._dash_rows(*_dashes(*row)) == [(0, 5)]
    assert lane_trace._dash_rows(*_dashes((-12.0, -2.0), *row)) == [(1, 6)]  # after a continuous stretch
    assert lane_trace._dash_rows(*_dashes(*row[:3])) == []
    short = [(2.0 * k, 2.0 * k + 1.0) for k in range(7)]  # a guide line, and one of its dashes under a car
    assert lane_trace._dash_rows(*_dashes(*short[:3], *short[4:])) == [(0, 6)]
    uneven = [(0.0, 1.0), (2.0, 5.5), (6.5, 7.5), (8.5, 12.0)]
    askew = [(0.0, 2.0), (4.0, 6.0), (6.6, 8.6), (12.4, 14.4)]
    long = [(8.0 * k, 8.0 * k + 6.0) for k in range(5)]
    assert [lane_trace._dash_rows(*_dashes(*ends)) for ends in (uneven, askew, long)] == [[], [], []]


def _along(*ends, y=0.0, **more):
    """Strokes along y, from x to x."""
    return [{"pts": np.column_stack([np.linspace(a, b, 9), np.full(9, y)]), "length_m": b - a, "width_m": 0.15, **more}
            for a, b in ends]


def _stay(*parts):
    """What stays of one chain on the road, from x to x: its parts are (their strokes, the share of asphalt on the
    left, on the right), and the ground is as bright as the strokes where it is none."""
    line = []
    for ends, *asphalt in parts:
        for a, b in ends:
            samples = 2 * (b - a) + 1
            line += _along((a, b), sides={
                "hits": [3 * samples * share for share in asphalt], "total": [3 * samples] * 2,
                "near": [samples * share for share in asphalt], "side_v": [[200], [200]], "own_v": [210]})
    chains = lane_trace._on_the_road(line, [[(k, False, None) for k in range(len(line))]])
    return [(line[m[0][0]]["pts"][0][0], line[m[-1][0]]["pts"][-1][0]) for m in chains]


def test_a_broken_edge_line_beside_a_paved_bay_is_known_by_its_beat():
    """A bus bay or an entrance is seldom of asphalt, and a kerb goes on from the end of the line."""
    dashes, kerb = [(2.0 * k, 2.0 * k + 0.9) for k in range(5)], [(12.0, 16.0), (17.0, 24.0)]
    assert _stay((dashes, 1, 0)) == _stay((dashes, 1, 0), (kerb, 1, 0)) == [(0.0, 8.9)]
    assert _stay((dashes, 0.3, 0)) == []  # the posts of a railing over a river
    # four dashes across a side street, where the kerb begins again: with asphalt on both sides they are a line
    assert _stay((dashes[:4], 1, 1), (kerb, 1, 0)) == [(0.0, 6.9)] and _stay((dashes[:4], 1, 0)) == []
    for ends in ([(1.5 * k, 1.5 * k + 0.8) for k in range(8)],  # a fence, a canopy's ribs
                 [(2.0 * k, 2.0 * k + 1.6) for k in range(8)],  # a kerb with the shadows of posts on it
                 [(2.0 * k + (k % 2) * 0.5, 2.0 * k + 1.0 + (k % 2) * 0.5) for k in range(8)],  # out of step
                 [(2.0 * k - x, 2.0 * k + x) for k, x in enumerate([0.25, 0.65] * 4)]):  # worn pieces of a kerb
        assert _stay((ends, 1, 0)) == [], ends


def _carried_on(sure, others):
    found = lane_trace._continued(sure, others, None)
    assert all(s["doubtful"] for s in found)
    return sorted((s["pts"][0][0], s["pts"][-1][0]) for s in found)


def test_a_doubtful_stroke_that_carries_a_sure_line_on_is_a_line():
    """The lines of a turning lane run along no road, and beside each other they look like stripes."""
    turn = [(8.0, 9.0), (10.0, 11.0), (12.0, 13.0)]
    assert _carried_on(_along((0.0, 6.0)), _along(*turn)) == turn
    assert _carried_on(_along((3.0, 6.0)), _along(*turn)) == []  # there is too little of the line
    assert _carried_on(_along((0.0, 6.0)), _along((11.0, 12.0), (13.0, 14.0))) == []  # or it is too far off
    # the arms of a signal's mast stand in a row, and nothing about them is a line beyond doubt
    assert _carried_on(_along((0.0, 6.0), y=9.0), _along(*turn)) == []


def test_a_piece_of_an_outline_is_a_dash_only_in_a_row_of_them():
    """A car stands on the line behind it, and its edge carries the line on."""
    assert _carried_on(_along((0.0, 6.0)), _along((8.0, 11.0), outline=True)) == []
    row = [(4.0 * k, 4.0 * k + 2.0) for k in range(5)]
    assert _carried_on(_along(*row[:3]), _along(*row[3:], outline=True)) == row[3:]
    assert _carried_on(_along(row[0]), _along(*row[1:], outline=True)) == []  # one sure dash speaks for no row
    # and what follows a row that holds together follows a line
    assert _carried_on(_along(*row[:2]), _along(*row[2:]) + _along((20.0, 26.0))) == [*row[2:], (20.0, 26.0)]


def test_the_line_of_a_turning_lane_is_followed_through_the_junction():
    """It leaves the lane's own line behind and turns across the road: beyond thirty degrees it runs along nothing."""
    a = np.radians(np.arange(0.0, 76.0, 2.5))
    turn = shapely.LineString(np.vstack([[-14.0, -5.0], np.column_stack([-4 + 11 * np.sin(a), 6 - 11 * np.cos(a)])]))
    ends = [(0.0, 10.0)] + [(s, s + 1.0) for s in np.arange(11.0, turn.length - 1.0, 2.0)]
    pieces = [substring(turn, *e).buffer(0.08, cap_style="flat") for e in ends]
    street = Street().paint(*pieces, box(-14, -1.06, -5, -0.94), box(-14, 4.94, 14, 5.06))
    read = lane_trace.read_paint(street.look()["photo"], street.roads(), [])
    lines = shapely.affinity.translate(shapely.MultiLineString([x["line"] for x in read["lines"]]), -E0, -N0)
    drawn = substring(turn, ends[0][0], ends[-1][1])
    assert drawn.intersection(lines.buffer(0.25)).length > 0.95 * drawn.length


def _solid(*points, kind="continuous"):
    """A line from point to point as the tracer gives it, in metres from the photo's south-west corner."""
    line = [[_Photo.e0 + x, _Photo.n1 - 50.0 + y] for x, y in points]
    long = round(float(shapely.LineString(line).length), 2)
    return {"type": kind, "line": line, "length_m": long, "painted_m": long, "dashes": [[0.0, long]]}


def _gaps(lines, *painted, closed=None):
    raw = np.full((_Photo.h, _Photo.w), not painted)  # paint everywhere, or
    for x0, x1 in painted:  # in a strip about y = 10
        raw[round(39.8 / PIXEL):round(40.1 / PIXEL), round(x0 / PIXEL):round(x1 / PIXEL)] = True
    return lane_trace.painted_gaps(lines, raw, closed, _Photo)


WEST, EAST = ((5.0, 10.0), (20.0, 10.0)), ((22.5, 10.1), (40.0, 10.1))


def test_a_solid_line_goes_on_in_the_next_where_the_paint_does():
    """The chaining has given the end of one of them to a line that crosses there."""
    west, east = _solid(*WEST), _solid(*EAST)
    (gap,) = _gaps([west, east], (5.0, 40.0))
    assert sorted(gap) == [west["line"][-1], east["line"][0]]
    assert _gaps([west, east], (5.0, 20.5), (22.0, 40.0)) == []  # bare between them
    assert _gaps([_solid(*WEST, kind="dashed"), east], (5.0, 40.0)) == []  # a broken line has gaps of its own
    crossing = shapely.box(_Photo.e0 + 21.0, _Photo.n1 - 45.0, _Photo.e0 + 21.5, _Photo.n1 - 35.0)
    assert _gaps([west, east], (5.0, 40.0), closed=crossing) == []  # the paint of a zebra
    for other in ([(22.5, 10.7), (40.0, 10.7)], [(21.0, 10.0), (30.0, 13.3)], [(24.5, 10.0), (40.0, 10.0)],
                  [(19.0, 10.1), (40.0, 10.1)]):  # beside it, off another way, too far on, and side by side with it
        assert _gaps([west, _solid(*other)]) == [], other
    near = _solid((21.0, 9.9), (30.0, 9.9))  # of two it could go on in it takes the nearer
    assert [sorted(g) for g in _gaps([west, east, near], (5.0, 40.0))] == [[west["line"][-1], near["line"][0]]]


def test_a_gap_is_closed_by_the_longer_of_its_lines_if_both_still_reach_it():
    """The check comes between the two: it may have left one of them out, or cut its end off."""
    gaps = _gaps([_solid(*WEST), _solid(*EAST)], (5.0, 40.0))
    west, east = _solid(*WEST), _solid(*EAST)
    east["dashes"] = [[0.0, 8.0], [9.0, 17.5]]
    lane_trace.close_gaps([west, east], gaps)
    assert west == _solid(*WEST) and east["line"] == [west["line"][-1], *_solid(*EAST)["line"]]
    assert east["length_m"] == east["painted_m"] == 20.0 and east["dashes"] == [[0.0, 10.5], [11.5, 20.0]]
    longer = _solid((1.0, 10.0), WEST[1])
    lane_trace.close_gaps([longer, _solid(*EAST)], gaps)
    assert longer["line"][-1] == _solid(*EAST)["line"][0]
    assert longer["length_m"] == 21.5 and longer["dashes"] == [[0.0, 21.5]]
    for left in ([_solid(*EAST)], [_solid((5.0, 10.0), (19.0, 10.0)), _solid(*EAST)]):
        before = [dict(x) for x in left]
        lane_trace.close_gaps(left, gaps)
        assert left == before


def _parted(turn, runs, read, gap=0):
    """Where a line is parted that turns by so many degrees in the middle of the gap after that run."""
    corner, a = (runs[gap][1] + runs[gap + 1][0]) / 2, np.radians(turn)
    on = runs[-1][1] - corner
    line = shapely.LineString([(0, 0), (corner, 0), (corner + on * np.cos(a), on * np.sin(a))])
    return lane_trace.broken_course(line, runs, read)


def test_a_line_keeps_its_course_over_a_gap():
    """What it turns off into is the edge of a car, a mast, or the end of another line."""
    runs = [[0.0, 9.0], [10.0, 13.0]]
    for solid in (True, False):  # a continuous line, and two dashes that only seem to be one
        read = [(0, 1, solid)]
        assert _parted(14.0, runs, read) == _parted(-14.0, runs, read) == pytest.approx(9.5)
        assert _parted(10.0, runs, read) is None
        assert _parted(14.0, [[0.0, 9.0], [13.5, 16.0]], read) is None  # over so long a gap it is a wide bend
        assert _parted(14.0, [[0.0, 9.0], [13.5, 14.0]], read) is None
        assert _parted(24.0, [[0.0, 9.0], [13.5, 16.0]], read) == pytest.approx(11.25)
    row = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 12.0]]
    assert _parted(14.0, row[:3], [(0, 2, False)], gap=1) is None  # the dashes that lead a turning lane
    assert _parted(14.0, row[:3], [(0, 2, True)], gap=1) == pytest.approx(3.5)
    assert _parted(14.0, row, [(0, 2, False), (3, 3, True)], gap=2) is None  # and the lane's own line after them


def test_a_dash_off_the_beat_that_turns_away_is_none_of_the_row():
    row = [[2.0 * k, 2.0 * k + 1.0] for k in range(4)]

    def last(start, turn=5.0, row=row):
        runs = [*row, [start, start + 1.5]]
        found = _parted(turn, runs, [(0, len(row), False)], gap=len(row) - 1)
        end = runs[-1][1]  # the same row walked from the other end
        back = _parted(turn, [[end - b, end - a] for a, b in runs[::-1]], [(0, len(row), False)])
        assert back == (None if found is None else pytest.approx(end - found))
        return found

    assert last(10.9) == pytest.approx(8.95)  # on the roof of a car
    assert last(10.2) is None  # the car hides one dash, and this is the next
    assert last(10.9, turn=1.0) is None  # straight on: the rest is worn
    assert last(8.6) is not None and last(8.45) is None  # not far on, only cut short
    assert last(10.9, row=[[0.0, 1.0], [2.0, 3.0], [4.7, 5.7], [6.0, 7.0]]) is None  # the row has no beat
    assert last(6.9, row=row[:2]) is None and last(8.9, row=row[:3]) is not None  # and two dashes are no row
    worn = [[0.0, 3.0], [4.0, 7.0], [8.0, 11.0], [14.0, 18.0]]  # a continuous line has no beat to be off
    assert _parted(5.0, worn, [(0, 3, True)], gap=2) is None
    assert _parted(5.0, worn, [(0, 3, False)], gap=2) == pytest.approx(12.5)


def test_what_a_line_turns_off_into_is_no_part_of_it():
    def read(*shapes):
        lines = lane_trace.read_paint(Street().paint(*shapes).look()["photo"], Street().roads(), [])["lines"]
        return sorted(tuple(sorted(round(x["line"][k][0] - E0) for k in (0, -1))) for x in lines)

    line = box(-12, -0.06, 2, 0.06)
    turned = lambda *ends: shapely.affinity.rotate(box(ends[0], -0.06, ends[1], 0.06), 17, origin=(2.7, 0))
    assert read(line, box(3.4, -0.06, 5.8, 0.06)) == [(-12, 6)]
    assert read(line, turned(3.4, 5.8)) == [(-12, 2)]  # the end of a car
    assert read(line, turned(3.2, 9.6)) == [(-12, 2), (3, 9)]  # another line
    assert read(box(0, -0.06, 1.3, 0.06), box(1.6, -0.06, 2.8, 0.06)) == []  # one dash with a nick in it is no line


def test_lanes_with_an_arrow_in_each_are_lanes_and_no_zebra():
    marks = [g for n in (-4.5, -1.5) for g in lay(symbols.drawing("P-8a", "short"), -2.5, n)]
    street = Street().paint(*marks, *[box(-2.5, n - 0.06, 2.5, n + 0.06) for n in (-6, -3, 0)])
    read = lane_trace.read_paint(street.look()["photo"], street.roads(), [])
    assert len(read["arrows"]) == 2 and read["zebras"] == []


def test_a_street_without_a_single_lane_line_is_read_as_well():
    read = lane_trace.read_paint(Street().paint(*zebra()).look()["photo"], Street().roads(), [])
    assert len(read["zebras"]) == 1 and read["lines"] == [] and lane_trace.chain([]) == []


def test_an_arrow_read_on_a_zebra_goes_and_so_does_the_way_it_points(monkeypatch):
    street = Street().paint(*zebra(e0=5.0, e1=10.0), *lay(symbols.drawing("P-8a", "short"), -10.0, -3.0))
    find = arrows.find

    def and_a_false_one(*given):
        (real,) = find(*given)
        moved = shapely.affinity.translate(symbols.shape_of(real["shape"]), 17.5, 5.75)
        return [real, {**real, "centre": [real["centre"][0] + 17.5, real["centre"][1] + 5.75],
                       "shape": symbols.rings_of(moved)}]

    monkeypatch.setattr(arrows, "find", and_a_false_one)
    read = lane_trace.read_paint(street.look()["photo"], street.roads(), [])
    assert len(read["zebras"]) == 1 and [round(a["centre"][1] - N0) for a in read["arrows"]] == [-3]
    here = np.array([[E0 + 10.0, N0 + 2.75], [E0 - 7.5, N0 - 3.0]])
    assert (read["field"].travel_at(here)[:, 0] > 0).tolist() == [False, True]  # the left half of a two-way street


class _East:
    """A direction field that runs east everywhere, as sure of it as it is told."""

    def __init__(self, sure):
        self.sure = sure

    def orientation_at(self, pts, like=None):
        return np.tile([1.0, 0.0], (len(pts), 1))

    def coherence_at(self, pts):
        return np.full(len(pts), self.sure)


def test_a_long_stroke_among_parallel_ones_is_a_line_and_no_stripe():
    lines, stripes = _along((0.0, 9.0)), _along((0.0, 5.0), y=1.0)
    kept, striped = lane_trace._along_after_all([], lines + stripes, _East(0.7))
    assert kept == lines and striped == stripes
    assert lane_trace._along_after_all([], lines + stripes, _East(0.9))[1] == []  # here the field is sure
    across = [{**s, "pts": s["pts"] @ [[0.0, 1.0], [-1.0, 0.0]]} for s in lines]
    assert lane_trace._along_after_all([], across, _East(0.9)) == ([], across)
    assert lane_trace._along_after_all([], lines, _East(0.2)) == ([], lines)  # it knows no course there
