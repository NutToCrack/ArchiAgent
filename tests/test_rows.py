"""Rows of blocks across the lanes read by the regulation's drawings: cycle crossings of squares (P-11), stop lines of
rectangles (P-14), give-way lines of triangles (P-13)."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon

from archi.site import bars, lane_trace, rows, zebras
from fixtures.paint import E0, N0, Street, blocks, box, zebra

RED = (190, 70, 60)  # the surfacing of a cycle path


def _find(street, crossings=None):
    """(cycle crossings, lines of blocks), as rows.find gives them, with the zebras the photo shows beside them."""
    seen = street.look()
    look = zebras.Look(seen["bright"], seen["road"], seen["unseen"], seen["photo"], seen["roads"])
    crossings = look.find() if crossings is None else crossings
    return rows.find(look, seen["road"], crossings, seen["photo"], seen["roads"])


def _back(street, rings):
    """Rings back in the street's own frame."""
    c, s = np.cos(street.turned), np.sin(street.turned)
    return [Polygon((np.array(r) - (E0, N0)) @ np.array([[c, -s], [s, c]])) for r in rings]


def _overlap(street, rings, painted):
    a, b = shapely.union_all(_back(street, rings)), shapely.union_all(painted)
    return a.intersection(b).area / a.union(b).area


@pytest.mark.parametrize("turned", [0.0, 33.0])
def test_two_rows_of_squares_are_one_cycle_crossing(turned):
    painted = blocks("P-11", -1.25, -7.0, 15) + blocks("P-11", 1.25, -7.0, 15)
    street = Street(turned=turned, height=32.0 if turned else 20.0).paint(*painted)
    (c,), lines = _find(street)
    assert lines == [] and len(c["stripes"]) == 30 and _overlap(street, c["stripes"], painted) > 0.75
    assert (c["kind"], c["sign"], c["road"], c["source"], c["guessed"], c["traced"]) \
        == ("cycle", "P-11", "osm-1", "orthophoto", False, True)
    assert c["length_m"] == pytest.approx(3.0, abs=0.12) and c["width_m"] == pytest.approx(14.5, abs=0.15)
    assert c["added"] == 0 and c["filled"] == []


def test_worn_squares_are_read_along_a_red_path():
    """In its red alone the path between them is as bright as what is left of their paint."""
    painted = blocks("P-11", -1.25, -7.0, 15) + blocks("P-11", 1.25, -7.0, 15)
    street = Street().paint(box(-1.05, -7.6, 1.05, 8.1), colour=RED).paint(*painted, left=0.6)
    (c,), lines = _find(street)
    assert lines == [] and len(c["stripes"]) == 30 and _overlap(street, c["stripes"], painted) > 0.75


@pytest.mark.parametrize("north", [(0, 1.5, 2.9, 4.5, 5.4, 7), (0, 1, 2)])
def test_squares_along_a_red_strip_are_a_cycle_crossing_however_few_and_uneven(north):
    """Beside a zebra whose stripes are painted unevenly they are as uneven. On bare asphalt the same squares are the
    worn rectangles of a stop line."""
    painted = [box(-0.25, n - 3.75, 0.25, n - 3.25) for n in north]
    (c,), lines = _find(Street().paint(box(0.25, -8, 2.25, 8), colour=RED).paint(*painted))
    assert lines == [] and len(c["stripes"]) == len(north)
    crossings, (x,) = _find(Street().paint(*painted))
    assert crossings == [] and (x["sign"], len(x["shape"])) == ("P-14", len(north))


def test_a_line_before_a_red_lane_is_no_cycle_crossing():
    """The surfacing goes on for further than any crossing is wide."""
    street = Street().paint(box(0.25, -5.6, 12.0, -1.4), colour=RED).paint(*blocks("P-11", 0.0, -5.0, 4))
    crossings, (x,) = _find(street)
    assert crossings == [] and (x["sign"], len(x["shape"])) == ("P-14", 4)


@pytest.mark.parametrize("wide, deep, read", [(0.65, 0.6, 0), (0.75, 0.5, 6)])
def test_sleepers_are_no_line_of_blocks_where_the_track_reaches_the_street(wide, deep, read):
    """A stop line beside a track, the second case, is the very drawing."""
    street, turned = Street(width=30.0, height=36.0), np.radians(50)
    u, v = np.array([np.cos(turned), np.sin(turned)]), np.array([-np.sin(turned), np.cos(turned)])
    track = np.array([[0.0, 9.3] + s * u for s in (-14, 10)])
    street.rails.append({"id": "osm-9", "level": "rail", "line": (track + (E0, N0)).tolist()})
    outline = [(x * wide / 2, y * deep / 2) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    street.paint(*[Polygon([[0.0, 9.3] + (k + x) * u + y * v for x, y in outline]) for k in range(6)], left=0.6)
    crossings, lines = _find(street)
    assert crossings == [] and sum(len(x["shape"]) for x in lines) == read


@pytest.mark.parametrize("sign, step, n", [("P-14", 1.0, 7), ("P-13", 0.75, 9)])
def test_a_line_of_blocks_is_drawn_block_by_block(sign, step, n):
    painted = blocks(sign, 3.0, -7.0, n)
    street = Street().paint(*painted, left=0.6)
    crossings, (x,) = _find(street)
    assert crossings == [] and (x["sign"], x["type"], x["kind"]) == (sign, "dashed", "stop_line")
    assert len(x["shape"]) == n and _overlap(street, [r[0] for r in x["shape"]], painted) > 0.65
    ends = sorted(p[1] - N0 for p in x["line"])
    half = (step - 0.25) / 2
    assert ends == pytest.approx([-7.0 - half, -7.0 + (n - 1) * step + half], abs=0.12)
    assert x["span_m"] == pytest.approx(ends, abs=0.05) and x["road"] == "osm-1"  # left of the road's course positive


@pytest.mark.parametrize("way", [1, -1])
def test_the_triangles_point_at_those_who_give_way(way):
    street = Street().paint(*blocks("P-13", 0.0, -7.0, 9, way=way))
    _, (x,) = _find(street)
    tips = [max(r[0][:3], key=lambda p: way * p[0])[0] - E0 for r in x["shape"]]
    assert way * np.median(tips) == pytest.approx(0.35, abs=0.08)
    assert all(np.ptp([p[0] for p in r[0]]) == pytest.approx(0.7, abs=0.02) for r in x["shape"])


def test_a_stop_line_begins_anew_in_every_lane():
    """Between the last block of a lane and the first of the next there is any distance, and a lane line."""
    painted = blocks("P-14", 0.0, -7.2, 3) + blocks("P-14", 0.0, -3.7, 3) + blocks("P-14", 0.0, 0.2, 3)
    street = Street().paint(*painted).paint(*[box(0.25, y - 0.06, 16, y + 0.06) for y in (-4.45, -0.65)])
    _, lines = _find(street)
    assert sum(len(x["shape"]) for x in lines) == 9 and {x["sign"] for x in lines} == {"P-14"}
    assert _overlap(street, [r[0] for x in lines for r in x["shape"]], painted) > 0.7


def test_a_square_hidden_between_two_others_is_drawn_and_an_island_is_not_painted():
    rows_of = [blocks("P-11", e, -7.0, 15, skip=skip) for e, skip in ((-1.25, (4, 8, 9, 10)), (1.25, (8, 9, 10)))]
    (c,), _ = _find(Street().paint(*rows_of[0], *rows_of[1]))
    middles = np.array([np.mean(r[:4], axis=0) - (E0, N0) for r in c["stripes"]])
    for e in (-1.25, 1.25):
        north = np.sort(middles[np.abs(middles[:, 0] - e) < 0.3, 1])
        assert north == pytest.approx([-7.0 + k for k in range(15) if k not in (8, 9, 10)], abs=0.12)
    assert c["added"] == 1 and middles[c["filled"][0]] == pytest.approx((-1.25, -3.0), abs=0.12)


def test_a_single_row_of_squares_beside_a_zebra_is_the_far_edge_of_a_cycle_crossing():
    """The red strip between them belongs to both (the regulation's figure 4.2.2.3)."""
    street = Street().paint(box(2.0, -8, 4.0, 8), colour=(150, 70, 66)).paint(*zebra(), *blocks("P-11", 4.25, -7.25, 15))
    (c,), lines = _find(street)
    assert lines == [] and len(c["stripes"]) == 15 and c["length_m"] == pytest.approx(0.5, abs=0.05)


def test_the_squares_of_a_crossing_that_runs_askew_have_sides_along_the_road():
    lean = 0.3
    painted = [Polygon([(e + lean * y + d, y) for y, d in ((n, -0.25), (n, 0.25), (n + 0.5, 0.25), (n + 0.5, -0.25))])
               for e in (-1.5, 1.5) for n in np.arange(-7.25, 7.5)]
    street = Street().paint(*painted)
    (c,), _ = _find(street)
    assert len(c["stripes"]) == len(painted) and _overlap(street, c["stripes"], painted) > 0.75
    sides = np.array([np.subtract(r[2], r[1]) for r in c["stripes"]])
    assert np.abs(sides[:, 1] / sides[:, 0]).max() < 0.05  # along the road, which runs east


@pytest.mark.parametrize("what", ["dashes along the lanes", "squares along the lanes", "sleepers", "a zebra", "a kerb",
                                  "two squares", "narrow marks"])
def test_what_is_no_row_across_the_lanes(what):
    street = Street()
    if what == "dashes along the lanes":  # P-1d
        street.paint(*[box(e, -0.06, e + 1, 0.06) for e in np.arange(-15, 15, 2.0)])
    elif what == "squares along the lanes":
        street.paint(*[box(e, -0.25, e + 0.5, 0.25) for e in np.arange(-6, -2.0)])
    elif what == "sleepers":
        street.paint(*[box(e, -1.3, e + 0.25, 1.3) for e in np.arange(-15, 15, 0.65)], left=0.4)
    elif what == "a zebra":  # and its worn ends
        street.paint(*zebra()).paint(*[box(2.0, y, 2.4 + 0.2 * (k % 2), y + 0.5) for k, y in
                                       enumerate(np.arange(-7.5, 8.0))], left=0.5)
    elif what == "a kerb":
        street.paint(box(-0.25, -8, 0.25, 8))
    elif what == "two squares":
        street.paint(*blocks("P-11", 0.0, -1.0, 2))
    else:
        street.paint(*[box(-0.1, y, 0.1, y + 0.2) for y in np.arange(-7.5, 8.0)])
    assert _find(street) == ([], [])


def test_the_edge_of_a_cycle_crossing_is_no_stop_line_and_no_lane_line_is_drawn_on_it():
    """As it was before the blocks were read: squares half a metre apart run together into one thick bar."""
    street = Street(width=40.0).paint(*blocks("P-11", -1.0, -7.25, 15), *blocks("P-11", 1.0, -7.25, 15))
    street.paint(*[box(a, y - 0.06, b, y + 0.06) for y in (-4.0, 0.0, 4.0) for a, b in ((-20, -3), (3, 20))])
    street.paint(box(8.0, -7.6, 8.5, -0.2))  # and a true stop line further on
    seen = street.look()
    read = lane_trace.read_paint(seen["photo"], seen["roads"], [], None, [])
    assert [c["kind"] for c in read["cycle_crossings"]] == ["cycle"] and read["zebras"] == []
    assert [x["sign"] for x in read["stop_lines"]] == ["P-12"]
    assert LineString(read["stop_lines"][0]["line"]).centroid.x - E0 == pytest.approx(8.25, abs=0.15)
    crossing = shapely.multipoints(np.vstack(read["cycle_crossings"][0]["stripes"])).convex_hull
    assert len(read["lines"]) >= 5
    assert all(LineString(x["line"]).intersection(crossing).length < 0.3 for x in read["lines"])


@pytest.mark.parametrize("sign, first, n", [("P-14", -3.0, 3), ("P-13", -3.4, 5)])
def test_a_short_line_of_one_lane(sign, first, n):
    painted = blocks(sign, 0.0, first, n)
    crossings, (x,) = _find(Street().paint(*painted, left=0.8))
    assert crossings == [] and (x["sign"], len(x["shape"])) == (sign, n)
    assert _overlap(Street(), [r[0] for r in x["shape"]], painted) > 0.65


def test_two_blocks_in_each_lane_with_a_lane_line_between():
    """No three blocks in a row stand a step apart, so the row starts across the gap."""
    painted = [b for y in (-7.0, -3.8, -0.6) for b in blocks("P-14", 0.0, y, 2)]
    street = Street().paint(*painted).paint(*[box(0.25, y - 0.06, 16, y + 0.06) for y in (-4.9, -1.7)])
    _, lines = _find(street)
    assert {x["sign"] for x in lines} == {"P-14"} and sum(len(x["shape"]) for x in lines) == 6


def _north(line):
    """How far north of the street's middle the blocks of a line lie."""
    return sorted(float(np.mean([p[1] for p in r[0][:3]])) - N0 for r in line["shape"])


@pytest.mark.parametrize("pitch", [0.75, 1.5])
def test_the_dashes_past_the_end_of_a_give_way_line_are_no_triangles(pitch):
    """The edge line goes on where the triangles end, in the same line and a whole number of steps on."""
    dashes = [box(-0.2, n - 0.3, 0.0, n + 0.3) for n in -1.3 - pitch * np.arange(4)]
    crossings, (x,) = _find(Street().paint(*blocks("P-13", 0.0, 1.7, 8)).paint(*dashes))
    assert crossings == [] and x["sign"] == "P-13" and x["added"] == 0
    assert _north(x) == pytest.approx([1.7 + 0.75 * k for k in range(8)], abs=0.25)
    assert min(p[1] for p in x["line"]) - N0 == pytest.approx(1.45, abs=0.12)


def test_triangles_that_go_on_past_a_worn_stretch_are_one_line():
    painted = blocks("P-13", 0.0, -7.0, 5) + blocks("P-13", 0.0, 0.5, 6)
    lines = _find(Street().paint(*painted))[1]
    assert {x["sign"] for x in lines} == {"P-13"} and sum(len(x["shape"]) for x in lines) == 11


@pytest.mark.parametrize("colour, aside", [((112, 112, 114), 0.0), ((118, 122, 112), 0.1)])
def test_a_weak_patch_past_the_end_of_a_stop_line_is_no_block(colour, aside):
    patch = box(aside - 0.175, 0.6, aside + 0.175, 1.35)
    crossings, (x,) = _find(Street().paint(*blocks("P-14", 0.0, 2.0, 4)).paint(patch, colour=colour))
    assert crossings == [] and x["sign"] == "P-14" and len(x["shape"]) == 4 and min(_north(x)) > 1.5
    assert min(p[1] for p in x["line"]) - N0 == pytest.approx(1.625, abs=0.25)


@pytest.mark.parametrize("sign, first, n", [("P-14", 2.0, 4), ("P-13", 1.7, 7)])
def test_the_last_block_stays_where_a_shadow_spoils_it(sign, first, n):
    street = Street().paint(*blocks(sign, 0.0, first, n)).shade(box(-3, -8, 3, first + 0.05), light=0.6)
    _, (x,) = _find(street)
    assert len(x["shape"]) == n


def test_a_few_squares_alone_are_the_worn_rectangles_of_a_stop_line():
    """The two edges of a cycle crossing are longer, and seldom alone."""
    crossings, (x,) = _find(Street().paint(*blocks("P-11", 0.0, -5.0, 4)))
    assert crossings == [] and x["sign"] == "P-14" and len(x["shape"]) == 4
    # with a zebra beside them the same four are squares
    (c,), lines = _find(Street().paint(*zebra(), *blocks("P-11", 3.4, -5.25, 4)))
    assert lines == [] and len(c["stripes"]) == 4


def _bands(seen):
    paint, looked = lane_trace.paint_mask(seen["photo"], seen["roads"], [])[:2]
    look = zebras.Look(seen["bright"], seen["road"], seen["unseen"], seen["photo"], seen["roads"])
    return look, bars.bands(paint, looked, seen["bright"], seen["road"], [], look.lines, seen["photo"])


def test_a_band_of_paint_is_looked_at_for_a_row_of_its_own(monkeypatch):
    """Worn blocks whose gaps are half full run together into one, and on a poor photo no three of them stand out."""
    painted = blocks("P-14", 0.0, -5.0, 3)
    street = Street().paint(box(-0.25, -5.375, 0.25, -2.625), left=0.3).paint(*painted, left=0.7)
    seen = street.look()
    look, (band,) = _bands(seen)
    assert band["against"] == [] and band["gap"] == pytest.approx(0.5, abs=0.1)
    monkeypatch.setattr(rows, "_promising", lambda *_: [])  # none stands out here
    read = (look, seen["road"], [], seen["photo"], seen["roads"])
    assert rows.find(*read) == ([], [])
    crossings, (x,) = rows.find(*read, [band])
    assert crossings == [] and (x["sign"], len(x["shape"])) == ("P-14", 3)
    assert _overlap(street, [r[0] for r in x["shape"]], painted) > 0.65
    assert bars.find([band], [], [x], [], look.lines) == []  # and the band is no solid line as well


GOOD = {"sign": "P-14", "n": 6, "fit": 0.95, "own": 0.9, "even": 1.0, "width": 0.75, "gap": 0.9, "height": 60.0,
        "base": 100.0, "across": 1.0, "track": False, "beside": False, "band": False, "zebra": 99.0}


@pytest.mark.parametrize("seen, said", [
    ({}, []),
    ({"n": 3}, []), ({"n": 3, "fit": 0.9, "own": 0.8}, ["few"]),
    ({"n": 3, "fit": 0.82, "own": 0.65, "band": True, "gap": 0.5}, []),  # on a band with gaps
    ({"n": 3, "fit": 0.82, "own": 0.65, "band": True, "gap": 0.3}, ["few", "fit"]),
    ({"n": 5, "width": 0.65, "own": 0.8}, ["short"]),
    ({"even": 0.4, "own": 0.8}, ["uneven"]),
    ({"gap": 0.2}, ["solid"]),  # the edge of a shadow
    ({"height": 210.0}, ["light"]),  # the sun between two shadows
    ({"across": 0.0, "own": 0.85}, ["along"]), ({"across": 0.3, "own": 0.85}, []),
    ({"across": 0.3, "own": 0.85, "track": True}, ["along"]), ({"across": 0.3, "track": True}, []),
    ({"zebra": 0.1}, ["zebra"]),
    ({"height": 7.0}, ["pale"]), ({"height": 7.0, "n": 9}, []),  # many in step may be paler
    ({"sign": "P-11", "own": 0.75}, ["fit"]), ({"sign": "P-11", "own": 0.75, "beside": True}, []),
    ({"sign": "P-11", "width": 0.35}, ["width"]), ({"sign": "P-13", "width": 0.45}, ["width"])])
def test_what_speaks_against_a_row(seen, said):
    assert rows.against({**GOOD, **seen}) == said


def test_a_good_row_is_not_lost_to_a_longer_one_that_is_none():
    """Both are read from the same blocks, the longer one with marks of something else in it."""
    good, long = ({"at": np.column_stack([np.zeros(n), np.arange(n, dtype=float)]), "n": n, "fit": 0.95, "own": 0.9,
                   "against": reasons} for n, reasons in ((4, []), (9, ["uneven"])))
    assert rows._apart([long, good]) == [good]
    assert rows._apart([dict(long, against=[]), good])[0]["n"] == 9
