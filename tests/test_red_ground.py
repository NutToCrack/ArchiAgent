"""Red ground painted for bicycles, read from the orthophoto (red_ground.py). On a drawn street."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon

from archi.site import coloured, red_ground
from fixtures.paint import ASPHALT, E0, N0, Street, blocks, box, zebra

RED, BRICK, FRESH, FADED = (142, 92, 94), (156, 104, 80), (178, 62, 60), (112, 90, 93)
THIN, WORN = (110, 92, 95), (101, 92, 95)  # two fifths and a fifth as red as RED
WARM = (97, 94, 97)  # asphalt, a little redder than the road's


def _world(street, shapes):
    return [street.at(g.exterior.coords).round(3).tolist() for g in shapes]


def _read(street, zebras=(), squares=(), roads=None, buildings=(), coarse=()):
    """`zebras` and `squares`: the stripes of each crossing read before, as shapes on the street."""
    look = street.look()
    look["photo"].coarse = list(coarse)
    before = {"tones": coloured.tones(look["photo"], look["road"]),
              "zebras": [{"stripes": _world(street, z)} for z in zebras],
              "cycle_crossings": [{"stripes": _world(street, s)} for s in squares]}
    return red_ground.read(look["photo"], before, street.roads() if roads is None else roads, list(buildings))


def _ground(entry, turned=0.0):
    g = shapely.union_all([Polygon(rings[0], rings[1:]) for rings in entry["outline"]])
    return shapely.affinity.rotate(shapely.affinity.translate(g, -E0, -N0), -turned, origin=(0, 0))


def _alike(a, b):
    return a.intersection(b).area / a.union(b).area


def _corners(entry):
    return len(entry["outline"][0][0]) - 1


def _road(line, width=6.0, **more):
    return {"id": "osm-2", "level": "road", "kind": "residential", "width_m": width,
            "line": [[E0 + e, N0 + n] for e, n in line], **more}


# --------------------------------------------------------------------------------------------- what says it is painted


@pytest.mark.parametrize("turned", [0.0, 27.0])
def test_a_lane_along_the_street_is_read_with_four_corners(turned):
    band = box(-12, -6.5, 12, -4.7)
    (lane,) = _read(Street(height=32.0, turned=turned).paint(band, colour=RED))
    assert (lane["colour"], lane["of"], lane["source"], lane["guessed"], lane["traced"]) \
        == ("red", "cycle_lane", "orthophoto", False, True)
    assert _alike(_ground(lane, turned), band) > 0.95 and _corners(lane) == 4
    middle = np.asarray(_ground(lane).centroid.coords[0]) + (E0, N0)
    assert lane["id"] == f"red-{middle[0]:.0f}-{middle[1]:.0f}" and lane["area_m2"] == pytest.approx(band.area, abs=1.5)


def test_a_crossing_goes_across_the_street():
    band = box(-1.5, -8, 1.5, 8)
    (crossing,) = _read(Street().paint(band, colour=RED))
    assert crossing["of"] == "cycle_crossing" and _alike(_ground(crossing), band) > 0.95


def test_a_short_piece_needs_something_that_says_so():
    """Red, but worn in patches and no longer than a car: a crossing by the squares beside it, or a zebra."""
    worn = lambda: Street(half=3.0).paint(box(-1.4, -3, 1.4, 3), colour=RED).paint(  # noqa: E731
        box(-1.4, -3, 1.4, -0.6), box(-1.4, 1.6, 1.4, 3.0), colour=FADED)
    squares = blocks("P-11", -1.15, -2.5, 6) + blocks("P-11", 1.15, -2.5, 6)
    assert _read(worn()) == []
    (one,) = _read(worn().paint(*squares), squares=[squares])
    assert one["of"] == "cycle_crossing" and _alike(_ground(one), box(-1.4, -3, 1.4, 3)) > 0.9
    row = blocks("P-11", -1.65, -2.5, 6)  # the one beside it that is left
    assert len(_read(worn().paint(*row), squares=[row])) == 1
    elsewhere = blocks("P-11", 10.0, -2.5, 6)
    assert _read(worn().paint(*elsewhere), squares=[elsewhere]) == []
    beside, away = (zebra(-2.5, 6, e, e + 3.0) for e in (2.0, 3.2))
    (one,) = _read(worn().paint(*beside), zebras=[beside])
    assert one["of"] == "cycle_crossing" and _alike(_ground(one), box(-1.4, -3, 1.4, 3)) > 0.9
    assert _read(worn().paint(*away), zebras=[away]) == []


def _by_turns(ground, *colours):
    """A piece painted in pieces of a metre, by turns of these colours."""
    e0, n0, e1, n1 = ground.bounds
    return [([box(e, n0, min(e + 1, e1), n1) for e in np.arange(e0 + k, e1, len(colours))], c)
            for k, c in enumerate(colours)]


BAND, VAN = box(-7, 1.0, 7, 2.9), box(-3.1, 1.0, 3.1, 2.9)
LOOKS = {  # what lies on the carriageway: [(shapes, colour), ...]
    "a strip narrower than a car": [([box(-2.0, 1.0, 2.0, 2.2)], RED)],
    "a patch of one tone, the box before a stop line": [([box(-1.6, 1.0, 1.4, 4.5)], RED)],
    "a long band, worn here and there": _by_turns(BAND, RED, (122, 92, 94)),
}
NONE = {
    "a car": [([box(-2.2, 1.0, 2.2, 2.9)], RED), ([box(-1.0, 1.2, 1.0, 2.7)], (118, 84, 86)),
              ([box(0.9, 1.3, 1.3, 2.6), box(-1.5, 1.3, -1.2, 2.6)], (60, 52, 56))],
    "a van as wide as a car and longer": [([VAN], RED),
                                          ([box(-3.1, 1.0, -1.4, 2.9), box(1.2, 1.0, 3.1, 2.9)], (129, 92, 94))],
    "a hedge in autumn": _by_turns(BAND, (170, 70, 72), (118, 92, 95)),
    "bricks": [([box(-10, 1.0, 10, 3.0)], BRICK)],
    "wider than any lane for bicycles": [([box(-12, -2.5, 12, 2.5)], RED)],
    "violet": [([box(-3.0, 1.0, 3.0, 1.9)], (150, 90, 130))],
    "a patch hardly red": [([box(-1.6, 1.0, 1.4, 4.5)], (112, 98, 101))],
    "a small patch": [([box(-0.8, 1.0, 0.8, 2.4)], RED)],
    "a short strip": [([box(-1.1, 1.0, 1.1, 2.15)], RED)],
    "a scrap of a strip": [([box(-1.35, 1.0, 1.35, 1.65)], RED)],
}


@pytest.mark.parametrize("what", [*LOOKS, *NONE])
def test_a_piece_by_its_own_looks(what):
    street, drawn = Street(), {**LOOKS, **NONE}[what]
    for shapes, colour in drawn:
        street.paint(*shapes, colour=colour)
    read = _read(street)
    assert len(read) == (what in LOOKS)
    if read:
        assert _alike(_ground(read[0]), shapely.union_all([g for shapes, _ in drawn for g in shapes])) > 0.95


def test_an_orange_red_needs_a_zebra_beside_it():
    """Paving is as yellow as that more often than paint is."""
    street = lambda: Street(half=4.0).paint(box(-1.5, -4, 1.5, 4), colour=(150, 98, 94))  # noqa: E731
    beside = zebra(-3.5, 8, 2.0, 5.0)
    assert _read(street()) == []
    (one,) = _read(street().paint(*beside), zebras=[beside])
    assert _alike(_ground(one), box(-1.5, -4, 1.5, 4)) > 0.93


def test_beside_a_zebra_it_takes_more_than_a_scrap():
    stripes = zebra(-2.5, 6, 2.0, 5.0)
    street = Street(half=3.0).paint(box(-0.6, -1.1, 1.4, 1.0), colour=RED)
    street.paint(box(-0.6, -1.1, 1.4, -0.4), colour=(120, 92, 95))
    assert _read(street.paint(*stripes), zebras=[stripes]) == []


def test_red_slabs_on_the_pavement_beyond_a_zebra_are_no_paint():
    stripes = zebra(-3.5, 8)
    street = Street(half=4.0).paint(*stripes).paint(box(-1.5, 4.6, 1.5, 7.6), colour=RED)
    assert _read(street, zebras=[stripes]) == []


def test_a_small_piece_near_one_that_is_painted_is_painted_too():
    """What is left of a band beyond a bus stop; a red car that stands there is not."""
    band, scrap = box(-14, -6.5, 2, -4.7), lambda e: box(e, -6.6, e + 1.9, -4.7)
    both = _read(Street().paint(band, scrap(5.0), colour=RED))
    assert len(both) == 2 and _alike(_ground(min(both, key=lambda g: g["area_m2"])), scrap(5.0)) > 0.85
    (lane,) = _read(Street().paint(band, scrap(8.0), colour=RED))
    assert _alike(_ground(lane), band) > 0.93
    street = Street().paint(band, colour=RED).paint(box(4.0, -6.65, 8.4, -4.75), colour=FRESH)
    street.paint(box(5.3, -6.45, 7.1, -4.95), box(7.7, -6.5, 8.3, -4.9), colour=(206, 140, 134))  # its roof shines
    street.paint(box(7.1, -6.4, 7.5, -5.0), box(4.9, -6.4, 5.25, -5.0), colour=(60, 56, 60))
    (lane,) = _read(street)
    assert _alike(_ground(lane), band) > 0.93


def test_the_map_may_have_a_street_a_little_too_narrow():
    band = box(-9, 3.55, 9, 5.35)
    (lane,) = _read(Street(half=4.0).paint(band, colour=RED))
    assert _alike(_ground(lane), band) > 0.9


def test_over_a_tunnel_there_is_no_street():
    street = Street().paint(box(-9, 1.0, 9, 2.8), colour=RED)
    (road,) = street.roads()
    assert len(_read(street)) == 1 and _read(street, roads=[{**road, "brunnel": "tunnel"}]) == []


def test_a_mapped_cycle_way_counts_as_a_carriageway_does():
    """It is painted where it crosses the tracks of a tram, say."""
    street = Street(height=30.0, half=3.0).paint(box(-4.0, 7.0, 4.0, 9.0), colour=RED)
    way = _road([(-15, 8), (15, 8)], 2.0, level="path", kind="path", subclass="cycleway")
    assert _read(street) == []
    assert _read(street, roads=street.roads() + [way]) == []  # by its own looks only on a carriageway,
    beside = zebra(6.5, 3, 4.6, 7.6)
    (one,) = _read(street.paint(*beside), zebras=[beside], roads=street.roads() + [way])
    assert one["of"] == "cycle_crossing" and _alike(_ground(one), box(-4.0, 7.0, 4.0, 9.0)) > 0.9


def test_paving_beside_it_as_red_as_it_is_no_road():
    """A path of red slabs that a strip of paint runs into, and one of its own: neither lies on the carriageway."""
    street = Street(half=4.0).paint(box(-14, 5.0, 14, 7.0), colour=RED)
    assert _read(street) == []
    assert len(_read(street, roads=street.roads() + [_road([(-15, 6), (15, 6)])])) == 1


def test_what_is_as_red_all_around_is_no_paint():
    """Redder slabs in brick paving, on ground the map has for a street."""
    strip, beside = box(-6, 3.7, 6, 5.5), _road([(-20, 4.6), (20, 4.6)], 3.0)
    street = Street(half=3.0)
    assert len(_read(street.paint(strip, colour=RED), roads=street.roads() + [beside])) == 1
    street = Street(half=3.0).paint(box(-16, 3, 16, 8), colour=BRICK).paint(strip, colour=RED)
    assert _read(street, roads=street.roads() + [beside]) == []


def test_a_band_beside_brick_paving_is_read_by_itself():
    band = box(-9, 2.2, 9, 4.0)
    (lane,) = _read(Street(half=4.0).paint(box(-16, 4.0, 16, 8.0), colour=BRICK).paint(band, colour=RED))
    assert _alike(_ground(lane), band) > 0.97


# --------------------------------------------------------------------------------------------- cars, roofs, shade


def test_a_band_goes_on_under_a_car_and_not_over_bare_road():
    band = box(-13, -6.5, 13, -4.7)
    street = Street().paint(band, colour=RED).car(1.0, -5.6)
    (lane,) = _read(street)
    assert _alike(_ground(lane), band) > 0.94
    parts = [box(-13, -6.5, -2, -4.7), box(3, -6.5, 13, -4.7)]
    lanes = _read(Street().paint(*parts, colour=RED))
    assert len(lanes) == 2 and all(max(_alike(_ground(x), p) for p in parts) > 0.93 for x in lanes)


@pytest.mark.parametrize("colour", [FRESH, RED])
def test_a_red_car_beside_a_lane_is_no_part_of_it(colour):
    """One far redder than the paint, and one as red: it sticks out of the band."""
    band = box(-14, -6.5, 14, -4.5)
    street = Street().paint(band, colour=RED).paint(box(-2.1, -4.6, 2.1, -2.9), colour=colour)
    (lane,) = _read(street)
    assert _alike(_ground(lane), band) > 0.92


def test_what_sticks_out_of_a_band_is_cut_off():
    """Too much of it for the band to be told by its two sides alone."""
    band = box(-6, -6.5, 6, -4.6)
    (lane,) = _read(Street().paint(band, box(-1.9, -4.7, -0.1, -2.9), box(1.0, -8.2, 2.8, -6.4), colour=RED))
    assert _alike(_ground(lane), band) > 0.96


def test_a_car_on_a_short_crossing_leaves_no_hole():
    band = box(-1.7, -3.5, 1.7, 3.5)
    (one,) = _read(Street(half=4.0).paint(band, colour=RED).paint(box(-0.85, -2.0, 0.85, 2.0), colour=(206, 206, 210)))
    assert _alike(_ground(one), band) > 0.97 and len(one["outline"][0]) == 1


def test_a_band_goes_on_under_a_bus_of_one_colour_and_not_over_a_long_gap():
    band = box(-14, -6.5, 14, -4.7)
    (lane,) = _read(Street().paint(band, colour=RED).paint(box(-4, -6.9, 4, -4.3), colour=(206, 170, 60)))
    assert _alike(_ground(lane), band) > 0.97
    street = Street(width=48.0).paint(box(-20, -6.5, -6.5, -4.7), box(6.5, -6.5, 20, -4.7), colour=RED)
    assert len(_read(street.car(-3.6, -5.6).car(3.0, -5.6))) == 2


def test_two_bands_beside_one_another_are_not_joined_over_a_car():
    street = Street().paint(box(-14, -6.5, 0, -4.7), box(3, -3.4, 10, -1.6), colour=RED).car(1.5, -4.0)
    assert len(_read(street)) == 2


def test_white_paint_across_a_band_does_not_cut_it():
    """A white symbol as wide as the lane: at one side the red nearly meets."""
    band, white = box(-13, -6.5, 13, -4.7), Polygon([(-0.15, -6.7), (0.15, -6.7), (0.75, -4.5), (-0.75, -4.5)])
    (lane,) = _read(Street().paint(band, colour=RED).paint(white))
    assert _alike(_ground(lane), band) > 0.97


def test_paint_in_the_shade_is_still_red():
    band = box(-13, -6.5, 13, -4.7)
    (lane,) = _read(Street().paint(band, colour=RED).shade(box(0, -9, 14, 9)))
    assert _alike(_ground(lane), band) > 0.93


def test_red_roofs_are_none_nor_the_eaves_that_reach_beyond_a_building():
    street = Street().paint(box(-7, 4.0, 7, 7.0), colour=RED)  # the edge of a petrol station's canopy
    house = lambda n: [{"footprint": [[E0 + e, N0 + m] for e, m in ((-7, n), (7, n), (7, 9), (-7, 9))]}]  # noqa: E731
    assert len(_read(street)) == 1
    assert _read(street, buildings=house(4.0)) == [] and _read(street, buildings=house(5.2)) == []


def test_nothing_is_read_where_the_photo_is_coarse():
    street = Street().paint(box(-12, -6.5, 12, -4.7), colour=RED)
    assert _read(street, coarse=[box(E0 - 20, N0 - 20, E0 + 20, N0 + 20)]) == []


# --------------------------------------------------------------------------------------------- its outline


def test_ends_may_be_slanted():
    band = Polygon([(-12, -7), (10, -7), (12, -4.4), (-9.5, -4.4)])
    (lane,) = _read(Street().paint(band, colour=RED))
    assert _corners(lane) == 4 and _alike(_ground(lane), band) > 0.95


def _arc(r, deg, n):
    a = np.radians(np.linspace(-deg / 2, deg / 2, 40))
    return LineString(np.column_stack([r * np.sin(a), n + r - r * np.cos(a)]))


def test_a_bend_is_a_run_of_straight_edges():
    band = _arc(13.0, 140.0, -5.0).buffer(0.9, cap_style="flat")
    wheels = [_arc(12.2, 140.0, -4.2).interpolate(d).buffer(0.45) for d in (3.0, 7.0, 11.0, 15.0, 19.0, 23.0, 27.0)]
    (lane,) = _read(Street(height=24.0).paint(band, colour=RED).paint(*wheels, colour=ASPHALT))
    assert _alike(_ground(lane), band) > 0.93 and 8 <= _corners(lane) <= 24


@pytest.mark.parametrize("shape", ["gentle bend", "corner"])
def test_a_band_that_is_not_straight_has_more_than_four_corners(shape):
    band = _arc(60.0, 25.0, -3.0).buffer(0.9, cap_style="flat") if shape == "gentle bend" \
        else shapely.union_all([box(-7, -6.5, 3, -4.3), box(0.4, -6.5, 3, 0.5)])
    (lane,) = _read(Street().paint(band, colour=RED))
    assert _alike(_ground(lane), band) > (0.93 if shape == "gentle bend" else 0.99) and _corners(lane) > 4


def test_squares_and_wheels_bite_no_pieces_out_of_its_edge():
    band = box(-1.5, -8, 1.5, 8)
    squares = blocks("P-11", -1.5, -7.5, 16) + blocks("P-11", 1.5, -7.5, 16)
    (one,) = _read(Street().paint(band, colour=RED).paint(*squares), squares=[squares])
    assert _corners(one) == 4 and _alike(_ground(one), band) > 0.92


def test_a_ring_keeps_its_middle():
    """A cycle lane around a small roundabout, whole and with a gap."""
    ring, gap = Point(0, 0).buffer(6.5) - Point(0, 0).buffer(4.5), box(-1.0, -7.0, 1.0, -4.0)
    (one,) = _read(Street().paint(ring, colour=RED))
    assert _alike(_ground(one), ring) > 0.92 and len(one["outline"][0]) == 2
    (one,) = _read(Street().paint(ring, colour=RED).paint(gap, colour=ASPHALT))
    assert _alike(_ground(one), ring - gap) > 0.85
    narrow = Point(0, 0).buffer(4.0) - Point(0, 0).buffer(2.8)  # there is no straight run in it
    (one,) = _read(Street().paint(narrow, colour=RED))
    assert _alike(_ground(one), narrow) > 0.85 and len(one["outline"][0]) == 2


# -------------------------------------------------------------------------------------------- zebras and squares on red


def test_a_zebra_on_red_ground():
    stripes = zebra()
    street = Street().paint(box(-2.1, -7.6, 2.1, 8.1), colour=RED).paint(*stripes)
    (one,) = _read(street, zebras=[stripes])
    assert one["of"] == "crossing" and _alike(_ground(one), box(-2.1, -7.6, 2.1, 8.1)) > 0.95
    assert _read(Street().paint(*stripes), zebras=[stripes]) == []
    table = Street().paint(box(-2.1, -7.6, 2.1, 8.1), colour=BRICK)  # it stands on bricks, which are yellower
    assert _read(table.paint(*stripes), zebras=[stripes]) == []


def _edges(e, first=-7.5, n=16):
    """The two rows of squares of a crossing, their middles this far from its own."""
    return blocks("P-11", -e, first, n) + blocks("P-11", e, first, n)


def test_where_it_is_red_between_the_squares_it_reaches_over_them():
    squares, band = _edges(1.25), box(-1.5, -7.75, 1.5, 7.75)
    (one,) = _read(Street().paint(band, colour=RED).paint(*squares), squares=[squares])
    assert one["of"] == "cycle_crossing" and _alike(_ground(one), band) > 0.95
    inner = box(-1.0, -7.75, 1.0, 7.75)  # grey between them: it ends where they begin
    (one,) = _read(Street().paint(inner, colour=RED).paint(*squares), squares=[squares])
    assert _alike(_ground(one), inner) > 0.93


def test_a_faded_crossing_by_the_red_that_is_left_between_its_squares():
    squares = _edges(1.25)
    street = Street().paint(*(box(e - 0.25, -7.75, e + 0.25, 7.75) for e in (-1.25, 1.25)), colour=RED)
    (one,) = _read(street.paint(*squares), squares=[squares])
    assert _alike(_ground(one), box(-1.5, -7.75, 1.5, 7.75)) > 0.93
    row = blocks("P-11", 0.0, -7.5, 16)  # one row of them alone is no band
    assert _read(Street().paint(box(-0.25, -7.75, 0.25, 7.75), colour=RED).paint(*row), squares=[row]) == []


def test_a_crossing_worn_in_its_middle_is_red_all_along():
    """What is left between the squares is measured by the paint right beside it, not by the fresh one at the ends."""
    squares, band = _edges(1.25), box(-1.5, -7.75, 1.5, 7.75)
    street = Street().paint(band, colour=RED).paint(box(-1.5, -5, 1.5, 5), colour=WORN).paint(*squares)
    (one,) = _read(street, squares=[squares])
    assert _alike(_ground(one), band) > 0.95
    assert _read(Street().paint(band, colour=WARM).paint(*squares), squares=[squares]) == []


def test_red_reaches_over_a_single_row_of_squares_by_the_red_beside_it():
    row, band, inner = blocks("P-11", 1.25, -7.5, 16), box(-1.5, -7.75, 1.5, 7.75), box(-1.5, -7.75, 1.0, 7.75)
    for between, ground in ((RED, band), (THIN, band), (WORN, inner)):
        (one,) = _read(Street().paint(band, colour=between).paint(inner, colour=RED).paint(*row), squares=[row])
        assert _alike(_ground(one), ground) > 0.93


def test_an_island_parts_a_crossing_and_a_car_does_not():
    parts, squares = [box(-1.5, -8, 1.5, -1.5), box(-1.5, 1.5, 1.5, 8)], _edges(1.25)
    street = Street().paint(box(-1.5, -8, 1.5, 8), colour=RED).paint(*squares)
    two = _read(street.pave(box(-3, -1.5, 3, 1.5)), squares=[[s for s in squares if abs(s.centroid.y) > 1.6]])
    assert len(two) == 2 and all(max(_alike(_ground(g), p) for p in parts) > 0.9 for g in two)
    street = Street().paint(box(-1.5, -8, 1.5, 8), colour=RED).pave(box(-3, -2.7, 3, -1.5)).pave(box(-3, 1.5, 3, 2.7))
    assert len(_read(street)) == 3  # two narrow ones: nor over the part between them
    street = Street().paint(box(-1.5, -8, 1.5, 8), colour=RED).paint(*squares).car(0.4, 0.0)
    (one,) = _read(street, squares=[[s for s in squares if abs(s.centroid.y) > 1.2]])
    assert _alike(_ground(one), box(-1.5, -8, 1.5, 8)) > 0.93


def test_a_crossing_over_the_tracks_of_a_tram_lies_on_no_carriageway():
    squares = _edges(1.25, 4.5, 5)
    street = Street(height=30.0, half=3.0).paint(box(-1.0, 4.2, 1.0, 9.0), colour=RED).paint(*squares)
    assert _read(street) == []
    (one,) = _read(street, squares=[squares])
    assert one["of"] == "cycle_crossing" and _alike(_ground(one), box(-1.0, 4.2, 1.0, 9.0)) > 0.9


def test_ground_ends_where_the_photo_does():
    (lane,) = _read(Street(height=24.0, turned=20.0).paint(box(-40, -6.5, 40, -4.7), colour=RED))
    e0, n0, e1, n1 = _ground(lane).bounds
    assert e0 == pytest.approx(-16, abs=0.02) and e1 == pytest.approx(16, abs=0.02) and n1 - n0 > 10
