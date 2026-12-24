"""Parking bays for the disabled read from their blue ground (blue_bays.py). On a drawn street."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon

from archi.site import blue_bays, coloured, lane_trace, pictograms, symbols
from fixtures.paint import E0, N0, PAINT, Street, box, lay

BLUE = (62, 90, 130)
WIDE, LONG = 3.6, 5.0


def _bay(e=0.0, n=0.0, slant=0.0, wide=WIDE, long=LONG):
    """A bay whose sides run north, its foot `slant` metres further west than its head."""
    return Polygon([(e - wide / 2 - slant / 2, n - long / 2), (e + wide / 2 - slant / 2, n - long / 2),
                    (e + wide / 2 + slant / 2, n + long / 2), (e - wide / 2 + slant / 2, n + long / 2)])


def _lines(bay, cross=False, sides=True):
    c = np.asarray(bay.exterior.coords)[:4]
    pairs = [(c[k], c[(k + 1) % 4]) for k in range(4)] * sides + [(c[0], c[2]), (c[1], c[3])] * cross
    return [LineString(p).buffer(0.06, cap_style="square") for p in pairs]


def _draw(street, *bays, cross=False, chair=True, sides=True, colour=BLUE, white=PAINT):
    """Blue bays with their white lines, each with a wheelchair at its foot, below the cross, along its sides."""
    street.paint(*bays, colour=colour)
    for b in bays:
        c = np.asarray(b.exterior.coords)
        up = c[3] - c[0]
        e, n = np.mean(c[:4], axis=0) - (0.32 if cross else 0.24) * up
        deg = float(np.degrees(np.arctan2(up[1], up[0])))
        street.paint(*_lines(b, cross, sides), *(_chair(e, n, deg) if chair else ()), colour=white)
    return street


def _chair(e, n, deg=90.0):
    return lay(symbols.drawing("P-24"), e, n, deg)


def _before(street):
    """What lane_trace.read_paint has read by then, as far as the reader asks for it."""
    look, roads = street.look(), street.roads()
    photo = look["photo"]
    _, looked, _, _, _, contrast, surface, _, road = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    beside = lane_trace._beside(looked, lane_trace.MARKS_NEAR_M, photo)
    signs = pictograms.find(contrast, surface, road, beside, photo, [])
    return photo, {"tones": coloured.tones(photo, road), "symbols": signs, "surface": surface, "road": road}


def _read(street, mapped=(), buildings=(), roads=None):
    photo, before = _before(street)
    return blue_bays.read(photo, before, street.roads() if roads is None else roads, list(buildings), list(mapped))


def _ground(entry, turned=0.0):
    g = shapely.union_all([Polygon(rings[0], rings[1:]) for rings in entry["outline"]])
    return shapely.affinity.rotate(shapely.affinity.translate(g, -E0, -N0), -turned, origin=(0, 0))


def _alike(a, b):
    return a.intersection(b).area / a.union(b).area


def _parts(entry, guessed=False):
    parts = [x["part"] for x in entry["lines"] if x["guessed"] == guessed]
    return {p: parts.count(p) for p in set(parts)}


# ------------------------------------------------------------------------------------------- the bay about a wheelchair


@pytest.mark.parametrize("slant, turned", [(0.0, 0.0), (0.0, 33.0), (2.6, 0.0), (-2.6, 14.0)])
def test_a_bay_is_read_whichever_way_it_lies(slant, turned):
    bay = _bay(slant=slant)
    read = _read(_draw(Street(turned=turned), bay))
    (row,), (ground,) = read["parking"], read["coloured"]
    assert _alike(_ground(ground, turned), bay) > 0.94
    assert (row["sign"], row["bays"], row["for"], row["source"], row["guessed"]) \
        == ("P-18", 1, ["disabled"], "orthophoto", False) and "reserved" not in row
    assert _parts(row) == {"side": 2, "along": 2} and _parts(row, True) == {}
    assert (ground["colour"], ground["of"]) == ("blue", "bays") and ground["area_m2"] == pytest.approx(18.0, abs=0.9)
    assert ground["id"].split("-")[1:] == row["id"].split("-")[2:]
    assert read["symbols"] == []  # the wheelchair was read before


def test_a_bay_without_lines_ends_where_its_blue_does():
    bay = _bay()
    read = _read(_draw(Street(), bay, sides=False))
    assert _alike(_ground(read["coloured"][0]), bay) > 0.92 and read["parking"][0]["lines"] == []


def test_a_worn_bay_half_in_the_shade_is_read_too():
    street = _draw(Street(), _bay(), colour=(88, 104, 128)).shade(box(-16, -10, 16, -0.4))
    (ground,) = _read(street)["coloured"]
    assert _alike(_ground(ground), _bay()) > 0.9


def test_of_two_bays_alike_the_one_with_right_angles_is_it():
    """A white line runs across it at a slant and looks like its end."""
    street = _draw(Street(), _bay(), sides=False).paint(LineString([(-1.8, 0.75), (1.8, 1.65)]).buffer(0.06))
    (ground,) = _read(street)["coloured"]
    assert _alike(_ground(ground), _bay()) > 0.93


def test_the_wheelchair_may_stand_askew_but_in_the_middle():
    bay = _bay()
    (ground,) = _read(Street().paint(bay, colour=BLUE).paint(*_chair(0.0, -1.2, 102.0)))["coloured"]
    assert _alike(_ground(ground), bay) > 0.94
    assert _read(Street().paint(bay, colour=BLUE).paint(*_chair(-1.3, 0.0)))["parking"] == []


def _about(street, n):
    """The bay about a wheelchair that stands there."""
    return blue_bays.bay_about(_before(street)[1]["tones"], (E0, N0 + n), 90.0)


def test_a_wheelchair_on_the_end_of_an_outline_is_not_in_it():
    street = _draw(Street(), _bay(), chair=False)
    assert _about(street, -2.0)["worth"] > 0.95 and _about(street, -2.5) is None


def test_an_outline_is_worth_less_where_little_within_it_is_blue():
    worth = lambda blue: _about(Street().paint(blue, colour=BLUE).paint(*_lines(_bay())), -1.2)["worth"]  # noqa: E731
    assert worth(_bay()) > 0.95 > 0.85 > worth(box(-1.0, -2.2, 1.0, -0.2))


def test_blue_squares_about_the_wheelchairs_of_grey_bays_are_no_bays():
    squares = box(-1.2, -2.45, 1.2, -0.55), box(-1.2, 1.45, 1.2, 2.45)
    assert _read(Street().paint(*squares, colour=BLUE).paint(*_chair(0.0, -1.5)))["parking"] == []


def test_the_corners_of_a_crossed_bay_are_where_its_cross_ends():
    """A tree hides one of them."""
    street = _draw(Street(), _bay(), cross=True).paint(box(-3.4, 0.5, -1.0, 3.4), colour=(60, 66, 52))
    (ground,) = _read(street)["coloured"]
    assert _alike(_ground(ground), _bay()) > 0.88


def test_a_wheelchair_on_grey_ground_has_no_blue_bay():
    street = _draw(Street(), _bay(-8.0), colour=(96, 96, 100))
    _draw(street, _bay(8.0), colour=(100, 100, 109))  # a repaired patch, a little bluer than the road
    assert _read(street) == {"parking": [], "coloured": [], "symbols": []}


def test_white_on_light_blue_is_read_in_the_red_channel():
    """The brightest channel of such a blue is nearly white itself."""
    street = _draw(Street(asphalt=(158, 156, 152)), _bay(), colour=(122, 200, 224), white=(224, 226, 227))
    street.paint(*lay(symbols.drawing("P-23"), 10.0, 0.0, 90.0), colour=(224, 226, 227))
    photo, before = _before(street)
    assert [s["sign"] for s in before["symbols"]] == ["P-23"]
    read = blue_bays.read(photo, before, street.roads(), [], [])
    (chair,) = read["symbols"]
    assert (chair["id"], chair["sign"], chair["guessed"]) == ("symbol-1", "P-24", False)
    assert np.allclose(chair["centre"], [E0, N0 - 1.2], rtol=0, atol=0.15)
    assert _alike(_ground(read["coloured"][0]), _bay()) > 0.94


# --------------------------------------------------------------------------------------------- without a wheelchair


def test_a_painted_cross_tells_a_blue_bay_by_itself():
    bay = _bay()
    read = _read(_draw(Street(), bay, cross=True, chair=False))
    (row,), (ground,) = read["parking"], read["coloured"]
    assert (row["sign"], row["bays"], row["reserved"]) == ("P-20", 1, 1)
    assert _parts(row) == {"side": 2, "along": 2, "cross": 2} and _alike(_ground(ground), bay) > 0.94


@pytest.mark.parametrize("bay, how", [
    (_bay(), {"colour": (88, 97, 114)}),  # faded
    (_bay(), {"white": (90, 112, 140)}),  # its lines hardly to be seen
    (_bay(wide=2.4), {}),  # narrow: its strokes run close to its sides
])
def test_a_crossed_bay_worn_or_narrow(bay, how):
    read = _read(_draw(Street(), bay, cross=True, chair=False, **how))
    (row,), (ground,) = read["parking"], read["coloured"]
    assert row["reserved"] == 1 and _alike(_ground(ground), bay) > 0.9


@pytest.mark.parametrize("wide, off", [(0.2, 0.0), (0.06, 0.2)])
def test_a_cross_of_thick_strokes_or_beside_the_corners(wide, off):
    c = np.asarray(_bay().exterior.coords)[:4]
    strokes = [LineString([c[i] + (off, 0), c[j] + (off, 0)]).buffer(wide / 2 + 0.03) for i, j in ((0, 2), (1, 3))]
    (row,) = _read(Street().paint(_bay(), colour=BLUE).paint(*_lines(_bay()), *strokes))["parking"]
    assert row["reserved"] == 1


def test_what_is_as_grey_as_a_photo_can_have_it_is_not_blue():
    """Beside a road that is brown on the photo a grey patch is far bluer than it."""
    street = _draw(Street(asphalt=(150, 132, 112)), _bay(), colour=(104, 104, 106))
    assert _read(street)["parking"] == []


@pytest.mark.parametrize("what", ["bay", "car", "one stroke", "cross in the shade", "hatching in the shade",
                                  "a tree's shadow", "a bare tree's shadow", "soft edges"])
def test_what_is_blue_and_no_bay_for_the_disabled(what):
    street, stroke = Street(), lambda e, n: [LineString([(-e, -n * k), (e, n * k)]).buffer(0.08) for k in (-1, 1)]
    if what == "bay":  # with lines round it, but nothing on it
        _draw(street, _bay(), chair=False)
    elif what == "cross in the shade":  # there the white is bluer than the asphalt; white on blue paint is less blue
        _draw(street, _bay(), cross=True, chair=False, colour=(80, 88, 104), white=(150, 170, 205))
    elif what == "car":
        street.paint(box(-2.2, -0.95, 2.2, 0.95), colour=(50, 80, 150))
        street.paint(box(-0.9, -0.7, 1.1, 0.7), colour=(30, 40, 60))
    elif what == "one stroke":
        _draw(street, _bay(), chair=False).paint(LineString([(-1.8, -2.5), (1.8, 2.5)]).buffer(0.06))
    elif what == "a tree's shadow":  # blue, with light between its branches, and of no shape
        street.paint(Point(0, 0).buffer(2.6), colour=BLUE).paint(*stroke(1.6, 2.0))
    elif what == "a bare tree's shadow":  # ragged as well
        bites = [box(e, n, e + 0.8, n + 0.9) for e in (-1.9, 1.1) for n in (-2.15, -0.75, 0.65, 2.05)]
        bites += [box(e, n, e + 0.9, n + 0.8) for n in (-2.6, 1.8) for e in (-1.45, -0.05, 1.35)]
        ragged = _bay().difference(shapely.union_all(bites))
        street.paint(*getattr(ragged, "geoms", [ragged]), colour=BLUE).paint(*stroke(1.8, 2.5))
    elif what == "soft edges":  # as a shadow has them, and paint has not
        for k in range(8):
            colour = tuple(round(a + (b - a) * (k + 1) / 8) for a, b in zip((96, 96, 100), BLUE))
            street.paint(_bay().buffer(0.6 - 0.17 * k, join_style="mitre"), colour=colour)
        street.paint(*stroke(1.8, 2.5))
    else:
        street.paint(*(LineString([(k * 1.25 - 6, -3), (k * 1.25, 3)]).buffer(0.12) for k in range(10)))
        street.paint(*(LineString([(k * 1.25, -3), (k * 1.25 - 6, 3)]).buffer(0.12) for k in range(10)))
        street.shade(box(-2.5, -3, 2.5, 3), 0.35, tint=(0.75, 1.0, 1.5))
    assert _read(street)["parking"] == []


# --------------------------------------------------------------------------------------------- a row of them


def test_a_row_of_crossed_bays_is_one_entry_and_shares_its_lines():
    bays = [_bay(e) for e in (-WIDE, 0.0, WIDE)]
    street = _draw(Street(width=80.0), *bays, cross=True, chair=False)  # on a short one the paint would be the measure
    street.paint(*_chair(0.0, -1.6))  # the one of the middle bay alone is painted
    read = _read(street)
    (row,), (ground,) = read["parking"], read["coloured"]
    assert (row["sign"], row["bays"], row["reserved"]) == ("P-20", 3, 3)
    assert _parts(row) == {"side": 4, "along": 6, "cross": 6} and _parts(row, True) == {}
    assert _alike(_ground(ground), shapely.union_all(bays)) > 0.94
    assert read["symbols"] == []  # nothing stands on the others that would hide theirs


def test_a_plain_bay_beside_a_crossed_one_gets_no_cross():
    street = _draw(_draw(Street(width=60.0), _bay(), cross=True), _bay(WIDE))
    (row,) = _read(street)["parking"]
    assert (row["bays"], row["reserved"], row["sign"]) == (2, 1, "P-18") and _parts(row, True) == {}


def test_a_side_without_a_line_gets_none():
    lines = _lines(_bay())
    (row,) = _read(Street().paint(_bay(), colour=BLUE).paint(*lines[:2], lines[3], *_chair(0.0, -1.2)))["parking"]
    assert _parts(row) == {"side": 2, "along": 1} and _parts(row, True) == {}


def test_two_bays_that_do_not_quite_meet_are_one_ground():
    """Each is laid about its own wheelchair; under the line between them the ground goes on."""
    bays = [_bay(e * (WIDE / 2 + 0.08)) for e in (-1, 1)]
    (ground,) = _read(_draw(Street(width=60.0), *bays))["coloured"]
    assert len(ground["outline"]) == 1 and _alike(_ground(ground), shapely.union_all(bays)) > 0.92


@pytest.mark.parametrize("wide", [3.0, 4.4])
def test_the_bay_beside_it_may_be_narrower_or_wider(wide):
    other = _bay((WIDE + wide) / 2, wide=wide)
    read = _read(_draw(_draw(Street(), _bay()), other, chair=False))
    (row,), (ground,) = read["parking"], read["coloured"]
    assert row["bays"] == 2 and _alike(_ground(ground), shapely.union_all([_bay(), other])) > 0.93
    assert read["symbols"] == []  # nothing hides a wheelchair there: it has none


def test_the_bay_beside_it_counts_only_with_the_same_blue():
    street = _draw(Street(), _bay(0.0))
    _draw(street, _bay(WIDE), chair=False, colour=(84, 92, 110))  # hardly blue
    _draw(street, _bay(-WIDE), chair=False, colour=(36, 54, 80))  # as blue and far darker
    (row,) = _read(street)["parking"]
    assert row["bays"] == 1


def _van(street, e, n, wide=2.0, long=4.6, colour=(196, 198, 202)):
    """A car seen from above, its bonnet and its windows darker, standing north."""
    street.paint(box(e - wide / 2, n - long / 2, e + wide / 2, n + long / 2), colour=colour)
    windows = box(e - 0.8, n + 0.6, e + 0.8, n + 1.4), box(e - 0.8, n - 2.0, e + 0.8, n - 1.4)
    return street.paint(*windows, colour=(40, 46, 58))


@pytest.mark.parametrize("car", [(196, 198, 202), (30, 45, 90), (92, 90, 88)], ids=["white", "dark blue", "grey"])
def test_what_a_car_hides_of_a_row_is_guessed(car):
    """The bay in the middle has a car on it: its cross and its wheelchair are drawn as the others have them. The grey
    one is just as bright as the paint, the dark blue one just as blue."""
    bays = [_bay(e) for e in (-WIDE, 0.0, WIDE)]
    street = _draw(Street(width=80.0), *bays, cross=True)
    read = _read(_van(street, 0.0, 0.0, long=4.2) if car[0] > 100 else
                 street.paint(box(-1.15, -2.45, 1.15, 2.45), colour=car))
    (row,), (ground,) = read["parking"], read["coloured"]
    assert (row["bays"], row["reserved"], row["sign"]) == (3, 2, "P-18")
    assert _parts(row) == {"side": 4, "along": 6, "cross": 4} and _parts(row, True) == {"cross": 2}
    assert _alike(_ground(ground), shapely.union_all(bays)) > 0.94
    (chair,) = read["symbols"]
    assert (chair["guessed"], chair["traced"], chair["sign"]) == (True, False, "P-24") and chair["id"] == "symbol-2"
    assert np.allclose(chair["centre"], [E0, N0 - 1.6], rtol=0, atol=0.2)


def test_a_wheelchair_half_under_a_car_and_half_in_its_shadow_is_guessed():
    """The one is brighter than the paint, the other darker: in the middle they are as bright as it."""
    street = _draw(_draw(Street(), _bay(-WIDE)), _bay(), chair=False)
    street.shade(box(-1.3, -2.4, -0.15, 2.4), 0.4).paint(box(0.2, -2.3, 1.3, 2.3), colour=(196, 198, 202))
    (chair,) = _read(street)["symbols"]
    assert chair["guessed"] and np.allclose(chair["centre"], [E0, N0 - 1.2], rtol=0, atol=0.2)


def test_strips_of_the_same_blue_tell_the_bay_under_a_car():
    """At the end of the one read, the car on it over its line: there its wheelchair may stand either way."""
    street = _draw(Street(height=26.0), _bay(n=-2.5), _bay(n=2.5), chair=False).paint(*_chair(0.0, -3.7))
    read = _read(_van(street, -0.7, 3.0, wide=2.6, long=5.6, colour=(44, 46, 50)))
    (row,), (ground,) = read["parking"], read["coloured"]
    assert row["bays"] == 2 and _alike(_ground(ground), _bay(long=10.0)) > 0.9 and read["symbols"] == []
    assert _parts(row, True)  # what it hides of its lines


def test_the_paint_of_a_bay_has_two_colours_where_half_of_it_is_in_the_shade():
    """And the strips that show beside the car on the next one are all in the shade."""
    street = _draw(Street(height=26.0), _bay(n=-2.5), _bay(n=2.5), chair=False).paint(*_chair(0.0, -3.7))
    street.shade(box(-16, -2.5, 16, 13), 0.4)
    (row,) = _read(_van(street, -0.7, 3.0, wide=2.6, long=5.6, colour=(20, 21, 23)))["parking"]
    assert row["bays"] == 2


def test_paint_spilled_over_its_side_is_no_bay_beside_it():
    street = _draw(Street(), _bay()).paint(box(1.8, -2.5, 2.55, 2.5), colour=BLUE)
    (row,) = _read(_van(street, WIDE + 0.4, 0.0, wide=2.4, long=4.8))["parking"]
    assert row["bays"] == 1


def test_blue_that_goes_on_past_its_flanks_is_no_bay():
    """A yard painted blue all over: beside the bay with the lines there is paint, but nothing that ends."""
    street = Street(height=48.0, half=4.0).paint(box(-9, 6, 9, 20), colour=BLUE)
    (row,) = _read(_draw(street, _bay(n=13.0)))["parking"]
    assert row["bays"] == 1


def test_beside_a_pale_blue_the_asphalt_has_nearly_its_colour():
    street = Street(asphalt=(150, 142, 128))
    street.paint(box(-16, -2.5, 16, 2.5), colour=(96, 96, 100))  # between two pavements
    (row,) = _read(_draw(street, _bay(), colour=(90, 97, 110)))["parking"]
    assert row["bays"] == 1


# -------------------------------------------------------------------------------------------- where they are looked for


def test_a_speck_of_blue_is_no_place_to_look_at():
    photo, before = _before(Street().paint(_bay(), box(8, -1, 9.4, 0.4), colour=BLUE))
    (place,) = blue_bays.regions(before["tones"], np.ones_like(before["tones"].blue, dtype=bool))
    assert np.allclose(np.mean(place["hull"][:-1], axis=0), [E0, N0], rtol=0, atol=0.3)


def test_a_cross_counts_beside_a_street_or_in_a_car_park_and_on_no_roof():
    street = _draw(Street(height=60.0, half=4.0), _bay(n=2.0), _bay(n=25.0), cross=True, chair=False)
    middles = lambda read: sorted(round(_ground(g).centroid.y) for g in read["coloured"])  # noqa: E731
    assert middles(_read(street)) == [2]  # the other lies 21 m from the carriageway
    square = np.array([(-6, -6), (6, -6), (6, 6), (-6, 6), (-6, -6)])
    around = lambda n: (square + (E0, N0 + n)).tolist()  # noqa: E731
    assert middles(_read(street, mapped=[{"id": "way-1", "kind": "car_park", "ring": around(25.0)}])) == [2, 25]
    roof = {"footprint": around(2.0), "base_h": 100.0, "top_h": 110.0}
    assert middles(_read(street, buildings=[roof])) == []
    photo, before = _before(street)
    photo.coarse = [Polygon(around(2.0))]  # where the photo is too coarse to read lines from
    assert blue_bays.read(photo, before, street.roads(), [], [])["coloured"] == []


def test_a_bay_is_cut_off_where_the_photo_ends():
    street = _draw(Street(), _bay(n=-9.0, long=5.0), cross=True, chair=False)
    street.paint(*_chair(0.0, -8.6))
    read = _read(street)
    assert all(_ground(g).bounds[1] >= -10.001 for g in read["coloured"])
    assert all(N0 - 10.001 <= n for p in read["parking"] for x in p["lines"] for _, n in x["line"])
