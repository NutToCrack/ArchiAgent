"""Bicycles (P-23) and wheelchairs (P-24) read by laying the regulation's figures over the photo. On a drawn street."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon

from archi.site import lane_trace, pictograms, symbols, words
from fixtures.paint import E0, N0, Street, box, lay


def _find(street, taken=(), every=False):
    photo, roads = street.look()["photo"], street.roads()
    _, looked, _, _, _, contrast, surface, _, road = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    looked = lane_trace._beside(looked, lane_trace.MARKS_NEAR_M, photo)
    return (pictograms.fits if every else pictograms.find)(contrast, surface, road, looked, photo, list(taken))


def _laid(code, e, n, deg):
    return shapely.union_all(lay(symbols.drawing(code), e, n, deg))


def _shape(entry):
    g = shapely.union_all([Polygon(rings[0], rings[1:]) for rings in entry["shape"]])
    return shapely.affinity.translate(g, -E0, -N0)


def _alike(a, b):
    return a.intersection(b).area / a.union(b).area


def _off(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def test_both_are_read_whichever_way_they_stand():
    """A wheelchair stands across its bay, a bicycle along its own path: the road's course says nothing about either."""
    drawn = [(code, -12.0 + 3.0 * k, 3.0 if code == "P-23" else -3.0, 10.0 + 41.0 * k)
             for code in pictograms.SIGNS for k in range(9)]
    street = Street()
    for code, e, n, deg in drawn:
        street.paint(*lay(symbols.drawing(code), e, n, deg))
    found = _find(street)
    assert len(found) == len(drawn) and [s["id"] for s in found] == [f"symbol-{k}" for k in range(len(drawn))]
    for code, e, n, deg in drawn:
        s = min(found, key=lambda s: np.hypot(s["centre"][0] - E0 - e, s["centre"][1] - N0 - n))
        assert (s["sign"], s["type"], s["size"]) == (code, symbols.traced()[code]["name"].split(" (")[0], "full")
        assert (s["source"], s["guessed"], s["traced"]) == ("orthophoto", False, True)
        assert _alike(_shape(s), _laid(code, e, n, deg)) > 0.7, (code, deg)
        assert _off(s["bearing_deg"], 90.0 - deg) <= 3.0, (code, deg)
        assert s["direction"] == pytest.approx([np.cos(np.radians(deg)), np.sin(np.radians(deg))], abs=0.06)
        assert s["area_m2"] == pytest.approx(symbols.drawing(code).area, abs=0.01)


def test_worn_ones_and_those_in_the_shade_are_read_too():
    street = Street()
    for k, code in enumerate(pictograms.SIGNS):
        street.paint(*lay(symbols.drawing(code), -8.0, 3.0 - 6 * k, 25.0), left=0.4)  # worn all over
        street.paint(*lay(symbols.drawing(code), 0.0, 3.0 - 6 * k, 25.0))  # a lamp's shadow across it
        street.paint(box(-0.1, -7, 0.1, 7), colour=(60, 62, 70))
        street.paint(*lay(symbols.drawing(code), 8.0, 3.0 - 6 * k, 25.0))
    street.shade(box(4, -8, 16, 8))
    assert sorted((s["sign"], round(s["centre"][0] - E0)) for s in _find(street)) \
        == [(code, e) for code in pictograms.SIGNS for e in (-8, 0, 8)]


def test_a_bicycle_whose_wheels_touch_its_lanes_line_is_read():
    """As in a narrow cycle lane. The mask of the paint is no help there: it keeps a third of the figure, in crumbs."""
    street = Street().paint(box(-16, -0.12, 16, 0.12), *lay(symbols.drawing("P-23"), 0.0, 0.7, 0.0))
    paint = lane_trace.paint_mask(street.look()["photo"], street.roads(), [], None)[0]
    assert paint[165:196, 300:341].sum() * 0.05 ** 2 < 0.5 * symbols.drawing("P-23").area
    (s,) = _find(street)
    assert s["sign"] == "P-23" and np.allclose(s["centre"], [E0, N0 + 0.7], rtol=0, atol=0.15)


def test_they_are_looked_for_on_the_cycle_path_beside_the_road_too_but_not_in_the_yard_behind_it():
    street = Street(height=44.0, half=5.0).pave(box(-16, 5, 16, 22)).pave(box(-16, -22, 16, -5))
    for n in (0.0, 9.0, 15.0):
        street.paint(*lay(symbols.drawing("P-23"), -6.0, n, 0.0), *lay(symbols.drawing("P-24"), 6.0, n, 90.0))
    assert sorted((s["sign"], round(s["centre"][1] - N0)) for s in _find(street)) \
        == [("P-23", 0), ("P-23", 9), ("P-24", 0), ("P-24", 9)]


def test_a_wheelchair_on_a_blue_bay_has_to_fit_less():
    """What is blue is measured against the road of that brightness: in the shade everything is bluer."""
    street = Street()
    street.paint(box(-14, -3, -10, 3), box(2, -3, 6, 3), colour=(88, 120, 172))
    for e in (-12.0, -4.0, 4.0, 12.0):
        street.paint(*lay(symbols.drawing("P-24"), e, 0.0, 90.0))
    street.shade(box(0, -8, 16, 8))
    chairs = [a for a in _find(street, every=True) if a["sign"] == "P-24" and a["fit"] > 0.7]
    found = {round((a["at"][0] - E0) / 4): a for a in chairs}
    assert set(found) == {-3, -1, 1, 3}
    assert found[-3]["blue"] > pictograms.BLUE and found[1]["blue"] > pictograms.BLUE / 2
    assert abs(found[-1]["blue"]) < 6 and abs(found[3]["blue"]) < 6
    assert [pictograms._least(found[k]) < pictograms.FIT_AND_LEAD["P-24"] - 0.05 for k in (-3, -1, 1, 3)] \
        == [True, False, True, False]


@pytest.mark.parametrize("what", ["cars", "lids", "dashes", "arrows", "words", "shadow of a tree"])
def test_what_is_neither(what):
    street = Street()
    if what == "cars":
        for e in (-10, -3, 4, 11):
            street.car(e, 3.0).car(e, -3.0)
    elif what == "lids":  # and rings, squares and slabs of a figure's size
        rings = [Point(e, n).buffer(r) - Point(e, n).buffer(q) for e, n, r, q in ((0, 3, 0.6, 0.4), (4, 3, 0.5, 0.3))]
        street.paint(Point(-8, 3).buffer(0.4), Point(-4, 3).buffer(0.55), *rings, box(-8, -4, -7.2, -3.2),
                     box(-4, -4, -3, -3), box(0, -4, 1.0, -2.6), box(5, -4, 5.5, -2.5))
    elif what == "dashes":
        street.paint(*(box(x, y - 0.12, x + 2, y + 0.12) for x in range(-15, 15, 4) for y in (3.5, 0.0, -3.5)))
    elif what == "arrows":
        street.paint(*(p for k, code in enumerate(("P-8a", "P-8b", "P-8f", "P-15"))
                       for p in lay(symbols.drawing(code), -12.0 + 7 * k, 0.0, 0.0)))
    elif what == "words":
        street.paint(*(p for k, w in enumerate(("BUS", "TAXI", "STOP")) for p in lay(words.drawing(w), -10.0 + 9 * k)))
    else:  # flecks of light between leaves
        rng = np.random.default_rng(11)
        street.shade(box(-14, -7, 14, 7), 0.35)
        street.paint(*(Point(rng.uniform(-13, 13), rng.uniform(-6, 6)).buffer(rng.uniform(0.05, 0.4))
                       for _ in range(220)), left=0.6)
    assert _find(street) == []


def test_the_ground_of_another_sign_is_not_read_again():
    street = Street().paint(*lay(symbols.drawing("P-23"), -5.0, 0.0, 0.0), *lay(symbols.drawing("P-24"), 5.0, 0.0, 0.0))
    ground = shapely.affinity.translate(box(-7, -2, -3, 2), E0, N0)
    assert [s["sign"] for s in _find(street, taken=[ground])] == ["P-24"]


def _judged(sign, fit, lead, blue=0.0, level=50.0, least=None):
    return pictograms.certain({"sign": sign, "fit": fit, "lead": lead, "level": level, "blue": blue}, least)


def test_with_a_limit_of_its_own_a_wheelchair_has_to_stand_on_blue():
    """What blue_bays asks for: leaves and cars in a blue place fit as well, on ground no bluer than the road."""
    assert _judged("P-24", 0.62, 0.20, blue=8.0, least=0.81) and not _judged("P-24", 0.62, 0.20, blue=8.0)
    assert not _judged("P-24", 0.62, 0.18, blue=8.0, least=0.81)
    assert not _judged("P-24", 0.62, 0.20, blue=0.0, least=0.81)


def test_what_real_photos_showed():
    """Those nearest to the limits on either side, looked at one by one on 41 photos of 36 towns."""
    assert _judged("P-23", 0.62, 0.23) and _judged("P-23", 0.70, 0.18)  # beside a kerb; half under a lamp's shadow
    assert not _judged("P-23", 0.67, 0.15) and not _judged("P-23", 0.67, 0.13)  # the front of a car; branches
    assert _judged("P-24", 0.83, 0.21) and _judged("P-24", 0.74, 0.28)  # on asphalt, whole and in the shade
    assert not _judged("P-24", 0.72, 0.25) and not _judged("P-24", 0.76, 0.20)  # a hatched corner; light between leaves
    assert _judged("P-24", 0.76, 0.08, 42.0) and _judged("P-24", 0.64, 0.14, 74.0)  # worn, or under a tree, on blue
    assert not _judged("P-24", 0.69, 0.13, 6.0)  # the roof of a car, its glass a little bluer than the road
    assert not _judged("P-23", 0.52, 0.33) and not _judged("P-23", 0.80, 0.30, level=5.0)


def test_they_are_among_the_symbols_of_the_whole_reading():
    """With the lane's own lines beside it, which the reading finds by itself."""
    street = Street(width=44.0).paint(*(box(-21, y - 0.12, 21, y + 0.12) for y in (3.0, -3.0, 0.0)),
                                      *lay(symbols.drawing("P-23"), 2.0, 0.7, 0.0))
    read = lane_trace.read_paint(street.look()["photo"], street.roads(), [])
    assert [(s["id"], s["sign"]) for s in read["symbols"]] == [("symbol-0", "P-23")]
    assert len(read["lines"]) == 3
