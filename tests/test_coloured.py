"""The colours of the ground (coloured.py): the road is the measure, and a shadow changes nothing. On a drawn street."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Point

from archi.site import coloured
from fixtures.paint import E0, N0, Street, box

RED, BLUE = (142, 92, 94), (70, 104, 150)


def _tones(street):
    look = street.look()
    return coloured.tones(look["photo"], look["road"])


def _of(t, m, e, n, r=0.6):
    """The middle of a measure over a small square about a place on the street."""
    return float(np.median(m[t.mask([box(E0 + e - r, N0 + n - r, E0 + e + r, N0 + n + r)])]))


@pytest.mark.parametrize("asphalt", [(96, 96, 100), (120, 108, 92)])  # grey, and with the cast of a warm photo
def test_the_road_is_the_measure_of_every_colour(asphalt):
    paint = lambda c: tuple(a * b / 100 for a, b in zip(c, asphalt))  # noqa: E731
    street = Street(asphalt=asphalt)
    street.paint(box(-12, -2, -8, 2), colour=paint(RED)).paint(box(-2, -2, 2, 2), colour=paint(BLUE))
    t = _tones(street)
    assert all(abs(_of(t, m, 10, 0)) < 1.5 for m in (t.red, t.yellow, t.blue))  # bare road
    assert _of(t, t.red, -10, 0) == pytest.approx(40, abs=6) and _of(t, t.blue, -10, 0) < -20
    assert _of(t, t.blue, 0, 0) == pytest.approx(68, abs=8) and _of(t, t.red, 0, 0) < -20


@pytest.mark.parametrize("asphalt", [(96, 96, 100), (120, 108, 92)])
def test_a_red_lane_that_covers_much_of_the_road_is_no_measure_of_it(asphalt):
    street = Street(asphalt=asphalt)
    street.paint(box(-16, -8, 16, -4), colour=tuple(a * b / 100 for a, b in zip(RED, asphalt)))
    t = _tones(street)
    assert _of(t, t.red, 0, -6) == pytest.approx(40, abs=6) and abs(_of(t, t.red, 0, 3)) < 1.5


def test_paint_has_the_same_colour_in_the_shade():
    street = Street().paint(box(-14, -2, 14, 2), colour=RED).shade(box(0, -8, 16, 8), tint=(1.0, 1.0, 1.0))
    t = _tones(street)
    assert _of(t, t.light[1], 7, 0) < _of(t, t.light[1], -7, 0) - 60  # less than half as bright
    assert _of(t, t.red, 7, 0) == pytest.approx(_of(t, t.red, -7, 0), abs=5)


def test_from_the_sun_into_the_shade_the_measure_goes_with_the_road():
    """Little by little darker and bluer: were it to change in steps, a road would be blue at some of them."""
    street = Street(width=60.0)
    light = np.linspace(1.0, 0.3, street.w)[None, :, None]
    street.rgb = street.rgb * light * (1 + (1 - light) * np.array([-0.2, 0.0, 0.35]))
    t = _tones(street)
    along = [_of(t, t.blue, e, 0, 0.3) for e in np.arange(-26.0, 26.0, 0.5)]
    assert np.abs(along).max() < 2.5


def test_places_and_cells_are_the_same_both_ways():
    t = _tones(Street())
    assert t.red.shape == (200, 320) and np.allclose(t.cell([t.e0 + 0.05, t.n1 - 0.05]), [0, 0], atol=1e-6)
    xy = np.array([[E0 + 3.21, N0 - 4.56], [E0 - 7.0, N0 + 1.0]])
    assert np.allclose(t.world(t.cell(xy)), xy, rtol=0, atol=1e-6)
    m = t.mask([box(E0 + 1, N0 + 2, E0 + 3, N0 + 3)])
    rows, cols = np.nonzero(m)
    assert m.sum() == pytest.approx(200, abs=35) and not t.mask([]).any()
    assert np.allclose(t.world([cols.mean(), rows.mean()]), [E0 + 2, N0 + 2.5], rtol=0, atol=0.1)


def test_gaps_are_closed_and_thin_things_left_out():
    m = np.zeros((60, 60), dtype=bool)
    m[10:50, 10:50] = True
    cut = m.copy()
    cut[28:31, :] = False  # a line across it, three cells wide
    assert (coloured.closed(cut, 3.0)[15:45, 15:45] == m[15:45, 15:45]).all()
    assert not coloured.closed(cut, 1.0)[29, 20]
    whisker = m.copy()
    whisker[20:23, 50:58] = True
    assert (coloured.opened(whisker, 3.0)[:, 52:] == 0).all() and coloured.opened(whisker, 3.0)[25:35, 12:48].all()
    assert coloured.opened(whisker, 1.0)[21, 55]


def test_the_outline_of_a_mask_lies_where_its_cells_do():
    t = _tones(Street())
    ring = Point(E0 + 2, N0 - 1).buffer(3) - Point(E0 + 2, N0 - 1).buffer(1)
    m = t.mask([ring.convex_hull]) & ~t.mask([Point(E0 + 2, N0 - 1).buffer(1)])
    i, j = 5, 7
    shape = coloured.outline(m[i:, j:], i, j, t)
    assert shape.geom_type == "Polygon" and len(shape.interiors) == 1
    assert shape.area == pytest.approx(m.sum() * coloured.CELL_M ** 2)
    assert shape.intersection(ring).area / shape.union(ring).area > 0.9
