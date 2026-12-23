"""Arrows and give-way triangles read by laying the regulation's drawings on the photo."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage

from archi.site import arrows, lane_detect, lane_trace, symbols
from fixtures.paint import Street, box, lay

E0, N0, SIDE = 637000.0, 487000.0, 40.0
PIXEL = 0.05
ASPHALT, PAINT = 95.0, 205.0
FINER = 4  # drawn this many times finer than the photo, for soft edges


class _Field:
    """A direction field that knows one course everywhere, and which way the traffic goes when told."""

    def __init__(self, course=(0.0, 1.0), sure=1.0, travel=(0.0, 0.0)):
        self.course, self.sure, self.travel = np.array(course), sure, np.array(travel)

    def orientation_at(self, pts):
        return np.tile(self.course, (len(pts), 1))

    def coherence_at(self, pts):
        return np.full(len(pts), self.sure)

    def travel_at(self, pts):
        return np.tile(self.travel, (len(pts), 1))


def _laid(code, e, n, way=(0.0, 1.0), size="short"):
    return symbols.to_world(symbols.drawing(code, size), np.array([E0 + e, N0 + n]), np.array(way))


def _read(tmp_path, paint, field=None, wear=None, roads=(), noise=3.0, ground=None):
    """What the reader finds of `paint`, [(polygon, strength 0..1), ...], on asphalt. `wear` maps the painted share of
    every pixel to what is left of it, given its place too; `ground` says where there is asphalt, by the place."""
    side = int(SIDE / PIXEL)
    left = np.zeros((side, side), dtype=np.float32)
    for g, strength in paint:
        img = Image.new("L", (side * FINER, side * FINER))
        d = ImageDraw.Draw(img)
        for p in getattr(g, "geoms", [g]):
            for ring, fill in [(p.exterior, 255)] + [(r, 0) for r in p.interiors]:
                d.polygon([((e - E0) / PIXEL * FINER, (N0 + SIDE - n) / PIXEL * FINER) for e, n in ring.coords], fill=fill)
        share = np.asarray(img.resize((side, side), Image.BOX), dtype=np.float32) / 255
        left = np.maximum(left, ndimage.gaussian_filter(share, 1.0) * strength)
    if wear is not None:
        i, j = np.mgrid[0:side, 0:side]
        left = wear(left, (j + 0.5) * PIXEL, SIDE - (i + 0.5) * PIXEL)
    rng = np.random.default_rng(7)
    value = ASPHALT + (PAINT - ASPHALT) * left + ndimage.gaussian_filter(rng.normal(0, 1, left.shape), 1.0) * 3.5 * noise
    path = tmp_path / "o.png"
    Image.fromarray(np.repeat(np.clip(value, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)).save(path)
    photo = lane_detect.Photo(path, {"bbox": [E0, N0, E0 + SIDE, N0 + SIDE], "pixel_m": PIXEL, "year": 2025})
    contrast = value - ASPHALT
    if ground is not None:
        i, j = np.mgrid[0:side, 0:side]
        ground = ground((j + 0.5) * PIXEL, SIDE - (i + 0.5) * PIXEL)
    return arrows.find(contrast, np.full_like(value, ASPHALT), np.ones(value.shape, dtype=bool), photo, list(roads),
                       field or _Field(), ground)


def test_every_arrow_is_read_as_the_one_it_is_and_the_way_it_points(tmp_path):
    kinds = [(code, size) for code, sizes in symbols.ARROWS.items() for size in sizes]
    for back in (False, True):
        way, laid = (0.0, -1.0) if back else (0.0, 1.0), []
        for k, (code, size) in enumerate(kinds):
            e, n = 4.5 + 5.0 * (k % 7), 2.0 + 9.5 * (k // 7)
            laid.append((code, size, e, n + 7.5 if back else n))
        found = _read(tmp_path, [(_laid(code, e, n, way, size), 1.0) for code, size, e, n in laid])
        assert len(found) == len(kinds), [(a["sign"], a["centre"]) for a in found]
        for code, size, e, n in laid:
            a = min(found, key=lambda a: abs(a["centre"][0] - E0 - e) + abs(a["centre"][1] - N0 - n - 3 * way[1]))
            assert (a["sign"], a["size"], a["type"]) == (code, size, symbols.TYPES[code])
            assert abs((a["bearing_deg"] - (180.0 if back else 0.0) + 180) % 360 - 180) < 2.0
            half = symbols.drawing(code, size).bounds[3] / 2
            assert a["centre"] == pytest.approx([E0 + e, N0 + n + half * way[1]], abs=0.06)
            assert a["area_m2"] == pytest.approx(symbols.drawing(code, size).area, abs=0.01)


def test_a_worn_straight_or_right_arrow_is_not_read_as_a_straight_one_pointing_back(tmp_path):
    """The arrow of Plac Grunwaldzki in Wrocław: the straight head and the middle of the shaft are nearly gone, and what
    stands out is the branch by the tail with the shaft beyond it, which looks like an arrow the other way round."""
    def wear(left, e, n):
        return left * np.where(n > 17.6, 0.3, np.where(n > 16.6, 0.45, 1.0))

    found = _read(tmp_path, [(_laid("P-8f", 20.0, 14.0), 0.8)], wear=wear)
    assert [a["type"] for a in found] == ["straight_right"]
    assert found[0]["bearing_deg"] == pytest.approx(0.0, abs=3.0) or found[0]["bearing_deg"] > 357.0
    ring = np.asarray(found[0]["outline"]) - [E0 + 20.0, N0 + 14.0]
    assert ring[:, 0].max() == pytest.approx(0.975, abs=0.08) and ring[:, 0].min() == pytest.approx(-0.375, abs=0.08)
    # and the same arrow the other way round is read the other way round
    found = _read(tmp_path, [(_laid("P-8f", 20.0, 26.0, (0.0, -1.0)), 0.8)],
                  wear=lambda left, e, n: wear(left, e, 40.0 - n))
    assert [a["type"] for a in found] == ["straight_right"] and found[0]["bearing_deg"] == pytest.approx(180.0, abs=3.0)


def test_what_is_painted_in_a_lane_and_is_no_arrow_is_not_read_as_one(tmp_path):
    def at(e0, n0, e1, n1):
        return box(E0 + e0, N0 + n0, E0 + e1, N0 + n1)

    paint = [at(4.0, 5.0, 4.24, 9.0), at(7.0, 5.0, 7.12, 35.0),  # a dash and a line that does not end
             at(26.0, 30.0, 26.24, 38.0), at(26.36, 30.0, 26.6, 38.0)]  # a double line
    paint += [at(12.0 + k, 10.0, 12.5 + k, 14.0) for k in range(8)]  # a zebra
    paint += [at(12.0 + k, 20.0, 12.5 + k, 20.5) for k in range(8)]  # the squares of a cycle crossing
    paint += [at(12.0, 26.0, 20.0, 26.5)]  # a stop line
    paint += [at(30.0, 10.0, 31.8, 14.5)]  # a white car
    assert _read(tmp_path, [(g, 1.0) for g in paint]) == []


def test_an_arrow_against_the_known_traffic_needs_a_better_fit(tmp_path):
    def rubbed(left, e, n):  # the head's one half is worn away
        return left * np.where((n > 17.0) & (e > 20.0), 0.25, 1.0)

    paint = [(_laid("P-8a", 20.0, 14.0), 0.7)]
    with_it = _read(tmp_path, paint, _Field(travel=(0.0, 1.0)), wear=rubbed)
    assert [a["type"] for a in with_it] == ["straight"] and with_it[0]["fit"] < 0.9
    assert _read(tmp_path, paint, _Field(travel=(0.0, -1.0)), wear=rubbed) == []
    # and a clear one is read whatever the traffic is thought to do
    assert len(_read(tmp_path, [(_laid("P-8a", 20.0, 14.0), 1.0)], _Field(travel=(0.0, -1.0)))) == 1


def test_the_road_gives_the_course_where_the_field_does_not_know_it(tmp_path):
    way = np.array([0.8, 0.6])
    road = {"id": "osm-7", "level": "road", "width_m": 7.0,
            "line": [(np.array([E0 + 20, N0 + 20]) - 25 * way).tolist(), (np.array([E0 + 20, N0 + 20]) + 25 * way).tolist()]}
    paint = [(_laid("P-8d", 18.0, 17.0, way), 1.0)]
    assert _read(tmp_path, paint, _Field(sure=0.0)) == []  # nothing says which way a lane may run
    found = _read(tmp_path, paint, _Field(sure=0.0), roads=[road])
    assert [a["type"] for a in found] == ["right"] and found[0]["road"] == "osm-7" and found[0]["forward"] is True
    assert found[0]["bearing_deg"] == pytest.approx(53.13, abs=2.0)


def test_an_arrow_with_no_other_beside_it_lies_on_asphalt(tmp_path):
    """A kerb, the cobbles of a median and the gap between two parked cars are as long and as pale as an arrow."""
    paint = [(_laid("P-8a", 20.0, 14.0), 0.8)]
    paved = lambda e, n: e < 17.5  # the arrow is on the pavement east of it
    assert _read(tmp_path, paint, ground=paved) == []
    assert len(_read(tmp_path, paint, ground=lambda e, n: e < 22.0)) == 1
    # one more in the next lane, on the asphalt: then it is an arrow whatever the ground is taken for
    assert len(_read(tmp_path, [*paint, (_laid("P-8a", 16.0, 14.0), 1.0)], ground=paved)) == 2


def test_a_head_without_most_of_its_shaft_is_an_arrow_only_beside_others(tmp_path):
    def covered(left, e, n):  # by a car that stands on the shaft
        return np.where((abs(e - 20.0) < 1.0) & (n < 15.8), 0.0, left)

    head = [(_laid("P-8a", 20.0, 14.0), 0.9)]
    assert _read(tmp_path, head, wear=covered) == []
    found = _read(tmp_path, [*head, (_laid("P-8a", 16.5, 14.0), 0.9)], wear=covered)
    assert [a["type"] for a in found] == ["straight", "straight"]
    assert all(abs((a["bearing_deg"] + 180) % 360 - 180) < 3.0 for a in found)


def test_a_worn_arrow_is_read_whatever_the_course_is_off_by(tmp_path):
    """What the lines beside a lane make of its course turns by a degree with every dash that is read or not."""
    def worn(left, e, n):
        return left * np.where(np.sin(9 * e) + np.sin(7 * n) > 0.9, 0.35, 1.0)

    paint = [(_laid("P-8f", 20.0, 6.0), 0.55), (_laid("P-8a", 16.5, 6.0), 0.55), (_laid("P-8b", 13.0, 6.0), 0.55)]
    for deg in (86.0, 88.5, 90.0, 91.2, 92.4, 94.0):
        a = np.radians(deg)
        found = _read(tmp_path, paint, _Field((np.cos(a), np.sin(a))), wear=worn)
        assert [x["type"] for x in found] == ["left", "straight", "straight_right"], deg


def _find(fit, head, shaft, beside, corners, level, surface, sign="P-8a", **more):
    return {"sign": sign, "size": "short", "fit": fit, "head": head, "shaft": shaft, "beside": beside,
            "corners": corners, "level": level, "surface": surface, "against": False, "ground": 1.0, **more}


def test_what_real_photos_showed_beside_a_certain_arrow():
    """Straight arrows that only a neighbour speaks for, looked at one by one in 41 places."""
    arrow = [_find(0.59, 0.88, 0.21, 0.021, 0.71, 55, 117), _find(0.76, 0.93, 0.66, 0.065, 0.95, 50, 83),
             _find(0.61, 1.0, 0.11, 0.031, 0.99, 84, 135)]
    none = [_find(0.62, 0.82, 0.58, 0.104, 0.66, 45, 79),  # light between leaves
            _find(0.67, 0.89, 0.58, 0.092, 0.69, 76, 79),  # a hedge
            _find(0.58, 0.91, 0.30, 0.088, 0.70, 71, 79),  # cars
            _find(0.72, 0.90, 0.71, 0.100, 0.75, 64, 133)]  # two dashes
    assert all(arrows.certain(a, True) and not arrows.certain(a) for a in arrow)
    assert not any(arrows.certain(a, True) for a in none)


@pytest.mark.parametrize("light, left", [(None, 1.0), (0.4, 1.0), (0.3, 0.6)])
def test_a_lane_end_arrow_is_read_whole_in_the_sun_and_in_the_shade(light, left):
    """Its head is so broad that what tells paint from the road's own brightness takes the middle of it for road."""
    street = Street().paint(*lay(symbols.drawing("P-9a"), -8.0, 3.0, 0.0), left=left)
    street.paint(*lay(symbols.drawing("P-9b"), 4.0, -3.0, 180.0), left=left)
    if light:
        street.shade(box(-16, -9, 16, 9), light)
    photo, roads = street.look()["photo"], street.roads()
    _, looked, ground, _, _, contrast, surface, *_ = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    found = arrows.find(contrast, surface, looked, photo, roads, _Field((1.0, 0.0)), ground)
    assert [(a["sign"], round(a["bearing_deg"])) for a in found] == [("P-9a", 90), ("P-9b", 270)]
    assert all(a["fit"] > 0.95 for a in found)


def test_no_arrow_is_painted_on_a_zebra():
    """A stripe half in the shade looks like one: a thin dark shaft and a bright head."""
    on, touching, off = ({"id": n, "shape": symbols.rings_of(_laid("P-8a", e, 0.0))} for n, e in
                         (("on", 10.0), ("touching", 10.45), ("off", 14.0)))
    stripe = [[E0 + 9.75, N0 + 1], [E0 + 10.25, N0 + 1], [E0 + 10.25, N0 + 5], [E0 + 9.75, N0 + 5], [E0 + 9.75, N0 + 1]]
    assert arrows.off_crossings([on, touching, off], [{"stripes": [stripe]}]) == [touching, off]
    assert arrows.off_crossings([on], []) == [on] and arrows.off_crossings([], [{"stripes": [stripe]}]) == []


def test_a_lane_end_arrow_beside_another_may_fit_a_little_less():
    worn = _find(0.76, 0.8, 0.8, 0.12, 0.8, 40, 110, sign="P-9b")
    assert arrows.certain(worn, True) and not arrows.certain(worn)
    assert not arrows.certain({**worn, "beside": 0.14}, True) and not arrows.certain({**worn, "fit": 0.75}, True)


def test_the_clearest_of_the_places_that_fit_as_well_speaks_for_an_arrow(monkeypatch):
    """The drawing fits as well a finger's breadth aside, where the worse corner of its head is seen to be painted."""
    settled = _find(0.80, 0.88, 0.74, 0.0, 0.50, 55, 109)
    aside = lambda fit, corners: {**settled, "fit": fit, "corners": corners}
    paint = object.__new__(arrows._Paint)

    def clearest(near, *about, a=settled):
        monkeypatch.setattr(paint, "about", lambda _: list(about), raising=False)
        return paint.clearest(a, near)

    settled["fit"] = 0.69  # with corners this bare it is not certain, and with better ones it is
    assert not arrows.certain(settled, True) and arrows.certain(aside(0.685, 0.75), True)
    assert clearest(True, aside(0.682, 0.75), aside(0.685, 0.75))["fit"] == 0.685
    assert clearest(True, aside(0.67, 0.75)) is None  # it fits worse there
    assert clearest(True, aside(0.69, 0.5)) is None  # and there it looks no better
    sure = {**settled, "fit": 0.95, "corners": 1.0}
    assert clearest(False, a=sure) is sure
    # standing alone it has to fit as well to a hair, and to show its shaft
    alone = _find(0.747, 0.88, 0.74, 0.03, 0.8, 60, 109)
    better = {**alone, "fit": 0.7501}
    assert not arrows.certain(alone) and arrows.certain(better)
    assert clearest(False, better, a=alone) is better
    assert clearest(False, better, a={**alone, "shaft": 0.4}) is None
