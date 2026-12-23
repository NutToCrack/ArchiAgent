"""Arrows and give-way triangles read by laying the regulation's drawings on the photo."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage

from archi.site import arrows, lane_detect, symbols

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


def _read(tmp_path, paint, field=None, wear=None, roads=(), noise=3.0):
    """What the reader finds of `paint`, [(polygon, strength 0..1), ...], on asphalt. `wear` maps the painted share of
    every pixel to what is left of it, given its place too."""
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
    return arrows.find(contrast, np.full_like(value, ASPHALT), np.ones(value.shape, dtype=bool), photo, list(roads),
                       field or _Field())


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
    from shapely.geometry import box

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
