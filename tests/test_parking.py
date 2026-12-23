"""Parking bays (P-18, P-20) and the edges of parking strips (P-19) read from a synthetic orthophoto, with the car parks
and the single bays OpenStreetMap maps; and the way they go from there: out of the lane lines, into lanes.json, the
CAD files and the map."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, Point, Polygon

from archi.config import ArchiError, Deadline
from archi.site import geo, lane_detect, lanes, parking
from fixtures.make_site import E0, N0

PIXEL, SIZE = 0.05, (90.0, 50.0)  # metres
BBOX = [E0, N0, E0 + SIZE[0], N0 + SIZE[1]]
GRASS, ASPHALT, PAINT, CAR = (112, 145, 92), (105, 105, 108), (226, 226, 222), (60, 62, 70)
STREET = {"id": "osm-1", "level": "road", "kind": "secondary", "subclass": "secondary", "width_m": 13.0, "oneway": False,
          "line": [[E0, N0 + 9.0], [E0 + SIZE[0], N0 + 9.0]]}  # from y = 2.5 to 15.5
LANES = (6.0, 9.0)  # its broken lane lines
STRIP_Y, STRIP = 13.0, (20.0, 60.0)  # the dashed edge of the parking strip beside it, from x to x
VAN = (38.0, 43.0)  # stands over it
YARD = (15.0, 20.0, 70.0, 46.0)  # the car park
BAYS_X = 20.0 + 2.5 * np.arange(17)  # the lines of a double row, back to back,
BAYS_Y, BACK_Y = (28.0, 38.0), 33.0  # and the line between its two rows
RESERVED = 5  # this bay of the southern row has a cross
CROWN = (45.0, 35.5, 1.6)  # a tree over a line of the northern row


def _photo(tmp_path, bays=True, strip=True, yard=ASPHALT, marks=(), cars=(), shorter=0, parked=(), arrow=()):
    rng = np.random.default_rng(7)
    img = Image.new("RGB", (round(SIZE[0] / PIXEL), round(SIZE[1] / PIXEL)), GRASS)
    d = ImageDraw.Draw(img)

    def fill(x0, y0, x1, y1, colour):
        d.rectangle([x0 / PIXEL, (SIZE[1] - y1) / PIXEL, x1 / PIXEL - 1, (SIZE[1] - y0) / PIXEL - 1], fill=colour)

    def line(a, b, width, colour=PAINT):
        d.polygon([(x / PIXEL, (SIZE[1] - y) / PIXEL) for x, y in
                   LineString([a, b]).buffer(width / 2, cap_style="flat").exterior.coords], fill=colour)

    fill(0.0, 2.5, SIZE[0], 15.5, ASPHALT)
    fill(*YARD, yard)
    for y in LANES:
        for x in np.arange(1.0, SIZE[0] - 2.0, 6.0):
            line((x, y), (x + 2.0, y), 0.12)
    if strip:
        for x in np.arange(STRIP[0], STRIP[1], 1.0):
            line((x, STRIP_Y), (x + 0.5, STRIP_Y), 0.24)
        fill(VAN[0], STRIP_Y - 0.4, VAN[1], STRIP_Y + 1.6, CAR)
    if bays:
        for k, x in enumerate(BAYS_X):
            line((x, BAYS_Y[0]), (x, BAYS_Y[1] if k < len(BAYS_X) - shorter else BACK_Y), 0.12)
        line((BAYS_X[0], BACK_Y), (BAYS_X[-1], BACK_Y), 0.12)
        x0, x1 = BAYS_X[RESERVED], BAYS_X[RESERVED + 1]
        line((x0, BAYS_Y[0]), (x1, BACK_Y), 0.12)
        line((x0, BACK_Y), (x1, BAYS_Y[0]), 0.12)
        x, y, r = CROWN
        d.ellipse([(x - r) / PIXEL, (SIZE[1] - y - r) / PIXEL, (x + r) / PIXEL, (SIZE[1] - y + r) / PIXEL], fill=(52, 84, 46))
        for k in parked:  # over a line of the northern row, but for its two ends
            fill(BAYS_X[k] - 0.9, BACK_Y + 1.0, BAYS_X[k] + 0.9, BAYS_Y[1] - 0.6, CAR)
    if arrow:
        d.polygon([(x / PIXEL, (SIZE[1] - y) / PIXEL) for x, y in arrow], fill=PAINT)
    for x, colour in cars:  # each with a gleam along the middle of its roof
        fill(x - 0.9, 28.2, x + 0.9, 32.8, CAR)
        line((x, 28.2), (x, 32.8), 0.12, colour)
    for x in marks:
        line((x, 28.0), (x, 33.0), 0.12)
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8))).astype(float)
    a += rng.normal(0.0, 2.5, a.shape[:2])[:, :, None]
    path = tmp_path / "yard.png"
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(path)
    info = {"bbox": BBOX, "pixel_m": PIXEL, "year": 2025, "size_px": list(img.size)}
    return path, info


def _ring(x0, y0, x1, y1):
    return [[E0 + x, N0 + y] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]


def _read(tmp_path, mapped=(), painted=(), hatching=(), **how):
    return parking.read(lane_detect.Photo(*_photo(tmp_path, **how)), [STREET], [], list(mapped), painted=list(painted),
                        hatching=[{"outline": [[_ring(*area)]]} for area in hatching])


CAR_PARK = {"id": "way-7", "kind": "car_park", "ring": _ring(*YARD)}


def _local(x):
    return np.asarray(x["line"]) - [E0, N0]


def _of(entries, sign):
    return [p for p in entries if p["sign"] == sign]


# --------------------------------------------------------------------------------------------- what the map has


def _way(points):
    lat, lon = geo.from_2180(np.array([p[0] for p in points]), np.array([p[1] for p in points]))
    return [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon)]


def test_car_parks_and_bays_are_taken_from_overpass():
    outer, hole = _ring(0, 0, 40, 20), _ring(10, 5, 20, 10)
    found = parking.areas_of([
        {"type": "way", "id": 1, "tags": {"amenity": "parking", "parking": "surface"}, "geometry": _way(_ring(50, 0, 60, 9))},
        {"type": "way", "id": 2, "tags": {"amenity": "parking", "parking": "underground"}, "geometry": _way(outer)},
        {"type": "way", "id": 3, "tags": {"amenity": "parking", "surface": "gravel"}, "geometry": _way(outer)},
        {"type": "way", "id": 4, "tags": {"amenity": "parking_space", "parking_space": "disabled"},
         "geometry": _way(_ring(50, 0, 53.6, 5))},
        {"type": "way", "id": 5, "tags": {"highway": "service"}, "geometry": _way(outer[:3])},
        {"type": "node", "id": 6, "tags": {"highway": "crossing"}, "lat": 51.0, "lon": 17.0},
        {"type": "relation", "id": 7, "tags": {"amenity": "parking", "type": "multipolygon"},  # its outline in two ways
         "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": _way(outer[:3])},
                     {"type": "way", "ref": 2, "role": "inner", "geometry": _way(hole)},
                     {"type": "way", "ref": 3, "role": "outer", "geometry": _way(outer[2:])}]},
        {"type": "relation", "id": 8, "tags": {"amenity": "parking", "type": "multipolygon"}}])  # without its members
    assert [(a["id"], a["kind"], a.get("for")) for a in found] == [
        ("way-1", "car_park", None), ("way-4", "bay", "disabled"), ("relation-7", "car_park", None)]
    assert abs(Polygon(found[0]["ring"]).area - 90.0) < 0.5
    assert "holes" not in found[0] and len(found[2]["holes"]) == 1
    assert abs(Polygon(found[2]["ring"], found[2]["holes"]).area - 750.0) < 2.0


def test_the_query_asks_for_the_outlines_of_relations():
    """`out tags` gives a relation without its members, and so without its outline."""
    asked = lanes.query((E0 - 50, N0 - 50, E0 + 50, N0 + 50))
    ways, relations = asked.split("out geom tags;")
    assert 'way["amenity"~"^(parking|parking_space)$"]' in ways
    assert relations.startswith('relation["amenity"="parking"]') and relations.endswith("out geom;")


def test_bays_the_map_has_one_by_one_are_drawn_by_the_sides_they_share(tmp_path):
    row = [{"id": f"way-{k}", "kind": "bay", "ring": _ring(20 + 2.5 * k, 22, 22.5 + 2.5 * k, 27)} for k in range(4)]
    alone = {"id": "way-9", "kind": "bay", "for": "disabled", "ring": _ring(50, 22, 53.6, 27)}
    hall = {"id": "way-10", "kind": "bay", "ring": _ring(55, 22, 75, 42)}  # not the size of a bay
    frame = Polygon(_ring(0, 0, *SIZE))
    found = parking.from_map([*row, alone, hall], frame)
    assert sorted((p["bays"], p.get("for"), len(p["lines"])) for p in found) == [(1, ["disabled"], 4), (4, None, 5)]
    assert all(p["source"] == "osm" and p["guessed"] and all(x["guessed"] for x in p["lines"]) for p in found)
    sides = next(p for p in found if p["bays"] == 4)["lines"]  # five lines across the row, and none along its open end
    assert sorted(round(float(_local(x)[:, 0].mean()), 1) for x in sides) == [20.0, 22.5, 25.0, 27.5, 30.0]
    # where a row was read from the paint, or the edge of a strip runs past the bays, the map adds nothing
    assert parking.from_map(row, frame, rows=Polygon(_ring(19, 21, 31, 28))) == []
    assert parking.from_map(row, frame, edges=LineString([[E0 + 10, N0 + 27.2], [E0 + 40, N0 + 27.2]])) == []


# --------------------------------------------------------------------------------------------- what the photo shows


@pytest.fixture(scope="module")
def yard(tmp_path_factory):
    return _read(tmp_path_factory.mktemp("yard"), [CAR_PARK])


def test_a_double_row_of_bays_is_read_line_by_line(yard):
    rows = _of(yard, "P-18")
    assert sum(p["bays"] for p in rows) == 32 and {p["car_park"] for p in rows} == {"way-7"}
    assert all(abs(p["apart_m"] - 2.5) < 0.03 and abs(p["length_m"] - 5.0) < 0.3 for p in rows)
    sides = [_local(x) for p in rows for x in p["lines"] if x["part"] == "side"]
    for x in BAYS_X:  # each line where it is painted, over its whole length
        on = [s for s in sides if abs(s[:, 0].mean() - x) < 0.1]
        ys = np.concatenate([s[:, 1] for s in on])
        assert abs(ys.min() - BAYS_Y[0]) < 0.25 and abs(ys.max() - BAYS_Y[1]) < 0.25, x
    assert all(np.abs(BAYS_X - s[:, 0].mean()).min() < 0.1 for s in sides)  # and no other
    along = [_local(x) for p in rows for x in p["lines"] if x["part"] == "along"]
    assert along and all(abs(s[:, 1].mean() - BACK_Y) < 0.1 for s in along)


def test_a_row_ends_where_its_own_lines_do(tmp_path):
    """The northern row is four bays shorter than the one at its back, and bare asphalt lies beside it."""
    rows = _of(_read(tmp_path, [CAR_PARK], strip=False, shorter=4), "P-18")
    assert sorted(p["bays"] for p in rows) == [12, 16]
    assert max(_local(x)[:, 0].max() for p in rows for x in p["lines"] if _local(x)[:, 1].mean() > BACK_Y + 0.5) < BAYS_X[-5] + 0.5


def test_two_rows_back_to_back_are_two_where_cars_hide_half_of_one(tmp_path):
    parked = (1, 2, 3, 5, 7, 9, 11, 13, 14, 15)
    rows = _of(_read(tmp_path, [CAR_PARK], strip=False, parked=parked), "P-18")
    assert [p["bays"] for p in rows] == [16, 16] and all(abs(p["length_m"] - 5.0) < 0.3 for p in rows)


def test_an_arrow_beside_a_row_is_no_line_of_it(tmp_path):
    """It lies across the end of the aisle, as far off the last bay as the next line would, and is known as an arrow."""
    x = BAYS_X[-1] + 2.5
    arrow = [(x - 0.07, 30.6), (x + 0.07, 30.6), (x + 0.07, 34.0), (x + 0.35, 34.0), (x, 35.6), (x - 0.35, 34.0),
             (x - 0.07, 34.0)]
    known = {"type": "straight", "outline": [[E0 + u, N0 + v] for u, v in arrow]}
    rows = _of(_read(tmp_path, [CAR_PARK], painted=[known], strip=False, arrow=arrow), "P-18")
    assert sum(p["bays"] for p in rows) == 32
    assert max(_local(q)[:, 0].max() for p in rows for q in p["lines"]) < BAYS_X[-1] + 0.5


def test_a_line_under_a_tree_is_guessed_and_a_reserved_bay_keeps_its_cross(yard):
    lines = [(x, _local(x)) for p in _of(yard, "P-18") for x in p["lines"]]
    tree = Point(CROWN[0], CROWN[1])
    under = [x["guessed"] for x, s in lines if x["part"] == "side" and LineString(s).distance(tree) < 0.2]
    assert under and all(under)
    free = [x["guessed"] for x, s in lines if x["part"] == "side" and LineString(s).distance(tree) > 4.0 and s[:, 1].mean() > BACK_Y]
    assert not any(free)
    crosses = [s for x, s in lines if x["part"] == "cross"]
    assert len(crosses) == 2 and sum(p.get("reserved", 0) for p in _of(yard, "P-18")) == 1
    assert all(abs(s[:, 0].mean() - (BAYS_X[RESERVED] + 1.25)) < 0.2 and s[:, 1].mean() < BACK_Y for s in crosses)


def test_the_dashed_edge_of_a_strip_is_read_with_the_dashes_under_a_van_guessed(yard):
    strip, = _of(yard, "P-19")
    assert abs(strip["length_m"] - (STRIP[1] - STRIP[0])) < 2.0
    assert all(abs(_local(x)[:, 1] - STRIP_Y).max() < 0.1 for x in strip["lines"])
    for x in strip["lines"]:
        start = _local(x)[0, 0]
        at = np.array([start + (a + b) / 2 for a, b in x["dashes"]])
        assert np.abs((at - STRIP[0] - 0.25 + 0.5) % 1.0 - 0.5).max() < 0.15  # in the painted ones' rhythm
        inside = (at > VAN[0] + 0.3) & (at < VAN[1] - 0.3)
        assert inside.any() == x["guessed"] and (x["guessed"] or len(at) > 25)


def test_rows_and_strips_end_at_a_hatched_area(tmp_path):
    """Its stripes may stand as evenly as the lines of bays and the dashes of a strip."""
    behind, corner = (BAYS_X[-4], BAYS_Y[0] - 1.0, 62.0, BACK_Y), (57.0, 36.0, 62.0, 39.0)
    before, after = (18.0, 12.0, 24.8, 14.0), (45.2, 12.0, 62.0, 14.0)  # along the strip
    found = _read(tmp_path, [CAR_PARK], hatching=[behind, corner, before, after])
    south, north = sorted(_of(found, "P-18"), key=lambda p: min(_local(x)[:, 1].min() for x in p["lines"]))
    assert (south["bays"], north["bays"]) == (13, 16)  # the last bay before the area has its line, on the area's border
    areas = [Polygon(_ring(*a)).buffer(-0.35) for a in (behind, corner)]
    lines = [LineString(x["line"]) for p in (south, north) for x in p["lines"]]
    assert not any(line.intersects(a) for line in lines for a in areas)
    last = [_local(x) for x in north["lines"] if x["part"] == "side" and abs(_local(x)[:, 0].mean() - BAYS_X[-1]) < 0.1]
    assert last and abs(max(s[:, 1].max() for s in last) - 36.25) < 0.1  # cut short, not left out
    strip, = _of(found, "P-19")
    line, runs = LineString(_local(strip["lines"][0])), [r for x in strip["lines"] for r in x["dashes"]]
    at = sorted(line.interpolate((a + b) / 2).x for a, b in runs)
    assert np.allclose(at, np.arange(25.25, 45.5), atol=0.15)  # those painted between the two areas, each in its place
    assert abs(strip["length_m"] - 20.5) < 0.2


def test_no_strip_is_left_of_one_that_lies_in_a_hatched_area(tmp_path):
    assert _read(tmp_path, bays=False, hatching=[(25.2, 12.0, 62.0, 14.0)]) == []


def test_lane_lines_and_bare_ground_are_no_parking(tmp_path):
    assert _read(tmp_path, [CAR_PARK], bays=False, strip=False) == []
    assert _read(tmp_path, bays=False, strip=False) == []


def test_three_lines_are_a_row_only_side_by_side(tmp_path):
    """Where the fourth is the gleam on the roof of a car, edges of other cars might be the three."""
    car = [(35.0, (68, 70, 78))]
    assert _read(tmp_path, [CAR_PARK], bays=False, strip=False, marks=(30.0, 32.5, 37.5), cars=car) == []
    row, = _read(tmp_path, [CAR_PARK], bays=False, strip=False, marks=(30.0, 32.5, 37.5, 40.0), cars=car)
    assert row["bays"] == 4 and [x["guessed"] for x in row["lines"]].count(True) == 1


def test_a_line_that_bounds_no_bay_is_not_drawn(tmp_path):
    """The one past a place that is plainly bare."""
    row, = _read(tmp_path, [CAR_PARK], bays=False, strip=False, marks=(30.0, 32.5, 35.0, 37.5, 42.5))
    assert row["bays"] == 3
    assert sorted(round(float(_local(x)[:, 0].mean()), 1) for x in row["lines"]) == [30.0, 32.5, 35.0, 37.5]


def test_bays_the_map_does_not_know_are_read_beside_a_street(tmp_path):
    """No car park is mapped, and the row starts within reach of the street."""
    street = {**STREET, "line": [[E0, N0 + 22.0], [E0 + SIZE[0], N0 + 22.0]], "width_m": 6.0}
    found = parking.read(lane_detect.Photo(*_photo(tmp_path, strip=False)), [street], [], [])
    rows = _of(found, "P-18")
    assert sum(p["bays"] for p in rows) >= 16 and all("car_park" not in p for p in rows)


def test_lines_of_parking_are_no_lane_lines(yard):
    traced = [{"id": k, "line": (np.asarray(pts) + [E0, N0]).tolist()} for k, pts in {
        "lane": [(5.0, 9.0), (80.0, 9.0)], "strip": [(21.0, 13.1), (58.0, 13.1)], "back": [(21.0, 33.1), (55.0, 32.9)],
        "side": [(25.05, 28.5), (25.05, 32.5)], "partly": [(50.0, 13.0), (80.0, 13.0)]}.items()]
    assert [t["id"] for t in parking.clear(traced, yard)] == ["lane", "partly"]
    assert parking.clear(traced, []) == traced and parking.clear([], yard) == []


def test_what_is_traced_within_a_mapped_car_park_is_no_lane_line():
    """Hatching, single bays, a roof of solar panels: only a street that crosses the car park has lane lines in it."""
    traced = [{"id": k, "line": (np.asarray(pts) + [E0, N0]).tolist()} for k, pts in {
        "lane": [(5.0, 9.0), (80.0, 9.0)], "hatch": [(62.0, 36.0), (66.0, 40.0)], "edge": [(20.0, 20.4), (60.0, 20.4)],
        "street": [(20.0, 24.0), (65.0, 24.0)], "aisle": [(20.0, 43.0), (60.0, 43.0)]}.items()]
    across = [{**STREET, "id": k, "kind": kind, "width_m": 6.0, "line": [[E0 + 10, N0 + y], [E0 + 80, N0 + y]]}
              for k, kind, y in (("osm-2", "minor", 24.0), ("osm-3", "service", 43.0))]
    left = parking.clear(traced, [], [CAR_PARK], [STREET, *across])
    assert [t["id"] for t in left] == ["lane", "edge", "street"]
    alone = [{"id": "way-8", "kind": "bay", "ring": CAR_PARK["ring"]}]  # a single bay is no car park
    assert parking.clear(traced, [], alone, [STREET]) == traced


def test_edited_parking_stays_and_what_was_read_on_its_ground_gives_way(yard):
    rows = _of(yard, "P-18")
    edited = {**rows[0], "bays": 3, "edited": True}
    again = parking.merge({"parking": [edited, _of(yard, "P-19")[0]]}, yard)
    assert again[0] == edited and len(again) == len(yard)
    drawn = {"id": "mine", "sign": "P-18", "source": "me", "edited": True, "lines": rows[0]["lines"]}
    assert rows[0]["id"] not in {p["id"] for p in parking.merge({"parking": [drawn]}, yard)}
    assert parking.merge(None, yard) == yard and parking.merge({"lines": []}, yard) == yard


# --------------------------------------------------------------------------------------------- through the fetch


def _elements():
    return [{"type": "way", "id": 7, "tags": {"amenity": "parking"}, "geometry": _way(CAR_PARK["ring"])},
            *({"type": "way", "id": 20 + k, "tags": {"amenity": "parking_space"},  # beyond the car park, in the grass
               "geometry": _way(_ring(75 + 2.5 * k, 22, 77.5 + 2.5 * k, 27))} for k in range(3))]


@pytest.fixture
def fetched(tmp_path, monkeypatch):
    from archi.site import services
    from archi.site.tools import ORTHOPHOTO_FILE, ORTHOPHOTO_INFO, _fetch_lanes

    def offline(*args, **kwargs):
        raise ArchiError("offline")

    gis = tmp_path / "00-gis"
    gis.mkdir()
    path, info = _photo(tmp_path)
    Image.open(path).save(gis / ORTHOPHOTO_FILE, format="PNG")
    (gis / ORTHOPHOTO_INFO).write_text(json.dumps(info), encoding="utf-8")
    monkeypatch.setattr(lanes, "fetch", lambda area, dl: _elements())
    monkeypatch.setattr(services, "_request", offline)

    def fetch(pixel=PIXEL):
        (gis / ORTHOPHOTO_INFO).write_text(json.dumps({**info, "pixel_m": pixel}), encoding="utf-8")
        sources, warnings = {}, []
        _fetch_lanes(tuple(BBOX), [STREET], [], gis, Deadline(600, "x"), sources, warnings, "now")
        return json.loads((gis / "lanes.json").read_text(encoding="utf-8")), sources, warnings

    return fetch, offline


def test_a_fetch_writes_the_parking_beside_the_lanes(fetched, monkeypatch):
    fetch, offline = fetched
    data, sources, warnings = fetch()
    assert {(p["sign"], p["source"]) for p in data["parking"]} == {("P-18", "orthophoto"), ("P-19", "orthophoto"), ("P-18", "osm")}
    assert [a["kind"] for a in data["car_parks"]] == ["car_park", "bay", "bay", "bay"]
    assert sources["lanes"]["parking_bays"] == 35
    assert [w for w in warnings if "parking bays" in w] == [
        "3 parking bays are drawn as OpenStreetMap has them: the orthophoto does not show their paint. They are marked guessed."]
    # the strip's edge and the bays' lines are not among the lane lines, which are still there
    ys = [float(_local(x)[:, 1].mean()) for x in data["lines"]]
    assert all(min(abs(y - at) for at in LANES) < 0.3 for y in ys) and {round(y) for y in ys} == {6, 9}
    # the next time OpenStreetMap does not answer, and what it had is remembered
    monkeypatch.setattr(lanes, "fetch", offline)
    again, _, _ = fetch()
    assert again["parking"] == data["parking"] and again["car_parks"] == data["car_parks"]


def test_the_hatched_areas_of_the_photo_reach_the_reader_of_bays(tmp_path, monkeypatch):
    from archi.site import lane_trace

    first, area = lane_trace.read_paint, {"outline": [[_ring(BAYS_X[-4], BAYS_Y[0], 62.0, BAYS_Y[1])]]}
    monkeypatch.setattr(lane_trace, "read_paint", lambda *a: {**first(*a), "hatching": [area]})
    path, info = _photo(tmp_path, strip=False)
    report = lane_detect.detect(path, info, [STREET], [], mapped=[CAR_PARK])
    assert sum(p["bays"] for p in _of(report["parking"], "P-18")) == 26


def test_a_photo_too_coarse_for_paint_leaves_the_bays_of_the_map(fetched):
    data, sources, warnings = fetched[0](pixel=0.25)
    assert [(p["source"], p["bays"], p["guessed"]) for p in data["parking"]] == [("osm", 3, True)]
    assert sources["lanes"]["parking_bays"] == 3


# --------------------------------------------------------------------------------------------- outputs


def _parking_job(jobs, name):
    from fixtures.make_site import write_site

    gis = write_site(jobs / name)
    e, n = E0 - 20.0, N0 - 12.0
    side = lambda x, guessed: {"line": [[e + x, n], [e + x, n + 5.0]], "part": "side", "guessed": guessed}  # noqa: E731
    (gis / "lanes.json").write_text(json.dumps({"lines": [], "crossings": [], "parking": [
        {"id": "bays-1", "sign": "P-18", "source": "orthophoto", "guessed": False, "bays": 3,
         "lines": [side(0.0, False), side(2.5, False), side(5.0, True), side(7.5, False)]},
        {"id": "strip-1", "sign": "P-19", "source": "orthophoto", "guessed": False, "length_m": 10.0, "lines": [
            {"line": [[e + 15, n], [e + 25, n]], "part": "edge", "guessed": False,
             "dashes": [[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]]}]}]}), encoding="utf-8")
    return name, gis


def test_parking_is_a_layer_of_its_own_in_every_format(jobs):
    from archi.site.tools import export_site_model

    name, _ = _parking_job(jobs, "site-synthetic-parking-0000")
    data = export_site_model(name, formats=["dxf", "obj", "ifc", "gltf"]).data
    folder = jobs / name / "cad"
    assert "MARKING_PARKING" in data["layers"]["model"] and data["layers"]["plan"]["MARKING_PARKING"] == 0.13
    assert not any(x.startswith("MARKING_") and x != "MARKING_PARKING" for x in data["layers"]["model"])
    import ifcopenshell
    import trimesh

    ifc = ifcopenshell.open(str(folder / "site.ifc"))
    painted = [x for x in ifc.by_type("IfcCivilElement") if x.ObjectType == "RoadMarking"]
    assert {x.Name for x in painted} == {"Parking bays"}
    glb = trimesh.load(str(folder / "site.glb"))
    paint = glb.geometry["marking_parking"]
    # four lines 5 m long and 0.12 m wide, three dashes of 0.5 m and 0.24 m
    assert abs(paint.area - (4 * 5.0 * 0.12 + 3 * 0.5 * 0.24)) < 0.05
    assert paint.body_count == 7


def test_parking_shows_on_the_map_at_1_to_500_and_not_at_1_to_2000(jobs):
    from archi.site import sitemap

    name, gis = _parking_job(jobs, "site-synthetic-parking-map-0000")

    def page(scale):
        shown = sitemap.make_site_map(name, scale=scale, pages=["plan"]).data["pages"][0]["preview"]
        return np.asarray(Image.open(jobs / shown).convert("RGB")).astype(int)

    with_bays = {s: page(s) for s in (500, 2000)}
    (gis / "lanes.json").unlink()
    assert np.abs(with_bays[500] - page(500)).sum() > 0
    assert np.abs(with_bays[2000] - page(2000)).sum() == 0
