"""Lane markings read from a synthetic orthophoto: painted dashed and continuous lines and a zebra on a grey road,
partly hidden by a tree, combined with the lines calculated from OpenStreetMap tags."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from PIL import Image, ImageDraw

from archi.site import lane_detect, lanes, symbols
from fixtures.make_site import E0, N0

PIXEL = 0.08
BBOX = [E0 - 60.0, N0 - 25.0, E0 + 60.0, N0 + 25.0]
W, H = round(120 / PIXEL), round(50 / PIXEL)
ROAD = {"id": "osm-1", "level": "road", "kind": "secondary", "width_m": 12.0, "oneway": False,
        "line": [[E0 - 60, N0], [E0 + 60, N0]]}
TAGS = {"lanes": "4", "lanes:forward": "2", "lanes:backward": "2"}
CENTRE_OFF = 0.2  # the painted centre line lies this far from the calculated one
TREE = (E0 - 26.0, N0 + 1.0, 5.0)  # a crown over the lines, x, y, radius in metres


def _px(e, n):
    return ((e - BBOX[0]) / PIXEL, (BBOX[3] - n) / PIXEL)


PATH = {"id": "osm-2", "level": "path", "kind": "path", "subclass": "footway", "width_m": 2.0, "oneway": False,
        "line": [[E0 - 60, N0 - 9.0], [E0 + 60, N0 - 9.0]]}  # the footway on the pavement


ARROWS = {  # painted arrows: a straight one in the eastbound lane, a left-turn one in the westbound lane
    "P-8a": ((E0 - 45.0, N0 - 1.6), (1.0, 0.0)),  # (tail, direction of travel)
    "P-8b": ((E0 + 45.0, N0 + 4.9), (-1.0, 0.0))}


def _arrow(code, tail, direction):
    """A P-8 arrow as the regulation draws it, on the ground."""
    return symbols.to_world(symbols.drawing(code), np.array(tail), np.array(direction))


def _photo(path, tree=True, kerb=False, arrows=False, skew=0.0, stop=False):
    img = Image.new("RGB", (W, H), (112, 145, 92))  # grass
    d = ImageDraw.Draw(img)
    d.rectangle([*_px(E0 - 60, N0 + 6.0), *_px(E0 + 60, N0 - 6.0)], fill=(104, 104, 110))  # the carriageway
    paint = (236, 236, 232)
    if kerb:  # a paved pavement south of the road, a pale concrete kerb at its edge, and an edge line beside it
        d.rectangle([*_px(E0 - 60, N0 - 6.0), *_px(E0 + 60, N0 - 12.0)], fill=(150, 146, 140))
        for k in range(0, 400):  # paving slabs 0.3 m square, every other one a shade paler
            for m in range(20):
                if (k + m) % 2:
                    x, y = E0 - 60 + k * 0.3, N0 - 6.0 - m * 0.3
                    d.rectangle([*_px(x, y), *_px(x + 0.3, y - 0.3)], fill=(160, 156, 150))
        d.rectangle([*_px(E0 - 60, N0 - 6.0), *_px(E0 + 60, N0 - 6.15)], fill=(214, 212, 206))
        d.rectangle([*_px(E0 - 60, N0 - 5.6 + 0.06), *_px(E0 + 60, N0 - 5.6 - 0.06)], fill=paint)

    def bar(x0, x1, y0, y1):
        d.rectangle([*_px(x0, y1), *_px(x1, y0)], fill=paint)

    bar(E0 - 60, E0 + 60, N0 + CENTRE_OFF - 0.075, N0 + CENTRE_OFF + 0.075)  # the continuous centre line
    for y in (-3.1, 3.1):  # dashes 3 m long every 9 m, none through the zebra
        x = E0 - 59.0
        while x < E0 + 58:
            if x + 3.0 < E0 + 19.5 or x > E0 + 24.5:
                bar(x, x + 3.0, N0 + y - 0.075, N0 + y + 0.075)
            x += 9.0
    for k in range(12):  # a zebra from kerb to kerb: stripes 0.5 m wide along the road, every 1 m, 4 m long
        if not skew:
            bar(E0 + 20, E0 + 24, N0 - 6.0 + k, N0 - 5.5 + k)
        else:  # the stripes turned by `skew` degrees about the zebra's centre, as at a slanting junction arm
            c = np.array([E0 + 22.0, N0])
            rot = np.array([[np.cos(np.radians(skew)), -np.sin(np.radians(skew))],
                            [np.sin(np.radians(skew)), np.cos(np.radians(skew))]])
            corners = np.array([[20.0, -6.0 + k], [24.0, -6.0 + k], [24.0, -5.5 + k], [20.0, -5.5 + k]])
            d.polygon([_px(*(c + (q - [22.0, 0.0]) @ rot.T)) for q in corners], fill=paint)
    if stop:  # a stop line across the eastbound half, 0.5 m wide, 8 m before the zebra
        bar(E0 + 11.5, E0 + 12.0, N0 - 6.0, N0 + CENTRE_OFF)
    if arrows:
        for code, (tail, direction) in ARROWS.items():
            d.polygon([_px(*p) for p in _arrow(code, tail, direction).geoms[0].exterior.coords], fill=paint)
    if tree:
        te, tn, r = TREE
        d.ellipse([*_px(te - r, tn + r), *_px(te + r, tn - r)], fill=(54, 104, 48))
    img.save(path, quality=95)
    return {"bbox": BBOX, "pixel_m": PIXEL, "year": 2025}


def _run(tmp_path, tree=True, pixel_info=None, kerb=False, arrows=False, skew=0.0, stop=False):
    path = tmp_path / "o.jpg"
    info = _photo(path, tree, kerb, arrows, skew, stop)
    info.update(pixel_info or {})
    calc, _ = lanes.build([ROAD], {"osm-1": {"osm_way": 1, "tags": TAGS}}, [])
    report = lane_detect.detect(path, info, [ROAD], [])
    lines, crossings, summary = lane_detect.combine(report, [ROAD], calc, [])
    return calc, lines, crossings, summary


def _offsets(line):
    return np.mean([p[1] for p in line]) - N0


def _either_side_of_the_zebra(pieces):
    """A line painted along the whole road is drawn in two pieces, from end to end but for the zebra (+20 to +24),
    where no lane line is painted: the stripe on its course is the zebra's."""
    spans = sorted((min(p[0] for p in x["line"]) - E0, max(p[0] for p in x["line"]) - E0) for x in pieces)
    assert len(spans) == 2, spans
    (a0, a1), (b0, b1) = spans
    return a0 < -58 and 19.0 < a1 < 20.1 and 23.9 < b0 < 25.0 and b1 > 58


def test_painted_lines_are_traced_within_20_cm_in_the_paints_own_course(tmp_path):
    calc, lines, _, summary = _run(tmp_path, tree=False)
    seen = [x for x in lines if x["source"] == "orthophoto" and x.get("kind") != "stop_line"]
    painted = [-3.1, CENTRE_OFF, 3.1]
    # every line stops at the zebra and goes on after it
    assert len(seen) == 6 and all(x["traced"] and x["guessed"] is False for x in seen)
    assert not [x for x in lines if x["source"] == "osm"]  # the photo shows the road: no calculated lines
    by = {}
    for x in seen:
        nearest = min(painted, key=lambda v: abs(v - _offsets(x["line"])))
        assert abs(nearest - _offsets(x["line"])) < 0.2  # within 20 cm of the painted line
        xs = [p[0] - E0 for p in x["line"]]
        if nearest != CENTRE_OFF:
            assert max(xs) <= 20.0 + 0.3 or min(xs) >= 24.0 - 0.3  # not across the zebra
            # a broken line: its type from its own dashes (3 m every 9 m, nearest the P-1a pattern of 4 and 8),
            # each dash where the paint is
            assert x["type"] == "dashed" and x["sign"] == "P-1a", (x["sign"], x["dash_m"], x["gap_m"])
            assert x["dash_m"] == pytest.approx(3.0, abs=0.3) and x["gap_m"] == pytest.approx(6.0, abs=0.3)
            start = x["line"][0][0] - E0
            for a, b in x["dashes"]:
                left = min(start + a, start + b) if xs[-1] > xs[0] else min(start - a, start - b)
                assert (left + 59.0) % 9.0 < 0.4 or (left + 59.0) % 9.0 > 8.6, (left, a, b)  # a drawn dash's start
        else:
            assert x["type"] == "continuous" and x["sign"] == "P-2a" and len(x["dashes"]) >= 1
        by.setdefault(nearest, []).append(x)
    assert sorted(by) == painted and _either_side_of_the_zebra(by[CENTRE_OFF])
    assert summary["roads"]["osm-1"]["coverage"] > 0.9


def test_an_edge_line_beside_the_kerb_is_traced_and_the_kerb_is_not(tmp_path):
    _, lines, _, _ = _run(tmp_path, tree=False, kerb=True)
    seen = [x for x in lines if x["source"] == "orthophoto" and x.get("kind") != "stop_line"]
    offs = sorted(_offsets(x["line"]) for x in seen)
    # the edge line has pavement beyond its outer side, but asphalt right beside it and is far brighter than the
    # pavement; the kerb is bright too, but has the pavement right beside it. The other edge is grass
    assert _either_side_of_the_zebra([x for x in seen if abs(_offsets(x["line"]) + 5.6) < 0.2])
    assert not [o for o in offs if abs(o + 6.0) < 0.25], offs
    assert len(seen) == 8, offs  # with the two broken lines and the centre line, each on both sides of the zebra


def test_the_road_surface_is_the_carriageway_and_not_the_pavement(tmp_path):
    from archi.site import road_surface

    path = tmp_path / "o.jpg"
    info = _photo(path, tree=False, kerb=True)
    photo = lane_detect.Photo(path, info)
    found = road_surface.surface(photo, [ROAD, PATH], [], {})
    assert found["voted"]
    road = found["road"]
    rows = lambda a, b: slice(int((BBOX[3] - (N0 + a)) / PIXEL), int((BBOX[3] - (N0 + b)) / PIXEL))
    assert road[rows(5.5, -5.5)].mean() > 0.97  # the carriageway, paint and all
    assert road[rows(-6.5, -11.5)].mean() < 0.03  # the pavement: paving slabs, with the footway on it
    assert road[rows(13.0, 7.0)].mean() < 0.01  # the grass


def test_painted_arrows_are_read_with_their_type_and_direction_of_travel(tmp_path):
    _, _, _, summary = _run(tmp_path, tree=False, arrows=True)
    found = sorted(summary["symbols"], key=lambda a: a["centre"][0])
    assert [a["type"] for a in found] == ["straight", "left"]
    straight, left = found
    assert straight["bearing_deg"] == pytest.approx(90.0, abs=3.0) and straight["forward"] is True
    assert left["bearing_deg"] == pytest.approx(270.0, abs=3.0) and left["forward"] is False
    assert straight["road"] == "osm-1" and left["road"] == "osm-1"
    for a, (code, (tail, direction)) in zip(found, ARROWS.items()):  # each where it is painted, in its own shape
        painted, laid = _arrow(code, tail, direction), shapely.Polygon(a["outline"])
        assert a["sign"] == code and laid.intersection(painted).area > 0.8 * laid.union(painted).area
        assert a["length_m"] == pytest.approx(painted.bounds[2] - painted.bounds[0], abs=0.01)
        assert a["area_m2"] == pytest.approx(painted.area, abs=0.01)
        assert a["centre"] == pytest.approx((np.add(tail, np.multiply(direction, a["length_m"] / 2))).tolist(), abs=0.15)


def test_the_direction_field_gives_every_traced_line_what_travels_on_its_sides(tmp_path):
    _, lines, _, summary = _run(tmp_path, tree=False, arrows=True)
    assert summary["flow"]["travel_known"] > 0.7 and summary["flow"]["coherent"] > 0.7
    seen = [x for x in lines if x["source"] == "orthophoto" and x.get("kind") != "stop_line"]
    assert len(seen) == 6
    for x in seen:
        off = _offsets(x["line"])
        east = x["line"][-1][0] > x["line"][0][0]  # the line's own course runs east
        if abs(off - CENTRE_OFF) < 0.2:  # eastbound traffic south of the centre line, westbound north of it:
            assert x["flow"]["role"] == "centre"  # the lane on the line's right runs with it, whichever way it is drawn
            assert x["flow"]["right"] == "with" and x["flow"]["left"] == "against"
        else:  # a line between two lanes going the same way, as the right-hand rule and the arrows say
            assert x["flow"]["role"] == "lane", (off, x["flow"])
            assert x["flow"]["left"] == x["flow"]["right"] == (("with" if east else "against") if off < 0
                                                               else ("against" if east else "with"))
    _, lines, _, _ = _run(tmp_path, tree=False, kerb=True)
    edge = [x for x in lines if x["source"] == "orthophoto" and abs(_offsets(x["line"]) + 5.6) < 0.2]
    assert len(edge) == 2 and {x["flow"]["role"] for x in edge} == {"edge"}  # the pavement on one side, eastbound on
    # the other, before the zebra and after it


ARC_R, ARC_X = 40.0, 30.0  # a bend of radius 40 m, centred 40 m south of N0, spanning 30 m either side of E0


def _arc(offset, x0=-ARC_X, x1=ARC_X, n=80):
    """Points along the bend at this offset from its centre line (positive outwards, north)."""
    a0, a1 = np.arcsin(x0 / ARC_R), np.arcsin(x1 / ARC_R)
    a = np.linspace(a0, a1, n)
    r = ARC_R + offset
    return np.column_stack([E0 + r * np.sin(a), N0 - ARC_R + r * np.cos(a)])


def _bend_photo(path):
    """A road on a bend: continuous edge lines, and a broken centre line of 3 m dashes 12 m apart along it, so
    that a chord across a gap misses the bend by 0.45 m."""
    img = Image.new("RGB", (W, H), (112, 145, 92))
    d = ImageDraw.Draw(img)
    paint = (236, 236, 232)
    ring = np.vstack([_arc(3.5), _arc(-3.5)[::-1]])
    d.polygon([_px(*p) for p in ring], fill=(104, 104, 110))
    for off in (3.0, -3.0):
        d.polygon([_px(*p) for p in np.vstack([_arc(off + 0.075), _arc(off - 0.075)[::-1]])], fill=paint)
    s = 0.0
    while s + 3.0 < 2 * ARC_X - 2:  # dashes by their chord positions along x, near enough on this radius
        x0 = -ARC_X + 1.0 + s
        d.polygon([_px(*p) for p in np.vstack([_arc(0.075, x0, x0 + 3.0, 12), _arc(-0.075, x0, x0 + 3.0, 12)[::-1]])],
                  fill=paint)
        s += 15.0
    img.save(path, quality=95)
    return {"bbox": BBOX, "pixel_m": PIXEL, "year": 2025}


def test_a_broken_line_on_a_bend_is_bridged_along_the_bend_not_the_chord(tmp_path):
    path = tmp_path / "o.jpg"
    info = _bend_photo(path)
    road = {"id": "osm-1", "level": "road", "kind": "secondary", "width_m": 7.0, "oneway": False,
            "line": np.round(_arc(0.0, n=20), 3).tolist()}
    report = lane_detect.detect(path, info, [road], [])
    lines, _, _ = lane_detect.combine(report, [road], [], [])
    centre = [x for x in lines if x.get("traced") and any(g > 10.0 for g in x["gaps_m"])]
    assert len(centre) == 1, [(x["strokes"], x["gaps_m"]) for x in lines]
    assert centre[0]["strokes"] >= 3 and centre[0]["flow"]["role"] == "centre"
    pts = np.asarray(centre[0]["line"])
    r = np.hypot(pts[:, 0] - E0, pts[:, 1] - (N0 - ARC_R))
    assert np.abs(r - ARC_R).max() < 0.15, np.abs(r - ARC_R).max()  # a chord would stray 0.45 m inside the bend
    for off in (3.0, -3.0):  # the edge lines are read too, each on the bend
        edge = [x for x in lines if x.get("traced") and x["painted_m"] > 50
                and abs(np.hypot(x["line"][0][0] - E0, x["line"][0][1] - (N0 - ARC_R)) - (ARC_R + off)) < 0.3]
        assert len(edge) == 1 and edge[0]["flow"]["role"] == "edge"


def test_zebra_crossing_is_found(tmp_path):
    _, _, crossings, _ = _run(tmp_path, tree=False)
    seen = [c for c in crossings if c["source"] == "orthophoto"]
    assert len(seen) == 1 and seen[0]["kind"] == "zebra" and len(seen[0]["stripes"]) == 12
    assert seen[0]["centre"][0] == pytest.approx(E0 + 22.0, abs=0.6)
    assert seen[0]["length_m"] == pytest.approx(4.0, abs=0.3)
    for ring in seen[0]["stripes"]:  # each stripe runs along the road, 0.5 m wide, from +20 to +24
        xs, ys = [p[0] - E0 for p in ring], [p[1] - N0 for p in ring]
        assert min(xs) == pytest.approx(20.0, abs=0.3) and max(xs) == pytest.approx(24.0, abs=0.3)
        assert max(ys) - min(ys) == pytest.approx(0.5, abs=0.15)


def test_a_slanting_zebra_and_a_stop_line_are_read_where_they_are_painted(tmp_path):
    _, lines, crossings, _ = _run(tmp_path, tree=False, skew=25.0, stop=True)
    seen = [c for c in crossings if c["source"] == "orthophoto"]
    assert len(seen) == 1 and seen[0]["traced"] and len(seen[0]["stripes"]) == 12
    z = seen[0]
    assert z["centre"][0] == pytest.approx(E0 + 22.0, abs=0.5) and z["centre"][1] == pytest.approx(N0, abs=0.5)
    assert z["length_m"] == pytest.approx(4.0, abs=0.3) and z["width_m"] == pytest.approx(11.5, abs=0.5)
    bearing = np.degrees(np.arctan2(z["axis"][0], z["axis"][1])) % 180.0  # the stripes' own course
    assert bearing == pytest.approx(90.0 - 25.0, abs=3.0)
    for ring in z["stripes"]:  # each stripe its own slanting rectangle, 0.5 m wide and 4 m long
        r = np.asarray(ring[:4])
        sides = np.linalg.norm(np.diff(np.vstack([r, r[:1]]), axis=0), axis=1)
        assert sorted(sides)[0] == pytest.approx(0.5, abs=0.15) and sorted(sides)[-1] == pytest.approx(4.0, abs=0.3)
    stops = [x for x in lines if x.get("kind") == "stop_line"]
    assert len(stops) == 1 and stops[0]["traced"] and stops[0]["road"] == "osm-1"
    (ax, ay), (bx, by) = stops[0]["line"]
    assert abs(ax - bx) < 0.3 and ax == pytest.approx(E0 + 11.75, abs=0.3)  # across the road, where it is painted
    assert min(ay, by) == pytest.approx(N0 - 6.0, abs=0.4) and max(ay, by) == pytest.approx(N0 + CENTRE_OFF, abs=0.4)
    d0, d1 = stops[0]["span_m"]  # offsets from the road's line, left positive: the whole southern half
    assert d0 == pytest.approx(-6.0, abs=0.4) and d1 == pytest.approx(CENTRE_OFF, abs=0.4)


def test_a_tree_over_the_lines_does_not_break_them(tmp_path):
    calc, lines, _, summary = _run(tmp_path, tree=True)
    assert summary["roads"]["osm-1"]["photo"] is True
    centre = [x for x in lines if abs(_offsets(x["line"]) - CENTRE_OFF) < 0.1 and x["road"] == "osm-1"]
    # the strokes either side of the crown are chained across it (a 10 m gap), and what the crown hides is no gap in
    # a continuous line, so it runs under the tree
    assert all(x["traced"] and x["type"] == "continuous" for x in centre) and _either_side_of_the_zebra(centre)
    assert not [x for x in lines if x["source"] == "osm"]


def test_a_road_the_photo_barely_shows_keeps_the_calculated_lines(tmp_path):
    path = tmp_path / "o.jpg"
    info = _photo(path, tree=False)
    img = Image.open(path)
    ImageDraw.Draw(img).rectangle([*_px(E0 - 60, N0 + 6), *_px(E0 + 60, N0 - 2.5)], fill=(54, 104, 48))  # a canopy
    img.save(path, quality=95)
    calc, _ = lanes.build([ROAD], {"osm-1": {"osm_way": 1, "tags": TAGS}}, [])
    report = lane_detect.detect(path, info, [ROAD], [])
    lines, _, summary = lane_detect.combine(report, [ROAD], calc, [])
    assert summary["roads"]["osm-1"]["photo"] is False
    assert all(c in lines for c in calc)  # and what the photo still shows is traced beside them
    assert [x for x in lines if x.get("traced")]


def test_coarse_photos_find_no_lane_lines_and_very_coarse_ones_nothing(tmp_path):
    _, lines, crossings, summary = _run(tmp_path, tree=False, pixel_info={"pixel_m": 0.2})
    assert summary["mode"] == "bars" and all(x["guessed"] for x in lines)  # the calculated lines stay
    assert [c["kind"] for c in crossings if c["source"] == "orthophoto"] == ["zebra"]
    _, lines, crossings, summary = _run(tmp_path, tree=False, pixel_info={"pixel_m": 0.5})
    assert summary["mode"] == "none" and all(x["guessed"] for x in lines)


def test_a_crossing_survives_on_a_road_whose_length_is_not_a_whole_number_of_steps(tmp_path):
    """The centre line is sampled at length / (n - 1), which equals STEP_M only when the length divides by it.
    A window one step wide then caught a single sample, and every crossing and stop line the photo found was
    dropped on the way into lanes.json."""
    odd = dict(ROAD, line=[[E0 - 60, N0], [E0 + 59.37, N0]])  # 119.37 m: 477.48 steps of 0.25 m
    path = tmp_path / "o.jpg"
    info = _photo(path, tree=False)
    report = lane_detect.detect(path, info, [odd], [])
    assert len(report["roads"]["osm-1"]["crossings"]) == 1  # the photo sees it either way
    _, crossings, _ = lane_detect.combine(report, [odd], [], [])
    assert [c["kind"] for c in crossings] == ["zebra"]  # and it reaches the model
    assert len(crossings[0]["stripes"]) == 12


def test_a_zebra_across_the_split_between_two_ways_is_still_one_zebra(tmp_path):
    """OSM splits a street at the crossing node, which puts half the zebra on each piece."""
    path = tmp_path / "o.jpg"
    info = _photo(path, tree=False)  # the zebra's centre is at x = +22
    west = dict(ROAD, id="osm-w", line=[[E0 - 60, N0], [E0 + 22, N0]])
    east = dict(ROAD, id="osm-e", line=[[E0 + 60, N0], [E0 + 22, N0]])  # drawn the other way round
    assert [[w["id"] for w, _ in c] for c in lane_detect.chains([west, east])] == [["osm-w", "osm-e"]]
    assert [rev for c in lane_detect.chains([west, east]) for _, rev in c] == [False, True]
    report = lane_detect.detect(path, info, [west, east], [])
    found = [(rid, z) for rid, r in report["roads"].items() for z in r["crossings"]]
    assert len(found) == 1 and found[0][1]["kind"] == "zebra" and len(found[0][1]["stripes"]) == 12
    _, crossings, _ = lane_detect.combine(report, [west, east], [], [])
    assert len(crossings) == 1 and crossings[0]["centre"][0] == pytest.approx(E0 + 22.0, abs=0.6)
    # the continuous centre line is traced once, up to the zebra and on from it, in the paint's own course
    assert _either_side_of_the_zebra([x for x in report["traced"] if abs(_offsets(x["line"]) - CENTRE_OFF) < 0.1])


def test_streets_are_not_chained_through_a_junction_or_round_a_corner():
    a = dict(ROAD, id="a", line=[[E0 - 60, N0], [E0, N0]])
    b = dict(ROAD, id="b", line=[[E0, N0], [E0 + 60, N0]])
    side = dict(ROAD, id="s", line=[[E0, N0], [E0, N0 + 60]])
    assert sorted(len(c) for c in lane_detect.chains([a, b, side])) == [1, 1, 1]  # three meet: a junction
    bend = dict(ROAD, id="c", line=[[E0, N0], [E0 + 40, N0 + 40]])  # 45 degrees: a different street
    assert sorted(len(c) for c in lane_detect.chains([a, bend])) == [1, 1]
    assert [len(c) for c in lane_detect.chains([a, b])] == [2]


def test_a_crossing_a_coarse_photo_shows_on_a_service_road_needs_osm_to_agree(tmp_path):
    path = tmp_path / "o.jpg"
    info = {**_photo(path, tree=False), "pixel_m": 0.2}
    yard = dict(ROAD, id="osm-y", kind="service")
    report = lane_detect.detect(path, info, [yard], [])
    assert report["mode"] == "bars" and report["roads"]["osm-y"]["crossings"]  # seen
    _, alone, _ = lane_detect.combine(report, [yard], [], [])
    assert alone == []  # parking bays look just like this
    agreed = lanes.zebra(yard, E0 + 25.0, N0, "node-7", "zebra")
    _, both, _ = lane_detect.combine(report, [yard], [], [agreed])
    assert len(both) == 1 and both[0]["source"] == "orthophoto"  # the photo's, where OSM has one beside it
    # the next fetch, with Overpass down: the file still knows the place OpenStreetMap had a crossing at
    _, crossings, points = lanes.remembered({"crossings": both, "crossing_points": [[E0 + 25.0, N0]]})
    assert crossings == []
    known = lane_detect.detect(path, info, [yard], [], crossings=points)
    _, again, _ = lane_detect.combine(known, [yard], [], crossings)
    assert again == both
    bare = {**known, "roads": {"osm-y": {**known["roads"]["osm-y"], "crossings": []}}}
    assert lane_detect.combine(bare, [yard], [], crossings)[1] == []  # and no more than that: what the photo no
    # longer shows is not drawn


def test_a_fine_photo_reads_a_zebra_and_a_stop_line_on_a_service_road_by_itself(tmp_path):
    """The stripes stand a metre apart and end in line across the whole road, as no parking bay does, and the line is
    half a metre wide, as none of a bay's is. The way out of a car park has a stop line as often as a street."""
    path = tmp_path / "o.jpg"
    info = _photo(path, tree=False, stop=True)
    yard = dict(ROAD, id="osm-y", kind="service")
    report = lane_detect.detect(path, info, [yard], [])
    lines, (z,), _ = lane_detect.combine(report, [yard], [], [])
    assert z["traced"] and z["road"] == "osm-y" and len(z["stripes"]) == 12
    assert [(x["sign"], x["road"]) for x in lines if x.get("kind") == "stop_line"] == [("P-12", "osm-y")]


def _seen(*crossings, stops=(), bare=()):
    """A report of a photo read as a whole that shows these crossings and stop lines and nothing else; `bare` are the
    places where it shows plain ground."""
    class Look:
        def bare(self, hull):
            return any(hull.intersects(shapely.Point(p)) for p in bare)

    return {"mode": "all", "pixel_m": 0.05, "year": 2025, "roads": {}, "traced": [], "look": Look(),
            "traced_crossings": list(crossings), "traced_stops": list(stops)}


def _squares(e):
    """A cycle crossing 3 m wide: two rows of squares across the road, about x = e."""
    rings = [shapely.box(E0 + x - 0.25, N0 + y, E0 + x + 0.25, N0 + y + 0.5) for x in (e - 1.25, e + 1.25)
             for y in np.arange(-6.0, 6.0)]
    return {"id": "cycle-trace-0", "road": "osm-1", "kind": "cycle", "sign": "P-11", "centre": [E0 + e, N0],
            "stripes": [np.array(g.exterior.coords).tolist() for g in rings], "source": "orthophoto", "traced": True}


def test_a_cycle_crossing_leaves_the_zebra_beside_it_and_takes_the_place_of_one_it_lies_on():
    osm = lanes.zebra(ROAD, E0 + 20.0, N0, "node-1", "zebra")  # calculated; the photo hides it
    beside, on = _squares(24.0), _squares(20.5)
    assert {c["id"] for c in lane_detect.combine(_seen(beside), [ROAD], [], [osm])[1]} == {osm["id"], beside["id"]}
    assert lane_detect.combine(_seen(on), [ROAD], [], [osm])[1] == [on]
    zebra = {**osm, "id": "crossing-trace-0", "source": "orthophoto", "traced": True}  # a zebra the photo shows does
    assert lane_detect.combine(_seen(zebra), [ROAD], [], [osm])[1] == [zebra]


def test_a_mapped_zebra_goes_where_the_photo_shows_plain_ground_and_stays_where_it_is_hidden():
    here, there = (lanes.zebra(ROAD, E0 + x, N0, f"node-{x}", "zebra") for x in (-20, 20))
    _, crossings, summary = lane_detect.combine(_seen(bare=[(E0 - 20.0, N0)]), [ROAD], [], [here, there])
    assert crossings == [there] and summary["no_zebra"] == [{"id": here["id"], "centre": here["centre"]}]


def test_a_stop_line_counts_on_any_road():
    """Solid or made of blocks, on the way out of a car park too, and with no road the map has beside it."""
    yard = dict(ROAD, id="osm-y", kind="service")
    bar = {"id": "stop-trace-0", "road": "osm-y", "kind": "stop_line", "sign": "P-12", "type": "continuous",
           "line": [[E0, N0 - 5], [E0, N0]]}
    row = {**bar, "id": "stop-row-0", "sign": "P-13", "type": "dashed",
           "shape": [[[[E0, N0], [E0 + 0.7, N0 + 0.25], [E0, N0 + 0.5], [E0, N0]]]]}
    lost = {**row, "id": "stop-row-1", "road": None}
    lines, _, _ = lane_detect.combine(_seen(stops=[bar, row, lost, {**bar, "id": "b", "road": "osm-1"}]), [yard, ROAD],
                                      [], [])
    assert [x["id"] for x in lines] == ["stop-trace-0", "stop-row-0", "stop-row-1", "b"]


def test_a_window_one_step_wide_still_gives_a_line():
    frame = lane_detect._frame(np.array([[E0, N0], [E0 + 101.3, N0]]))
    assert frame["s"][1] - frame["s"][0] != pytest.approx(lane_detect.STEP_M, abs=1e-9)
    pts = lane_detect._along(frame, 50.0, 50.0 + lane_detect.STEP_M, 0.0)
    assert pts is not None and len(pts) >= 2
    assert pts[0][0] == pytest.approx(E0 + 50.0, abs=0.01)  # the ends are interpolated, not snapped
    assert pts[-1][0] == pytest.approx(E0 + 50.25, abs=0.01)


def test_paint_at_one_offset_is_a_line_only_when_it_is_regular_or_nearly_whole():
    """A queue of light-coloured cars or a tram rail leaves paint-bright pixels in a few scattered pieces at
    one offset. A broken line is regular; a continuous line covers nearly the whole road."""
    dashes = [(0, 6), (18, 24), (36, 42), (54, 60)]  # 3 m painted, 6 m bare, in 0.5 m cells
    runs = [(a, b) for a, b in dashes]
    gaps = [b0 - a1 for (_, a1), (b0, _) in zip(runs[:-1], runs[1:])]
    assert lane_detect._kind(runs, gaps, 0.33) == "dashed"
    assert lane_detect._kind([(0, 190)], [], 0.95) == "continuous"
    scattered = [(0, 4), (120, 126), (300, 303)]  # three pieces, gaps of 58 m and 87 m
    s_gaps = [b0 - a1 for (_, a1), (b0, _) in zip(scattered[:-1], scattered[1:])]
    assert lane_detect._kind(scattered, s_gaps, 0.4) is None


def test_nothing_is_read_where_a_coarser_photo_fills_in(tmp_path):
    """The fine photo ends at x = E0 + 5; beyond it the picture is a coarse one stretched, and what looks like paint
    there is no evidence. A road the fine photo hardly reaches keeps its calculated lines."""
    from archi.site import lane_trace

    path = tmp_path / "o.jpg"
    info = {**_photo(path, tree=False), "coarse": [[E0 + 5.0, BBOX[1], BBOX[2], BBOX[3]]]}
    read = lane_trace.read_paint(lane_detect.Photo(path, info), [ROAD], [])
    assert read["lines"] and max(p[0] for x in read["lines"] for p in x["line"]) < E0 + 5.5 and not read["zebras"]
    most = {"coarse": [[E0 - 40.0, BBOX[1], BBOX[2], BBOX[3]]]}
    calc, lines, crossings, summary = _run(tmp_path, tree=False, pixel_info=most)
    assert summary["roads"]["osm-1"]["photo"] is False and {c["id"] for c in calc} <= {x["id"] for x in lines}
    assert max(p[0] for x in lines if x["source"] == "orthophoto" for p in x["line"]) < E0 - 39.5


def _fetched(tmp_path, monkeypatch):
    """A job with the drawn photo, and a fetch of its lanes that does not go online: () -> (lanes.json, sources,
    warnings)."""
    import json

    from archi.config import ArchiError, Deadline
    from archi.site import geo, services
    from archi.site.tools import ORTHOPHOTO_FILE, ORTHOPHOTO_INFO, _fetch_lanes

    def offline(*args, **kwargs):
        raise ArchiError("offline")

    gis = tmp_path / "00-gis"
    gis.mkdir()
    info = _photo(gis / ORTHOPHOTO_FILE, tree=False)
    (gis / ORTHOPHOTO_INFO).write_text(json.dumps({**info, "size_px": [W, H]}), encoding="utf-8")
    e = np.array([E0 - 70, E0 + 70])
    lat, lon = geo.from_2180(e, np.array([N0, N0]))
    elements = [{"type": "way", "id": 1, "tags": {"highway": "secondary", **TAGS},
                 "geometry": [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon)]}]
    monkeypatch.setattr(lanes, "fetch", lambda area, dl: elements)
    monkeypatch.setattr(services, "_request", offline)

    def fetch():
        sources, warnings = {}, []
        _fetch_lanes(tuple(BBOX), [ROAD], [], gis, Deadline(600, "x"), sources, warnings, "now")
        return json.loads((gis / "lanes.json").read_text(encoding="utf-8")), sources, warnings

    return gis, fetch


def test_fetch_reads_the_photo_and_keeps_edits(tmp_path, monkeypatch):
    import json

    gis, fetch = _fetched(tmp_path, monkeypatch)
    data, sources, warnings = fetch()
    assert data["orthophoto"]["mode"] == "all" and data["orthophoto"]["roads"]["osm-1"]["photo"] is True
    assert {x["source"] for x in data["lines"]} == {"orthophoto"}  # the photo shows the whole road
    assert sources["lanes_orthophoto"]["year"] == 2025 and any("2025" in w for w in warnings)
    # a person corrects one line; a new fetch keeps it
    edited = data["lines"][1]
    edited.update(type="continuous", edited=True)
    (gis / "lanes.json").write_text(json.dumps(data), encoding="utf-8")
    again, _, _ = fetch()
    assert [x for x in again["lines"] if x["id"] == edited["id"]] == [edited]


def test_fetch_draws_a_solid_line_the_chaining_left_in_two_in_one(tmp_path, monkeypatch):
    from shapely.geometry import LineString
    from shapely.ops import substring, unary_union

    from archi.site import lane_trace

    chained = lane_trace._lines_of

    def part(x, a, b):
        line = [[round(v, 3) for v in p] for p in substring(LineString(x["line"]), a, b).coords]
        return {**x, "line": line, "length_m": b - a, "painted_m": b - a, "dashes": [[0.0, b - a]]}

    def in_two(*given):
        return [y for x in chained(*given) for y in ([part(x, 0.0, 30.0), part(x, 32.0, x["length_m"])]
                                                     if x["type"] == "continuous" and x["length_m"] > 60.0 else [x])]

    monkeypatch.setattr(lane_trace, "_lines_of", in_two)
    data, _, _ = _fetched(tmp_path, monkeypatch)[1]()
    centre = [LineString(x["line"]) for x in data["lines"] if abs(_offsets(x["line"]) - CENTRE_OFF) < 0.1]
    assert len(centre) == 3  # two before the zebra, one behind it
    whole = LineString([(E0 - 58.0, N0 + CENTRE_OFF), (E0 + 18.0, N0 + CENTRE_OFF)])
    assert whole.difference(unary_union(centre).buffer(0.1)).length < 0.1


def test_fetch_draws_a_double_line_as_two(tmp_path, monkeypatch):
    from archi.site.tools import ORTHOPHOTO_FILE

    gis, fetch = _fetched(tmp_path, monkeypatch)
    before, _, _ = fetch()
    rgb = np.asarray(Image.open(gis / ORTHOPHOTO_FILE).convert("RGB")).astype(np.float64)
    north = N0 + 25.0 - (np.arange(H) + 0.5) * PIXEL - (N0 + CENTRE_OFF)
    share = sum(_softened(north - m, 0.12) for m in (0.12, -0.12))[:, None, None]  # in place of the centre line
    rows, beside_the_zebra = np.abs(north) < 0.8, np.r_[0:round(79.9 / PIXEL), round(84.1 / PIXEL):W]
    rgb[np.ix_(rows, beside_the_zebra)] = (104, 104, 110) * (1 - share[rows]) + np.array([236, 236, 232]) * share[rows]
    Image.fromarray(rgb.astype(np.uint8)).save(gis / ORTHOPHOTO_FILE, quality=95)
    after, _, _ = fetch()
    two = [x for x in after["lines"] if abs(_offsets(x["line"]) - CENTRE_OFF) < 0.3]
    assert {x["sign"] for x in two} == {"P-4"} and {x["type"] for x in two} == {"continuous"}
    for side in (0.12, -0.12):
        half = [x for x in two if abs(_offsets(x["line"]) - CENTRE_OFF - side) < 0.03]
        assert len(half) == 2 and sum(x["painted_m"] for x in half) == pytest.approx(115.0, abs=2.5)  # beside the zebra
    assert len({x["id"] for x in after["lines"]}) == len(after["lines"]) and len(two) == 4
    others = [sum(abs(_offsets(x["line"]) - CENTRE_OFF) > 0.3 for x in data["lines"]) for data in (before, after)]
    assert others[0] == others[1] > 2


def _softened(off, width, blur=0.08):
    """How much of a line of this width a photo shows this far from its middle."""
    from scipy.special import erf

    return 0.5 * (erf((off + width / 2) / (blur * 2 ** 0.5)) - erf((off - width / 2) / (blur * 2 ** 0.5)))


def test_fetch_writes_the_hatched_areas_and_keeps_one_a_person_corrected(tmp_path, monkeypatch):
    import json

    from archi.site import hatched

    def area(name, e):
        ring = [[E0 + e, N0], [E0 + e + 6, N0 - 1], [E0 + e + 6, N0 + 1], [E0 + e, N0]]
        return {"id": name, "type": "hatching", "sign": "P-21a", "outline": [[ring]], "shape": [[ring]], "stripes": 5}

    monkeypatch.setattr(hatched, "find", lambda *a, **k: [area("hatching-0", 20.0), area("hatching-1", 40.0)])
    gis, fetch = _fetched(tmp_path, monkeypatch)
    data, _, _ = fetch()
    assert data["hatching"] == [area("hatching-0", 20.0), area("hatching-1", 40.0)]
    data["hatching"][0].update(stripes=9, edited=True)
    (gis / "lanes.json").write_text(json.dumps(data), encoding="utf-8")
    again, _, _ = fetch()
    assert [(h["id"], h["stripes"]) for h in again["hatching"]] == [("hatching-0", 9), ("hatching-1", 5)]


def test_fetch_goes_on_without_overpass(tmp_path, monkeypatch):
    """The paint on the photo needs no lane tags; a road the photo hides has its lines from the tags of an earlier
    fetch, or none. Without a photo that shows paint there is nothing to go on."""
    import json

    from archi.config import ArchiError

    def down(area, dl):
        raise ArchiError("Overpass is busy")

    gis, fetch = _fetched(tmp_path, monkeypatch)
    answers = lanes.fetch
    monkeypatch.setattr(lanes, "fetch", down)
    data, sources, warnings = fetch()
    assert data["lines"] and {x["source"] for x in data["lines"]} == {"orthophoto"} and data["ways"] == {}
    assert "lanes" not in sources and "lanes_orthophoto" in sources
    assert any("painted on the orthophoto" in w for w in warnings) and not any("has lane tags" in w for w in warnings)

    monkeypatch.setattr(lanes, "fetch", answers)
    whole, _, _ = fetch()
    monkeypatch.setattr(lanes, "fetch", down)
    again, _, warnings = fetch()
    assert again["ways"] == whole["ways"] != {} and again["lines"] == whole["lines"]
    assert any("tags are those of the last fetch" in w for w in warnings)

    (gis / "lanes.json").unlink()
    info = json.loads((gis / "orthophoto.json").read_text(encoding="utf-8"))
    (gis / "orthophoto.json").write_text(json.dumps({**info, "pixel_m": 0.25}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):  # nothing is written
        fetch()


def test_fetch_leaves_out_what_the_check_rejects_and_says_so(tmp_path, monkeypatch):
    import json

    from archi.site import lane_check

    gis, fetch = _fetched(tmp_path, monkeypatch)
    before, sources, warnings = fetch()  # the base map does not answer, but every line is plainly paint
    assert before["orthophoto"]["checked"] == {"left_out": [], "survey": None, "years": None}
    assert "lanes_check" not in sources and not any("could not be checked" in w for w in warnings)
    with monkeypatch.context() as m:  # were they edges by their looks, somebody should have been asked
        m.setattr(lane_check, "on_even_ground", lambda bits, rgb, bbox: lane_check.Look(
            even=np.zeros(len(bits), dtype=bool), apart=np.ones(len(bits)), above=np.zeros(len(bits)),
            colour=np.zeros((len(bits), 3)), width=np.zeros(len(bits))))
        m.setattr(lane_check, "regular", lambda lines, bits: np.zeros(len(bits), dtype=bool))
        doubted, sources, warnings = fetch()
    assert doubted["orthophoto"]["checked"] == {"left_out": [], "survey": None, "years": []}
    assert doubted["lines"] == before["lines"] and "lanes_check" not in sources
    assert any("could not be checked" in w for w in warnings)
    ids = [x["id"] for x in before["lines"] if x.get("traced")]
    whole = lane_check.check

    def strict(path, info, lines, roads, deadline):
        found = whole(path, info, lines, roads, deadline)
        gone = found["lines"].pop(1)
        return {**found, "survey": "areas", "years": [2023, 2021], "left_out": [{**gone, "why": "survey"}]}

    monkeypatch.setattr(lane_check, "check", strict)
    after, sources, warnings = fetch()
    left = [x["id"] for x in after["lines"] if x.get("traced")]
    assert len(ids) > 2 and set(ids) - set(left) == {"trace-1"} and set(left) < set(ids)  # the others keep their ids
    gone = after["orthophoto"]["checked"]["left_out"]
    assert [x["line"] for x in gone] == [x["line"] for x in before["lines"] if x["id"] == "trace-1"]
    assert sources["lanes_check"]["survey"] == "areas" and sources["lanes_check"]["years"] == [2023, 2021]
    told = [w for w in warnings if "left out" in w]
    assert len(told) == 1 and f"{round(gone[0]['length_m'])} m lies on a kerb" in told[0]
    # a person puts it back, as the note in the file says, and it stays
    after["lines"].append({**gone[0], "edited": True})
    (gis / "lanes.json").write_text(json.dumps(after), encoding="utf-8")
    again, _, _ = fetch()
    assert sorted(x["id"] for x in again["lines"] if x.get("traced")) == sorted(ids)
