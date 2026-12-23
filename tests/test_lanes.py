"""Lane lines and zebra crossings from OpenStreetMap lane tags, offline."""

from __future__ import annotations

import json

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from archi.config import ArchiError, Deadline
from archi.site import geo, lanes
from fixtures.make_site import E0, N0


def _road(rid="osm-1", width=14.0, oneway=False, x=(-60.0, 60.0)):
    return {"id": rid, "level": "road", "kind": "secondary", "width_m": width, "oneway": oneway,
            "line": [[E0 + x[0], N0], [E0 + x[1], N0]]}


def test_four_lanes_two_each_way_give_three_lines():
    out = lanes.lane_lines(_road(), {"lanes": "4", "lanes:forward": "2", "lanes:backward": "2"})
    assert [x["type"] for x in out] == ["dashed", "continuous", "dashed"]
    ys = [np.mean([p[1] for p in x["line"]]) - N0 for x in out]
    assert ys == pytest.approx([-3.5, 0.0, 3.5], abs=1e-6)  # evenly across 14 m: 4 lanes of 3.5 m
    assert all(x["source"] == "osm" and x["guessed"] is True for x in out)
    assert all(x["line"][0][0] == pytest.approx(E0 - 60) and x["line"][-1][0] == pytest.approx(E0 + 60) for x in out)


def test_one_way_lines_are_all_dashed_and_untagged_roads_have_none():
    out = lanes.lane_lines(_road(width=7.0, oneway=True), {"lanes": "2", "oneway": "yes"})
    assert [x["type"] for x in out] == ["dashed"]
    assert lanes.lane_lines(_road(), {"highway": "secondary"}) == []
    assert lanes.lane_lines(_road(width=4.0), {"lanes": "4"}) == []  # the tags and the width disagree


def test_turn_lane_line_runs_only_before_the_junction():
    tags = {"lanes": "3", "oneway": "yes", "turn:lanes": "left|through|through"}
    out = lanes.lane_lines(_road(width=10.5, oneway=True), tags)
    assert len(out) == 2
    short, full = sorted(out, key=lambda x: len(x["line"]))[0], max(out, key=lambda x: x["line"][-1][0] - x["line"][0][0])
    # the line beside the left turn lane runs the last 30 m of the way (it ends at its junction, at +60)
    lengths = sorted(abs(x["line"][-1][0] - x["line"][0][0]) for x in out)
    assert lengths == pytest.approx([lanes.TURN_RUN_M, 120.0], abs=1e-6)
    turn = next(x for x in out if abs(x["line"][-1][0] - x["line"][0][0]) < 100)
    assert turn["line"][-1][0] == pytest.approx(E0 + 60)


def test_zebra_crossing_is_a_band_of_stripes_along_the_road_from_kerb_to_kerb():
    road = _road()
    c = lanes.zebra(road, E0, N0 + 1.0, "node-1", "zebra")
    assert c["source"] == "osm" and c["guessed"] is True and c["length_m"] == 4.0
    assert len(c["stripes"]) == 14  # 0.5 m stripes and 0.5 m gaps across the 14 m carriageway
    for ring in c["stripes"]:
        poly = Polygon(ring)
        assert poly.is_valid and poly.area == pytest.approx(4.0 * 0.5, rel=1e-6)
        assert abs(poly.bounds[2] - poly.bounds[0] - 4.0) < 1e-6  # the stripe runs along the road (east-west)
        assert abs(poly.bounds[3] - poly.bounds[1] - 0.5) < 1e-6
    ys = sorted(Polygon(ring).bounds[1] for ring in c["stripes"])
    assert ys[0] == pytest.approx(N0 - 6.75) and ys[-1] == pytest.approx(N0 + 6.25)  # centred on the carriageway
    assert all(b - a == pytest.approx(1.0) for a, b in zip(ys, ys[1:]))


def _way(rid, a, b, kind="secondary", width=14.0):
    return {"id": rid, "level": "road", "kind": kind, "width_m": width, "oneway": False,
            "line": [[E0 + a[0], N0 + a[1]], [E0 + b[0], N0 + b[1]]]}


FOUR = {"lanes": "4", "lanes:forward": "2", "lanes:backward": "2"}


def _xs(line):
    return sorted(p[0] - E0 for p in line)


def test_lane_lines_stop_before_the_crossing_carriageway_at_a_crossroads():
    """OSM ways end at the junction's centre node, so untrimmed lines cross the whole box."""
    roads = [_way("a1", (-60, 0), (0, 0)), _way("a2", (0, 0), (60, 0)),
             _way("b1", (0, -60), (0, 0), width=10.0), _way("b2", (0, 0), (0, 60), width=10.0)]
    lines = [x for r in roads for x in lanes.lane_lines(r, FOUR)]
    assert all(_xs(x["line"])[-1] == pytest.approx(0.0) for x in lines if x["road"] == "a1")  # to the node
    out = lanes.trim(lines, [], roads)
    a1 = [x for x in out if x["road"] == "a1"]
    assert len(a1) == 3 and all(_xs(x["line"])[-1] == pytest.approx(-(10 / 2 + lanes.BOX_M)) for x in a1)
    b1 = [x for x in out if x["road"] == "b1"]
    assert all(max(p[1] - N0 for p in x["line"]) == pytest.approx(-(14 / 2 + lanes.BOX_M)) for x in b1)
    assert all(x["part_of"] == x["id"].rsplit("-t", 1)[0] and x["from_m"] == 0.0 for x in a1)


def test_a_main_road_keeps_its_lines_past_a_side_street_which_stops_at_its_edge():
    main = _way("a", (-60, 0), (60, 0))
    side = _way("b", (0, -60), (0, 0), kind="minor", width=6.0)
    lines = lanes.lane_lines(main, FOUR) + lanes.lane_lines(side, {"lanes": "2"})
    out = lanes.trim(lines, [], [main, side])
    assert [x["line"] for x in out if x["road"] == "a"] == [x["line"] for x in lines if x["road"] == "a"]
    b = [x for x in out if x["road"] == "b"]
    assert len(b) == 1 and max(p[1] - N0 for p in b[0]["line"]) == pytest.approx(-(14 / 2 + lanes.BOX_M))


def test_lines_break_for_a_zebra_and_run_to_the_junction_only_beyond_it():
    main = _way("a", (-60, 0), (60, 0))
    lines = lanes.lane_lines(main, FOUR)
    mid = lanes.zebra(main, E0 + 20, N0, "n1", "zebra")  # mid-block: a gap, nothing more
    out = lanes.trim(lines, [mid], [main])
    centre = sorted((x for x in out if x["offset_m"] == 0.0), key=lambda x: _xs(x["line"])[0])
    assert len(centre) == 2
    assert _xs(centre[0]["line"])[-1] == pytest.approx(20 - 2 - lanes.CROSSING_GAP_M)
    assert _xs(centre[1]["line"])[0] == pytest.approx(20 + 2 + lanes.CROSSING_GAP_M)
    assert centre[1]["from_m"] == pytest.approx(60 + 22.5)  # so its dashes keep the line's rhythm
    # before a junction: the lines stop at the zebra and nothing is drawn between it and the box
    roads = [_way("a1", (-60, 0), (0, 0)), _way("b1", (0, -60), (0, 0)), _way("b2", (0, 0), (0, 60))]
    lines = lanes.lane_lines(roads[0], FOUR)
    near = lanes.zebra(roads[0], E0 - 10, N0, "n2", "zebra")
    out = lanes.trim(lines, [near], roads)
    assert all(_xs(x["line"])[-1] == pytest.approx(-10 - 2 - lanes.CROSSING_GAP_M) for x in out)


def test_a_stop_line_cuts_the_lanes_it_spans_up_to_the_junction():
    roads = [_way("a1", (-60, 0), (0, 0)), _way("b1", (0, -60), (0, 0)), _way("b2", (0, 0), (0, 60))]
    lines = lanes.lane_lines(roads[0], FOUR)  # offsets -3.5, 0, 3.5; the approach is the right half, y < 0
    stop = {"id": "stop-a1", "road": "a1", "kind": "stop_line", "type": "continuous", "span_m": [-7.0, 0.0],
            "line": [[E0 - 14, N0 - 7], [E0 - 14, N0]], "source": "orthophoto", "guessed": False}
    out = lanes.trim(lines + [stop], [], roads)
    assert any(x.get("kind") == "stop_line" for x in out)  # the stop line itself is never cut
    ends = {x["offset_m"]: _xs(x["line"])[-1] for x in out if x.get("kind") != "stop_line"}
    assert ends[-3.5] == pytest.approx(-14) and ends[0.0] == pytest.approx(-14)
    assert ends[3.5] == pytest.approx(-(14 / 2 + lanes.BOX_M))  # the other direction runs on to the box


def _element_way(way_id, line_2180, tags):
    e, n = np.array([p[0] for p in line_2180]), np.array([p[1] for p in line_2180])
    lat, lon = geo.from_2180(e, n)
    return {"type": "way", "id": way_id, "tags": tags,
            "geometry": [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon)]}


def test_ways_are_matched_to_roads_and_built():
    road = _road()
    other = {**_road("osm-2"), "line": [[E0 - 60, N0 + 200], [E0 + 60, N0 + 200]]}
    elements = [_element_way(77, [(E0 - 70, N0 + 0.5), (E0 + 70, N0 + 0.5)],
                             {"highway": "secondary", "lanes": "4", "lanes:forward": "2", "surface": "asphalt"}),
                _element_way(78, [(E0 - 70, N0 + 400), (E0 + 70, N0 + 400)], {"highway": "primary", "lanes": "2"})]
    lat, lon = geo.from_2180(np.array([E0]), np.array([N0 + 1.0]))
    elements.append({"type": "node", "id": 5, "lat": float(lat[0]), "lon": float(lon[0]),
                     "tags": {"highway": "crossing", "crossing": "zebra"}})
    ways = lanes.match_ways(elements, [road, other])
    assert list(ways) == ["osm-1"] and ways["osm-1"]["osm_way"] == 77 and "surface" not in ways["osm-1"]["tags"]
    found, stripes = lanes.build([road, other], ways, lanes.crossings_of(elements))
    assert [x["type"] for x in found] == ["dashed", "continuous", "dashed"]
    assert len(stripes) == 1 and stripes[0]["road"] == "osm-1"


def test_people_cross_at_every_mapped_crossing_but_the_unmarked_ones():
    """Crossings with signals have a zebra as often as not, whatever OpenStreetMap calls them: the photo is asked."""
    def node(k, **tags):
        lat, lon = geo.from_2180(np.array([E0 + 10.0 * k]), np.array([N0]))
        return {"type": "node", "id": k, "lat": float(lat[0]), "lon": float(lon[0]),
                "tags": {key.replace("_", ":"): v for key, v in tags.items()}}

    elements = [node(0, highway="crossing", crossing="zebra"), node(1, highway="crossing", crossing="traffic_signals"),
                node(2, highway="crossing", crossing="unmarked"), node(3, highway="crossing"),
                node(4, highway="crossing", crossing="marked", crossing_markings="no"),
                node(5, highway="traffic_signals"), {**node(6, highway="crossing"), "type": "way"}]
    points = lanes.crossing_points(elements)
    assert [round((e - E0) / 10, 2) for e, _ in points] == [0, 1, 3] and points[0][1] == pytest.approx(N0, abs=0.01)
    # they are kept in lanes.json for a fetch that Overpass does not answer; an older file has only its crossings
    crossing = {"id": "crossing-n1", "source": "osm", "centre": [E0, N0]}
    seen = {"id": "crossing-trace-0", "source": "orthophoto", "centre": [E0 + 30, N0]}
    old = {"ways": {"osm-1": {}}, "crossings": [crossing, seen]}
    assert lanes.remembered({**old, "crossing_points": points}) == ({"osm-1": {}}, [crossing], points)
    assert lanes.remembered(old) == ({"osm-1": {}}, [crossing], [[E0, N0], [E0 + 30, N0]])
    assert lanes.remembered(None) == ({}, [], [])


def test_edits_survive_a_new_fetch():
    old = {"lines": [{"id": "lane-osm-1-2", "edited": True, "type": "dashed", "line": [[0, 0], [1, 1]]},
                     {"id": "lane-osm-1-1", "type": "dashed", "line": [[0, 0], [2, 2]]}],
           "crossings": []}
    new = [{"id": "lane-osm-1-2", "type": "continuous", "line": []}, {"id": "lane-osm-1-3", "type": "dashed", "line": []}]
    lines, _ = lanes.merge(old, new, [])
    assert [(x["id"], x["type"]) for x in lines] == [("lane-osm-1-2", "dashed"), ("lane-osm-1-3", "dashed")]


def test_a_busy_overpass_is_quoted_without_its_markup(monkeypatch):
    page = (b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN"\n "x.dtd">'
            b'<html><head><title>OSM3S Response</title></head><body><p>The data is made available under ODbL.</p>\n'
            b'<p><strong style="color:#FF0000">Error</strong>: runtime error: timeout. The server is probably too busy'
            b' to handle your request. </p></body></html>')
    monkeypatch.setattr(lanes.time, "sleep", lambda s: None)
    with pytest.raises(ArchiError) as told:
        lanes.fetch((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(60, "x"), post=lambda *a: page)
    assert "(Error : runtime error: timeout. The server is probably too busy to handle your request.)" in str(told.value)


def test_overpass_gives_up_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(lanes.time, "sleep", lambda s: None)
    calls = []

    def post(url, body, timeout, retries):
        calls.append(url)
        raise ArchiError("busy")

    with pytest.raises(ArchiError, match="Overpass"):
        lanes.fetch((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(60, "x"), post)
    assert len(calls) == lanes.ATTEMPTS * len(lanes.OVERPASS)
    ok = lambda url, body, t, r: json.dumps({"elements": [{"type": "node", "id": 1}]}).encode()  # noqa: E731
    assert lanes.fetch((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(60, "x"), ok) == [{"type": "node", "id": 1}]
    assert "out geom" in lanes.query((E0 - 50, N0 - 50, E0 + 50, N0 + 50))


# ----------------------------------------------------------------------------- outputs


def _lanes_job(jobs, name):
    from fixtures.make_site import write_site

    gis = write_site(jobs / name)
    line_a = [[E0 - 30, N0 - 12], [E0 + 30, N0 - 12]]
    line_b = [[E0 - 30, N0 - 8], [E0 + 30, N0 - 8]]
    zebra = lanes.zebra(_road(width=8.0), E0 + 10, N0 - 10, "node-9", "zebra")
    zebra["centre"][1] = N0 - 10
    for ring in zebra["stripes"]:  # the road of the test runs along y = N0; put the crossing on the lane lines
        for p in ring:
            p[1] -= 10.0
    (gis / "lanes.json").write_text(json.dumps({
        "lines": [{"id": "l1", "type": "dashed", "line": line_a, "source": "osm", "guessed": True},
                  {"id": "l2", "type": "continuous", "line": line_b, "source": "osm", "guessed": True}],
        "crossings": [zebra]}), encoding="utf-8")
    return name, gis


def test_markings_are_surfaces_on_a_layer_of_their_own_in_the_cad_files(jobs):
    from archi.site.tools import export_site_model

    name, _ = _lanes_job(jobs, "site-synthetic-lanes-0000")
    data = export_site_model(name, formats=["dxf", "obj", "ifc"]).data
    folder = jobs / name / "cad"
    # each kind of marking on its own layer, not one bucket
    assert {"MARKING_LINE_BROKEN", "MARKING_LINE_CONTINUOUS", "MARKING_CROSSING"} <= set(data["layers"]["model"])
    assert data["layers"]["plan"]["MARKING_LINE_BROKEN"] == 0.13
    obj = (folder / "site.obj").read_text(encoding="ascii")
    assert obj.count("g marking_continuous") == 1 and obj.count("g marking_crossing") == 1
    assert "g marking_dashed" in obj
    # paint is a surface now: the markings carry faces, not just vertices
    groups = obj.split("\ng ")
    painted = [g for g in groups if g.startswith("marking_")]
    assert painted and all(any(ln.startswith("f ") for ln in g.splitlines()) for g in painted)
    # 2 cm above the road, which here is the ground
    zs = [float(x.split()[3]) for x in obj.splitlines() if x.startswith("v ")]
    assert min(zs) > 0.0
    import ifcopenshell

    ifc = ifcopenshell.open(str(folder / "site.ifc"))
    assert {e.Name for e in ifc.by_type("IfcCivilElement")} >= {"Continuous lane lines", "Zebra and cycle crossings"}
    assert {e.ObjectType for e in ifc.by_type("IfcCivilElement")} >= {"RoadMarking"}


def test_a_broken_line_is_cut_into_dashes_each_the_width_of_real_paint(jobs):
    import numpy as np

    from archi.site import markings

    # a straight 60 m line, as _lanes_job draws it
    centre = np.column_stack([np.linspace(0.0, 60.0, 61), np.zeros(61), np.zeros(61)])
    runs = markings.dash_runs(centre)
    assert len(runs) > 1
    lengths = [float(np.hypot(*(r[-1, :2] - r[0, :2]))) for r in runs]
    assert all(abs(x - markings.DASH_M) < 1e-6 for x in lengths[:-1])  # the last one is cut by the end
    gaps = [float(runs[i + 1][0, 0] - runs[i][-1, 0]) for i in range(len(runs) - 1)]
    assert all(abs(g - markings.GAP_M) < 1e-6 for g in gaps)
    verts, faces = markings.ribbon(runs[0], markings.LINE_M)
    assert len(faces) == 2 * (len(runs[0]) - 1)
    assert abs(float(verts[:, 1].max() - verts[:, 1].min()) - markings.LINE_M) < 1e-9


def test_the_dashes_of_one_line_keep_their_rhythm_across_the_pieces_it_was_cut_into():
    """lane_detect cuts a line where the photo stopped showing it. Without a phase every piece starts its
    dashes afresh, so the pattern breaks at each join and the paint reads as scattered."""
    import numpy as np

    from archi.site import markings

    whole = np.column_stack([np.linspace(0.0, 60.0, 61), np.zeros(61), np.zeros(61)])
    full = [float(r[0, 0]) for r in markings.dash_runs(whole)]
    cut_at = 23.0
    first = whole[whole[:, 0] <= cut_at]
    second = whole[whole[:, 0] >= cut_at] - np.array([cut_at, 0.0, 0.0])
    pieced = ([float(r[0, 0]) for r in markings.dash_runs(first, phase=0.0)]
              + [float(r[0, 0]) + cut_at for r in markings.dash_runs(second, phase=cut_at)])
    period = markings.DASH_M + markings.GAP_M
    assert all(any(abs(a - b) < 1e-6 for b in full) for a in pieced)  # every dash falls where it would have
    assert all(abs((a - full[0]) % period) < 1e-6 for a in pieced)    # one rhythm, not two
    # and without the phase the second piece would start its own pattern
    naive = [float(r[0, 0]) + cut_at for r in markings.dash_runs(second)]
    assert not all(any(abs(a - b) < 1e-6 for b in full) for a in naive)


def _blocks_job(jobs, name):
    """A give-way line of triangles, a stop line of rectangles and a cycle crossing whose squares lean, all on the
    street along y = N0 - 10; (job, the painted shapes by layer)."""
    from fixtures.make_site import write_site

    gis = write_site(jobs / name)
    y = N0 - 13.0 + np.arange(7)
    triangles = [Polygon([(E0 - 30, v), (E0 - 29.3, v + 0.25), (E0 - 30, v + 0.5)]) for v in y]
    blocks = [Polygon([(E0 - 20, v), (E0 - 19.5, v), (E0 - 19.5, v + 0.75), (E0 - 20, v + 0.75)]) for v in y]
    squares = [Polygon([(E0 + x, v), (E0 + x + 0.5, v), (E0 + x + 0.7, v + 0.5), (E0 + x + 0.2, v + 0.5)])
               for x in (10.0, 12.5) for v in y]

    def rings(shapes):
        return [np.array(g.exterior.coords).tolist() for g in shapes]

    def line(lid, sign, x, shapes):
        return {"id": lid, "road": "r1", "type": "dashed", "kind": "stop_line", "sign": sign, "traced": True,
                "line": [[E0 + x, y[0]], [E0 + x, y[-1] + 0.5]], "source": "orthophoto", "guessed": False,
                "shape": [[r] for r in rings(shapes)]}

    (gis / "lanes.json").write_text(json.dumps({
        "lines": [line("stop-row-0", "P-13", -29.65, triangles), line("stop-row-1", "P-14", -19.75, blocks)],
        "crossings": [{"id": "cycle-trace-0", "road": "r1", "kind": "cycle", "sign": "P-11", "centre": [E0 + 11.5, N0 - 10],
                       "stripes": rings(squares), "source": "orthophoto", "guessed": False, "traced": True}]}),
        encoding="utf-8")
    return name, {"marking_stop_line": triangles + blocks, "marking_crossing": squares}


def test_blocks_and_squares_are_painted_as_the_shapes_they_are_in_the_cad_files(jobs):
    from archi.site.cad import SiteGeometry
    from archi.site.tools import _load, export_site_model

    name, painted = _blocks_job(jobs, "site-synthetic-blocks-0000")
    made = SiteGeometry(_load(jobs / name / "00-gis")[1]).markings
    assert {k for k, v in made.items() if v} == set(painted)
    for kind, shapes in painted.items():
        left = list(shapes)
        for piece in made[kind]:
            laid = Polygon(np.asarray(piece["ring"])[:, :2] + (E0, N0))
            g = max(left, key=lambda g: g.intersection(laid).area)
            left.remove(g)
            assert laid.symmetric_difference(g).area < 0.01  # none widened to a line, none lost
            v = np.asarray(piece["vertices"])[np.asarray(piece["faces"])][:, :, :2]
            a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
            assert np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2 == pytest.approx(g.area, abs=0.01)
        assert left == []
    data = export_site_model(name, formats=["ifc"]).data
    assert {"MARKING_STOP_LINE", "MARKING_CROSSING"} <= set(data["layers"]["model"])


def test_blocks_and_squares_are_filled_one_by_one_on_the_map(jobs):
    from archi.site import sitemap

    name, painted = _blocks_job(jobs, "site-synthetic-blocks-map-0000")
    d = sitemap.load(jobs / name / "00-gis")
    sheet = sitemap.choose_sheet(tuple(d.meta["bbox"]), "A3", 500, sitemap._focus(d))
    img, _, _ = sitemap.plan_page(d, sheet)
    a, canvas = np.asarray(img).astype(int), sitemap.Canvas(sheet, (0, 0, 0))

    def white(e, n):
        (u, v), = canvas.px([[e, n]])
        return tuple(a[int(v), int(u)]) == sitemap.LANE_WHITE

    for shapes in painted.values():
        assert all(white(g.centroid.x, g.centroid.y) for g in shapes)
        for g, after in zip(shapes[:-1], shapes[1:]):  # and the road between two of them
            if after.centroid.distance(g.centroid) < 1.1:
                assert not white((g.centroid.x + after.centroid.x) / 2, (g.bounds[3] + after.bounds[1]) / 2)


def _signs_job(jobs, name):
    """A hatched area, the word BUS and a painted 30 on the street along y = N0 - 10, all of them shapes with holes;
    (job, {layer: what is painted there})."""
    import shapely
    import shapely.affinity

    from archi.site import limits, symbols, words
    from fixtures.make_site import write_site

    gis = write_site(jobs / name)
    outline = Polygon([(-6.0, -1.2), (6.0, -1.8), (6.0, 1.8), (-6.0, 1.2)])
    stripes = [LineString([(x, -3.0), (x + 6.0, 3.0)]).buffer(0.12) for x in np.arange(-9.0, 9.0, 0.9)]
    area = shapely.union_all(stripes).intersection(outline).union(outline.difference(outline.buffer(-0.24)))
    white, red = limits.drawing((1.4, 2.5), "30")
    at = lambda g, e: shapely.affinity.translate(g, E0 + e, N0 - 10.0)  # noqa: E731
    area, white, red, word = at(area, -25.0), at(white, 0.0), at(red, 0.0), at(words.drawing("BUS"), 12.0)
    entry = {"guessed": False, "traced": True, "source": "orthophoto"}
    (gis / "lanes.json").write_text(json.dumps({"lines": [], "crossings": [], "hatching": [
        {"id": "hatching-0", "type": "hatching", "sign": "P-21a", "outline": symbols.rings_of(at(outline, -25.0)),
         "shape": symbols.rings_of(area), "stripes": 12, **entry}],
        "orthophoto": {"symbols": [
            {"id": "word-0", "type": "word", "text": "BUS", "sign": "P-22", "shape": symbols.rings_of(word), **entry},
            {"id": "limit-0", "type": "speed_limit", "text": "30", "sign": "B-33", "shape": symbols.rings_of(white),
             "red": symbols.rings_of(red), **entry}]}}), encoding="utf-8")
    return name, {"marking_hatching": area, "marking_symbol": word.union(white), "marking_red": red}


def test_hatched_areas_words_and_painted_limits_keep_their_holes_in_every_format(jobs):
    from archi.site.tools import export_site_model

    name, painted = _signs_job(jobs, "site-synthetic-signs-0000")
    data = export_site_model(name, formats=["dxf", "obj", "ifc", "gltf"]).data
    folder = jobs / name / "cad"
    layers = {"MARKING_HATCHING", "MARKING_SYMBOL", "MARKING_RED"}
    for part in ("model", "plan"):
        assert {x for x in data["layers"][part] if x.startswith("MARKING_")} == layers
    holes = {k: sum(len(p.interiors) for p in getattr(g, "geoms", [g])) for k, g in painted.items()}
    assert holes["marking_hatching"] > 10 and holes["marking_symbol"] == 4 and holes["marking_red"] == 1

    import ifcopenshell
    import trimesh

    glb = trimesh.load(str(folder / "site.glb"))
    text = (folder / "site-plan.dxf").read_text(encoding="ascii").splitlines()
    drawn = [part.splitlines() for part in "\n".join(text[1::2]).split("\nLWPOLYLINE\n")]
    for kind, g in painted.items():
        assert glb.geometry[kind].area == pytest.approx(g.area, rel=0.01)  # the ground in the holes stays bare
        rings = len(getattr(g, "geoms", [g])) + holes[kind]
        assert sum(kind.upper() in part for part in drawn[1:]) == rings
    red, white = (glb.geometry[k].visual.material.main_color[:3].astype(int) for k in ("marking_red", "marking_symbol"))
    assert red[0] > 2 * red[1] and red[0] > 2 * red[2] and white.min() > 200
    ifc = ifcopenshell.open(str(folder / "site.ifc"))
    assert {x.Name for x in ifc.by_type("IfcCivilElement") if x.ObjectType == "RoadMarking"} \
        == {"Hatched areas", "Arrows, symbols and words", "Rings of painted speed limits"}
    obj = (folder / "site.obj").read_text(encoding="ascii")
    assert all(obj.count(f"g {kind}\n") == 1 for kind in painted)


def test_every_kind_of_marking_has_its_layer_and_its_colour_in_every_format():
    from archi.site import cad, gltf, markings, rhino

    for known in (cad.LAYERS_3D, cad.LAYERS_2D, cad.OBJ_COLOURS, gltf.ROUGHNESS, rhino.COLOURS, markings.NAMES):
        assert set(markings.KINDS) <= set(known)
    names = [cad.layer_name(kind) for kind in markings.KINDS]
    assert len(set(names)) == len(names) and all(x.startswith("MARKING_") for x in names)


def test_a_hatched_area_is_striped_on_the_map(jobs):
    from archi.site import sitemap

    name, painted = _signs_job(jobs, "site-synthetic-signs-map-0000")
    d = sitemap.load(jobs / name / "00-gis")
    sheet = sitemap.choose_sheet(tuple(d.meta["bbox"]), "A3", 500, sitemap._focus(d))
    img, _, _ = sitemap.plan_page(d, sheet)
    a, canvas = np.asarray(img).astype(int), sitemap.Canvas(sheet, (0, 0, 0))
    (area,) = getattr(painted["marking_hatching"], "geoms", [painted["marking_hatching"]])
    seen = {True: [], False: []}
    for x in np.arange(-5.4, 5.4, 0.05):
        spot = Point(E0 - 25 + x, N0 - 10).buffer(0.08)
        if area.contains(spot) or area.disjoint(spot):  # not on an edge, where the two mix
            (u, v), = canvas.px([[E0 - 25 + x, N0 - 10]])
            seen[area.contains(spot)].append(tuple(a[int(v), int(u)]) == sitemap.LANE_WHITE)
    assert len(seen[True]) > 20 and len(seen[False]) > 20 and all(seen[True]) and not any(seen[False])


def test_a_zebra_stripe_ring_becomes_its_axis_and_its_width():
    import numpy as np

    from archi.site import markings

    stripe = lanes.zebra(_road(width=8.0), E0 + 10, N0, "node-9", "zebra")["stripes"][0]
    axis, width = markings.ring_axis(np.asarray(stripe))
    assert abs(width - lanes.STRIPE_M) < 1e-6  # the stripe is as wide as it was drawn
    assert abs(float(np.hypot(*(axis[1] - axis[0]))) - lanes.CROSSING_LENGTH_M) < 1e-6  # and as long as the crossing


def test_lane_lines_show_on_the_map_at_1_to_500_and_not_at_1_to_2000(jobs):
    import numpy as np
    from PIL import Image

    from archi.site import sitemap

    name, gis = _lanes_job(jobs, "site-synthetic-lanes-map-0000")
    with_lanes = sitemap.make_site_map(name, scale=500, pages=["plan"]).data
    a = np.asarray(Image.open(jobs / with_lanes["pages"][0]["preview"]).convert("RGB")).astype(int)
    (gis / "lanes.json").rename(gis / "lanes.off")
    without = sitemap.make_site_map(name, scale=500, pages=["plan"]).data
    b = np.asarray(Image.open(jobs / without["pages"][0]["preview"]).convert("RGB")).astype(int)
    assert np.abs(a - b).sum() > 0  # the lines and stripes are there
    (gis / "lanes.off").rename(gis / "lanes.json")
    small = sitemap.make_site_map(name, scale=2000, pages=["plan"]).data
    (gis / "lanes.json").rename(gis / "lanes.off")
    small_without = sitemap.make_site_map(name, scale=2000, pages=["plan"]).data
    c = np.asarray(Image.open(jobs / small["pages"][0]["preview"]).convert("RGB")).astype(int)
    d = np.asarray(Image.open(jobs / small_without["pages"][0]["preview"]).convert("RGB")).astype(int)
    assert np.abs(c - d).sum() == 0
