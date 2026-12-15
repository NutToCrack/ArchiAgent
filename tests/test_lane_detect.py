"""Lane markings read from a synthetic orthophoto: painted dashed and continuous lines and a zebra on a grey road,
partly hidden by a tree, combined with the lines calculated from OpenStreetMap tags."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from archi_print_prep.site import lane_detect, lanes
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


def _photo(path, tree=True):
    img = Image.new("RGB", (W, H), (112, 145, 92))  # grass
    d = ImageDraw.Draw(img)
    d.rectangle([*_px(E0 - 60, N0 + 6.0), *_px(E0 + 60, N0 - 6.0)], fill=(104, 104, 110))  # the carriageway
    paint = (236, 236, 232)

    def bar(x0, x1, y0, y1):
        d.rectangle([*_px(x0, y1), *_px(x1, y0)], fill=paint)

    bar(E0 - 60, E0 + 60, N0 + CENTRE_OFF - 0.075, N0 + CENTRE_OFF + 0.075)  # the continuous centre line
    for y in (-3.1, 3.1):  # dashes 3 m long every 9 m
        x = E0 - 59.0
        while x < E0 + 58:
            bar(x, x + 3.0, N0 + y - 0.075, N0 + y + 0.075)
            x += 9.0
    for k in range(4):  # a zebra across the whole road: bars 0.5 m wide every 1 m
        bar(E0 + 20 + k, E0 + 20.5 + k, N0 - 6.0, N0 + 6.0)
    if tree:
        te, tn, r = TREE
        d.ellipse([*_px(te - r, tn + r), *_px(te + r, tn - r)], fill=(54, 104, 48))
    img.save(path, quality=95)
    return {"bbox": BBOX, "pixel_m": PIXEL, "year": 2025}


def _run(tmp_path, tree=True, pixel_info=None):
    path = tmp_path / "o.jpg"
    info = _photo(path, tree)
    info.update(pixel_info or {})
    calc, _ = lanes.build([ROAD], {"osm-1": {"osm_way": 1, "tags": TAGS}}, [])
    report = lane_detect.detect(path, info, [ROAD], [])
    lines, crossings, summary = lane_detect.combine(report, [ROAD], calc, [])
    return calc, lines, crossings, summary


def _offsets(line):
    return np.mean([p[1] for p in line]) - N0


def test_painted_lines_are_found_within_20_cm_with_the_right_types(tmp_path):
    calc, lines, _, summary = _run(tmp_path, tree=False)
    seen = [x for x in lines if x["source"] == "orthophoto" and x.get("kind") != "stop_line"]
    painted = [-3.1, CENTRE_OFF, 3.1]
    assert len(seen) == 3
    by = {}
    for x in seen:
        nearest = min(painted, key=lambda v: abs(v - _offsets(x["line"])))
        assert abs(nearest - _offsets(x["line"])) < 0.2  # within 20 cm of the painted line
        assert x["guessed"] is False
        by[nearest] = x
    assert sorted(by) == painted
    assert by[CENTRE_OFF]["type"] == "continuous" and by[-3.1]["type"] == "dashed" and by[3.1]["type"] == "dashed"
    assert summary["roads"]["osm-1"]["coverage"] > 0.9


def test_zebra_crossing_is_found(tmp_path):
    _, _, crossings, _ = _run(tmp_path, tree=False)
    seen = [c for c in crossings if c["source"] == "orthophoto"]
    assert len(seen) == 1 and seen[0]["kind"] == "zebra" and len(seen[0]["stripes"]) == 4
    assert seen[0]["centre"][0] == pytest.approx(E0 + 22.0, abs=0.6)


def test_the_hidden_stretch_is_filled_from_the_calculated_lines_and_marked_guessed(tmp_path):
    calc, lines, _, summary = _run(tmp_path, tree=True)
    assert summary["roads"]["osm-1"]["photo"] is True
    centre = [x for x in lines if abs(_offsets(x["line"]) - 0.0) < 0.3 and x["road"] == "osm-1"]
    guessed = [x for x in centre if x["guessed"]]
    seen = [x for x in centre if not x["guessed"]]
    assert seen and guessed
    hidden = [(min(p[0] for p in x["line"]) - E0, max(p[0] for p in x["line"]) - E0) for x in guessed]
    assert any(a <= TREE[0] - E0 + 1 and b >= TREE[0] - E0 - 1 for a, b in hidden)  # under the tree
    assert all(x["source"] == "osm" for x in guessed) and all(x["source"] == "orthophoto" for x in seen)
    # the guessed part is the calculated line: offset 0, not the painted 0.2
    assert all(abs(_offsets(x["line"])) < 0.05 for x in guessed)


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
    assert lines == calc


def test_coarse_photos_find_no_lane_lines_and_very_coarse_ones_nothing(tmp_path):
    _, lines, crossings, summary = _run(tmp_path, tree=False, pixel_info={"pixel_m": 0.2})
    assert summary["mode"] == "bars" and all(x["guessed"] for x in lines)  # the calculated lines stay
    assert [c["kind"] for c in crossings if c["source"] == "orthophoto"] == ["zebra"]
    _, lines, crossings, summary = _run(tmp_path, tree=False, pixel_info={"pixel_m": 0.5})
    assert summary["mode"] == "none" and all(x["guessed"] for x in lines)


def test_fetch_reads_the_photo_and_keeps_edits(tmp_path, monkeypatch):
    import json

    from archi_print_prep.config import Deadline
    from archi_print_prep.site import geo
    from archi_print_prep.site.tools import ORTHOPHOTO_FILE, ORTHOPHOTO_INFO, _fetch_lanes

    gis = tmp_path / "00-gis"
    gis.mkdir()
    info = _photo(gis / ORTHOPHOTO_FILE, tree=False)
    (gis / ORTHOPHOTO_INFO).write_text(json.dumps({**info, "size_px": [W, H]}), encoding="utf-8")
    e = np.array([E0 - 70, E0 + 70])
    lat, lon = geo.from_2180(e, np.array([N0, N0]))
    elements = [{"type": "way", "id": 1, "tags": {"highway": "secondary", **TAGS},
                 "geometry": [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon)]}]
    monkeypatch.setattr(lanes, "fetch", lambda area, dl: elements)
    sources, warnings = {}, []
    _fetch_lanes(tuple(BBOX), [ROAD], [], gis, Deadline(60, "x"), sources, warnings, "now")
    data = json.loads((gis / "lanes.json").read_text(encoding="utf-8"))
    assert data["orthophoto"]["mode"] == "all" and data["orthophoto"]["roads"]["osm-1"]["photo"] is True
    assert {x["source"] for x in data["lines"]} == {"orthophoto", "osm"}
    assert sources["lanes_orthophoto"]["year"] == 2025 and any("2025" in w for w in warnings)
    # a person corrects one line; a new fetch keeps it
    edited = data["lines"][1]
    edited.update(type="continuous", edited=True)
    (gis / "lanes.json").write_text(json.dumps(data), encoding="utf-8")
    _fetch_lanes(tuple(BBOX), [ROAD], [], gis, Deadline(60, "x"), {}, [], "later")
    again = json.loads((gis / "lanes.json").read_text(encoding="utf-8"))
    assert [x for x in again["lines"] if x["id"] == edited["id"]] == [edited]
