"""The lane-marking metrics on lines whose errors are known: a shift, a missing half, a wrong type, a line run
on into the junction box, a zebra half a metre off; and the photo check on the synthetic orthophoto."""

from __future__ import annotations

import numpy as np
import pytest

from archi.site import lane_detect, lane_eval, lanes
from fixtures.make_site import E0, N0
from test_lane_detect import ROAD, TAGS, _photo


def _line(lid, y, x0=-50.0, x1=50.0, typ="dashed", road="osm-1", **more):
    return {"id": lid, "road": road, "type": typ, "line": [[E0 + x0, N0 + y], [E0 + x1, N0 + y]], **more}


def _zebra(cid, x, y_from=-6.0, count=12, dx=0.0):
    stripes = []
    for k in range(count):
        y = N0 + y_from + k
        stripes.append([[E0 + x - 2 + dx, y], [E0 + x + 2 + dx, y], [E0 + x + 2 + dx, y + 0.5],
                        [E0 + x - 2 + dx, y + 0.5], [E0 + x - 2 + dx, y]])
    return {"id": cid, "road": "osm-1", "kind": "zebra", "centre": [E0 + x + dx, N0 + y_from + count / 2 - 0.5],
            "stripes": stripes}


REF = {"window": [E0 - 55, N0 - 10, E0 + 55, N0 + 10],
       "lines": [_line("a", -3.1), _line("b", 0.0, typ="continuous"), _line("c", 3.1),
                 {"id": "s", "road": "osm-1", "type": "continuous", "kind": "stop_line",
                  "line": [[E0 + 40, N0 - 6], [E0 + 40, N0]]}],
       "crossings": [_zebra("z", 20.0)],
       "no_paint": [[[E0 + 50, N0 - 6], [E0 + 60, N0 - 6], [E0 + 60, N0 + 6], [E0 + 50, N0 + 6]]]}
ROADS = [{"id": "osm-1", "kind": "secondary", "width_m": 12.0}, {"id": "osm-2", "kind": "service", "width_m": 4.0}]


def test_a_perfect_copy_scores_full_marks_everywhere():
    out = lane_eval.score(REF, REF, ROADS)
    cov, lat, geo = out["lines"]["coverage"], out["lines"]["lateral"], out["lines"]["geo"]
    assert cov["completeness"] == cov["correctness"] == cov["quality"] == 1.0
    assert lat["rms_m"] == 0.0 and lat["p95_m"] == 0.0
    assert geo["f1"] == 1.0
    assert out["lines"]["types"]["accuracy"] == 1.0
    assert out["lines"]["endpoints"]["median_m"] == 0.0 and out["lines"]["endpoints"]["missing"] == 0
    assert out["zebras"]["matched"] == 1 and out["zebras"]["stripe_iou"] == pytest.approx(1.0)
    assert out["stop_lines"]["count"]["f1"] == 1.0
    assert out["no_paint"]["inside_m"] == 0.0


def test_a_line_20_cm_off_is_still_the_line_and_its_offset_is_measured():
    drawn = {"lines": [_line("a", -3.1 + 0.2), _line("b", 0.0, typ="continuous"), _line("c", 3.1)]}
    out = lane_eval.score(drawn, {**REF, "lines": REF["lines"][:3]}, ROADS)
    assert out["lines"]["coverage"]["correctness"] == pytest.approx(1.0)
    assert out["lines"]["coverage"]["completeness"] == pytest.approx(1.0)
    assert out["lines"]["lateral"]["p95_m"] == pytest.approx(0.2, abs=1e-6)
    assert out["lines"]["lateral"]["rms_m"] == pytest.approx(np.sqrt(0.04 / 3), abs=1e-3)
    assert out["lines"]["geo"]["f1"] == pytest.approx(1.0)


def test_a_line_half_a_metre_off_is_a_wrong_line_and_a_missed_one():
    drawn = {"lines": [_line("a", -3.1 + 0.5), _line("b", 0.0, typ="continuous"), _line("c", 3.1)]}
    out = lane_eval.score(drawn, {**REF, "lines": REF["lines"][:3]}, ROADS)
    assert out["lines"]["coverage"]["correctness"] == pytest.approx(2 / 3, abs=1e-3)
    assert out["lines"]["coverage"]["completeness"] == pytest.approx(2 / 3, abs=1e-3)
    assert out["lines"]["coverage"]["quality"] == pytest.approx(2 / 4, abs=1e-3)  # TP 2, FP 1, FN 1 (in 100 m units)
    assert out["lines"]["geo"]["precision"] == pytest.approx(2 / 3, abs=0.01)


def test_a_missing_half_shows_in_completeness_and_not_in_correctness():
    drawn = {"lines": [_line("a", -3.1, x1=0.0), _line("b", 0.0, typ="continuous"), _line("c", 3.1)]}
    out = lane_eval.score(drawn, {**REF, "lines": REF["lines"][:3]}, ROADS)
    assert out["lines"]["coverage"]["correctness"] == pytest.approx(1.0)
    assert out["lines"]["coverage"]["completeness"] == pytest.approx(250 / 300, abs=1e-3)
    assert out["lines"]["endpoints"]["missing"] == 1  # the end at +50 of line a has no drawn end within 5 m


def test_the_wrong_type_on_the_right_line_is_a_type_error_only():
    drawn = {"lines": [_line("a", -3.1, typ="continuous"), _line("b", 0.0, typ="continuous"), _line("c", 3.1)]}
    out = lane_eval.score(drawn, {**REF, "lines": REF["lines"][:3]}, ROADS)
    assert out["lines"]["coverage"]["quality"] == pytest.approx(1.0)
    assert out["lines"]["types"]["accuracy"] == pytest.approx(2 / 3, abs=0.01)
    assert out["lines"]["types"]["confusion"]["dashed->continuous"] > 0


def test_a_line_run_on_into_the_junction_box_is_counted_in_metres():
    drawn = {"lines": [_line("a", -3.1, x1=58.0), _line("b", 0.0, typ="continuous"), _line("c", 3.1)]}
    out = lane_eval.score(drawn, {**REF, "lines": REF["lines"][:3]}, ROADS)
    # the window ends at +55, so 5 m of the overrun lie inside it, and all of those inside the no-paint box
    assert out["no_paint"]["inside_m"] == pytest.approx(5.0, abs=0.01)
    assert out["lines"]["coverage"]["correctness"] < 1.0
    assert out["lines"]["endpoints"]["within_1m"] == pytest.approx(5 / 6, abs=0.01)  # one end of six is 5 m out
    assert out["lines"]["endpoints"]["missing"] == 0  # but still on the line, so not missing


def test_lines_are_scored_by_the_kind_of_road_they_are_on():
    ref = {**REF, "lines": REF["lines"][:3] + [_line("d", 7.0, road="osm-2")]}
    drawn = {"lines": REF["lines"][:3]}  # the service road's line is missing
    out = lane_eval.score(drawn, ref, ROADS)
    kinds = out["lines"]["by_road_kind"]
    assert kinds["secondary"]["completeness"] == 1.0
    assert kinds["service"]["completeness"] == 0.0 and kinds["service"]["correctness"] is None
    assert out["lines"]["coverage"]["completeness"] == pytest.approx(0.75)


def test_a_zebra_half_a_metre_off_is_matched_with_a_lower_iou_and_two_metres_off_is_not():
    near = lane_eval.crossings([_zebra("z", 20.0, dx=0.5)], REF["crossings"])
    assert near["matched"] == 1 and near["f1"] == 1.0
    assert near["stripe_iou"] == pytest.approx(3.5 / 4.5, abs=0.01)  # stripes 4 m long overlap 3.5 of 4.5
    far = lane_eval.crossings([_zebra("z", 20.0, dx=2.0)], REF["crossings"])
    assert far["matched"] == 0 and far["precision"] == 0.0 and far["recall"] == 0.0


def test_stop_lines_count_by_midpoint():
    moved = {"id": "s", "road": "osm-1", "type": "continuous", "kind": "stop_line",
             "line": [[E0 + 40.6, N0 - 6], [E0 + 40.6, N0]]}
    assert lane_eval.stop_lines([moved], REF["lines"])["matched"] == 1
    moved["line"] = [[E0 + 42, N0 - 6], [E0 + 42, N0]]
    assert lane_eval.stop_lines([moved], REF["lines"])["matched"] == 0
    out = lane_eval.score({"lines": [moved]}, REF, ROADS)
    assert out["stop_lines"]["count"]["recall"] == 0.0 and out["lines"]["coverage"]["drawn_m"] == 0.0


def test_the_window_clips_what_is_scored():
    drawn = {"lines": [_line("a", -3.1, x0=-200.0, x1=200.0)]}  # far beyond the window both ways
    out = lane_eval.score(drawn, {**REF, "lines": [REF["lines"][0]]}, ROADS)
    assert out["lines"]["coverage"]["drawn_m"] == pytest.approx(110.0)  # the window is 110 m wide
    assert out["lines"]["coverage"]["reference_m"] == pytest.approx(100.0)
    assert out["lines"]["coverage"]["correctness"] == pytest.approx(100 / 110, abs=0.01)


def test_the_photo_check_finds_paint_under_the_right_lines_and_lists_what_they_miss(tmp_path):
    info = _photo(tmp_path / "ortho.jpg", tree=False)
    photo = lane_detect.Photo(tmp_path / "ortho.jpg", info)
    calc = lanes.lane_lines(ROAD, TAGS)  # the centre line 0.2 m off the paint, the dashed ones on it
    zebra = _zebra("z", 22.0, y_from=-6.0)
    out = lane_eval.paint_check(photo, [ROAD], [], calc, [zebra])
    cont, dash = out["markings"]["continuous"], out["markings"]["dashed"]
    assert cont["paint_near_share"] > 0.95
    assert cont["offset_median_m"] == pytest.approx(0.2, abs=0.06)  # the check measures what the line is off by
    assert cont["under_paint_share"] < 0.2  # 0.2 m off is outside the 0.15 m corridor
    assert dash["offset_median_m"] < 0.06 and 0.2 < dash["under_paint_share"] < 0.5  # 3 m painted in 9
    assert out["paint_explained_share"] > 0.9  # every stripe and dash is a drawn marking
    assert out["unexplained_patches"] == []
    # take the zebra away: its 12 stripes become unexplained paint, running along the road
    without = lane_eval.paint_check(photo, [ROAD], [], calc, [])
    along = [p for p in without["unexplained_patches"] if p["shape"] == "along"]
    assert len(along) >= 10 and all(3.5 <= p["length_m"] <= 4.5 for p in along)
    assert all(abs(p["centre"][0] - (E0 + 22)) < 0.5 for p in along)
    assert without["paint_explained_share"] < out["paint_explained_share"]
