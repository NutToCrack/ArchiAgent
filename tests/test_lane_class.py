"""The stroke classifier (archi.site.lane_class): weak labels from the pipeline's own reads, the rules that drop a
stroke, and a vote that stays quiet without examples."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "servers" / "archi" / "src"))

from archi.site import lane_class  # noqa: E402


class _Field:
    """A direction field that runs east everywhere, as sure as it is told."""

    def __init__(self, coherence: float = 0.95):
        self.c = coherence

    def orientation_at(self, pts, like=None):
        pts = np.atleast_2d(pts)
        return np.tile([1.0, 0.0], (len(pts), 1))

    def coherence_at(self, pts):
        return np.full(len(np.atleast_2d(pts)), self.c)


def _stroke(x0: float, y0: float, length: float, angle_deg: float = 0.0, width: float = 0.2, asphalt: float = 1.0):
    a = np.radians(angle_deg)
    n = max(2, int(length / 0.5) + 1)
    t = np.linspace(0.0, length, n)
    pts = np.column_stack([x0 + t * np.cos(a), y0 + t * np.sin(a)])
    total = 3 * n
    hits = int(round(asphalt * total))
    return {"pts": pts, "width_m": width, "length_m": float(length),
            "sides": {"hits": [hits, hits], "total": [total, total], "near": [n, n],
                      "side_v": [[60] * (total - hits), [60] * (total - hits)], "own_v": [200] * n}}


def _dashed_line(y: float, n: int, x0: float = 0.0, dash: float = 4.0, gap: float = 8.0):
    return [_stroke(x0 + k * (dash + gap), y, dash) for k in range(n)]


def _chains_of(strokes):
    """Every run of strokes at one y is one chain, in order of x."""
    by_y: dict[float, list[int]] = {}
    for k, s in enumerate(strokes):
        by_y.setdefault(round(float(s["pts"][0][1]), 3), []).append(k)
    return [[(k, False, None) for k in sorted(ks, key=lambda k: strokes[k]["pts"][0][0])] for ks in by_y.values()]


def test_a_stroke_in_a_strong_chain_along_the_field_is_a_lane_example_and_one_across_it_is_not():
    strokes = _dashed_line(0.0, 4) + [_stroke(50.0, 10.0, 3.0, angle_deg=70.0)] + [_stroke(50.0, 20.0, 2.0)]
    labels = lane_class.weak_labels(strokes, _Field(), _chains_of(strokes), [])
    assert labels[:4].tolist() == [1, 1, 1, 1]  # four dashes in a row, along the field
    assert labels[4] == -1  # 70 degrees off a course every source agrees on
    assert labels[5] == 0  # a lone short dash: the vote's to read


def test_a_long_stroke_that_follows_a_sure_course_is_a_lane_example_by_itself():
    strokes = [_stroke(0.0, 0.0, 5.5), _stroke(0.0, 5.0, 4.0), _stroke(0.0, 10.0, 5.5, angle_deg=20.0)]
    assert lane_class.weak_labels(strokes, _Field(0.7), _chains_of(strokes), []).tolist() == [1, 0, 0]
    assert lane_class.weak_labels(strokes, _Field(0.4), _chains_of(strokes), []).tolist() == [0, 0, 0]


def test_a_stroke_inside_an_arrow_or_a_zebra_stripe_is_dropped_by_rule():
    from shapely.geometry import Polygon
    strokes = _dashed_line(0.0, 3) + [_stroke(100.5, 10.2, 1.0)]
    outline = Polygon([(100, 10), (103, 10), (103, 11), (100, 11)])
    read = lane_class.classify(strokes, [], _Field(), _chains_of(strokes), [outline])
    assert read["keep"] == [True, True, True, False]
    assert read["labels"][3] == -1
    assert read["summary"]["dropped_by_rule"] == 1 and read["summary"]["voted"] is False


def test_the_vote_waits_for_examples_of_both_kinds():
    strokes = _dashed_line(0.0, 40) + [_stroke(10.0, 7.0, 1.5)]
    read = lane_class.classify(strokes, [], _Field(), _chains_of(strokes), [])
    assert read["summary"]["lane_examples"] == 40 and read["summary"]["symbol_examples"] == 0
    assert read["summary"]["voted"] is False and read["keep"][-1] is True
    assert np.isnan(read["votes"][-1])


def test_the_vote_drops_a_stroke_that_looks_like_the_symbol_examples_only_where_the_field_is_sure():
    lanes = _dashed_line(0.0, 40) + _dashed_line(3.5, 40)
    # the symbol examples: short strokes crowded together and across the field, as lettering is
    symbols = [_stroke(200.0 + (k % 8) * 0.6, 20.0 + (k // 8) * 0.7, 0.8, angle_deg=70.0, asphalt=0.4)
               for k in range(40)]
    # two unlabelled strokes that look just like them, one where the field is sure, one where it is not
    lookalike = _stroke(300.0, 20.0, 0.8, angle_deg=0.0, asphalt=0.4)
    for k in range(7):  # the same crowd around it, along the field so the rule does not take it
        lookalike_crowd = _stroke(300.0 + k * 0.6, 20.7, 0.8, angle_deg=0.0, asphalt=0.4)
        symbols.append(lookalike_crowd)
    strokes = lanes + [lookalike]
    read = lane_class.classify(strokes, symbols, _Field(0.95), _chains_of(lanes), [])
    assert read["summary"]["voted"] is True
    assert read["votes"][-1] >= lane_class.DROP_SHARE and read["keep"][-1] is False
    read_box = lane_class.classify(strokes, symbols, _Field(0.3), _chains_of(lanes), [])
    assert read_box["keep"][-1] is True  # in a junction box the examples do not reach


def test_off_course_reads_the_field_only_where_it_is_sure():
    strokes = [_stroke(0, 0, 3.0, angle_deg=0.0), _stroke(0, 5, 3.0, angle_deg=40.0)]
    assert lane_class.off_course(strokes, _Field(0.95), 25.0).tolist() == [False, True]
    assert lane_class.off_course(strokes, _Field(0.2), 25.0).tolist() == [True, True]
    assert lane_class.off_course(strokes, None, 25.0).tolist() == [True, True]
