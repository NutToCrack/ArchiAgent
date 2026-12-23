"""Road markings as surfaces (site/markings.py): the sign catalogue, the widths and the dashes."""

from __future__ import annotations

import numpy as np

from archi.site import markings


def test_a_traced_line_is_cut_at_the_dashes_the_photo_saw():
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.1], [20.0, 0.0, 0.0]])
    runs = markings.dash_runs_at(pts, [[1.0, 3.0], [7.0, 9.0], [12.0, 12.1], [18.0, 25.0]])
    assert len(runs) == 3  # the 0.1 m speck is not worth a surface, the last dash is cut at the line's end
    assert runs[0][0][0] == 1.0 and runs[0][-1][0] == 3.0
    assert runs[1][0][0] == 7.0 and runs[1][-1][0] == 9.0 and np.allclose(runs[1][:, 2], 0.07, atol=0.03)
    assert runs[2][0][0] == 18.0 and runs[2][-1][0] == 20.0
    # a piece cut from the line further along: the dashes are shifted by where the piece starts
    piece = markings.dash_runs_at(pts[1:], [[7.0, 9.0], [12.0, 14.0]], offset=10.0)
    assert len(piece) == 1 and piece[0][0][0] == 12.0 and piece[0][-1][0] == 14.0


def test_signs_give_the_width_and_the_pattern():
    assert markings.line_width("marking_dashed", None, "P-1c") == 0.24
    assert markings.line_width("marking_continuous", None, "P-4") == 0.12
    assert markings.line_width("marking_continuous", {"kind": "motorway"}, None) == 0.24
    assert markings.line_width("marking_dashed", {"kind": "residential"}, None) == 0.12
    assert markings.line_width("marking_stop_line", None, "P-1a") == 0.5
    assert markings.pattern_of("P-1a") == (4.0, 8.0) and markings.pattern_of("P-6") == (4.0, 2.0)
    assert markings.pattern_of("P-2a") == (2.0, 4.0) and markings.pattern_of(None) == (2.0, 4.0)
    for sign in ("P-1a", "P-1b", "P-1c", "P-1d", "P-1e", "P-3a", "P-3b", "P-5", "P-6", "P-7a", "P-7c"):
        dash, gap, _ = markings.SIGNS[sign]
        assert dash and gap  # every broken sign has a pattern, as the regulation draws it
    assert all(markings.line_width("marking_dashed", None, sign) == 0.12 for sign in markings.DOUBLE_SIGNS)
