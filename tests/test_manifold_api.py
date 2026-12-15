"""Every manifold3d name Archi uses exists in the installed version.

manifold3d 4.0 removed names Archi called (FillRule, the circular_segments keyword, Manifold.compose), and every
site build failed in users' hands. A breaking release should fail here instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import manifold3d as mf
import pytest

SRC = Path(__file__).resolve().parents[1] / "servers" / "print_prep" / "src" / "archi_print_prep"

# Module and class names Archi reaches as mf.<name>. A new one in the code fails test_names_are_listed until it is
# added here.
NAMES = {
    "CrossSection", "CrossSection.batch_boolean", "Error.NoError", "FillRule.EvenOdd",
    "JoinType.Miter", "JoinType.Round", "JoinType.Square", "Manifold", "Manifold.batch_boolean",
    "Manifold.compose", "Manifold.cube", "Manifold.cylinder", "Manifold.hull_points", "Manifold.sphere", "Mesh",
    "OpType.Add",
}

# Methods Archi calls on CrossSection and Manifold objects.
METHODS = {
    "CrossSection": ["area", "bounds", "decompose", "extrude", "is_empty", "offset", "scale", "simplify",
                     "to_polygons", "translate"],
    "Manifold": ["bounding_box", "decompose", "is_empty", "minkowski_sum", "num_tri", "refine_to_length",
                 "rotate", "slice", "status", "to_mesh", "transform", "translate", "trim_by_plane", "volume",
                 "warp_batch"],
}


def _resolve(name: str):
    obj = mf
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


@pytest.mark.parametrize("name", sorted(NAMES))
def test_name_exists(name):
    try:
        _resolve(name)
    except AttributeError:
        pytest.fail(f"manifold3d has no {name}: the installed version breaks Archi")


@pytest.mark.parametrize("cls,method", [(c, m) for c, ms in METHODS.items() for m in ms])
def test_method_exists(cls, method):
    assert hasattr(getattr(mf, cls), method), f"manifold3d.{cls} has no {method}"


def test_names_are_listed():
    used = set()
    for path in SRC.rglob("*.py"):
        used |= set(re.findall(r"\bmf\.([A-Z]\w*(?:\.\w+)?)", path.read_text(encoding="utf-8")))
    assert used <= NAMES, f"add these to NAMES: {sorted(used - NAMES)}"


def test_offset_takes_a_segment_count():
    square = mf.CrossSection.square((10, 10))
    grown = square.offset(1, mf.JoinType.Round, circular_segments=8)
    assert grown.area() > 100


def test_even_odd_rings_make_a_hole():
    outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
    hole = [(3, 3), (7, 3), (7, 7), (3, 7)]
    assert mf.CrossSection([outer, hole], mf.FillRule.EvenOdd).area() == pytest.approx(84)


def test_compose_keeps_both_parts():
    a = mf.Manifold.cube((1, 1, 1))
    b = mf.Manifold.cube((1, 1, 1)).translate((3, 0, 0))
    assert len(mf.Manifold.compose([a, b]).decompose()) == 2
