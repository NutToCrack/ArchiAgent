"""Every manifold3d name Archi uses exists in the installed version, and the calls that differ between 3.5 and 4.x
(archi_print_prep.mfx) work the same on both.

manifold3d 4.0 removed names Archi called (FillRule, the circular_segments keyword, Manifold.compose), and every
site build failed in users' hands. A breaking release should fail here instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import manifold3d as mf
import numpy as np
import pytest

from archi_print_prep import mfx

SRC = Path(__file__).resolve().parents[1] / "servers" / "print_prep" / "src" / "archi_print_prep"

# Module and class names Archi reaches as mf.<name>. A new one in the code fails test_names_are_listed until it is
# added here. Names only one version has are reached in mfx with getattr, and are not listed.
NAMES = {
    "CrossSection", "CrossSection.batch_boolean", "Error.NoError", "JoinType", "JoinType.Miter", "JoinType.Round",
    "JoinType.Square", "Manifold", "Manifold.batch_boolean", "Manifold.cube", "Manifold.cylinder",
    "Manifold.hull_points", "Manifold.sphere", "Mesh", "Mesh64", "OpType.Add",
}

# Methods Archi calls on CrossSection and Manifold objects.
METHODS = {
    "CrossSection": ["area", "bounds", "decompose", "extrude", "is_empty", "offset", "scale", "simplify",
                     "to_polygons", "translate"],
    "Manifold": ["bounding_box", "decompose", "is_empty", "minkowski_sum", "num_tri", "refine_to_length",
                 "rotate", "slice", "status", "to_mesh", "to_mesh64", "transform", "translate", "trim_by_plane",
                 "volume", "warp_batch"],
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
    square = mf.CrossSection([[(0, 0), (10, 0), (10, 10), (0, 10)]])
    grown = mfx.offset(square, 1, mf.JoinType.Round, 8)
    assert grown.area() == pytest.approx(100 + 40 + 2 * 2 ** 0.5, abs=1e-6)  # four quarter circles of 2 sides


OUTER = [(0, 0), (10, 0), (10, 10), (0, 10)]
HOLE = [(2, 2), (8, 2), (8, 8), (2, 8)]


@pytest.mark.parametrize("hole", [HOLE, HOLE[::-1]])
def test_even_odd_rings_make_a_hole_whichever_way_they_run(hole):
    assert mfx.even_odd([np.array(OUTER), np.array(hole)]).area() == pytest.approx(64)
    assert mfx.even_odd([]).is_empty()


def test_compose_keeps_every_part_and_void():
    shell = mf.Manifold.cube((10, 10, 10)) - mf.Manifold.cube((2, 2, 2)).translate((4, 4, 4))
    far = mf.Manifold.cube((1, 1, 1)).translate((20, 0, 0))
    pieces = mfx.shells(shell)
    assert sorted(round(p.volume(), 6) for p in pieces) == [-8, 1000]  # the void apart from its body
    both = mfx.compose(pieces + [far])
    assert both.status() == mf.Error.NoError
    assert both.volume() == pytest.approx(993)
    assert len(mfx.shells(both)) == 3


def test_a_mesh_that_is_not_closed_gives_an_empty_solid():
    mesh = mf.Mesh(vert_properties=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
                   tri_verts=np.array([[0, 1, 2]], np.uint32))
    assert mfx.from_mesh(mesh).is_empty()


def test_an_extrusion_of_no_height_is_empty():
    square = mf.CrossSection([OUTER])
    assert mfx.extrude(square, 0).is_empty() and mfx.extrude(square, -1).is_empty()
    assert mfx.extrude(square, 2).volume() == pytest.approx(200)


def test_simplify_moves_no_vertex_to_a_new_place():
    """4.x's simplify places vertices anew: a wall cut through the deepest point of a dent 0.015 mm deep got a
    corner 1.4 micrometres above its roof, and tile seams turned thin. mfx.simplify collapses onto vertices the
    solid has, as 3.x did."""
    dent = [(90, 25), (99.4704, 25), (99.9196, 25.0065), (100, 25.0146), (100.0804, 25.0065), (100.5296, 25),
            (110, 25), (110, 60), (90, 60)]
    wall = mf.CrossSection([dent]).extrude(30.0).trim_by_plane((-1, 0, 0), -100.0)
    before = np.asarray(wall.to_mesh64().vert_properties)[:, :3]
    after = np.asarray(mfx.simplify(wall, 0.01).to_mesh64().vert_properties)[:, :3]
    moved = np.min(np.linalg.norm(after[:, None] - before[None], axis=2), axis=1)
    assert moved.max() < 1e-9 and after[:, 2].max() == pytest.approx(30.0)
    assert mfx.simplify(wall, 0.01).volume() == pytest.approx(wall.volume(), abs=2.0)
