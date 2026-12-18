"""The manifold3d calls that changed in 4.0, in one place, so Archi runs on 3.5 and 4.x alike.

4.0 removed FillRule (CrossSection.even_odd builds even-odd cross sections instead), renamed the
circular_segments keyword to quality, and removed Manifold.compose. It also raises ManifoldError where 3.5
returned an empty Manifold with an error status: for a mesh that isn't a closed surface, and for an extrusion of
no height. Manifold.simplify places vertices anew instead of collapsing edges onto the ones there, and
decompose() keeps a void with the body around it. Names that exist in only one version are looked up with
getattr, so tests/test_manifold_api.py, which checks every mf.<name> in the code against the installed version,
passes on both.
"""

from __future__ import annotations

from typing import Sequence

import manifold3d as mf
import numpy as np

_EVEN_ODD = getattr(mf.CrossSection, "even_odd", None)  # 4.x
_FILL_RULE = getattr(mf, "FillRule", None)  # 3.x
V4 = _EVEN_ODD is not None
_SEGMENTS = "quality" if V4 else "circular_segments"
# what 4.x raises for a mesh or a construction it refuses; 3.x raises nothing and flags the status instead
ERRORS: tuple[type[BaseException], ...] = (getattr(mf, "ManifoldError"),) if hasattr(mf, "ManifoldError") else ()


def even_odd(rings: Sequence[np.ndarray]) -> mf.CrossSection:
    """A cross section of rings read by the even-odd rule: a ring inside another is a hole, whichever way it
    runs."""
    rings = [np.ascontiguousarray(np.asarray(r, dtype=np.float64)[:, :2]) for r in rings if len(r) >= 3]
    if not rings:
        return mf.CrossSection()
    if V4:
        return _EVEN_ODD(rings)
    return mf.CrossSection(rings, _FILL_RULE.EvenOdd)


def offset(cs: mf.CrossSection, delta: float, join: mf.JoinType, segments: int) -> mf.CrossSection:
    """cs grown by delta (shrunk where it is negative), round joins with `segments` sides to a full circle."""
    return cs.offset(delta, join, 2.0, **{_SEGMENTS: segments})


def compose(pieces: Sequence[mf.Manifold]) -> mf.Manifold:
    """Separate solids as one Manifold without a boolean, the inverse of decompose(). The pieces must not overlap;
    a void (a piece of negative volume) stays a void in the piece around it. Vertices keep double precision."""
    pieces = [p for p in pieces if not p.is_empty()]
    if len(pieces) < 2:
        return pieces[0] if pieces else mf.Manifold()
    verts, tris, n = [], [], 0
    for p in pieces:
        m = p.to_mesh64()
        v = np.asarray(m.vert_properties, dtype=np.float64)[:, :3]
        verts.append(v)
        tris.append(np.asarray(m.tri_verts, dtype=np.int64) + n)
        n += len(v)
    mesh = mf.Mesh64(vert_properties=np.ascontiguousarray(np.vstack(verts)),
                     tri_verts=np.ascontiguousarray(np.vstack(tris), dtype=np.uint64))
    return from_mesh(mesh)


def shells(man: mf.Manifold) -> list[mf.Manifold]:
    """Every closed surface of man as a Manifold of its own: a void (negative volume) apart from the body around
    it, as decompose() gave them in 3.x. 4.x keeps a void with its body, and Archi fills small pockets by
    leaving them out."""
    if not V4:
        return man.decompose()
    if man.is_empty():
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = man.to_mesh64()
    v = np.asarray(m.vert_properties, dtype=np.float64)[:, :3]
    t = np.asarray(m.tri_verts, dtype=np.int64)
    edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v)))
    k, label = connected_components(graph, directed=False)
    tri_label = label[t[:, 0]]
    if len(np.unique(tri_label)) < 2:
        return [man]
    out = []
    for i in np.unique(tri_label):
        sel = t[tri_label == i]
        used, inverse = np.unique(sel, return_inverse=True)
        part = from_mesh(mf.Mesh64(vert_properties=np.ascontiguousarray(v[used]),
                                   tri_verts=np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.uint64)))
        if not part.is_empty():
            out.append(part)
    return out


def simplify(man: mf.Manifold, tolerance: float) -> mf.Manifold:
    """man with edges shorter than tolerance collapsed onto vertices it already has, so nothing moves more than
    tolerance: 3.x's simplify. 4.x's simplify places vertices anew (a roof's corner a little above the roof, say),
    so there the precision is set to the tolerance for a cleanup of degenerate triangles instead."""
    if not V4:
        return man.simplify(tolerance)
    if man.is_empty():
        return man
    scale = float(np.abs(np.asarray(man.bounding_box(), dtype=np.float64)).max())
    if scale <= 0:
        return man
    precision = man.get_precision()
    return man.with_precision(tolerance / scale).remove_degenerates().with_precision(precision)


def from_mesh(mesh: mf.Mesh) -> mf.Manifold:
    """The Manifold of a mesh; an empty one when the mesh isn't an oriented closed surface."""
    try:
        man = mf.Manifold(mesh)
    except ERRORS:
        return mf.Manifold()
    return man if man.status() == mf.Error.NoError else mf.Manifold()


def extrude(cs: mf.CrossSection, height: float) -> mf.Manifold:
    """cs extruded upwards by height; empty when there is no height or no cross section."""
    if not height > 0 or cs.is_empty():
        return mf.Manifold()
    return cs.extrude(height)
