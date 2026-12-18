"""Mesh helpers shared by planning, preparation and the printability checks."""

from __future__ import annotations

import numpy as np
import trimesh

try:  # Embree makes ray casting ~50x faster; trimesh falls back to rtree without it.
    import embreex  # noqa: F401

    HAS_EMBREE = True
except ImportError:  # pragma: no cover - platform dependent
    HAS_EMBREE = False

RAY_SAMPLE_CAP = 200_000 if HAS_EMBREE else 30_000


def to_trimesh(verts: np.ndarray, faces: np.ndarray, process: bool = True) -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces), process=process)


CUT_SIDE_MM = 0.02  # a hit this close to the part's bounding box side counts as on that side


def ray_distances(mesh: trimesh.Trimesh, origins: np.ndarray, directions: np.ndarray,
                  open_sides: bool = False) -> np.ndarray:
    """Distance to the first hit along each ray, inf where the ray escapes.

    open_sides: a hit on the part's vertical sides (its bounding box in x and y) is no hit, for a ray that does
    not itself start on a side. For a tile of a site model those sides are cuts: the model goes on in the next
    tile, so a ray from a face inside the tile that leaves through one has measured only how close the face is to
    the cut, not a thin wall or a gap. A face on a side is measured as always (a fin lying on the edge is thin).
    """
    dist = np.full(len(origins), np.inf)
    if len(origins) == 0:
        return dist
    locations, index_ray, _ = mesh.ray.intersects_location(origins, directions, multiple_hits=False)
    if len(index_ray) and open_sides:
        lo, hi = mesh.bounds[0][:2], mesh.bounds[1][:2]

        def at_side(xy: np.ndarray) -> np.ndarray:
            return (np.abs(xy - lo) < CUT_SIDE_MM).any(axis=1) | (np.abs(xy - hi) < CUT_SIDE_MM).any(axis=1)

        leaves = at_side(locations[:, :2]) & ~at_side(origins[index_ray][:, :2])
        locations, index_ray = locations[~leaves], index_ray[~leaves]
    if len(index_ray):
        d = np.linalg.norm(locations - origins[index_ray], axis=1)
        # several hits per ray can come back on some backends; keep the nearest
        np.minimum.at(dist, index_ray, d)
    return dist


def sample_faces(mesh: trimesh.Trimesh, cap: int = RAY_SAMPLE_CAP, seed: int = 0) -> np.ndarray:
    """Face indices to measure: all of them, or an area-weighted sample when there are too many."""
    n = len(mesh.faces)
    if n <= cap:
        return np.arange(n)
    areas = mesh.area_faces
    p = areas / areas.sum() if areas.sum() > 0 else None
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=cap, replace=False, p=p))


def face_thickness(mesh: trimesh.Trimesh, faces: np.ndarray, eps: float, open_sides: bool = False) -> np.ndarray:
    """Through-thickness at each face: cast inward from the face centre to the opposite surface.

    Near-horizontal faces (tops, undersides, gently sloping terrain) are probed straight down or up:
    the material stacked under a surface is what matters for FDM, and a probe tilted along the normal
    of a long sliver face beside an edge would leave through the side wall and read as thin.
    """
    normals = mesh.face_normals[faces]
    directions = -normals.copy()
    flat = np.abs(normals[:, 2]) > 0.9
    directions[flat] = 0.0
    directions[flat, 2] = -np.sign(normals[flat, 2])
    origins = mesh.triangles_center[faces] + directions * eps
    return ray_distances(mesh, origins, directions, open_sides) + eps


def face_gap(mesh: trimesh.Trimesh, faces: np.ndarray, eps: float, open_sides: bool = False) -> np.ndarray:
    """Clear distance in front of each face: cast outward until the ray meets the model again."""
    normals = mesh.face_normals[faces]
    origins = mesh.triangles_center[faces] + normals * eps
    return ray_distances(mesh, origins, normals, open_sides) + eps


def weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    if cum[-1] <= 0:
        return float(np.median(v))
    return float(v[np.searchsorted(cum, q * cum[-1])])


def element_thickness(verts: np.ndarray, faces: np.ndarray) -> float | None:
    """Typical thickness of one element, in the units of verts.

    Rays cast inward from every face; the area-weighted 20th percentile of the distances.
    For a wall that is its width, for a slab its depth, for a column its smaller side.
    """
    mesh = to_trimesh(verts, faces)
    if len(mesh.faces) == 0 or mesh.area <= 0:
        return None
    idx = sample_faces(mesh, cap=4000)
    eps = max(float(mesh.scale) * 1e-6, 1e-9)
    t = face_thickness(mesh, idx, eps)
    ok = np.isfinite(t) & (t > 4 * eps)
    if not ok.any():
        return None
    return weighted_percentile(t[ok], mesh.area_faces[idx][ok], 0.2)


def fit_on_bed(points_xy: np.ndarray, height: float, bed: tuple[float, float, float], margin: float) -> dict:
    """Whether a footprint fits the bed, and the rotation about Z that makes it fit best."""
    bx, by, bz = bed[0] - 2 * margin, bed[1] - 2 * margin, bed[2]
    lo, hi = points_xy.min(axis=0), points_xy.max(axis=0)
    ex, ey = (hi - lo).tolist()
    result = {"size_xy": [ex, ey], "rotation_deg": 0.0, "fits": False}

    def fits(a: float, b: float) -> bool:
        return (a <= bx and b <= by) or (b <= bx and a <= by)

    if fits(ex, ey):
        result["fits"] = height <= bz
        return result
    if len(points_xy) >= 3:
        try:
            transform, extents = trimesh.bounds.oriented_bounds_2D(points_xy)
            angle = float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0])))
            if fits(*extents):
                result.update(rotation_deg=round(angle, 2), size_xy_rotated=[float(e) for e in extents])
                result["fits"] = height <= bz
        except Exception:  # noqa: BLE001 - degenerate footprints simply don't rotate
            pass
    return result
