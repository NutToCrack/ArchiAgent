"""The one check that is a feasibility question: does a square of a given side fit inside the plot?

WT 2026 § 11 calls a plot narrow when a 16 x 16 m square does not fit in it. For a fixed orientation the
centres where a square fits are the plot eroded by the square, which is exact in plain geometry: the set of
centres c with c + S inside P is P minus the Minkowski sum of P's boundary with S, and the sum of one boundary
edge with a square is the convex hull of the edge's endpoints shifted by the square's four corners. Sweeping the
orientation over a quarter turn gives the answer; the tests check it against a small linear programme.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

STEP_DEG = 0.5
TOL_M2 = 1e-6


def _corners(side: float, angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    half = side / 2
    return np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) @ rot.T


def centres(polygon: Polygon, side: float, angle_deg: float) -> shapely.Geometry:
    """Where the centre of a square of `side`, turned by `angle_deg`, can stand so that the square lies in the
    polygon. Exact for any simple polygon, holes included."""
    corners = _corners(side, angle_deg)
    rings = [np.asarray(polygon.exterior.coords)] + [np.asarray(r.coords) for r in polygon.interiors]
    swept = []
    for ring in rings:
        for a, b in zip(ring[:-1], ring[1:]):
            pts = np.vstack([a + corners, b + corners])
            swept.append(shapely.convex_hull(shapely.MultiPoint(pts)))
    blocked = shapely.union_all(swept) if swept else Polygon()
    return polygon.difference(blocked)


def fits(shape: Polygon | MultiPolygon, side: float, step_deg: float = STEP_DEG) -> tuple[bool, float | None]:
    """Whether the square fits in any orientation, and the first orientation (degrees) where it does."""
    polygons = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    for angle in np.arange(0.0, 90.0, step_deg):
        for poly in polygons:
            if poly.area < side * side - TOL_M2:
                continue
            if centres(poly, side, float(angle)).area > TOL_M2:
                return True, float(angle)
    return False, None


def largest_square(shape: Polygon | MultiPolygon, step_deg: float = STEP_DEG, precision_m: float = 0.1) -> float:
    """The side of the largest square that fits, to `precision_m`, by bisection over `fits`."""
    polygons = list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape]
    hi = max(math.sqrt(p.area) for p in polygons) if polygons else 0.0
    lo = 0.0
    if hi <= 0:
        return 0.0
    while hi - lo > precision_m:
        mid = (lo + hi) / 2
        if fits(shape, mid, step_deg)[0]:
            lo = mid
        else:
            hi = mid
    return round(lo, 2)


def min_width(shape: Polygon | MultiPolygon) -> float:
    """The plot's width in the 2002 sense: the shorter side of its smallest enclosing rectangle."""
    rect = shape.minimum_rotated_rectangle
    pts = np.asarray(rect.exterior.coords)[:-1]
    sides = [float(np.linalg.norm(pts[i] - pts[(i + 1) % len(pts)])) for i in range(len(pts))]
    return round(min(sides), 2) if sides else 0.0
