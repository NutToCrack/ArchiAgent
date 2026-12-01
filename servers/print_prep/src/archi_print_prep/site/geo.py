"""Coordinates: the Polish grid EPSG:2180 (PUWG 1992) and plain geometry helpers.

EPSG:2180 is a transverse Mercator projection of the GRS80 ellipsoid (central meridian 19°E,
scale 0.9993, false easting 500 000 m, false northing -5 300 000 m). The series below
(Krüger, to n³) round-trip to about a millimetre inside Poland, far below what a model shows.
Everything in Archi's site code uses (easting, northing) in metres.
"""

from __future__ import annotations

import math
import re

import numpy as np

A_GRS80 = 6378137.0
F_GRS80 = 1 / 298.257222101
LON0 = math.radians(19.0)
K0 = 0.9993
E0 = 500000.0
N0 = -5300000.0

_n = F_GRS80 / (2 - F_GRS80)
_A = A_GRS80 / (1 + _n) * (1 + _n**2 / 4 + _n**4 / 64)
_e = 2 * math.sqrt(_n) / (1 + _n)
_alpha = (_n / 2 - 2 * _n**2 / 3 + 5 * _n**3 / 16, 13 * _n**2 / 48 - 3 * _n**3 / 5, 61 * _n**3 / 240)
_beta = (_n / 2 - 2 * _n**2 / 3 + 37 * _n**3 / 96, _n**2 / 48 + _n**3 / 15, 17 * _n**3 / 480)
_delta = (2 * _n - 2 * _n**2 / 3 - 2 * _n**3, 7 * _n**2 / 3 - 8 * _n**3 / 5, 56 * _n**3 / 15)


def to_2180(lat: np.ndarray | float, lon: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Latitude/longitude in degrees (ETRS89, which OpenStreetMap in Poland matches) to easting, northing."""
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    lam = np.radians(np.asarray(lon, dtype=np.float64)) - LON0
    t = np.sinh(np.arctanh(np.sin(phi)) - _e * np.arctanh(_e * np.sin(phi)))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    x, y = xi.copy(), eta.copy()
    for j, a in enumerate(_alpha, start=1):
        x += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        y += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    return E0 + K0 * _A * y, N0 + K0 * _A * x


def from_2180(east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in EPSG:2180 to latitude, longitude in degrees."""
    xi = (np.asarray(north, dtype=np.float64) - N0) / (K0 * _A)
    eta = (np.asarray(east, dtype=np.float64) - E0) / (K0 * _A)
    xp, yp = xi.copy(), eta.copy()
    for j, b in enumerate(_beta, start=1):
        xp -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        yp -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xp) / np.cosh(yp))
    phi = chi.copy()
    for j, d in enumerate(_delta, start=1):
        phi += d * np.sin(2 * j * chi)
    lam = LON0 + np.arctan2(np.sinh(yp), np.cos(xp))
    return np.degrees(phi), np.degrees(lam)


def in_poland(east: float, north: float) -> bool:
    return 140_000 <= east <= 880_000 and 120_000 <= north <= 790_000


def parse_wkt_polygons(wkt: str) -> list[list[np.ndarray]]:
    """POLYGON / MULTIPOLYGON WKT (optionally with SRID=...;) to a list of polygons, each a list of rings."""
    body = wkt.split(";", 1)[1] if wkt.upper().startswith("SRID=") else wkt
    polygons = []
    for poly in re.findall(r"\(\(([^()]*(?:\)\s*,\s*\([^()]*)*)\)\)", body):
        rings = []
        for ring in re.split(r"\)\s*,\s*\(", poly):
            pts = [tuple(map(float, p.split()[:2])) for p in ring.split(",") if p.strip()]
            rings.append(np.array(pts, dtype=np.float64))
        polygons.append(rings)
    return polygons


def ring_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def bbox_of(points: np.ndarray) -> tuple[float, float, float, float]:
    lo, hi = points.min(axis=0), points.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])
