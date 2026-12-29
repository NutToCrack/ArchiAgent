"""Coordinates: the Polish grids EPSG:2180 (PUWG 1992) and EPSG:2176-2179 (PUWG 2000), the grid of Lombardy
EPSG:7791 (RDN2008 / UTM zone 32N), and plain geometry helpers.

A site is worked in one grid, its own: EPSG:2180 in Poland, EPSG:7791 in Lombardy. Each tool that reads or writes a
job calls use_site with the job's grid first; to_site, from_site, site_to and to_site_from then go by it.

EPSG:2180 is a transverse Mercator projection of the GRS80 ellipsoid (central meridian 19°E,
scale 0.9993, false easting 500 000 m, false northing -5 300 000 m). PUWG 2000 is the same projection in four
zones 3° wide: zone 5 to 8 (EPSG:2176 to 2179) on the central meridians 15°, 18°, 21° and 24°E, scale 0.999923,
false easting zone × 1 000 000 + 500 000 m, false northing 0. The series below (Krüger, to n³) round-trip to
about a millimetre inside Poland, far below what a model shows. Everything in Archi's site code uses
(easting, northing) in metres, also for PUWG 2000, whose official axis order is northing first.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .. import i18n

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


# PUWG 2000: EPSG code -> zone, and each zone's central meridian
CRS_2000 = {"EPSG:2176": 5, "EPSG:2177": 6, "EPSG:2178": 7, "EPSG:2179": 8}
K0_2000 = 0.999923
CRS = ("EPSG:2180", *CRS_2000)
UTM32 = "EPSG:7791"
# EPSG:32632 is the same grid on WGS 84, within a metre of RDN2008: the region's services answer in it
CRS_LOMBARDY = (UTM32, "EPSG:32632")
LON0_UTM32, K0_UTM, E0_UTM = math.radians(9.0), 0.9996, 500000.0
CRS_NAMES = {UTM32: "RDN2008 / UTM zone 32N", "EPSG:32632": "WGS 84 / UTM zone 32N",
             "EPSG:2180": "ETRS89 / Poland CS92 (PUWG 1992)", "EPSG:2176": "ETRS89 / Poland CS2000 zone 5 (15°E)",
             "EPSG:2177": "ETRS89 / Poland CS2000 zone 6 (18°E)", "EPSG:2178": "ETRS89 / Poland CS2000 zone 7 (21°E)",
             "EPSG:2179": "ETRS89 / Poland CS2000 zone 8 (24°E)"}


def _tm_forward(lat: np.ndarray | float, lon: np.ndarray | float, lon0: float, k0: float, fe: float, fn: float
                ) -> tuple[np.ndarray, np.ndarray]:
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    lam = np.radians(np.asarray(lon, dtype=np.float64)) - lon0
    t = np.sinh(np.arctanh(np.sin(phi)) - _e * np.arctanh(_e * np.sin(phi)))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    x, y = xi.copy(), eta.copy()
    for j, a in enumerate(_alpha, start=1):
        x += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        y += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    return fe + k0 * _A * y, fn + k0 * _A * x


def _tm_inverse(east: np.ndarray | float, north: np.ndarray | float, lon0: float, k0: float, fe: float, fn: float
                ) -> tuple[np.ndarray, np.ndarray]:
    xi = (np.asarray(north, dtype=np.float64) - fn) / (k0 * _A)
    eta = (np.asarray(east, dtype=np.float64) - fe) / (k0 * _A)
    xp, yp = xi.copy(), eta.copy()
    for j, b in enumerate(_beta, start=1):
        xp -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        yp -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xp) / np.cosh(yp))
    phi = chi.copy()
    for j, d in enumerate(_delta, start=1):
        phi += d * np.sin(2 * j * chi)
    lam = lon0 + np.arctan2(np.sinh(yp), np.cos(xp))
    return np.degrees(phi), np.degrees(lam)


def to_2180(lat: np.ndarray | float, lon: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Latitude/longitude in degrees (ETRS89, which OpenStreetMap in Poland matches) to easting, northing."""
    return _tm_forward(lat, lon, LON0, K0, E0, N0)


def from_2180(east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in EPSG:2180 to latitude, longitude in degrees."""
    return _tm_inverse(east, north, LON0, K0, E0, N0)


def _zone_params(zone: int) -> tuple[float, float, float, float]:
    if zone not in (5, 6, 7, 8):
        raise ValueError(f"PUWG 2000 has zones 5 to 8, not {zone}")
    return math.radians(3.0 * zone), K0_2000, zone * 1_000_000.0 + 500_000.0, 0.0


def to_2000(lat: np.ndarray | float, lon: np.ndarray | float, zone: int) -> tuple[np.ndarray, np.ndarray]:
    """Latitude/longitude in degrees to easting, northing in PUWG 2000 zone 5 to 8."""
    return _tm_forward(lat, lon, *_zone_params(zone))


def from_2000(east: np.ndarray | float, north: np.ndarray | float, zone: int) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in PUWG 2000 zone 5 to 8 to latitude, longitude in degrees."""
    return _tm_inverse(east, north, *_zone_params(zone))


def from_2180_to(crs: str, east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in EPSG:2180 to easting, northing in crs (EPSG:2180 or 2176 to 2179)."""
    if crs == "EPSG:2180":
        return np.asarray(east, dtype=np.float64), np.asarray(north, dtype=np.float64)
    return to_2000(*from_2180(east, north), CRS_2000[crs])


def to_2180_from(crs: str, east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in crs (EPSG:2180 or 2176 to 2179) to easting, northing in EPSG:2180."""
    if crs == "EPSG:2180":
        return np.asarray(east, dtype=np.float64), np.asarray(north, dtype=np.float64)
    return to_2180(*from_2000(east, north, CRS_2000[crs]))


def in_poland(east: float, north: float) -> bool:
    return 140_000 <= east <= 880_000 and 120_000 <= north <= 790_000


def in_lombardy(east: float, north: float) -> bool:
    """In the box around Lombardy, in EPSG:7791."""
    return 455_000 <= east <= 710_000 and 4_940_000 <= north <= 5_170_000


# ----------------------------------------------------------------------------- the site's grid

_site = "EPSG:2180"


def in_utm() -> bool:
    """Whether the site's grid is Lombardy's."""
    return site_crs() == UTM32


def use_site(crs: str) -> None:
    """Work in the grid of a job: its site.json's "crs"."""
    global _site
    _site = UTM32 if crs in CRS_LOMBARDY else "EPSG:2180"
    i18n.set_region("lombardy" if _site == UTM32 else None)


def site_crs() -> str:
    return _site


def output_crs() -> tuple[str, ...]:
    """The grids files of the site can be written in."""
    return CRS_LOMBARDY if _site == UTM32 else CRS


def height_datum() -> str:
    return "Genova 1942 (Italian national heights)" if _site == UTM32 else "PL-KRON86-NH"


def to_site(lat: np.ndarray | float, lon: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Latitude/longitude in degrees to easting, northing in the site's grid."""
    if _site == UTM32:
        return _tm_forward(lat, lon, LON0_UTM32, K0_UTM, E0_UTM, 0.0)
    return to_2180(lat, lon)


def from_site(east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in the site's grid to latitude, longitude in degrees."""
    if _site == UTM32:
        return _tm_inverse(east, north, LON0_UTM32, K0_UTM, E0_UTM, 0.0)
    return from_2180(east, north)


def site_to(crs: str, east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in the site's grid to easting, northing in crs, one of output_crs()."""
    if _site == UTM32:
        return np.asarray(east, dtype=np.float64), np.asarray(north, dtype=np.float64)
    return from_2180_to(crs, east, north)


def to_site_from(crs: str, east: np.ndarray | float, north: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Easting, northing in crs, one of output_crs(), to easting, northing in the site's grid."""
    if _site == UTM32:
        return np.asarray(east, dtype=np.float64), np.asarray(north, dtype=np.float64)
    return to_2180_from(crs, east, north)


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
