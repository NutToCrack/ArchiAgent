"""The photo's ground, turned: a piece of the orthophoto read in a frame that stands along a direction of one's choice.

Parking is painted in thin, worn, half hidden lines, and what gives them away is not one bright pixel but many in a row,
or a rhythm. Both are easy to add up once the lines stand upright in the picture, so bays.py and strips.py turn the
ground to the direction they look along. Brightness is taken as 100 x its logarithm, on which a shadow shifts the ground
and its paint alike: 10 on this scale is 10 % brighter, in the sun and out of it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage

SAMPLE_M = 0.05  # the samples of a turned frame,
COARSE_M = 0.10  # and those of the scans for directions and rhythms
SIDE_M = 0.30  # a line is as bright as it is above the ground this far to both sides of it


def _shrunk(a: np.ndarray, k: int) -> np.ndarray:
    """An image averaged over k x k pixels."""
    if k == 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3), dtype=np.float32)


class Ground:
    """A piece of the photo as parking is read from it: 100 x the logarithm of its brightness, and what of it shows no
    ground (leaves, black shadow)."""

    def __init__(self, photo: Any, shape: Any, pad: float = 2.0):
        x0, y0, x1, y1 = shape.bounds
        j0, i0 = max(0, int((x0 - pad - photo.e0) / photo.px_e)), max(0, int((photo.n1 - y1 - pad) / photo.px_n))
        j1, i1 = int((x1 + pad - photo.e0) / photo.px_e) + 1, int((photo.n1 - y0 + pad) / photo.px_n) + 1
        rgb = photo.rgb[i0:max(i1, i0 + 4), j0:max(j1, j0 + 4)]
        c = rgb.astype(np.int16)
        self.light = (100 * np.log(rgb.astype(np.float32).mean(axis=2) + 10)).astype(np.float32)
        green = (c[:, :, 1] > c[:, :, 0] + 8) & (c[:, :, 1] > c[:, :, 2] + 8)
        self.hidden = (green | (c.max(axis=2) < 20)).astype(np.float32)
        self.e0, self.n1 = photo.e0 + j0 * photo.px_e, photo.n1 - i0 * photo.px_n
        self.px_e, self.px_n = photo.px_e, photo.px_n
        self.k = max(1, int(round(COARSE_M / photo.px_e)))
        self.coarse, self.coarse_hidden = _shrunk(self.light, self.k), _shrunk(self.hidden, self.k)


class Frame:
    """Ground turned so that the direction `deg` stands upright: rows of samples follow one another along it (v),
    columns across it (u, to its right). Places in it are metres from its corner."""

    def __init__(self, shape: Any, deg: float, q: float = SAMPLE_M, pad: float = 1.0):
        a = np.radians(deg)
        self.v = np.array([np.cos(a), np.sin(a)])
        self.u = np.array([self.v[1], -self.v[0]])
        pts = shapely.get_coordinates(shape)
        x, y = pts @ self.u, pts @ self.v
        self.x0, self.y0 = float(x.min() - pad), float(y.min() - pad)
        self.q, self.deg = q, float(deg)
        self.w = int((x.max() + pad - self.x0) / q) + 1
        self.h = int((y.max() + pad - self.y0) / q) + 1

    def matrix(self, g: Ground, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(matrix, offset) from this frame's samples to the pixels of the ground's image shrunk k times."""
        pe, pn, o = g.px_e * k, g.px_n * k, self.u * self.x0 + self.v * self.y0
        return (np.array([[-self.v[1] * self.q / pn, -self.u[1] * self.q / pn],
                          [self.v[0] * self.q / pe, self.u[0] * self.q / pe]]),
                np.array([(g.n1 - o[1]) / pn - 0.5, (o[0] - g.e0) / pe - 0.5]))

    def take(self, g: Ground, image: np.ndarray, k: int = 1, empty: float = np.nan) -> np.ndarray:
        """The image in this frame, `empty` where it does not reach."""
        m, o = self.matrix(g, k)
        return ndimage.affine_transform(image, m, o, output_shape=(self.h, self.w), order=1, mode="constant",
                                        cval=empty, prefilter=False)

    def inside(self, shape: Any) -> np.ndarray:
        """Which samples lie in the shape."""
        img = Image.new("1", (self.w, self.h))
        d = ImageDraw.Draw(img)
        for p in getattr(shape, "geoms", [shape]):
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            for k, ring in enumerate([p.exterior, *p.interiors]):
                x, y = self.local(np.asarray(ring.coords)[:, :2])
                d.polygon(list(zip(x / self.q, y / self.q)), fill=0 if k else 1)
        return np.asarray(img)

    def ground(self, g: Ground, shape: Any) -> tuple[np.ndarray, np.ndarray]:
        """(brightness, where there is none to read: off the photo, outside the shape, under leaves)."""
        light = self.take(g, g.light)
        off = ~np.isfinite(light)
        bad = off | (self.take(g, g.hidden, empty=1.0) > 0.3) | ~self.inside(shape)
        return np.where(off, 0.0, light).astype(np.float32), bad

    def world(self, x: Any, y: Any) -> np.ndarray:
        return np.outer(self.x0 + np.atleast_1d(x), self.u) + np.outer(self.y0 + np.atleast_1d(y), self.v)

    def local(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return pts @ self.u - self.x0, pts @ self.v - self.y0


def polygons(shape: Any, least: float = 0.0) -> list[Any]:
    return [p for p in getattr(shape, "geoms", [shape]) if p.geom_type == "Polygon" and p.area > least]


def off(a: float, b: float) -> float:
    """How far one direction is off another, in degrees, 0 to 90."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


def course_of(a: Any, b: Any) -> float:
    """The direction from one point to another, in degrees, 0 to 180."""
    return float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])) % 180.0)


def contrast_along(light: np.ndarray, bad: np.ndarray, p: np.ndarray, q: np.ndarray, n: int = 24) -> np.ndarray:
    """Along segments from p to q ((m, 2), in metres of the frame): how much brighter each of n points on them is
    than the ground SIDE_M to both sides, (m, n), NaN where the photo does not show all three."""
    t = np.linspace(0.0, 1.0, n)[None, :, None]
    at = p[:, None] * (1 - t) + q[:, None] * t
    d = (q - p) / np.maximum(np.hypot(*(q - p).T), 1e-9)[:, None]
    across = np.column_stack([-d[:, 1], d[:, 0]])[:, None]

    def value(off: float) -> np.ndarray:
        total = np.zeros(at.shape[:2])
        for o in (off - 0.05, off, off + 0.05):
            j, i = np.moveaxis(np.round((at + across * o) / SAMPLE_M).astype(int), 2, 0)
            ok = (i >= 0) & (j >= 0) & (i < light.shape[0]) & (j < light.shape[1])
            i, j = np.clip(i, 0, light.shape[0] - 1), np.clip(j, 0, light.shape[1] - 1)
            total += np.where(ok & ~bad[i, j], light[i, j], np.nan)
        return total / 3

    return value(0.0) - np.fmax(value(-SIDE_M), value(SIDE_M)) + 0 * value(-SIDE_M) * value(SIDE_M)


def mean_known(contrast: np.ndarray) -> np.ndarray:
    """The mean of each segment's contrast, NaN where the photo shows less than half of it."""
    known = np.isfinite(contrast)
    n = known.sum(axis=1)
    return np.where(n >= 0.5 * contrast.shape[1], np.where(known, contrast, 0.0).sum(axis=1) / np.maximum(n, 1), np.nan)
