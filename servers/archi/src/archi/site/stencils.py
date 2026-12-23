"""Drawings laid on the orthophoto by correlation: what words.py and limits.py share.

A marking the regulation draws once is painted from that drawing, so it is looked for by sliding the drawing over the
photo's contrast (how far each pixel stands above the road beside it) and asking where the two rise and fall together.
The correlation does not mind how pale the paint is, only how well its shape shows. A `Bank` holds drawings as the
blurred pictures a photo would have of them; `patches` cuts the ground out along a course, `Bank.over` slides every
drawing over every patch at once, by the Fourier transform.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import fft, ndimage

from . import lane_detect as LD

TAKEN_M = 0.15  # the paint of a sign already read reaches this far beyond its drawing
PALE = 20  # so far above the road is looked at as paint too: paint in deep shade and old yellow paint are in no mask
AT_ONCE = 32  # so many patches at a time stay in the processor's cache


def paint_share(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, taken: list[Any], photo: Any, cell: float
                ) -> tuple[np.ndarray, np.ndarray, int]:
    """(the share of each cell that may be painted, but for the signs already `taken`; whether its middle is `looked`
    at; the cell's side in pixels, as near to `cell` metres as they come)."""
    paint = raw | (contrast >= PALE)
    if taken:
        paint &= ~LD._mask([g.buffer(TAKEN_M) for g in taken], (0, 0, photo.w, photo.h), photo.to_px)
    k = max(1, int(round(cell / photo.pixel)))
    h, w = paint.shape[0] // k, paint.shape[1] // k
    return (paint[:h * k, :w * k].reshape(h, k, w, k).mean(axis=(1, 3), dtype=np.float32),
            looked[k // 2::k, k // 2::k][:h, :w], k)


def unit(deg: float) -> np.ndarray:
    """The direction `deg` degrees from east."""
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


def beside(at: np.ndarray, deg: float, x: float, y: float) -> np.ndarray:
    """The place x metres to the right of `at` and y metres ahead of it, for who looks along `deg`."""
    d = unit(deg)
    return at + x * np.array([d[1], -d[0]]) + y * d


def raster(geom: Any, middle: tuple[float, float], nx: int, ny: int, cell: float, blur: float) -> np.ndarray:
    """The share of each cell a drawing paints, blurred by `blur` metres: nx by ny cells about `middle`, y up."""
    over = max(1, int(np.ceil(cell / 0.0125)))
    x, y = (m + (np.arange(k * over) - (k * over - 1) / 2) * cell / over for m, k in zip(middle, (nx, ny)))
    fine = shapely.contains_xy(geom, *np.meshgrid(x, y)).astype(np.float32)
    fine = ndimage.gaussian_filter(fine, blur * over / cell, mode="constant")
    return fine.reshape(ny, over, nx, over).mean(axis=(1, 3))


def patches(ground: Any, at: np.ndarray, deg: np.ndarray, n: int, cell: float) -> np.ndarray:
    """(poses x n x n): the ground (arrows.Ground) about each point, its x to the right of the course `deg` (from
    east), its y along it. `n` is odd, so that turning a patch round keeps its middle."""
    g = ((np.arange(n) - n // 2) * cell).astype(np.float32)
    x, y = np.meshgrid(g, g)
    a = np.radians(np.asarray(deg, dtype=np.float64))[:, None, None]
    c, s = np.cos(a), np.sin(a)
    return ground.at(at[:, 0, None, None] + s * x + c * y, at[:, 1, None, None] - c * x + s * y)


class Bank:
    """Drawings as kernels for patches of n by n cells, each `cell` metres wide, with `rim` metres of bare ground around
    each drawing and its paint blurred by `blur`. A list of drawings stands for how they look on the average."""

    def __init__(self, drawings: dict[Any, Any], cell: float, n: int, rim: float, blur: float):
        self.cell, self.n = cell, n
        self.looks: dict[Any, np.ndarray] = {}
        self.kernels: dict[Any, tuple[np.ndarray, float, tuple[int, int]]] = {}
        self.boxes: dict[tuple[int, int], np.ndarray] = {}
        for name, drawn in drawings.items():
            geoms = drawn if isinstance(drawn, list) else [drawn]
            x0, y0, x1, y1 = geoms[0].bounds
            nx, ny = (int(np.ceil((b - a + 2 * rim) / cell)) | 1 for a, b in ((x0, x1), (y0, y1)))
            look = np.mean([raster(g, ((x0 + x1) / 2, (y0 + y1) / 2), nx, ny, cell, blur) for g in geoms], axis=0)
            flat = look - look.mean()
            self.looks[name] = look
            self.kernels[name] = (self._spectrum(flat), float((flat * flat).sum()), (nx, ny))
            if (nx, ny) not in self.boxes:
                self.boxes[nx, ny] = self._spectrum(np.full((ny, nx), 1.0 / (nx * ny)))

    def _spectrum(self, kernel: np.ndarray) -> np.ndarray:
        ny, nx = kernel.shape
        k = np.zeros((self.n, self.n), dtype=np.float32)
        k[:ny, :nx] = kernel
        return np.conj(fft.rfft2(np.roll(k, (-(ny // 2), -(nx // 2)), axis=(0, 1))))

    def over(self, ground: np.ndarray, floor: float) -> dict[Any, tuple[np.ndarray, np.ndarray]]:
        """{drawing: (how it correlates with every patch when its middle lies on each cell, -1 to 1; how much brighter
        than the ground its paint is there)}. `floor` is the least variance of the ground, below which nothing shows."""
        def back(spectrum: np.ndarray) -> np.ndarray:
            return fft.irfft2(spectrum, s=(self.n, self.n))

        f, squares = fft.rfft2(ground), fft.rfft2(ground * ground)
        spread = {}
        for (nx, ny), box in self.boxes.items():
            mean = back(f * box)
            spread[nx, ny] = np.sqrt(np.maximum(back(squares * box) - mean * mean, floor) * (nx * ny))
        out = {}
        for name, (kernel, weight, size) in self.kernels.items():
            level = back(f * kernel) / np.float32(weight)
            out[name] = (level * np.float32(np.sqrt(weight)) / spread[size], level)
        return out
