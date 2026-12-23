"""Distances in the big, mostly empty masks of a photo. scipy's distance transform takes seconds on a photo of 27
million pixels, whatever is in it; here it is taken tile by tile, only where there is something, and only as far as it
is needed. Every distance is in pixels.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from scipy import ndimage

TILE_PX = 256


def _tiles(shape: tuple[int, int], reach: float) -> Iterator[tuple[tuple[slice, slice], ...]]:
    """(the slices of each tile, those of it widened by `reach` pixels, those of the tile in the widened one)."""
    m = int(np.ceil(reach)) + 1
    for i in range(0, shape[0], TILE_PX):
        for j in range(0, shape[1], TILE_PX):
            i0, j0 = max(0, i - m), max(0, j - m)
            i1, j1 = min(shape[0], i + TILE_PX), min(shape[1], j + TILE_PX)
            yield (slice(i, i1), slice(j, j1)), (slice(i0, i1 + m), slice(j0, j1 + m)), \
                (slice(i - i0, i1 - i0), slice(j - j0, j1 - j0))


def depth(mask: np.ndarray, reach: float) -> np.ndarray:
    """How far each true pixel lies from the nearest false one: exact up to `reach`, no less than that beyond."""
    out = np.zeros(mask.shape, dtype=np.float32)
    for tile, wide, own in _tiles(mask.shape, reach):
        if mask[tile].any():
            part = mask[wide]
            out[tile] = reach + 1 if part.all() else ndimage.distance_transform_edt(part)[own]
    return out


def within(mask: np.ndarray, reach: float) -> np.ndarray:
    """The pixels at most `reach` from a true one."""
    out = np.zeros(mask.shape, dtype=bool)
    for tile, wide, own in _tiles(mask.shape, reach):
        if mask[wide].any():
            out[tile] = ndimage.distance_transform_edt(~mask[wide])[own] <= reach
    return out


def spread(labels: np.ndarray, reach: float) -> np.ndarray:
    """Each pixel's nearest label (what is not 0) within `reach`, 0 where there is none."""
    out = np.zeros_like(labels)
    for tile, wide, own in _tiles(labels.shape, reach):
        part = labels[wide]
        if part.any():
            d, (i, j) = ndimage.distance_transform_edt(part == 0, return_indices=True)
            out[tile] = np.where(d <= reach, part[i, j], 0)[own]
    return out
