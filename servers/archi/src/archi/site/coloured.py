"""Colour of the ground on the orthophoto, for what is painted as a whole and not in lines: the red ground of cycle ways
(red_ground.py) and the blue ground of the bays kept for the disabled (blue_bays.py).

A colour is measured as the ratio of two channels, not as their difference: a shadow takes about the same share of
every channel, so the ratio of a red lane stays what it is where the shadow of a house falls on it, and the difference
does not. Brightness and ratios are 100 x natural logarithms here, as in turned.py: 10 is 10 %.

What a photo calls grey is another matter. Each has a cast of its own, and shade is lit by the sky and bluer than the
sun. So each ratio is counted from what the bare carriageway of this photo has at the same brightness
(road_surface.tint_of): 0 is the colour of the road. On a small site a red lane may cover more of the carriageway than
anything else as bright, and would be the measure of itself. On 36 photos of Polish towns the road is at no brightness
more than 5 redder than grey, so a brightness at which it is redder than all of it by ROAD_RED says nothing about it.
Read again on squares of 160 m cut out of those photos, 105 of 112 pieces of red ground and 50 of 52 rows of blue bays
come out as on the whole photo, one of each is lost, and nothing is there that was not before.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import box

from . import lane_detect as LD
from . import masks, road_surface

CELL_M = 0.1  # the ground is looked at in cells of this size: a painted line is 0.12 m wide, a photo's pixel 0.05
ROAD_RED = 9.0  # where the carriageway is by so much redder than on the whole, most of what is as bright is painted
LOG = (100 * np.log(np.arange(256) + 10.0)).astype(np.float32)  # of a channel, black kept from running away


class Tones(NamedTuple):
    """The photo in cells: how much redder (red against green), yellower (green against blue) and bluer (blue against
    red) each is than the road, and its three channels, all 100 x logarithms."""

    red: np.ndarray
    yellow: np.ndarray
    blue: np.ndarray
    light: tuple[np.ndarray, np.ndarray, np.ndarray]
    e0: float
    n1: float

    def cell(self, xy: Any) -> np.ndarray:
        """Places of the world as (column, row) of the cells, the middle of the first one at (0, 0)."""
        xy = np.asarray(xy, dtype=np.float64)[..., :2]
        return np.stack([(xy[..., 0] - self.e0) / CELL_M - 0.5, (self.n1 - xy[..., 1]) / CELL_M - 0.5], axis=-1)

    def world(self, cr: Any) -> np.ndarray:
        cr = np.asarray(cr, dtype=np.float64)
        return np.stack([self.e0 + (cr[..., 0] + 0.5) * CELL_M, self.n1 - (cr[..., 1] + 0.5) * CELL_M], axis=-1)

    def mask(self, shapes: list[Any]) -> np.ndarray:
        """Which cells lie in the shapes."""
        h, w = self.red.shape
        if not shapes:
            return np.zeros((h, w), dtype=bool)
        return LD._mask(shapes, (0, 0, w, h), lambda xy: [((e - self.e0) / CELL_M, (self.n1 - n) / CELL_M)
                                                          for e, n in np.asarray(xy)[:, :2]])


def tones(photo: Any, road: np.ndarray) -> Tones:
    """The colours of a photo; `road` says which of its pixels are carriageway."""
    w, h = (max(1, round(m / CELL_M)) for m in (photo.e1 - photo.e0, photo.n1 - photo.n0))
    cells = np.asarray(Image.fromarray(photo.rgb).resize((w, h), Image.BOX))
    on = np.asarray(Image.fromarray(road).convert("L").resize((w, h), Image.BOX)) >= 128
    level = cells.max(axis=2)
    r, g, b = (LOG[cells[..., k]] for k in range(3))
    at, redder = level // road_surface.TINT_V, r - g
    most = ROAD_RED + (max(0.0, float(np.median(redder[on]))) if on.any() else 0.0)  # a warm photo is redder all over
    for k in np.unique(at[on]):
        if np.median(redder[on & (at == k)]) > most:
            on &= at != k

    def beyond_own(ratio: np.ndarray) -> np.ndarray:
        """From one level of brightness to the next the road's colour changes by up to 20: not in steps."""
        middles = (np.arange(256 // road_surface.TINT_V) + 0.5) * road_surface.TINT_V - 0.5
        own = np.interp(np.arange(256), middles, road_surface.tint_of(ratio, level, on))
        return ratio - own.astype(np.float32)[level]

    return Tones(beyond_own(r - g), beyond_own(g - b), beyond_own(b - r), (r, g, b), photo.e0, photo.n1)


def closed(m: np.ndarray, reach: float) -> np.ndarray:
    """A mask without the gaps narrower than twice `reach` cells: a line painted across it, a wire."""
    return ~masks.within(~masks.within(m, reach), reach) | m


def opened(m: np.ndarray, reach: float) -> np.ndarray:
    """A mask without what is narrower than twice `reach` cells."""
    return masks.within(masks.depth(m, reach + 1) > reach, reach) & m


def outline(m: np.ndarray, i0: int, j0: int, t: Tones) -> Any:
    """The ground of a mask whose first cell is (row i0, column j0), as polygons in the world."""
    runs = []
    for i, row in enumerate(m):
        at = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        for a, b in zip(at[::2], at[1::2]):
            runs.append(box(t.e0 + (j0 + a) * CELL_M, t.n1 - (i0 + i + 1) * CELL_M,
                            t.e0 + (j0 + b) * CELL_M, t.n1 - (i0 + i) * CELL_M))
    return shapely.union_all(runs)
