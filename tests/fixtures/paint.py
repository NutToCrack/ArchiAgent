"""A drawn orthophoto of a street, for the readers of road markings: paint on asphalt, worn, in the shade or under a
car. The street runs east through the middle of the picture; places are metres east and north of that middle."""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely.affinity
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import Polygon

from archi.site import lane_detect

E0, N0 = 364000.0, 362000.0
PIXEL = 0.05
FINER = 4  # drawn this many times finer than the photo, for soft edges
ASPHALT, PAINT = (96, 96, 100), (212, 212, 208)


class Photo(lane_detect.Photo):
    """The photo as the readers take it, without a file."""

    def __init__(self, rgb: np.ndarray):
        self.rgb = rgb
        self.h, self.w = rgb.shape[:2]
        self.e0, self.e1 = E0 - self.w * PIXEL / 2, E0 + self.w * PIXEL / 2
        self.n0, self.n1 = N0 - self.h * PIXEL / 2, N0 + self.h * PIXEL / 2
        self.px_e = self.px_n = self.pixel = PIXEL
        self.coarse: list[Any] = []


def box(e0: float, n0: float, e1: float, n1: float) -> Polygon:
    return Polygon([(e0, n0), (e1, n0), (e1, n1), (e0, n1)])


class Street:
    """`half` is the carriageway's half width; what lies beyond it is a pavement of about the same brightness."""

    def __init__(self, width: float = 32.0, height: float = 20.0, half: float = 8.0, turned: float = 0.0,
                 asphalt: Any = ASPHALT):
        self.w, self.h = round(width / PIXEL), round(height / PIXEL)
        self.half, self.turned = half, np.radians(turned)
        self.rgb = np.empty((self.h, self.w, 3), dtype=np.float32)
        self.rgb[:] = asphalt
        self.rails: list[dict[str, Any]] = []
        self.paved: list[Polygon] = []
        self.hidden: list[Polygon] = []

    def at(self, xy: Any) -> np.ndarray:
        """Places on the street in EPSG:2180: the whole street is turned about the middle by `turned` degrees."""
        c, s = np.cos(self.turned), np.sin(self.turned)
        return np.asarray(xy, dtype=np.float64)[..., :2] @ np.array([[c, s], [-s, c]]) + (E0, N0)

    def share(self, *shapes: Polygon) -> np.ndarray:
        """How much of each pixel the shapes cover, with the photo's blur."""
        img = Image.new("L", (self.w * FINER, self.h * FINER))
        d = ImageDraw.Draw(img)
        for g in shapes:
            for ring, fill in [(g.exterior, 255), *((r, 0) for r in g.interiors)]:
                d.polygon([(((e - E0) / PIXEL + self.w / 2) * FINER, (self.h / 2 - (n - N0) / PIXEL) * FINER)
                           for e, n in self.at(ring.coords)], fill=fill)
        small = np.asarray(img.resize((self.w, self.h), Image.BOX), dtype=np.float32) / 255
        return ndimage.gaussian_filter(small, 1.2)[..., None]

    def paint(self, *shapes: Polygon, left: float = 1.0, colour: Any = PAINT) -> "Street":
        """Shapes painted, with this much of the paint `left`."""
        share = self.share(*shapes) * left
        self.rgb = self.rgb * (1 - share) + np.array(colour, dtype=np.float32) * share
        return self

    def shade(self, shape: Polygon, light: float = 0.4, tint: Any = (0.9, 1.0, 1.15)) -> "Street":
        """What the shadow of a house leaves: this much of the light, bluer."""
        self.rgb = self.rgb * (1 - self.share(shape) * (1 - light * np.array(tint, dtype=np.float32)))
        return self

    def pave(self, shape: Polygon, colour: Any = (150, 142, 128)) -> "Street":
        """A pavement or an island that reaches into the street: it lies over the paint and is no road."""
        self.paved.append(shape)
        return self.paint(shape, colour=colour)

    def car(self, e: float, n: float) -> "Street":
        """A dark car 4.4 m long with a pale roof, across the street's paint."""
        self.paint(box(e - 2.2, n - 0.9, e + 2.2, n + 0.9), colour=(38, 40, 46))
        return self.paint(box(e - 0.9, n - 0.7, e + 1.1, n + 0.7), colour=(150, 152, 158))

    def hide(self, shape: Polygon, colour: Any) -> "Street":
        """What the mask knows for a car by its colour: nothing of the ground is seen there."""
        self.hidden.append(shape)
        return self.paint(shape, colour=colour)

    def roads(self) -> list[dict[str, Any]]:
        half = self.w * PIXEL / 2 + 5
        return [{"id": "osm-1", "level": "road", "kind": "secondary", "width_m": 2 * self.half,
                 "line": self.at([[-half, 0.0], [half, 0.0]]).tolist()}] + self.rails

    def look(self, noise: float = 2.5) -> dict[str, Any]:
        """What lane_trace.paint_mask gives the readers: {"photo", "bright", "road", "unseen", "roads"}."""
        rng = np.random.default_rng(5)
        grain = ndimage.gaussian_filter(rng.normal(0, 1, (self.h, self.w)), 1.0) * 3.5 * noise
        rgb = np.clip(self.rgb + grain[..., None], 0, 255).astype(np.uint8)
        reach = self.w * PIXEL
        road = self.share(box(-reach, -self.half, reach, self.half))[..., 0] > 0.5
        road &= self.share(*self.paved)[..., 0] <= 0.5
        return {"photo": Photo(rgb), "bright": rgb.max(axis=2), "road": road,
                "unseen": self.share(*self.hidden)[..., 0] > 0.5, "roads": self.roads()}


def lay(drawing: Any, e: float = 0.0, n: float = 0.0, deg: float = 0.0) -> list[Polygon]:
    """A sign's drawing (x across, y the way of travel) laid on the street with its middle at (e, n), to be read by who
    drives along `deg` from east."""
    g = shapely.affinity.translate(shapely.affinity.rotate(drawing, deg - 90.0, origin=(0, 0)), e, n)
    return list(getattr(g, "geoms", [g]))


def zebra(first: float = -7.5, n: int = 16, e0: float = -2.0, e1: float = 2.0, skew: float = 0.0) -> list[Polygon]:
    """The stripes of a zebra, half a metre wide and one every metre, their ends `skew` metres further east per metre
    north."""
    out = []
    for k in range(n):
        y = first + k
        out.append(Polygon([(e0 + skew * y, y), (e1 + skew * y, y), (e1 + skew * (y + 0.5), y + 0.5),
                            (e0 + skew * (y + 0.5), y + 0.5)]))
    return out


def blocks(sign: str, e: float, first: float, n: int, skip: Any = (), way: int = 1) -> list[Polygon]:
    """A row of the blocks of P-11, P-13 or P-14 across the street, its first block's middle `first` north; the tips
    of triangles point east, or west with `way` -1."""
    from archi.site import rows

    step, outline = rows.BLOCKS[sign]
    return [Polygon([(e - way * y, first + k * step + x) for x, y in outline]) for k in range(n) if k not in skip]
