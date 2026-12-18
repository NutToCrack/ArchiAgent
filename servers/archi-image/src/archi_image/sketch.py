"""A freehand sketch to massing blocks: the one route where nothing is measured and the result says so.

A sketch is not a drawing. It has no dimension strings, no title block, no wall pairs, no conventions to read
beyond one: a closed outline is a thing, and a number written inside it is how many storeys it has. So the
scale cannot be derived at all — the architect gives one length, and everything else follows from it. What
comes out is massing: blocks, at a plausible size, marked as a concept. Never an existing state, never a
survey, and never dressed up as either.

This is what most architects mean by "make a model from my sketch", and it is a fraction of the work of
reading a measured drawing, because it promises a fraction as much.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from archi.config import ArchiError

from .dxfread import Entity

SNAP_SHARE = 0.01  # ends closer than this share of the sketch's size are the same corner: a hand misses
MIN_BLOCK_SHARE = 0.002  # a face smaller than this share of the whole sketch is a scribble, not a block
MAX_STOREYS = 40
REFERENCES = ("width", "depth", "storey_height", "longest_side")


@dataclass
class Block:
    """One massing block: an outline, and how tall the sketch says it is."""

    outline: np.ndarray  # metres
    storeys: int
    storeys_source: str  # written | given
    height_m: float
    holes: list[np.ndarray] = field(default_factory=list)

    @property
    def area_m2(self) -> float:
        return float(Polygon(self.outline, [h for h in self.holes]).area)

    def as_dict(self) -> dict[str, Any]:
        return {"outline": [[round(float(v), 2) for v in p] for p in self.outline],
                "holes": [[[round(float(v), 2) for v in p] for p in h] for h in self.holes],
                "storeys": self.storeys, "storeys_source": self.storeys_source,
                "height_m": round(self.height_m, 2), "area_m2": round(self.area_m2, 1)}


def _storeys_written(text: str) -> int | None:
    """The number of storeys written inside a block, where the sketch says it: '4', '4k', '4 kond'."""
    raw = text.strip().lower().replace("kond.", "").replace("kond", "").replace("k", "").strip()
    if not raw.isdigit():
        return None
    value = int(raw)
    return value if 1 <= value <= MAX_STOREYS else None


def outlines(entities: Sequence[Entity]) -> list[Polygon]:
    """The closed shapes a sketch draws, in the file's own units.

    Strokes are joined before they are closed: a hand-drawn corner misses by a millimetre or two on the sheet,
    and a region that leaks through a gap is not a block.
    """
    lines: list[LineString] = []
    for e in entities:
        if e.kind == "line" and len(e.points) >= 2:
            pts = np.asarray(e.points, dtype=float)
            ring = np.vstack([pts, pts[:1]]) if e.closed and len(pts) > 2 else pts
            lines.append(LineString(ring))
        elif e.kind in ("arc", "circle"):
            lines.append(LineString(e.as_polyline()))
    if not lines:
        return []
    bounds = unary_union(lines).bounds
    size = max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    snap = max(size * SNAP_SHARE, 1e-9)
    grown = [LineString(_extend(np.asarray(line.coords), snap)) for line in lines]
    faces = [f for f in polygonize(unary_union(MultiLineString(grown)))]
    if not faces:
        return []
    biggest = max(f.area for f in faces)
    keep = [f for f in faces if f.area >= max(biggest * MIN_BLOCK_SHARE, 0.0)]
    return sorted(keep, key=lambda f: -f.area)


def _extend(points: np.ndarray, by: float) -> np.ndarray:
    """A stroke run on a little at both ends, so a corner the hand missed still closes."""
    if len(points) < 2:
        return points
    first, last = points[:2], points[-2:]
    a = first[0] - _unit(first[1] - first[0]) * by
    b = last[1] + _unit(last[1] - last[0]) * by
    return np.vstack([a, points, b])


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(*v))
    return v / n if n else np.array([1.0, 0.0])


def scale_from_reference(faces: Sequence[Polygon], what: str, metres: float, storeys: int) -> float:
    """File units to metres, from the one length the architect gives. There is nothing else to go on."""
    if what not in REFERENCES:
        raise ArchiError(f"reference must be one of {', '.join(REFERENCES)}, not '{what}'.")
    if not 0.2 <= metres <= 500.0:
        raise ArchiError(f"{metres} m is not a length to scale a sketch by. Give the real size of what you "
                         f"measured, in metres.")
    if not faces:
        raise ArchiError("No closed outline in the sketch. A massing block has to be drawn closed; a line that "
                         "does not come back on itself is not a block.")
    bounds = unary_union(faces).bounds
    width, depth = bounds[2] - bounds[0], bounds[3] - bounds[1]
    if what == "width":
        span = width
    elif what == "depth":
        span = depth
    elif what == "longest_side":
        span = max(width, depth)
    else:  # a storey height measured on an elevation sketch: the whole drawing is storeys tall
        span = depth / max(storeys, 1)
    if span <= 0:
        raise ArchiError("The sketch has no size in that direction.")
    return float(metres) / float(span)


def blocks(entities: Sequence[Entity], to_m: float, storeys: int, storey_height_m: float) -> list[Block]:
    """The massing: one block per closed outline, as tall as the sketch or the architect says."""
    labels = [e for e in entities if e.kind == "text" and len(e.points)]
    out: list[Block] = []
    for face in outlines(entities):
        shape = shapely_scale(face, to_m)
        written = [_storeys_written(t.text) for t in labels
                   if shape.contains(Point(np.asarray(t.points[0], dtype=float) * to_m))]
        found = next((v for v in written if v), None)
        count = found or storeys
        out.append(Block(outline=np.asarray(shape.exterior.coords)[:-1], storeys=count,
                         storeys_source="written" if found else "given",
                         height_m=count * storey_height_m,
                         holes=[np.asarray(r.coords)[:-1] for r in shape.interiors]))
    return out


def shapely_scale(face: Polygon, factor: float) -> Polygon:
    import shapely.affinity as affinity

    return affinity.scale(face, xfact=factor, yfact=factor, origin=(0.0, 0.0))


def solids(blocks_in: Sequence[Block]) -> Any:
    """The massing as one closed solid, ready for the print chain and the CAD writers."""
    import manifold3d as mf

    parts = []
    for block in blocks_in:
        ring = block.outline if _area(block.outline) > 0 else block.outline[::-1]
        cs = mf.CrossSection([[(float(x), float(y)) for x, y in ring]])
        for hole in block.holes:
            inner = hole if _area(hole) < 0 else hole[::-1]
            cs = cs - mf.CrossSection([[(float(x), float(y)) for x, y in inner]])
        parts.append(cs.extrude(max(block.height_m, 0.1)))
    if not parts:
        raise ArchiError("Nothing to extrude: no closed outline in the sketch.")
    return mf.Manifold.batch_boolean(parts, mf.OpType.Add)


def _area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0
