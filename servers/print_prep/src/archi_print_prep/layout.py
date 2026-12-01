"""Shelf packing of part footprints onto printer beds."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Placement:
    part: str
    plate: int  # 1-based
    x: float  # lower-left corner of the footprint on the bed, mm
    y: float
    rotated: bool  # turned 90 degrees about Z
    size_xy: tuple[float, float]  # footprint after rotation


def pack(parts: list[tuple[str, float, float]], bed_xy: tuple[float, float], spacing: float = 6.0,
         margin: float = 5.0) -> tuple[list[Placement], list[str]]:
    """Place (name, sx, sy) footprints on as few beds as a simple shelf packer manages.

    Returns the placements and the names of parts too big for an empty bed.
    """
    bx, by = bed_xy[0] - 2 * margin, bed_xy[1] - 2 * margin
    placements: list[Placement] = []
    too_big: list[str] = []
    items = []
    for name, sx, sy in parts:
        # lay the long side along X when it fits that way; shelves stay low
        if sx < sy and sy <= bx and sx <= by:
            items.append((name, sy, sx, True))
        elif sx <= bx and sy <= by:
            items.append((name, sx, sy, False))
        elif sy <= bx and sx <= by:
            items.append((name, sy, sx, True))
        else:
            too_big.append(name)
    items.sort(key=lambda it: (-it[2], -it[1]))

    plate, x, y, shelf_h = 1, 0.0, 0.0, 0.0
    for name, w, h, rot in items:
        if x > 0 and x + w > bx:  # next shelf
            x, y, shelf_h = 0.0, y + shelf_h + spacing, 0.0
        if y > 0 and y + h > by:  # next plate
            plate, x, y, shelf_h = plate + 1, 0.0, 0.0, 0.0
        placements.append(Placement(name, plate, margin + x, margin + y, rot, (w, h)))
        x += w + spacing
        shelf_h = max(shelf_h, h)
    return placements, too_big


def plate_count(placements: list[Placement]) -> int:
    return max((p.plate for p in placements), default=0)
