"""A synthetic floor plan, drawn the way a plan is drawn, for the recognition tests.

Nothing here is a scan: the point is to test what the recognizer makes of a drawing whose conventions are
known exactly, so a failure is the recognizer's and not the vectorizer's. Coordinates are metres, which is
what a sheet reads as once its scale is applied.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from archi.site.dxf import Dxf

WALL = 0.24
PART = 0.12


K = 1.0  # file units per metre: 1 for real metres, 1000/scale for a sheet in paper millimetres


def _run(dxf: Dxf, layer: str, points: list[tuple[float, float]]) -> None:
    dxf.polyline(layer, np.array(points, dtype=float) * K)


def write_plan(path: Path, door: bool = True, window: bool = True, partition: bool = True,
               stair: bool = True, axis: bool = True, labels: bool = True, scale: int | None = None,
               dimensions: bool = False, title: str = "") -> Path:
    """A 6 x 4 m plan: outer walls 24 cm, a partition, a door with its swing, a window, a stair, a grid axis.

    With `scale` the sheet is drawn in paper millimetres at 1:scale, the way a vectorized sheet comes back,
    with dimension lines and strings to measure it by; without it the coordinates are real metres.
    """
    global K
    K = 1.0 if scale is None else 1000.0 / scale
    dxf = Dxf()
    dxf.layer("WALLS", 7, 0.5)
    dxf.layer("THIN", 7, 0.13)
    dxf.layer("STAIRS", 7, 0.18)
    dxf.layer("AXES", 4, 0.13)
    dxf.layer("TEXT", 7, 0.13)
    w, h = 6.0, 4.0
    door_at = (2.0, 2.9)
    win_at = (3.0, 4.5)
    # the bottom wall, with the door's gap in both faces
    if door:
        for y in (0.0, WALL):
            _run(dxf, "WALLS", [(0.0, y), (door_at[0], y)])
            _run(dxf, "WALLS", [(door_at[1], y), (w, y)])
        dxf.arc("THIN", (door_at[0] * K, WALL / 2 * K), (door_at[1] - door_at[0]) * K, 0.0, 90.0)
    else:
        for y in (0.0, WALL):
            _run(dxf, "WALLS", [(0.0, y), (w, y)])
    # the top wall, with the window
    if window:
        for y in (h, h - WALL):
            _run(dxf, "WALLS", [(0.0, y), (win_at[0], y)])
            _run(dxf, "WALLS", [(win_at[1], y), (w, y)])
        _run(dxf, "THIN", [(win_at[0], h - WALL / 2), (win_at[1], h - WALL / 2)])
    else:
        for y in (h, h - WALL):
            _run(dxf, "WALLS", [(0.0, y), (w, y)])
    # the side walls
    for x in (0.0, WALL):
        _run(dxf, "WALLS", [(x, 0.0), (x, h)])
    for x in (w, w - WALL):
        _run(dxf, "WALLS", [(x, 0.0), (x, h)])
    if partition:
        for x in (3.0, 3.0 + PART):
            _run(dxf, "WALLS", [(x, WALL), (x, 1.2)])
            _run(dxf, "WALLS", [(x, 2.1), (x, h - WALL)])
    if stair:  # eight treads, 28 cm apart, 1.0 m wide, in the right-hand room
        for i in range(8):
            y = 0.6 + i * 0.28
            _run(dxf, "STAIRS", [(3.6, y), (4.6, y)])
    if axis:
        dxf.circle("AXES", (0.12 * K, -0.9 * K), 0.35 * K)
        dxf.text("AXES", (0.02 * K, -1.0 * K), 0.25 * K, "A")
        _run(dxf, "AXES", [(0.12, -0.55), (0.12, h + 0.6)])
    if labels:
        dxf.text("TEXT", (1.4 * K, 2.0 * K), 0.25 * K, "POKOJ")
        dxf.text("TEXT", (1.4 * K, 1.6 * K), 0.18 * K, "9,70 m2")
        dxf.text("TEXT", (4.4 * K, 3.2 * K), 0.25 * K, "KUCHNIA")
    if title:
        dxf.text("TEXT", (0.0, (h + 1.5) * K), 0.4 * K, title)
    if dimensions:  # a chain under the plan and one beside it, each with the real length in centimetres
        for (a, b), text, offset in (((0.0, 0.0), "600", (0.0, -0.5)), ((0.0, 0.0), "400", (-0.5, 0.0))):
            if text == "600":
                _run(dxf, "THIN", [(0.0 + offset[0], offset[1]), (w + offset[0], offset[1])])
                dxf.text("THIN", ((w / 2) * K, (offset[1] + 0.08) * K), 0.25 * K, text)
            else:
                _run(dxf, "THIN", [(offset[0], 0.0), (offset[0], h)])
                dxf.text("THIN", ((offset[0] + 0.08) * K, (h / 2) * K), 0.25 * K, text)
    dxf.write(path)
    return path


def write_sketch(path: Path, courtyard: bool = False, numbers: bool = True) -> Path:
    """A freehand massing sketch: two closed blobs drawn with a shaky hand, one with its storeys written in.

    The corners deliberately miss each other by a little, the way a hand does, so the test covers the snapping
    a sketch needs and a measured drawing does not.
    """
    dxf = Dxf()
    dxf.layer("SKETCH", 7, 0.5)
    dxf.layer("TEXT", 7, 0.13)
    # a block, drawn as four strokes that do not quite meet
    for a, b in (((0.0, 0.0), (10.0, -0.05)), ((10.02, 0.0), (10.0, 6.0)),
                 ((10.05, 6.02), (0.05, 6.0)), ((0.0, 6.03), (-0.02, 0.02))):
        dxf.polyline("SKETCH", np.array([a, b], dtype=float))
    # a second, smaller block beside it
    for a, b in (((12.0, 0.0), (18.0, 0.02)), ((18.01, 0.0), (18.0, 4.0)),
                 ((18.02, 4.01), (12.0, 4.0)), ((12.01, 4.02), (12.0, -0.01))):
        dxf.polyline("SKETCH", np.array([a, b], dtype=float))
    if courtyard:  # a hole inside the first block
        dxf.polyline("SKETCH", np.array([(3.0, 2.0), (7.0, 2.0), (7.0, 4.0), (3.0, 4.0)], dtype=float),
                     closed=True)
    if numbers:
        dxf.text("TEXT", (5.0, 3.0), 0.5, "4")
        dxf.text("TEXT", (15.0, 2.0), 0.5, "2")
    dxf.write(path)
    return path
