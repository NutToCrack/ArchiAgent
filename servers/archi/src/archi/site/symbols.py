"""Road-marking symbols as the standard draws them, placed where the photo reads one.

The photo gives a symbol's place, its way and its kind, not its shape: an arrow read from the paint is a blurred
patch 5 m long, and the model should show the arrow the road crew painted, not the blur. So each symbol has one
drawing here, taken from Załącznik 2 to the regulation on the technical conditions for road signs and signals
(Dz.U. 2019 poz. 2311), and `to_world` lays that drawing on the road at the place and in the way the reader gave.

The arrows (P-8a to P-8i, rys. 3.2.1.2 to 3.2.1.10, and the lane-end arrows P-9a and P-9b, rys. 3.2.2.1 and
3.2.2.2) and the give-way triangle (P-15) are put together from the measures of their figures: a shaft 0.15 m
wide, a straight head 0.75 m wide and 2.05 m long, a turn's band 0.75 m deep with a head 0.3 m out of it, in the
short size (5.0 m, roads up to 70 km/h) and the long one (7.5 m). Each comes out within 1 % of the area printed
beside its figure. The figures of the long P-8e and P-8h contradict themselves (100 cm where the total needs 145);
the printed area agrees with 145. One arrow is not in the regulation and is painted all the same, a left turn with
a U-turn on one shaft (P-8b+c here), drawn as Wrocław paints it. The bicycle (P-23, rys. 5.2.9.1) and the
wheelchair (P-24, rys. 5.2.9.2) have no dimensioned outline, only a figure on a 0.10 m grid, so they are traced
from that figure once and kept in data/road_symbols.json as polygons.

Every drawing is in its own frame: metres, x across (right positive), y the way the traffic goes, the arrow's
tail at y = 0 and the traced symbols centred. `to_world` turns it into the world.

The drawings are only laid here. The arrows are read by arrows.py, the bicycles and wheelchairs by pictograms.py; the
letters of BUS and STOP and the painted speed limits have drawings of their own (words.py, limits.py).
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

import numpy as np
import shapely.affinity
from shapely.geometry import MultiPolygon, Polygon

SHORT, LONG = "short", "long"  # a sign with one size in the regulation is kept under SHORT

# the drawings in cm, counter-clockwise, in the frame above, put together from the parts their figures share
_TAIL = [(-7.5, 0), (7.5, 0)]
_TURN = {SHORT: (80, 130, 120), LONG: (130, 180, 170)}  # a turn's head: how far it rises over its band, and the
# heights of the two halves of its outer edge


def _ahead(tip: float) -> list[tuple[float, float]]:
    """The straight head on the shaft, its point at `tip`."""
    return [(7.5, tip - 205), (37.5, tip - 205), (0, tip), (-37.5, tip - 205), (-7.5, tip - 205)]


def _left(low: float, size: str, ends: bool) -> list[tuple[float, float]]:
    """The left turn whose band leaves the shaft at `low`; `ends`: the shaft ends there, or goes on past it."""
    rise, a, b = _TURN[size]
    top = low + 175 + rise
    return [(7.5, low + 100) if ends else (-7.5, low + 115), (-67.5, low + 175), (-67.5, top), (-97.5, top - a),
            (-67.5, top - a - b), (-67.5, low + 75), (-7.5, low + 15)]


def _back(low: float) -> list[tuple[float, float]]:
    """The U-turn that leaves the shaft's left side at `low` and points back."""
    return [(-7.5, low + 115), (-67.5, low + 175), (-142.5, low + 100), (-142.5, 265), (-172.5, 265), (-135, 60),
            (-97.5, 265), (-127.5, 265), (-127.5, low + 15), (-67.5, low + 75), (-7.5, low + 15)]


def _mirror(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(-x, y) for x, y in pts][::-1]


def _mirrored(sizes: dict[str, list[Any]]) -> dict[str, list[Any]]:
    return {size: [_mirror(ring) for ring in rings] for size, rings in sizes.items()}


_P8B = {SHORT: [_TAIL + _left(245, SHORT, True)], LONG: [_TAIL + _left(445, LONG, True)]}
_P8E = {SHORT: [_TAIL + _ahead(500) + _left(35, SHORT, False)], LONG: [_TAIL + _ahead(750) + _left(145, LONG, False)]}
_P8G = {SHORT: [(7.5, 260), (67.5, 320), (67.5, 250), (97.5, 370), (67.5, 500), (67.5, 420), (0, 352.5)],
        LONG: [(7.5, 460), (67.5, 520), (67.5, 400), (97.5, 570), (67.5, 750), (67.5, 620), (0, 552.5)]}
_P9A = {SHORT: [[(145, 0), (145, 170), (15, 317.9), (15, 417.9), (-145, 500), (15, 114.1), (15, 224.1)]]}
# code: {size: [the outer ring, its holes]}
ARROWS: dict[str, dict[str, list[list[tuple[float, float]]]]] = {
    "P-8a": {SHORT: [_TAIL + _ahead(500)], LONG: [_TAIL + _ahead(750)]},
    "P-8b": _P8B,
    "P-8c": {SHORT: [_TAIL + [(7.5, 425), (-67.5, 500), (-142.5, 425), (-142.5, 265), (-172.5, 265), (-135, 60),
                              (-97.5, 265), (-127.5, 265), (-127.5, 340), (-67.5, 400), (-7.5, 340)]]},
    "P-8d": _mirrored(_P8B),
    "P-8e": _P8E,
    "P-8f": _mirrored(_P8E),
    "P-8g": {size: [_TAIL + half + _mirror(half[:-1])] for size, half in _P8G.items()},
    "P-8h": {size: [_TAIL + _mirror(_left(low, size, False)) + _ahead(tip) + _left(low, size, False)]
             for size, low, tip in ((SHORT, 35, 500), (LONG, 145, 750))},
    "P-8i": {SHORT: [_TAIL + _ahead(750) + _back(285)]},
    "P-8b+c": {SHORT: [_TAIL + _left(465, SHORT, True) + _back(265)]},
    "P-9a": _P9A,
    "P-9b": _mirrored(_P9A),
    "P-15": {SHORT: [[(-50, 330), (0, 0), (50, 330)], [(-22.46, 280), (22.46, 280), (0, 131.78)]],
             LONG: [[(-95, 500), (0, 0), (95, 500)], [(-49.75, 425), (49.75, 425), (0, 160.59)]]},
}
# what each says, as lanes.json names it
TYPES = {"P-8a": "straight", "P-8b": "left", "P-8c": "u_turn", "P-8d": "right", "P-8e": "straight_left",
         "P-8f": "straight_right", "P-8g": "left_right", "P-8h": "all", "P-8i": "straight_u_turn",
         "P-8b+c": "left_u_turn", "P-9a": "keep_left", "P-9b": "keep_right", "P-15": "give_way"}
NAMES = {"P-8a": "strzałka kierunkowa na wprost", "P-8b": "strzałka kierunkowa w lewo",
         "P-8c": "strzałka kierunkowa do zawracania", "P-8d": "strzałka kierunkowa w prawo",
         "P-8e": "strzałka kierunkowa na wprost lub w lewo", "P-8f": "strzałka kierunkowa na wprost lub w prawo",
         "P-8g": "strzałka kierunkowa w lewo lub w prawo",
         "P-8h": "strzałka kierunkowa na wprost, w lewo lub w prawo",
         "P-8i": "strzałka kierunkowa na wprost i do zawracania",
         "P-8b+c": "strzałka kierunkowa w lewo lub do zawracania", "P-9a": "strzałka naprowadzająca w lewo",
         "P-9b": "strzałka naprowadzająca w prawo", "P-15": "trójkąt podporządkowania", "P-23": "rower",
         "P-24": "miejsce dla pojazdu osoby niepełnosprawnej"}


def _traced() -> dict[str, Any]:
    with resources.files("archi.data").joinpath("road_symbols.json").open("r", encoding="utf-8") as f:
        return json.load(f)


_TRACED: dict[str, Any] | None = None


def traced() -> dict[str, Any]:
    """The traced symbols (data/road_symbols.json), read once."""
    global _TRACED
    if _TRACED is None:
        _TRACED = {k: v for k, v in _traced().items() if not k.startswith("_")}
    return _TRACED


def drawing(code: str, size: str = SHORT, scale: float = 1.0) -> MultiPolygon:
    """One symbol's drawing in its own frame (metres, x across, y the way of travel): an arrow in the `size`
    asked, a traced symbol scaled by `scale` (the P-23 mini is its `mini` share)."""
    if code in ARROWS:
        rings = [np.asarray(ring, dtype=np.float64) / 100.0 for ring in ARROWS[code][size]]
        return MultiPolygon([Polygon(rings[0], rings[1:])])
    entry = traced()[code]
    polys = [Polygon(np.asarray(rings[0]) * scale, [np.asarray(r) * scale for r in rings[1:]])
             for rings in entry["polygons"]]
    return MultiPolygon(polys)


def to_world(geom: Any, centre: np.ndarray, direction: np.ndarray, shift: tuple[float, float] = (0.0, 0.0)) -> Any:
    """A drawing laid on the ground: its frame's origin at `centre` + `shift` (across, along), its y along
    `direction` (unit, EPSG:2180)."""
    d = np.asarray(direction, dtype=np.float64)
    d /= max(float(np.linalg.norm(d)), 1e-9)
    right = np.array([d[1], -d[0]])
    sx, sy = shift
    o = np.asarray(centre, dtype=np.float64) + right * sx + d * sy
    # x along `right`, y along d: [[rx, dx], [ry, dy]] applied to (x, y)
    return shapely.affinity.affine_transform(geom, [right[0], d[0], right[1], d[1], o[0], o[1]])


def rings_of(geom: Any) -> list[list[list[list[float]]]]:
    """A geometry as lanes.json holds a symbol's shape: [[outer, hole, ...], ...], closed rings, rounded."""
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    out = []
    for p in polys:
        if p.is_empty or p.geom_type != "Polygon":
            continue
        rings = [np.round(np.asarray(p.exterior.coords), 3).tolist()]
        rings += [np.round(np.asarray(r.coords), 3).tolist() for r in p.interiors]
        out.append(rings)
    return out


def shape_of(rings: list[list[list[list[float]]]]) -> Any:
    """The geometry of a shape in lanes.json, the other way round."""
    return shapely.union_all([Polygon(r[0], r[1:]) for r in rings])
