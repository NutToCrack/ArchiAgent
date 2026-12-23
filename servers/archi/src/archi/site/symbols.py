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

`find` reads the traced symbols (arrows.py reads the arrows): a patch of paint of a symbol's size, on the carriageway
and not already an arrow or a stripe, is compared with each traced drawing laid at the patch's place, turned the way
the direction field runs there (both ways, and a little either side), and matched when the paint and the drawing
lie on each other: the paint within MATCH_MEAN_M of the drawing on average and the drawing within that of the
paint, nine tenths of each within MATCH_FAR_M, and the paint's area and extents near the drawing's (AREA_RATIO,
EXTENT_RATIO): a dash in shadow lies as close to a bicycle's drawing as the blurred bicycle does, but it is three
times longer than wide. The distances are exact, from each paint pixel's centre to the drawing's polygon and from
the drawing's outline, sampled every SAMPLE_M, to the paint, so a drawing is never rasterized: a bicycle's tubes
are 0.10 m, two pixels on the usual photo, and a raster of them would be the blur it is matched against. A
drawing whose strokes the photo shows under MIN_STROKE_PX wide (the P-23 mini at 5 cm a pixel) is not looked
for.

What is deliberately left out: lettering (BUS, STOP), which has no drawing here yet; and any scaling of a drawing
to the paint: a symbol is painted at the standard's size or not at all, so the drawing is laid down at its size
and the paint is only asked where and which way.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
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

# matching the traced symbols
SIZE_M = (0.5, 2.8)  # a patch of a symbol's size: its extent either way
AREA_M2 = (0.15, 1.6)  # and its paint area (a bicycle is 0.7 m2, a mini one 0.3, the wheelchair 0.36)
ON_ROAD = 0.6  # the share of it that lies on the carriageway the photo shows
MEND_M = 0.15  # paint this close is one patch: a symbol's parts, worn apart
THICK_M = 0.22  # a symbol is drawn in strokes: no paint of it is thicker than this (its half width)
MATCH_MEAN_M = 0.04  # the paint lies this close to the drawing on average, and the drawing to the paint: the
# blur of a pixel either side of a true symbol gives 0.02 to 0.03, a patch of flecks of its size 0.05 and over
MATCH_FAR_M = 0.12  # and nine tenths of either within this of the other
AREA_RATIO = (0.7, 1.9)  # the paint's area over the drawing's: the paint blurs wider, never much narrower
EXTENT_RATIO = (0.75, 1.35)  # and its extent over the drawing's, along the drawing and across it
STROKE_M = 0.10  # the symbols are drawn in strokes this wide (the P-23 mini's are STROKE_M times its scale)
MIN_STROKE_PX = 1.5  # a drawing is looked for only where the photo shows its strokes this wide at least
SAMPLE_M = 0.05  # the drawing's outline is sampled this often for its distance to the paint
TURN_DEG = (-10.0, 0.0, 10.0)  # the drawing is tried this much either side of the field's course
FIELD_COHERENCE = 0.4  # the field says which way the symbol stands when it knows the course this well
FREE_STEP_DEG = 15.0  # otherwise every course is tried, this far apart
PAD_M = 0.6  # the crop around a patch, so that the drawing laid on it fits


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


def _score(pts: np.ndarray, laid: Any, to_paint: np.ndarray, box: tuple[int, int, int, int], photo: Any
           ) -> tuple[float, float]:
    """(the mean, the ninth decile) of how far the paint lies from the drawing and the drawing from the paint,
    whichever is worse, in metres: `pts` are the paint pixels' centres, `to_paint` the distance to the paint over
    the crop `box` (x0, y0, x1, y1) of the photo, `laid` the drawing in the world."""
    a = shapely.distance(shapely.points(pts), laid)
    outline = shapely.get_coordinates(shapely.segmentize(laid.boundary, SAMPLE_M))
    x0, y0, x1, y1 = box
    px_xy = np.asarray(photo.to_px(outline))
    col = np.clip(px_xy[:, 0].astype(int) - x0, 0, x1 - x0 - 1)
    row = np.clip(px_xy[:, 1].astype(int) - y0, 0, y1 - y0 - 1)
    b = to_paint[row, col]
    return max(float(a.mean()), float(b.mean())), max(float(np.percentile(a, 90)), float(np.percentile(b, 90)))


def find(paint: np.ndarray, looked: np.ndarray, photo: Any, field: Any, taken: list[Any],
         why: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """The traced symbols the paint shows: [{"id", "sign", "type", "centre", "direction", "bearing_deg",
    "score", "size", "shape"}], in EPSG:2180. `taken` are the shapes already read (arrows, zebra stripes), which
    a patch inside is not matched against. `why`, when given, counts the patches of a symbol's size that were
    not matched, by the reason."""
    px = photo.pixel

    def drop(reason: str) -> None:
        if why is not None:
            why[reason] = why.get(reason, 0) + 1
    mend = max(1, int(round(MEND_M / px)))
    closed = ndimage.binary_closing(paint, structure=np.ones((mend, mend), dtype=bool)) | paint
    labels, n = ndimage.label(closed, structure=np.ones((3, 3), dtype=int))
    if not n:
        return []
    tree = shapely.STRtree(taken) if taken else None
    pad = int(np.ceil(PAD_M / px))
    templates = [(code, scale, drawing(code, scale=scale)) for code, entry in traced().items()
                 for scale in ((1.0, float(entry["mini"])) if entry.get("mini") else (1.0,))
                 if STROKE_M * scale / px >= MIN_STROKE_PX]
    if not templates:
        return []
    out = []
    for k, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        hpx, wpx = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (SIZE_M[0] <= hpx * px <= SIZE_M[1] and SIZE_M[0] <= wpx * px <= SIZE_M[1]):
            continue
        patch = (labels[sl] == k) & paint[sl]
        area = float(patch.sum()) * px * px
        if not (AREA_M2[0] <= area <= AREA_M2[1]):
            drop("area")
            continue
        if float(looked[sl][patch].mean()) < ON_ROAD:
            drop("off the road")
            continue
        if float(ndimage.distance_transform_edt(np.pad(patch, 1)).max()) * px > THICK_M:
            drop("solid")
            continue  # a solid patch (a stripe's piece, an arrow's head), not strokes
        ii, jj = np.nonzero(patch)
        centre = photo.world(ii + sl[0].start, jj + sl[1].start).mean(axis=0)
        if tree is not None and len(tree.query(shapely.Point(centre), predicate="within")):
            drop("taken")
            continue
        # the crop the drawing is laid in: the patch with room around it
        y0, x0 = max(0, sl[0].start - pad), max(0, sl[1].start - pad)
        y1, x1 = min(paint.shape[0], sl[0].stop + pad), min(paint.shape[1], sl[1].stop + pad)
        box = (x0, y0, x1, y1)
        crop = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        crop[sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0] = patch
        to_paint = ndimage.distance_transform_edt(~crop) * px
        courses = []
        if field is not None and float(field.coherence_at(centre[None, :])[0]) >= FIELD_COHERENCE:
            v = field.orientation_at(centre[None, :])[0]
            if v.any():
                base = float(np.degrees(np.arctan2(v[1], v[0])))
                courses = [base + t + flip for flip in (0.0, 180.0) for t in TURN_DEG]
        if not courses:
            courses = list(np.arange(0.0, 360.0, FREE_STEP_DEG))
        best = None
        world = photo.world(ii + sl[0].start, jj + sl[1].start)
        pts = world - centre
        for code, scale, geom in templates:
            gx0, gy0, gx1, gy1 = geom.bounds
            if not (AREA_RATIO[0] <= area / geom.area <= AREA_RATIO[1]):
                continue
            for deg in courses:
                d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
                right = np.array([d[1], -d[0]])
                along, across = pts @ d, pts @ right
                if not (EXTENT_RATIO[0] <= float(np.ptp(along)) / (gy1 - gy0) <= EXTENT_RATIO[1]
                        and EXTENT_RATIO[0] <= float(np.ptp(across)) / (gx1 - gx0) <= EXTENT_RATIO[1]):
                    continue
                shift = (float((across.min() + across.max()) / 2 - (gx0 + gx1) / 2),
                         float((along.min() + along.max()) / 2 - (gy0 + gy1) / 2))
                laid = to_world(geom, centre, d, shift)
                mean, far = _score(world, laid, to_paint, box, photo)
                if best is None or mean < best[0]:
                    best = (mean, far, code, scale, d, laid)
        if best is None:
            drop("no drawing of its extents")
            continue
        if best[0] > MATCH_MEAN_M or best[1] > MATCH_FAR_M:
            drop("fit")
            continue
        mean, far, code, scale, d, laid = best
        score = round(1.0 - mean / MATCH_MEAN_M, 3)
        out.append({"id": f"symbol-{len(out)}", "sign": code, "type": traced()[code]["name"].split(" (")[0],
                    "centre": np.round(centre, 3).tolist(), "direction": np.round(d, 4).tolist(),
                    "bearing_deg": round(float(np.degrees(np.arctan2(d[0], d[1])) % 360.0), 1),
                    "score": score, "fit_m": [round(mean, 3), round(far, 3)], "size": "mini" if scale < 1.0 else "full", "area_m2": round(area, 2),
                    "shape": rings_of(laid), "source": "orthophoto", "guessed": False, "traced": True})
    return out
