"""The road surface read from the orthophoto: every pixel of carriageway, whatever OpenStreetMap's width says.

The tracer needs to know where the road is, and the OpenStreetMap strip is a poor answer: a way's width is a class
default or a tag, so the outer lanes of a dual carriageway and the box of a junction lie outside it, and growing
the strip into asphalt-coloured ground reaches a car park behind the houses as readily as the missing lane, and
stops at the paving slabs of a tram crossing inside the junction. Here the photo is read in cells (CELL_M), each
described by what it looks like (brightness without the paint, colour, fine and coarse texture, edges, how much
of it is paint or a car), and a nearest-neighbour vote (K) against what this photo's own seed looks like
(the carriageway strips, the positives) and what its surroundings look like (the negatives: buildings, greenery,
the squares and the footways, which OpenStreetMap maps in cities) says of every cell whether it is asphalt. No
rule says what asphalt looks like: the photo says, so a shadowed, patched or sun-bleached surface is asphalt where
the seed has the same. The carriageway is then the seed grown through the asphalt cells, which may not cross a
barrier (a building, greenery, a footway's strip, a square, a tram reservation, the edge of the BDOT10k street
land), up to GROW_MAX_M from the seed; the paving inside it (a tram crossing, a car) is filled as a hole.

What this is not: a segmentation anyone trained. The labels are weak and this photo's own, so a site whose seed
is mostly under cars or trees gives a poor vote, and falls back to the seed grown by the brightness rule.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon

from . import lane_detect as LD

CELL_M = 0.2  # the cell a vote is cast for: a kerb is 0.15 m, a lane line 0.12, a cell is coarser than both
OPEN_M = 0.8  # the surface brightness is a grey opening this wide: the paint and the kerb stones fall out of it
COARSE_M = 1.0  # the coarse texture is the spread of cell brightness over this
SEED_IN_M = 0.3  # the positives: the carriageway strips drawn this much narrower than OpenStreetMap's width
SEED_MIN_HALF_M = 1.5  # (never under this half width), where the cell is neither unseen nor mostly paint
MARGIN_M = 0.5  # the seed itself (lane_trace.MARGIN_M): what is grown, and where a footway is on the road
PATH_HALF_M = 1.0  # a footway or cycleway is a negative and a barrier this far each side of its way
FOOTPRINT_M = 1.0  # a building, this much wider, is a negative and a barrier
GREEN_SHARE = 0.5  # a cell this green (lane_detect's green rule) is a negative and a barrier
LAND_BEYOND_M = 4.0  # outside the BDOT10k street land, this far beyond the seed, is a barrier: a yard, a car park
K = 25  # neighbours in the vote
TRAIN_MAX = 30000  # samples per class the vote is cast against
TRAIN_MIN = 300  # under this many of either class the photo cannot teach, and the brightness rule grows the seed
ASPHALT_P = 0.5  # a cell is asphalt at this share of the vote,
SURE_P = 0.8  # and surely asphalt at this one
GREEN_ROAD_M = 20.0  # a greenery area with this much carriageway line inside it was drawn over the street
UNSEEN_SHARE = 0.5  # a cell this much unseen (cars, trees, deep shade) casts no vote and is passed through
PAINT_SHARE = 0.4  # a cell this much paint (or car) is not a positive, though it may well be on the road
GROW_MAX_M = 12.0  # how far the carriageway may reach beyond the seed
HOLE_M2 = 400.0  # a hole in the carriageway up to this big is carriageway: a tram crossing's slabs, a bus
EDGE_M = 1.0  # a hole that touches the photo's edge is not a hole
TINT_V = 16  # the road's colour is read for every so many levels of surface brightness, a shadow being bluer than the
TINT_SHARE = 0.05  # sun, from the levels this share of the road lies at: what is rarer in it is a kerb or a car


def _opened(value: np.ndarray, pixel: float) -> np.ndarray:
    n = max(3, int(round(OPEN_M / pixel)) | 1)
    return ndimage.grey_opening(value, size=(n, n))


def tint_of(channel: np.ndarray, surface: np.ndarray, road: np.ndarray) -> np.ndarray:
    """What the bare road has in a colour channel (or in the difference of two), its median over the pixels `road`, for
    each level of the surface's brightness (surface // TINT_V): asphalt is grey underfoot and not in a photo, which has
    a cast of its own and is bluer in the shade than in the sun."""
    every, bare, there = np.arange(256 // TINT_V), channel[road], surface[road] // TINT_V
    known = [k for k in every if np.count_nonzero(there == k) > TINT_SHARE * there.size]
    return np.interp(every, known, [np.median(bare[there == k]) for k in known]) if known else np.zeros(len(every))


def _cells(a: np.ndarray, cell: int, how: str = "mean") -> np.ndarray:
    """A per-cell statistic of a pixel array: the array cropped to whole cells, then reduced."""
    h, w = a.shape[0] // cell * cell, a.shape[1] // cell * cell
    b = a[:h, :w].reshape(h // cell, cell, w // cell, cell).astype(np.float32)
    if how == "mean":
        return b.mean(axis=(1, 3))
    if how == "std":
        return b.std(axis=(1, 3))
    raise ValueError(how)


def _mask_cells(shapes: list[Any], photo: LD.Photo, cell: int) -> np.ndarray:
    """The share of each cell inside the shapes."""
    if not shapes:
        return np.zeros((photo.h // cell, photo.w // cell), dtype=np.float32)
    m = LD._mask(shapes, (0, 0, photo.w, photo.h), photo.to_px)
    return _cells(m, cell)


def _strips(roads: list[dict[str, Any]], level: str, half: Any) -> list[Any]:
    out = []
    for r in roads:
        if r.get("level") != level or len(r.get("line", [])) < 2:
            continue
        hw = half(float(r.get("width_m") or 0.0))
        if hw > 0:
            out.append(LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]).buffer(hw))
    return out


def _polygons(rings_list: list[Any] | None) -> list[Any]:
    out = []
    for rings in rings_list or []:
        if rings and len(rings[0]) >= 3:
            p = Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3])
            if p.is_valid and not p.is_empty:
                out.append(p)
    return out


def greenery_of(land: dict[str, Any], roads: list[dict[str, Any]]) -> list[Any]:
    """The greenery areas that are ground no car drives on. BDOT10k sometimes draws one area of low greenery over a
    whole junction, streets and all: one with a carriageway's line running GREEN_ROAD_M or more inside it says
    nothing about where the asphalt ends."""
    ways = [LineString(r["line"]) for r in roads
            if r.get("level") == "road" and len(r.get("line", [])) >= 2 and r.get("brunnel", "") != "tunnel"
            and r.get("service", "") != "parking_aisle"]
    areas = _polygons([p for k in ("high", "medium", "low") for p in (land.get(k) or [])])
    return [a for a in areas if sum(w.intersection(a).length for w in ways if w.intersects(a)) < GREEN_ROAD_M]


def features(photo: LD.Photo, cell: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(F, unseen, paint, green): per cell, the feature vector and the shares of pixels that are unseen (green,
    deep dark, coloured), paint or a car (far above the opened surface), and green."""
    c = photo.rgb.astype(np.int16)
    mx, mn = c.max(axis=2), c.min(axis=2)
    sat = mx - mn
    green = (c[:, :, 1] > c[:, :, 0] + 8) & (c[:, :, 1] > c[:, :, 2] + 8)
    opened = _opened(mx, photo.pixel)
    unseen = LD.hides(photo.rgb, opened)
    if photo.coarse:  # blurred ground would teach the vote what this photo's asphalt does not look like
        unseen |= LD._mask(photo.coarse, (0, 0, photo.w, photo.h), photo.to_px)
    above = mx - opened
    sx = ndimage.sobel(mx.astype(np.float32), axis=1)
    sy = ndimage.sobel(mx.astype(np.float32), axis=0)
    edge = np.hypot(sx, sy)
    v = _cells(opened, cell)
    coarse_n = max(3, int(round(COARSE_M / (cell * photo.pixel))) | 1)
    m1 = ndimage.uniform_filter(v, coarse_n, mode="nearest")
    m2 = ndimage.uniform_filter(v * v, coarse_n, mode="nearest")
    coarse = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    denom = (mx.astype(np.float32) + 1.0)
    F = np.stack([
        v,
        _cells(sat, cell),
        _cells((c[:, :, 0] - c[:, :, 2]) / denom, cell),
        _cells((c[:, :, 1] - c[:, :, 0]) / denom, cell),
        _cells(mx, cell, "std"),
        coarse,
        _cells(edge, cell),
        _cells(np.clip(above, 0, 80), cell),
    ], axis=-1).astype(np.float32)
    return (F, _cells(unseen, cell), _cells(above > LD.PAINT_ABOVE_ROAD, cell), _cells(green, cell))


def vote(F: np.ndarray, pos: np.ndarray, neg: np.ndarray, rng: Any = None) -> np.ndarray | None:
    """P(asphalt) per cell by K nearest labelled cells in feature space (robustly standardised), or None when
    either class has under TRAIN_MIN cells."""
    pi = np.flatnonzero(pos.ravel())
    ni = np.flatnonzero(neg.ravel() & ~pos.ravel())
    if len(pi) < TRAIN_MIN or len(ni) < TRAIN_MIN:
        return None
    rng = rng or np.random.default_rng(0)
    if len(pi) > TRAIN_MAX:
        pi = rng.choice(pi, TRAIN_MAX, replace=False)
    if len(ni) > TRAIN_MAX:
        ni = rng.choice(ni, TRAIN_MAX, replace=False)
    flat = F.reshape(-1, F.shape[-1])
    train = np.concatenate([flat[pi], flat[ni]])
    med = np.median(train, axis=0)
    iqr = np.percentile(train, 75, axis=0) - np.percentile(train, 25, axis=0)
    scale = np.where(iqr > 1e-6, iqr, 1.0)
    tree = cKDTree((train - med) / scale)
    labels = np.concatenate([np.ones(len(pi)), np.zeros(len(ni))])
    _, idx = tree.query((flat - med) / scale, k=K, workers=-1)
    return labels[idx].mean(axis=1).reshape(F.shape[:2]).astype(np.float32)


def surface(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
            land: dict[str, Any] | None = None) -> dict[str, Any]:
    """{"road": the carriageway pixels, "sure": the pixels surely asphalt (None without a vote), "p": the vote
    per cell, "cell": pixels per cell, "voted": whether the photo could teach}. `land` holds the job's
    street_land.json ("roads", "squares", "parking": lists of rings) and greenery.json ("high", "medium",
    "low") when it has them."""
    cell = max(2, int(round(CELL_M / photo.pixel)))
    F, unseen, paint, green = features(photo, cell)
    nci, ncj = F.shape[:2]
    seed_shapes = _strips(roads, "road", lambda w: w / 2 + MARGIN_M)
    seed = _mask_cells(seed_shapes, photo, cell) > 0.0
    core = _mask_cells(_strips(roads, "road", lambda w: max(SEED_MIN_HALF_M, w / 2 - SEED_IN_M)), photo, cell)
    pos = (core >= 0.9) & (unseen <= 0.2) & (paint <= PAINT_SHARE)
    footprints = [Polygon(b["footprint"]).buffer(FOOTPRINT_M) for b in buildings if len(b.get("footprint", [])) >= 3]
    land = land or {}
    greenery = greenery_of(land, roads)
    squares = _polygons(land.get("squares"))
    paths = _strips(roads, "path", lambda w: PATH_HALF_M)
    rails = _strips(roads, "rail", lambda w: max(1.5, w / 2))
    off_road = ~seed
    barrier = (_mask_cells(footprints, photo, cell) >= 0.5) | (green >= GREEN_SHARE)
    barrier |= (_mask_cells(greenery, photo, cell) >= 0.5) & off_road
    barrier |= (_mask_cells(squares, photo, cell) >= 0.5) & off_road
    barrier |= (_mask_cells(paths, photo, cell) >= 0.5) & off_road
    barrier |= (_mask_cells(rails, photo, cell) >= 0.5) & off_road
    street = _polygons(land.get("roads")) + squares + _polygons(land.get("parking"))
    if street:
        far = ndimage.distance_transform_edt(~seed) * cell * photo.pixel > LAND_BEYOND_M
        barrier |= (_mask_cells(street, photo, cell) < 0.5) & far
    neg = barrier & (unseen <= 0.5)
    p = vote(F, pos, neg)
    if p is None:
        return {"road": None, "sure": None, "p": None, "cell": cell, "voted": False}
    p[unseen > UNSEEN_SHARE] = np.nan
    passable = (np.isnan(p) | (p >= ASPHALT_P)) & ~barrier
    region = seed | passable
    labels, n = ndimage.label(region)
    touching = np.zeros(n + 1, dtype=bool)
    touching[np.unique(labels[seed])] = True
    touching[0] = False
    reach = ndimage.distance_transform_edt(~seed) * cell * photo.pixel <= GROW_MAX_M
    road = seed | (touching[labels] & reach)
    holes, n = ndimage.label(~road)
    if n:
        area = np.bincount(holes.ravel())[1:] * (cell * photo.pixel) ** 2
        edge_px = max(1, int(round(EDGE_M / (cell * photo.pixel))))
        rim = np.unique(np.concatenate([holes[:edge_px].ravel(), holes[-edge_px:].ravel(),
                                        holes[:, :edge_px].ravel(), holes[:, -edge_px:].ravel()]))
        small = np.zeros(n + 1, dtype=bool)
        small[1:] = area <= HOLE_M2
        small[rim] = False
        small[0] = False
        road |= small[holes]
    up = lambda m: np.repeat(np.repeat(m, cell, axis=0), cell, axis=1)
    full = np.zeros((photo.h, photo.w), dtype=bool)
    full[:nci * cell, :ncj * cell] = up(road)
    sure = np.zeros((photo.h, photo.w), dtype=bool)
    sure[:nci * cell, :ncj * cell] = up(np.nan_to_num(p, nan=0.0) >= SURE_P)
    return {"road": full, "sure": sure, "p": p, "cell": cell, "voted": True}
