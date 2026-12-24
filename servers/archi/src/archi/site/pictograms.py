"""Bicycles (P-23) and wheelchairs (P-24) painted on the road, read from the orthophoto.

They are read the way words are (words.py): the regulation's figure, traced once (symbols.traced), is laid on the
photo's contrast, how far each pixel stands above the road beside it, and asked how well it fits.

1. Search. Both figures are slid over the whole ground in cells of COARSE_M, turned by every STEP_DEG: a wheelchair
   stands across its bay and a bicycle along its own path, so the road's course says nothing about either. Nor does the
   paint mask help: strokes this thin are crumbs in it, or one patch with the line beside them.
2. Fit. Where a figure looks like one by SEARCH_FIT it is laid again in cells of FINE_M, in TURNS about its course, and
   moved and turned in small steps (SETTLE) to where it fits best: `fit` is its correlation with the ground, `lead` by
   how much that is more than the best of the plain shapes (_plain) fits there.
3. Choice. The roof of a car, a round lid or a gap between two trees fits a wheelchair as well as a worn wheelchair
   does, but a plain disc or half of one fits it better still: a figure has to fit and to have a lead, a longer one the
   worse it fits (FIT_AND_LEAD). A bay for the disabled is painted blue, which no light between leaves is: the bluer the
   ground of a wheelchair than the road, the less is asked for. Of figures on the same ground the better one stays.

On 41 photos of 36 Polish towns this reads 276 figures; looked at one by one (2026-12-23), 273 of them are what it says.

White hardly stands out from a light blue in the photo's brightest channel, the one all signs are read in. So where the
ground is blue, blue_bays.py looks for wheelchairs once more in the red channel, in which that blue is dark.

What is deliberately left out: the small bicycle of a cycle path (the P-23 mini), whose strokes are 6 cm wide, about one
pixel of the usual photo: nothing that fitted it was one.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import shapely
import shapely.affinity
from scipy import fft, ndimage
from shapely.geometry import MultiPolygon, Point, Polygon, box

from . import arrows, road_surface, stencils, symbols
from . import lane_detect as LD

SIGNS = ("P-23", "P-24")
COARSE_M = 0.1
STEP_DEG = 15.0
TILE = 128  # the road is gone over in squares of this many cells, a good size for the Fourier transform
APART_M = 0.9  # of the places that look like one sign, the best within this
SEARCH_FIT = {"P-23": 0.55, "P-24": 0.58}  # the least fit in the search that is worth a second look,
SEARCH_LESS = 0.36  # and no more than this below what it has to come to with its lead
FINE_M = 0.05
FINE_CELLS = 63
TURNS = (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)
PULL_M = 0.2  # the fit moves the figure no further than this
BLUR_M = 0.07  # the photo's blur, as the figures are drawn
RIM_M = 0.1  # bare ground asked for about each figure
SETTLE = ((0.03, 1.5), (0.015, 0.75))  # (metres, degrees), so many steps of each at most:
SETTLE_STEPS = 4
LEVEL = 8.0  # a figure's paint is brighter than the ground by this much at least
FIT = 0.55
FIT_AND_LEAD = {"P-23": 0.84, "P-24": 1.0}
BLUE = 30.0  # four fifths of a wheelchair's ground this much bluer than the road (its blue channel less its red one)
BLUE_LESS = 0.24  # lower its limit by this, and ground less blue by its share of it
BLUE_AT_ALL = 5.0  # leaves and cars that look like a wheelchair in a blue place are no bluer than this


@lru_cache(maxsize=1)
def _figures() -> dict[str, MultiPolygon]:
    """{sign: its figure, the middle of its box at the origin}."""
    out = {}
    for code in SIGNS:
        g = symbols.drawing(code)
        x0, y0, x1, y1 = g.bounds
        out[code] = shapely.affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)
    return out


def _plain(figure: MultiPolygon) -> dict[str, MultiPolygon]:
    """What the paint may be instead of the figure, each on ground of the figure's size (which two specks in the corners
    keep it to): the figure filled in, a disc, a ring, a half of the ground, a bar, a wedge."""
    x0, y0, x1, y1 = figure.bounds

    def disc(share: float) -> Polygon:
        return shapely.affinity.scale(Point(0, 0).buffer(1.0), 2 * x1 * share, 2 * y1 * share)

    shapes = {"filled": figure.convex_hull.buffer(-0.03), "disc": disc(0.35), "ring": disc(0.48) - disc(0.36),
              "far": box(x0, 0, x1, y1), "near": box(x0, y0, x1, 0), "left": box(x0, y0, 0, y1),
              "right": box(0, y0, x1, y1), "bar": box(-0.2, y0, 0.2, y1), "across": box(x0, -0.25, x1, 0.25),
              "wedge": Polygon([(x0, y0), (x1, y0), (0, y1)]), "point": Polygon([(x0, y1), (x1, y1), (0, y0)])}
    specks = [box(x0, y0, x0 + 0.01, y0 + 0.01), box(x1 - 0.01, y1 - 0.01, x1, y1)]
    return {name: MultiPolygon([g] + specks) for name, g in shapes.items()}


@lru_cache(maxsize=1)
def _banks() -> dict[str, tuple[stencils.Bank, stencils.Bank]]:
    """{sign: (its figure, the plain shapes)} for the fit."""
    return {code: tuple(stencils.Bank(d, FINE_M, FINE_CELLS, RIM_M, BLUR_M) for d in ({code: g}, _plain(g)))
            for code, g in _figures().items()}


def _spectra(kernels: list[np.ndarray]) -> np.ndarray:
    n = len(kernels[0])
    k = np.zeros((len(kernels), TILE, TILE), dtype=np.float32)
    k[:, :n, :n] = kernels
    return np.conj(fft.rfft2(np.roll(k, (-(n // 2), -(n // 2)), axis=(1, 2))))


@lru_cache(maxsize=2)
def _turned(cell: float) -> tuple[int, dict[str, tuple[np.ndarray, ...]]]:
    """(how many cells the figures reach from their middles, {sign: (the spectra of its pictures at every STEP_DEG, as
    a photo has them, rows from north to south; how much each weighs; the spectra of the ground they stand on, the same
    for a figure and that figure turned round; its cells)})."""
    reach = int(np.ceil(max(np.hypot(*g.bounds[2:]) + 1.5 * RIM_M for g in _figures().values()) / cell))
    n, out = 2 * reach + 1, {}
    for code, g in _figures().items():
        x0, y0, x1, y1 = g.bounds
        looks, grounds = [], []
        ground = box(x0 - RIM_M, y0 - RIM_M, x1 + RIM_M, y1 + RIM_M)
        for deg in np.arange(0.0, 360.0, STEP_DEG):
            look, stand = (stencils.raster(shapely.affinity.rotate(s, deg - 90.0, origin=(0, 0)), (0.0, 0.0), n, n,
                                           cell, blur)[::-1] for s, blur in ((g, BLUR_M), (ground, 0.001)))
            looks.append((look - (look * stand).sum() / stand.sum()) * stand)
            grounds.append(stand)
        grounds = grounds[:len(grounds) // 2]
        weigh = np.sqrt([(k * k).sum() for k in looks]).astype(np.float32)
        cells = np.array([k.sum() for k in grounds], dtype=np.float32)
        out[code] = _spectra(looks), weigh[:, None, None], _spectra(grounds), cells[:, None, None]
    return reach, out


@lru_cache(maxsize=1)
def _bare() -> np.ndarray:
    """[[x, y], ...]: the ground within a wheelchair's box that its paint does not reach."""
    figure = _figures()["P-24"]
    x0, y0, x1, y1 = figure.bounds
    at = np.stack(np.meshgrid(np.arange(x0, x1, FINE_M), np.arange(y0, y1, FINE_M)), axis=-1).reshape(-1, 2)
    return at[~shapely.contains_xy(figure.buffer(RIM_M), at)]


def _search(contrast: np.ndarray, looked: np.ndarray, taken: list[Any], photo: Any, signs: Any = SIGNS
            ) -> list[dict[str, Any]]:
    """What looks like a figure with its middle where it is `looked` for and off the signs `taken`: [{"sign", "at",
    "deg", "look"}], the best course for each place."""
    if taken:
        looked = looked & ~LD._mask(taken, (0, 0, photo.w, photo.h), photo.to_px)
    k = max(1, int(round(COARSE_M / photo.pixel)))
    h, w = (n // k for n in contrast.shape)
    ground = np.maximum(contrast[:h * k, :w * k], 0).reshape(h, k, w, k).mean(axis=(1, 3), dtype=np.float32)
    on = looked[k // 2::k, k // 2::k][:h, :w]
    reach, figures = _turned(round(k * photo.pixel, 4))
    figures = {code: figures[code] for code in signs}
    ground, use = np.pad(ground, ((reach, TILE), (reach, TILE))), TILE - 2 * reach
    look = {code: np.zeros((h, w), dtype=np.float32) for code in figures}
    turn = {code: np.zeros((h, w), dtype=np.int16) for code in figures}

    def back(spectrum: np.ndarray) -> np.ndarray:
        return fft.irfft2(spectrum, s=(TILE, TILE))[:, reach:reach + use, reach:reach + use]

    for i in range(0, h, use):
        for j in range(0, w, use):
            here = on[i:i + use, j:j + use]
            if not here.any():
                continue
            tile = ground[i:i + TILE, j:j + TILE]
            f, squares = fft.rfft2(tile), fft.rfft2(tile * tile)
            for code, (looks, weigh, stands, cells) in figures.items():
                mean = back(f * stands) / cells
                spread = np.sqrt(np.maximum(back(squares * stands) / cells - mean * mean, 1.0) * cells)
                r = (back(f * looks) / weigh / np.concatenate([spread, spread]))[:, :here.shape[0], :here.shape[1]]
                best = r.argmax(axis=0)
                turn[code][i:i + use, j:j + use] = best
                look[code][i:i + use, j:j + use] = np.where(here, np.take_along_axis(r, best[None], axis=0)[0], 0.0)
    out = []
    for code, r in look.items():
        near = int(round(APART_M / (k * photo.pixel))) | 1
        ii, jj = np.nonzero((r >= SEARCH_FIT[code]) & (r >= ndimage.maximum_filter(r, near)))
        for p, i, j in zip(photo.world((ii + 0.5) * k - 0.5, (jj + 0.5) * k - 0.5), ii, jj):
            out.append({"sign": code, "at": p, "deg": float(turn[code][i, j] * STEP_DEG), "look": float(r[i, j])})
    return out


def _lay(ground: Any, a: dict[str, Any]) -> dict[str, Any] | None:
    """The figure laid where it fits best near where the search found it; None where it does not fit by FIT."""
    (figure, plain), c, pull = _banks()[a["sign"]], FINE_CELLS // 2, int(round(PULL_M / FINE_M))
    deg = a["deg"] + np.array(TURNS)
    seen = stencils.patches(ground, np.repeat(a["at"][None, :], len(deg), axis=0), deg, FINE_CELLS, FINE_M)
    r, level = figure.over(seen, 1.0)[a["sign"]]
    near = r[:, c - pull:c + pull + 1, c - pull:c + pull + 1]
    k, i, j = np.unravel_index(np.argmax(near), near.shape)
    fit, i, j = float(near[k, i, j]), i + c - pull, j + c - pull
    if fit < FIT:
        return None
    other = max(float(p[0, i - 3:i + 4, j - 3:j + 4].max()) for p, _ in plain.over(seen[k:k + 1], 1.0).values())
    middle = stencils.beside(a["at"], deg[k], (j - c) * FINE_M, (i - c) * FINE_M)
    fit, middle, turn = _settled(ground, figure.looks[a["sign"]], fit, middle, float(deg[k]))
    geom = symbols.to_world(_figures()[a["sign"]], middle, stencils.unit(turn))
    return {"sign": a["sign"], "at": middle, "deg": turn % 360.0, "look": a["look"], "fit": fit, "lead": fit - other,
            "level": float(level[k, i, j]), "geom": geom, "ground": geom.convex_hull}


def _settled(ground: Any, look: np.ndarray, fit: float, at: np.ndarray, deg: float) -> tuple[float, np.ndarray, float]:
    """(the fit, the middle, the course) where a figure's picture fits best near by."""
    x, y = np.meshgrid(*((np.arange(n) - n // 2) * FINE_M for n in look.shape[::-1]))
    flat = (look - look.mean()) / np.sqrt(((look - look.mean()) ** 2).sum())

    def fits_at(p: np.ndarray, turn: float) -> float:
        d = stencils.unit(turn)
        g = ground.at(p[0] + d[1] * x + d[0] * y, p[1] - d[0] * x + d[1] * y)
        return float((flat * g).sum() / np.sqrt(max(((g - g.mean()) ** 2).sum(), g.size)))

    for step, turned in SETTLE:
        for _ in range(SETTLE_STEPS):
            near = [(stencils.beside(at, deg, dx * step, dy * step), deg + dt * turned)
                    for dx, dy, dt in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
            most, k = max((fits_at(*p), k) for k, p in enumerate(near))
            if most <= fit:
                break
            fit, (at, deg) = most, near[k]
    return fit, at, deg


def _least(a: dict[str, Any]) -> float:
    """What the fit of a figure and its lead have to come to."""
    return FIT_AND_LEAD[a["sign"]] - BLUE_LESS * float(np.clip(a["blue"] / BLUE, 0.0, 1.0))


def certain(a: dict[str, Any], least: float | None = None) -> bool:
    """Is it that figure? With `least` it has to be a wheelchair on blue ground whose fit and lead come to that."""
    if a["level"] < LEVEL or a["fit"] < FIT or least is not None and a["blue"] < BLUE_AT_ALL:
        return False
    return a["fit"] + a["lead"] >= (_least(a) if least is None else least)


def fits(contrast: np.ndarray, surface: np.ndarray, road: np.ndarray, looked: np.ndarray, photo: Any, taken: list[Any],
         signs: Any = SIGNS) -> list[dict[str, Any]]:
    """Every place where a figure fits the paint at all, `certain` or not, with its measures."""
    ground = arrows.Ground(contrast, photo, 0.0)
    blue = photo.rgb[..., 2].astype(np.int16) - photo.rgb[..., 0]
    own = road_surface.tint_of(blue, surface, road)

    def blueness(a: dict[str, Any]) -> float:
        if a["sign"] != "P-24":
            return 0.0
        d = stencils.unit(a["deg"])
        px = np.array(photo.to_px(a["at"] + _bare() @ np.array([[d[1], -d[0]], d])), dtype=np.int64)
        j, i = np.clip(px, 0, (photo.w - 1, photo.h - 1)).T
        return float(np.percentile(blue[i, j] - own[surface[i, j] // road_surface.TINT_V], 20))

    out = []
    for a in _search(contrast, looked, taken, photo, signs):
        a["blue"] = blueness(a)
        laid = _lay(ground, a) if a["look"] >= _least(a) - SEARCH_LESS else None
        if laid:
            out.append(dict(laid, blue=blueness(laid)))
    return out


def find(contrast: np.ndarray, surface: np.ndarray, road: np.ndarray, looked: np.ndarray, photo: Any, taken: list[Any],
         signs: Any = SIGNS, least: float | None = None, first: int = 0) -> list[dict[str, Any]]:
    """The bicycles and wheelchairs the photo shows: [{"id", "type" (the figure's name), "sign", "centre": [e, n],
    "direction": [de, dn] (unit, its foot to its top), "bearing_deg" (compass), "size": "full", "score" (its fit),
    "area_m2", "shape": [[outer, hole, ...], ...]}], in EPSG:2180, from west to east. `contrast` is how far each pixel
    stands above the brightness of the road beside it, that `surface`, `road` the carriageway, `looked` where the
    figures are looked for, `taken` the ground of the signs already read. Only `signs` are looked for, `certain` by
    `least` where it is given; the ids are counted from `first`."""
    kept: list[dict[str, Any]] = []
    for a in sorted(fits(contrast, surface, road, looked, photo, taken, signs), key=lambda a: -a["fit"]):
        if certain(a, least) and not any(a["ground"].intersects(b["ground"]) for b in kept):
            kept.append(a)
    out = []
    for n, a in enumerate(sorted(kept, key=lambda a: tuple(a["at"])), first):
        out.append({"id": f"symbol-{n}", "type": symbols.traced()[a["sign"]]["name"].split(" (")[0], "sign": a["sign"],
                    "centre": np.round(a["at"], 3).tolist(),
                    "direction": np.round(stencils.unit(a["deg"]), 4).tolist(),
                    "bearing_deg": round(float((90.0 - a["deg"]) % 360.0), 1), "size": "full",
                    "score": round(a["fit"], 2), "area_m2": round(float(a["geom"].area), 2),
                    "shape": symbols.rings_of(a["geom"]), "source": "orthophoto", "guessed": False, "traced": True})
    return out
