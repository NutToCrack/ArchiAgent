"""Speed limits painted in the lane: the sign B-33 drawn on the asphalt, a red ring about a white field with the number.

The regulation draws the upright sign out into an ellipse (annex 2, 5.2.10 and table 5.4) of three sizes, so it is
looked for as the words are (words.py), by laying the drawing on the photo.

1. Spots. The white field is a solid patch about a metre wide with bare asphalt round it: a peak of the paint's share
   where its surroundings are not painted as well (a zebra, a car park).
2. Search. The field with its digits, as they look on the average of all the NUMBERS, is correlated with the contrast
   along the lane's course (arrows.courses) in each of the SIZES_M. The red ring wears off first and is no brighter than
   the asphalt to begin with, so it takes no part in this.
3. Ring. What fits is a sign if it is redder where its ring should be than inside it and outside it. On 41 photos of 36
   Polish towns three white fields fitted that were signs, and about as well another 17 (parts of cars and of roofs);
   none of these had a ring.
4. Number. The digits are those of the upright signs (annex 1, 1.4.3), drawn here from their measures. At 5 cm a pixel
   one worn sign hardly tells 30 from 50, so the signs of one street are read together: each is laid where a number fits
   it best, they are put over each other, white where any of them is, and the number that fits this best is theirs if it
   does so by CLEAR more than the next. How well it fits depends on where the photo's pixels fall on a stroke two of
   them wide, so it is the mean of nine readings, the cells moved between them (PLACES_M).
   That was set on 4,500 drawn signs, worn by a fifth to a half and blurred as the
   photo is: at most three in a hundred of the numbers taken were wrong, however worn (60 is the hardest, it is a 50 but
   for one stroke). Where no number is clear the sign is drawn without. A sign faces the way its number fits better by
   WAY, or the traffic where it is too worn to tell. OpenStreetMap's limit is not asked: at the only
   signs seen so far it said otherwise.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from typing import Any

import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon, box

from . import arrows, stencils, symbols

# across and along, and the numbers each may have: on streets up to 60 km/h, on faster ones, and outside towns
SIZES_M = {(1.4, 2.5): ("20", "30", "40", "50", "60"), (1.6, 3.2): ("40", "50", "60", "70", "80"),
           (1.7, 5.1): ("40", "50", "60", "70", "80", "90")}
FIELD = 0.79  # the white field's share of the sign both ways; the rest is the ring
NUMBER = (0.633, 0.457)  # the share of the sign's width and of its length the two digits take together
DIGITS_APART = 0.6  # in strokes, as everything about the digits
CELL_M = 0.1
CELLS = 81
SPOT_M = 0.4  # the paint's share is blurred this much before its peaks are taken,
SPOT_SHARE = 0.35  # which are at least this high,
AROUND_M, AROUND_SHARE = 3.2, 0.35  # with no more of their surroundings painted than this
TURNS = (-5.0, 0.0, 5.0)
REACH_M = (0.6, 1.5)  # a sign's middle lies this near to its spot, across and along (above and below its digits a long
#                       one has a spot each)
RIM_M = 0.35  # what lies about the white field: the ring, as dark as the asphalt, and some of that
BLUR_M = 0.07
SMOOTH_M = 0.05  # and the photo is smoothed this much, as cells of CELL_M ask
FIT = 0.77
RING, FAR = (0.83, 0.96), (1.2, 1.5)  # where the ring and the bare road beyond it are looked at, as shares of the sign
RED = 1.0  # the least redness of the ring over its field and over the road
FINE_M = 0.05
FINE_CELLS = 61
FINE_TURNS = (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0)
FINE_REACH_M = 0.15
PLACES_M = (-0.033, 0.0, 0.033)
INK_BLUR_M = 0.03
WIDE, TALL = (0.9, 1.0, 1.08), (0.8, 0.88, 0.95, 1.02)  # digits are painted a little off their measures
CLEAR = (0.08, 0.05, 0.04)  # for one sign, for two, for three and more read together
WAY = 0.1


def _disc(x: float, y: float, r: float) -> Polygon:
    return Point(x, y).buffer(r, 32)


def _ring(x: float, y: float, r: float) -> Polygon:
    return _disc(x, y, r).difference(_disc(x, y, r - 1))


@lru_cache(maxsize=1)
def digits() -> dict[str, Any]:
    """The digits of upright signs, from the measures of their drawings: in strokes, 6 high, x from the left, y up from
    the foot. They are built as the drawing has them, y down from the top, and turned over at the end."""
    out: dict[str, Any] = {"1": box(1, 0, 2, 6).union(box(0, 0, 1.1, 2).difference(_disc(0, 0, 1)))}

    def touch(p: tuple[float, float], c: tuple[float, float], r: float) -> tuple[float, float]:
        """Where the line from `p` touches the circle."""
        d = np.subtract(p, c)
        a = np.arctan2(d[1], d[0]) - np.arccos(r / np.hypot(*d))
        return float(c[0] + r * np.cos(a)), float(c[1] + r * np.sin(a))

    c = (2.25, 1.75)
    p, q = touch((2.0, 5.0), c, 1.75), touch((0.375, 5.5), c, 0.75)
    half = Polygon([c, (0, 1.75), (0, -1), (5, -1), (5, 2), (c[0] + 3 * (p[0] - c[0]), c[1] + 3 * (p[1] - c[1]))])
    out["2"] = shapely.union_all([_ring(*c, 1.75).intersection(half.buffer(1e-6)),
                                  Polygon([q, p, (2.0, 5.0), (2.0, 5.5), (0.375, 5.5)]).buffer(1e-6),
                                  Polygon([(0.375, 6), (0.375, 5.5), (1.2, 5.0), (3.75, 5), (3.75, 6)])])
    top, low = _disc(2, 1.62, 0.75), _disc(2, 4.12, 1.0)  # the two holes of 3 and 8
    out["3"] = shapely.union_all([_ring(2, 1.62, 1.75).difference(box(0, 1.5, 1.75, 3.4)),
                                  _ring(2, 4.12, 2.0).difference(box(-0.1, 2, 1.75, 4.25)), box(1.75, 2.36, 2.3, 3.13)]
                                 ).difference(top).difference(low)
    out["4"] = Polygon([(2.5, 0), (3.5, 0), (3.5, 3.5), (4.24, 3.5), (4, 4.5), (3.5, 4.5), (3.5, 6), (2.5, 6),
                        (2.5, 4.5), (0, 4.5), (0, 3.5)], [[(2.5, 1.4), (2.5, 3.5), (1, 3.5)]])
    out["5"] = shapely.union_all([_ring(1.76, 4, 2.0).intersection(box(1.76, 1.9, 4, 6.1)),
                                  Polygon([(0.5, 0), (3.5, 0), (3.5, 1), (1.42, 1), (1.33, 2.03), (1.76, 2.0),
                                           (1.76, 3.0), (0.24, 3.0)]),
                                  Polygon([(1.76, 5), (0.1, 4.74), (0, 5.74), (1.76, 6)])])
    out["6"] = _ring(2, 4, 2.0).union(Polygon([(2.34, -0.25), (3.52, -0.25), (2.08, 2.0), (1.1, 3.55), (0.28, 3.0)])
                                      ).difference(_disc(2, 4, 1.0))
    out["7"] = Polygon([(0, 0), (3.5, 0), (3.5, 0.7), (1.5, 6), (0.44, 6), (2.32, 1), (0, 1)])
    out["8"] = _disc(2, 1.62, 1.75).union(_disc(2, 4.12, 2.0)).difference(top).difference(low)
    out["9"] = shapely.affinity.rotate(out["6"], 180, origin=(2, 3))

    def nought(end: float, side: float) -> Any:
        """Two round ends and two long arcs that touch them."""
        lens = _disc(5.5, 3, side).intersection(_disc(-1.5, 3, side))
        y = 1.25 * side / (side - end)
        return shapely.union_all([_disc(2, 1.75, end), _disc(2, 4.25, end),
                                  lens.intersection(box(-1, 3 - y, 5, 3 + y))])

    out["0"] = nought(1.75, 5.5).difference(nought(0.75, 4.5))
    return {ch: shapely.affinity.scale(shapely.affinity.translate(g, 0, -6), 1, -1, origin=(0, 0))
            for ch, g in out.items()}


def number(text: str, wide: float, tall: float) -> Any:
    """The digits of a sign side by side, `wide` metres across all of them and `tall`, about the origin."""
    x, out = 0.0, []
    for ch in text:
        g = digits()[ch]
        out.append(shapely.affinity.translate(g, x - g.bounds[0], 0))
        x += g.bounds[2] - g.bounds[0] + DIGITS_APART
    g = shapely.union_all(out)
    x0, _, x1, _ = g.bounds
    return shapely.affinity.scale(shapely.affinity.translate(g, -(x0 + x1) / 2, -3), wide / (x1 - x0), tall / 6,
                                  origin=(0, 0))


def _ellipse(size: tuple[float, float], share: float = 1.0) -> Polygon:
    return shapely.affinity.scale(Point(0, 0).buffer(0.5, 32), size[0] * share, size[1] * share)


def drawing(size: tuple[float, float], text: str = "") -> tuple[Any, Any]:
    """(the white paint, the red) of a sign in its own frame: metres, x across, y the way of travel, from its middle."""
    white, red = _ellipse(size, FIELD), _ellipse(size).difference(_ellipse(size, FIELD))
    return (white.difference(number(text, size[0] * NUMBER[0], size[1] * NUMBER[1])) if text else white), red


@lru_cache(maxsize=1)
def _signs() -> stencils.Bank:
    return stencils.Bank({size: [drawing(size, text)[0] for text in texts] for size, texts in SIZES_M.items()}, CELL_M,
                         CELLS, RIM_M, BLUR_M)


@lru_cache(maxsize=None)
def _fine(size: tuple[float, float]) -> stencils.Bank:
    n = int((size[1] * FIELD + 2 * RIM_M + 2 * FINE_REACH_M) / FINE_M) | 1
    return stencils.Bank({size: [drawing(size, text)[0] for text in SIZES_M[size]]}, FINE_M, n, RIM_M, BLUR_M)


@lru_cache(maxsize=None)
def _numbers(size: tuple[float, float]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(the numbers a sign of this size may have, each as wide and as tall as it is painted; how each looks, dark on
    white, over the part of the field about it, as unit vectors about their mean; the cells of that part, rows and
    columns from the sign's middle)."""
    nx, ny = (int(np.ceil((s * share * most + 0.1) / FINE_M)) | 1
              for s, share, most in zip(size, NUMBER, (WIDE[-1], TALL[-1])))
    i, j = np.mgrid[-(ny // 2):ny // 2 + 1, -(nx // 2):nx // 2 + 1]
    field = np.hypot(j * FINE_M / size[0], i * FINE_M / size[1]) <= FIELD / 2
    texts, looks = [], []
    for text in SIZES_M[size]:
        for w in WIDE:
            for t in TALL:
                drawn = number(text, size[0] * NUMBER[0] * w, size[1] * NUMBER[1] * t)
                texts.append(text)
                looks.append(-stencils.raster(drawn, (0.0, 0.0), nx, ny, FINE_M, INK_BLUR_M)[field])
    return texts, _unit_rows(np.array(looks)), np.stack([i[field], j[field]])


def _unit_rows(v: np.ndarray) -> np.ndarray:
    v = v - v.mean(axis=-1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _about(v: np.ndarray, cells: np.ndarray, reach: int) -> np.ndarray:
    """(places x cells): the `cells` of a picture about each place within `reach` of its middle, as unit vectors."""
    d = np.arange(-reach, reach + 1) + len(v) // 2
    return _unit_rows(v[cells[0] + np.repeat(d, len(d))[:, None], cells[1] + np.tile(d, len(d))[:, None]])


@lru_cache(maxsize=None)
def _zones(size: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points every 5 cm on the ring, on the field inside it and on the road about it, in the sign's frame."""
    x, y = (np.arange(-FAR[1] * s / 2, FAR[1] * s / 2 + 0.05, 0.05) for s in size)
    p = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    r = 2 * np.hypot(p[:, 0] / size[0], p[:, 1] / size[1])
    return tuple(p[(r >= a) & (r <= b)] for a, b in (RING, (0.0, FIELD - 0.05), FAR))


def spots_of(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, taken: list[Any], photo: Any) -> np.ndarray:
    """[[e, n], ...]: the middles of solid patches of paint of a white field's size."""
    share, looked, k = stencils.paint_share(contrast, raw, looked, taken, photo, CELL_M)
    cell = k * photo.pixel
    blur = ndimage.gaussian_filter(share, SPOT_M / cell)
    around = ndimage.uniform_filter(share, int(round(AROUND_M / cell)) | 1)
    peak = ndimage.maximum_filter(blur, int(round(1.0 / cell)) | 1) == blur
    ii, jj = np.nonzero(peak & (blur >= SPOT_SHARE) & (around <= AROUND_SHARE) & looked)
    return photo.world((ii + 0.5) * k - 0.5, (jj + 0.5) * k - 0.5) if len(ii) else np.zeros((0, 2))


def fits(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]], field: Any,
         taken: list[Any], least: float = FIT) -> list[dict[str, Any]]:
    """Every place where the white field fits the paint by `least`, best first and one to a place: [{"at", "deg" (its
    course from east, one way or the other), "size", "fit", "red" (how much redder the ring is than what lies about
    it)}]."""
    spots = spots_of(contrast, raw, looked, taken, photo)
    lines = [LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    if not len(spots) or field is None:
        return []
    spot, course = arrows.courses(spots, field, lines)
    ground = arrows.Ground(contrast, photo, SMOOTH_M)
    at, deg = np.repeat(spots[spot], len(TURNS), axis=0), (course[:, None] + np.array(TURNS)).ravel()
    g = np.abs(np.arange(CELLS) - CELLS // 2) * CELL_M
    near = (g[:, None] <= REACH_M[1] + 1e-6) & (g[None, :] <= REACH_M[0] + 1e-6)
    found = []
    for start in range(0, len(at), stencils.AT_ONCE):
        part = slice(start, start + stencils.AT_ONCE)
        for size, (r, _) in _signs().over(stencils.patches(ground, at[part], deg[part], CELLS, CELL_M), 1.0).items():
            r = np.where(near, r, 0.0).reshape(len(r), -1)
            best = r.argmax(axis=1)
            for k in np.flatnonzero(r[np.arange(len(r)), best] >= least):
                i, j = ((int(v) - CELLS // 2) * CELL_M for v in divmod(int(best[k]), CELLS))
                row = start + k
                found.append({"at": stencils.beside(at[row], deg[row], j, i), "deg": float(deg[row]), "size": size,
                              "fit": float(r[k, best[k]])})
    kept: list[dict[str, Any]] = []
    if found:
        rgb = photo.rgb.astype(np.int16)
        reds = arrows.Ground(rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2]), photo, 0.0)
        for a in sorted(found, key=lambda a: -a["fit"]):
            if not any(np.hypot(*(a["at"] - b["at"])) < b["size"][1] / 2 for b in kept):
                _lay(ground, a)
                ring, inside, far = (float(reds.under(p, a["at"][None, :], np.array([a["deg"]])).mean())
                                     for p in _zones(a["size"]))
                kept.append({**a, "red": min(ring, ring - inside, ring - far)})
    return kept


def _lay(ground: Any, a: dict[str, Any]) -> None:
    """Moves and turns a sign a little, to where it fits best in cells of FINE_M: its ring is no wider than three."""
    bank, deg = _fine(a["size"]), a["deg"] + np.array(FINE_TURNS)
    seen = stencils.patches(ground, np.repeat(a["at"][None, :], len(deg), axis=0), deg, bank.n, FINE_M)
    c, reach = bank.n // 2, int(round(FINE_REACH_M / FINE_M))
    r = bank.over(seen, 1.0)[a["size"]][0][:, c - reach:c + reach + 1, c - reach:c + reach + 1]
    k, i, j = np.unravel_index(np.argmax(r), r.shape)
    a["at"] = stencils.beside(a["at"], deg[k], (j - reach) * FINE_M, (i - reach) * FINE_M)
    a["deg"] = float(deg[k] % 360.0)


def _looks(photo: Any, a: dict[str, Any], deg: float) -> np.ndarray:
    """(places x turns x n x n): the sign as its driver sees it, between 0 for its darkest and 1 for its white, seen
    along `deg` and turned a little either way, with the cells' grid in each of the PLACES_M across and along; in the
    darkest of the photo's colours, in which red is no brighter than asphalt."""
    g = (np.arange(FINE_CELLS) - FINE_CELLS // 2) * FINE_M
    x, y = np.meshgrid(g, g)
    wide = int(FINE_CELLS * FINE_M / photo.pixel)
    mid_i, mid_j = int((photo.n1 - a["at"][1]) / photo.px_n), int((a["at"][0] - photo.e0) / photo.px_e)
    i0, j0 = max(mid_i - wide, 0), max(mid_j - wide, 0)
    dark = photo.rgb[i0:mid_i + wide + 1, j0:mid_j + wide + 1].min(axis=2).astype(np.float32)
    dark = ndimage.spline_filter(dark, output=np.float32, mode="nearest")
    field = np.hypot(x / a["size"][0], y / a["size"][1]) <= FIELD / 2
    out = np.zeros((len(PLACES_M) ** 2, len(FINE_TURNS), FINE_CELLS, FINE_CELLS), dtype=np.float32)
    for p, (dx, dy) in enumerate(product(PLACES_M, PLACES_M)):
        for k, t in enumerate(np.radians(deg + np.array(FINE_TURNS))):
            e = a["at"][0] + np.sin(t) * (x + dx) + np.cos(t) * (y + dy)
            n = a["at"][1] - np.cos(t) * (x + dx) + np.sin(t) * (y + dy)
            v = ndimage.map_coordinates(dark, [(photo.n1 - n) / photo.px_n - 0.5 - i0,
                                               (e - photo.e0) / photo.px_e - 0.5 - j0],
                                        order=3, mode="nearest", prefilter=False)
            lo, hi = np.percentile(v[field], (8, 92))
            out[p, k] = np.clip((v - lo) / max(hi - lo, 1.0), 0.0, 1.1)
    return out


def _read(signs: list[np.ndarray], size: tuple[float, float]) -> tuple[str, float, float]:
    """(the number the `signs`, each as _looks gives it, show together; how well it fits; how much better than the
    next)."""
    each = [_scores(list(v), size) for v in zip(*signs)]
    fit = {text: float(np.mean([s[text] for s in each])) for text in SIZES_M[size]}
    text, second = sorted(fit, key=lambda t: -fit[t])[:2]
    return text, fit[text], fit[text] - fit[second]


def _scores(signs: list[np.ndarray], size: tuple[float, float]) -> dict[str, float]:
    """{number: how well it fits the `signs` (each turns x n x n) laid over one another}."""
    texts, looks, cells = _numbers(size)
    reach = int(round(FINE_REACH_M / FINE_M))
    wide = 2 * reach + 1
    fits = [np.stack([_about(turned, cells, reach) @ looks.T for turned in v]) for v in signs]
    best = dict.fromkeys(SIZES_M[size], -1.0)
    for n, text in enumerate(texts):
        if len(signs) == 1:
            fit = float(fits[0][:, :, n].max())
        else:
            laid = []
            for v, f in zip(signs, fits):
                k, place = np.unravel_index(np.argmax(f[:, :, n]), f.shape[:2])
                laid.append(np.roll(v[k], (reach - place // wide, reach - place % wide), axis=(0, 1)))
            fit = float((_about(np.max(laid, axis=0), cells, 1) @ looks[n]).max())
        best[text] = max(best[text], fit)
    return best


def find(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]], field: Any,
         taken: list[Any]) -> list[dict[str, Any]]:
    """The painted limits the photo shows: [{"id", "type": "speed_limit", "sign": "B-33", "text": the number or "" where
    it cannot be read, "centre": [e, n], "direction": [de, dn] (unit, the way its reader drives), "bearing_deg", "size":
    [across, along] in metres, "score" (its fit), "area_m2" (white and red), "shape": [[outer, hole, ...], ...] of the
    white paint, "red": the same of the ring}], in EPSG:2180, from west to east. The arguments are those of
    words.find."""
    signs = [a for a in fits(contrast, raw, looked, photo, roads, field, taken) if a["red"] >= RED]
    if not signs:
        return []
    ways = field.travel_at(np.array([a["at"] for a in signs]))
    streets: dict[Any, list[dict[str, Any]]] = {}
    for a, way in zip(signs, ways):
        looks = [_looks(photo, a, a["deg"] + turn) for turn in (0.0, 180.0)]
        here, back = (_read([v], a["size"])[1] for v in looks)
        along = float(stencils.unit(a["deg"]) @ way)
        turned = here < back if abs(here - back) >= WAY or not along else along < 0
        a["deg"], a["looks"] = (a["deg"] + 180.0 * turned) % 360.0, looks[turned]
        streets.setdefault((_street(a["at"], roads), a["size"]), []).append(a)
    for (_, size), group in streets.items():
        text, _, clear = _read([a["looks"] for a in group], size)
        for a in group:
            a["text"] = text if clear >= CLEAR[min(len(group), len(CLEAR)) - 1] else ""
    out = []
    for n, a in enumerate(sorted(signs, key=lambda a: tuple(a["at"]))):
        d = stencils.unit(a["deg"])
        white, red = (symbols.to_world(g, a["at"], d) for g in drawing(a["size"], a["text"]))
        out.append({"id": f"limit-{n}", "type": "speed_limit", "sign": "B-33", "text": a["text"],
                    "centre": np.round(a["at"], 3).tolist(), "direction": np.round(d, 4).tolist(),
                    "bearing_deg": round(float((90.0 - a["deg"]) % 360.0), 1), "size": list(a["size"]),
                    "score": round(a["fit"], 2), "area_m2": round(float(white.area + red.area), 2),
                    "shape": symbols.rings_of(white), "red": symbols.rings_of(red), "source": "orthophoto",
                    "guessed": False, "traced": True})
    return out


def _street(at: np.ndarray, roads: list[dict[str, Any]]) -> str:
    """The name of the nearest street, or its own id where it has none."""
    on = [r for r in roads if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    if not on:
        return ""
    r = min(on, key=lambda r: LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]).distance(Point(at)))
    return r.get("name") or str(r.get("id", ""))
