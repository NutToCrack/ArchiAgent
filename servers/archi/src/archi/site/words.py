"""Words painted in a lane: BUS (P-22), STOP (P-16), TAXI, and the DOP that Warsaw paints beyond BUS.

A word is read the way an arrow is (arrows.py): the regulation's drawing is laid on the photo's contrast, how far each
pixel stands above the road beside it, and asked how well it fits. The drawing is not the word but its letters, from the
patterns of the regulation's chapter 9 (data/road_letters.json), set side by side in their fields: a word is painted
letter by letter, and over a tram track its letters stand apart, clear of the rail.

1. Spots. A letter is about two fifths paint, so a word is looked for only where a square of SPOT_M is painted between
   SPOT_SHARE of it, on the carriageway, and not where an arrow, a crossing or a hatched area has the paint already.
   Paint is here whatever stands a little above the road (stencils.PALE): words in deep shade are in no mask of it.
2. Search. About every spot the ground is cut out along the lane's course (arrows.courses), both ways round, in cells of
   COARSE_M, and every letter is correlated with it (stencils.Bank). A word stands where its letters do, each no more
   than SLACK_M from its place.
3. Fit. What looks like a word is laid again in cells of FINE_M, in TURNS about its course: `fit` is the mean of its
   letters' correlations, each letter taken where it fits best within SHIFT_M, less a little for being out of place;
   `lead` is by how much that is more than the best of the PLAIN shapes fits in the same places.
4. Choice. The stripes of a zebra and the slabs of a pavement fit letters about as well as worn letters do, and
   themselves better: a word has to fit by FIT and to have a lead. Of words that overlap the better one stays.
5. Second words. Another word may stand beyond the first or before it (TAXI above BUS, 5.2.8.1 and 7.9 of the
   regulation): it is looked for there, and half a fit is enough.

On 41 photos of 36 Polish towns, looked at one by one, this reads 128 of the 136 words there (the others are worn
through) and nothing else; the nearest to a mistake were a car that fitted BUS by 0.56 and bare ground, TAXI by 0.61.

What is deliberately left out: the long letters (4 m, for roads above 70 km/h), of which none of those photos had any to
try the reader on; and any other word, which would be read as nothing.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from . import arrows, stencils, symbols

WORDS = {"BUS": "P-22", "STOP": "P-16", "TAXI": "", "DOP": ""}  # what is looked for, and its sign where it has one
TALL_M = 1.6
SPOT_M = 1.5
SPOT_SHARE = (0.15, 0.85)
SPOT_CELL_M = 3.0  # one spot for each square of this size that has any
SPOT_PIXELS = 8  # and has more than a speck, in cells of COARSE_M
COARSE_M = 0.1
COARSE_CELLS = 63
SEARCH_TURNS = (-6.0, 0.0, 6.0)
REACH_M = 1.9  # a word's middle lies within this of its spot, across and along
PLACES = 3  # so many places for each word about a spot are worth a second look, none closer than half its height
SLACK_M = (0.3, 0.2)  # how far a letter may lie from its place in the search, across and along
LEVEL = 8.0  # a letter's paint is brighter than the ground by this much at least
FINE_M = 0.05
FINE_CELLS = 95
TURNS = (-6.0, -3.0, 0.0, 3.0, 6.0)
SHIFT_M = 0.1  # how far each letter may lie from its place in the fit,
ASIDE = 0.24  # which costs it this much per metre
PULL_M = 0.4  # the fit moves the word no further than this
BLUR_M = 0.07  # the photo's blur, as the letters are drawn
RIM_M = 0.1  # bare ground asked for about each letter
SEARCH_FIT = {"BUS": 0.55}  # the least fit in the search that is worth a second look
SEARCH_OTHER = 0.65
FIT = {"BUS": 0.58}
FIT_OTHER = 0.64
LEAD = 0.0  # and better than any of the PLAIN shapes in its letters' places, by this much
FIT_BESIDE = 0.5  # a word beyond a sure one, or before it,
BESIDE_M = (1.7, 4.5)  # from middle to middle; 2 m from line to line, and up to 4 m in 7.9
BESIDE_ASIDE_M = 0.4
OVER_SHARE = 0.15  # two words, or a word and another sign, do not share more ground than this
# what the paint may be instead of a letter: a stripe, a thin one, two side by side, the edge of a slab, three slabs
PLAIN = {"stripe": box(-0.24, -0.8, 0.24, 0.8), "line": box(-0.06, -0.8, 0.06, 0.8),
         "lines": MultiPolygon([box(-0.24, -0.8, -0.06, 0.8), box(0.06, -0.8, 0.24, 0.8)]),
         "edge": box(-0.24, -0.8, 0.24, 0.8).difference(box(-0.12, -0.68, 0.12, 0.68)),
         "slabs": MultiPolygon([box(-0.24, y, 0.24, y + 0.48) for y in (-0.8, -0.24, 0.32)])}


@lru_cache(maxsize=1)
def letters() -> dict[str, tuple[Polygon, float]]:
    """{letter: (its drawing, the width of its field)}, x from the field's left edge, y up from the foot of the line."""
    with resources.files("archi.data").joinpath("road_letters.json").open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {ch: (Polygon(v["rings"][0], v["rings"][1:]), float(v["box_m"])) for ch, v in data.items() if ch[0] != "_"}


@lru_cache(maxsize=None)
def places(word: str) -> tuple[tuple[str, float, float], ...]:
    """((letter, x, y), ...): where the middle of each letter's drawing lies from the middle of the word."""
    x, middles, edges = 0.0, [], []
    for ch in word:
        geom, field = letters()[ch]
        x0, y0, x1, y1 = geom.bounds
        middles.append((ch, x + (x0 + x1) / 2, (y0 + y1) / 2 - TALL_M / 2))
        edges += [x + x0, x + x1]
        x += field
    middle = (min(edges) + max(edges)) / 2
    return tuple((ch, a - middle, b) for ch, a, b in middles)


def drawing(word: str, shifts: Any = None) -> MultiPolygon:
    """The word in its own frame: metres, x across, y the way of travel, its middle at the origin. `shifts` puts each
    letter that far (across, along) from its place."""
    out = []
    for (ch, x, y), (sx, sy) in zip(places(word), shifts or [(0.0, 0.0)] * len(word)):
        geom = letters()[ch][0]
        x0, y0, x1, y1 = geom.bounds
        out.append(shapely.affinity.translate(geom, x + sx - (x0 + x1) / 2, y + sy - (y0 + y1) / 2))
    return MultiPolygon(out)


@lru_cache(maxsize=1)
def _banks() -> tuple[stencils.Bank, stencils.Bank]:
    drawn = {ch: letters()[ch][0] for ch in sorted(set("".join(WORDS)))}
    return (stencils.Bank(drawn, COARSE_M, COARSE_CELLS, RIM_M, BLUR_M),
            stencils.Bank({**drawn, **PLAIN}, FINE_M, FINE_CELLS, RIM_M, BLUR_M))


def spots_of(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, taken: list[Any], photo: Any) -> np.ndarray:
    """[[e, n], ...]: where the road is painted about as much as lettering is, one for each square of SPOT_CELL_M."""
    share, looked, k = stencils.paint_share(contrast, raw, looked, taken, photo, COARSE_M)
    share = ndimage.uniform_filter(share, int(round(SPOT_M / (k * photo.pixel))) | 1)
    ii, jj = np.nonzero((share >= SPOT_SHARE[0]) & (share <= SPOT_SHARE[1]) & looked)
    if not len(ii):
        return np.zeros((0, 2))
    cell = int(round(SPOT_CELL_M / (k * photo.pixel)))
    _, square, count = np.unique(ii // cell * share.shape[1] + jj // cell, return_inverse=True, return_counts=True)
    mid = np.column_stack([np.bincount(square, v) / count for v in (ii, jj)])[count >= SPOT_PIXELS]
    return photo.world(*((mid.T + 0.5) * k - 0.5))


def _fit(word: str, each: list[float]) -> float:
    """The mean of the letters' correlations, or of those but I, a plain bar that much on a road looks like."""
    return float(min(np.mean(each), np.mean([r for ch, r in zip(word, each) if ch != "I"])))


def _search(ground: Any, at: np.ndarray, deg: np.ndarray, words: Any, reach: tuple[float, float] = (REACH_M, REACH_M),
            least: float | None = None) -> list[dict[str, Any]]:
    """What looks like one of the `words` within `reach` (across, along) of each point, seen along the course `deg`:
    [{"word", "at", "deg", "look"}], the best PLACES for each word in each patch."""
    bank, c = _banks()[0], COARSE_CELLS // 2
    g = np.abs(np.arange(COARSE_CELLS) - c) * COARSE_M
    near = (g[:, None] <= reach[1] + 1e-6) & (g[None, :] <= reach[0] + 1e-6)
    wide, tall = (2 * int(round(m / COARSE_M)) + 1 for m in SLACK_M)
    out = []
    for start in range(0, len(at), stencils.AT_ONCE):
        part = slice(start, start + stencils.AT_ONCE)
        fits = bank.over(stencils.patches(ground, at[part], deg[part], COARSE_CELLS, COARSE_M), 1e-2)
        found = {ch: np.where(level >= LEVEL, r, 0.0) for ch, (r, level) in fits.items()}
        most = {ch: r.max(axis=(1, 2)) for ch, r in found.items()}
        for word in words:
            limit = SEARCH_FIT.get(word, SEARCH_OTHER) if least is None else least
            # only where its letters fit well enough anywhere at all
            rows = np.flatnonzero(np.mean([most[ch] for ch in word], axis=0) >= limit)
            if not len(rows):
                continue
            look = np.zeros((len(rows), COARSE_CELLS, COARSE_CELLS), dtype=np.float32)
            for ch, x, y in places(word):
                look += np.roll(ndimage.maximum_filter(found[ch][rows], (1, tall, wide)),
                                (-int(round(y / COARSE_M)), -int(round(x / COARSE_M))), axis=(1, 2))
            look = np.where(near, look / len(word), 0.0)
            for k in np.flatnonzero(look.max(axis=(1, 2)) >= limit):
                row, apart = start + rows[k], int(round(TALL_M / 2 / COARSE_M))
                for _ in range(PLACES):
                    i, j = np.unravel_index(np.argmax(look[k]), look[k].shape)
                    if look[k, i, j] < limit:
                        break
                    out.append({"word": word, "deg": float(deg[row]), "look": float(look[k, i, j]),
                                "at": stencils.beside(at[row], deg[row], (j - c) * COARSE_M, (i - c) * COARSE_M)})
                    look[k, max(i - apart, 0):i + apart + 1, max(j - apart, 0):j + apart + 1] = 0.0
    out.sort(key=lambda a: -a["look"])
    kept: list[dict[str, Any]] = []
    for a in out:
        if not any(a["word"] == b["word"] and np.hypot(*(a["at"] - b["at"])) < TALL_M / 2 for b in kept):
            kept.append(a)
    return kept


def _lay(ground: Any, a: dict[str, Any]) -> dict[str, Any]:
    """The word laid where it fits best near where the search found it."""
    bank, c, word = _banks()[1], FINE_CELLS // 2, a["word"]
    deg = a["deg"] + np.array(TURNS)
    seen = stencils.patches(ground, np.repeat(a["at"][None, :], len(deg), axis=0), deg, FINE_CELLS, FINE_M)
    fits = bank.over(seen, 1.0)
    pull, free = (int(round(m / FINE_M)) for m in (PULL_M, SHIFT_M))
    off = np.hypot(*np.meshgrid(*(np.arange(-free, free + 1),) * 2)) * FINE_M * ASIDE
    total, laid = 0.0, []
    for ch, x, y in places(word):
        i, j = c + int(round(y / FINE_M)), c + int(round(x / FINE_M))
        w = fits[ch][0][:, i - pull - free:i + pull + free + 1, j - pull - free:j + pull + free + 1]
        laid.append((ch, i, j))
        total = total + ndimage.grey_dilation(w, structure=-off[None])[:, free:-free, free:-free]
    k, di, dj = np.unravel_index(np.argmax(total), total.shape)
    shifts, each, level, plain = [], [], [], dict.fromkeys(PLAIN, 0.0)
    for ch, i, j in laid:
        i, j = i + di - pull, j + dj - pull
        near = fits[ch][0][k, i - free:i + free + 1, j - free:j + free + 1]
        si, sj = np.unravel_index(np.argmax(near - off), near.shape)
        each.append(float(near[si, sj]))
        i, j = i + si - free, j + sj - free
        level.append(float(fits[ch][1][k, i, j]))
        for name in PLAIN:
            plain[name] += float(fits[name][0][k, i - 2:i + 3, j - 2:j + 3].max()) / len(word)
        shifts.append(((sj - free) * FINE_M, (si - free) * FINE_M))
    middle = stencils.beside(a["at"], deg[k], (dj - pull) * FINE_M, (di - pull) * FINE_M)
    geom = symbols.to_world(drawing(word, shifts), middle, stencils.unit(deg[k]))
    fit = _fit(word, each)
    return {"word": word, "at": middle, "deg": float(deg[k] % 360.0), "look": a["look"], "fit": fit,
            "lead": fit - max(plain.values()), "each": each, "level": min(level), "geom": geom,
            "ground": geom.minimum_rotated_rectangle}


def certain(a: dict[str, Any], beside: bool = False) -> bool:
    """Is it that word? `beside`: it stands beyond a sure one, or before it."""
    return a["level"] >= LEVEL and a["lead"] >= LEAD \
        and a["fit"] >= (FIT_BESIDE if beside else FIT.get(a["word"], FIT_OTHER))


def _keep(found: list[dict[str, Any]], kept: list[dict[str, Any]], tree: Any, beside: bool = False
          ) -> list[dict[str, Any]]:
    """The certain ones of the `found`, best first, that lie on no ground of one another, of those `kept` or of another
    sign."""
    out: list[dict[str, Any]] = []
    for a in sorted(found, key=lambda a: -a["fit"]):
        ground = a["ground"]
        if not certain(a, beside) or any(ground.intersection(b["ground"]).area > OVER_SHARE * ground.area
                                         for b in kept + out):
            continue
        if tree is not None:
            over = tree.geometries[tree.query(ground, predicate="intersects")]
            if len(over) and shapely.union_all(over).intersection(ground).area > OVER_SHARE * ground.area:
                continue
        out.append(a)
    return out


def fits(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]], field: Any,
         taken: list[Any]) -> list[dict[str, Any]]:
    """Every place where a word fits the paint at all, `certain` or not, with its measures."""
    spots = spots_of(contrast, raw, looked, taken, photo)
    lines = [LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    if not len(spots) or field is None:
        return []
    spot, course = arrows.courses(spots, field, lines)
    if not len(spot):
        return []
    ground = arrows.Ground(contrast, photo, 0.0)
    turns = [flip + t for flip in (0.0, 180.0) for t in SEARCH_TURNS]
    at, deg = np.repeat(spots[spot], len(turns), axis=0), (course[:, None] + np.array(turns)).ravel()
    return [_lay(ground, a) for a in _search(ground, at, deg, WORDS)]


def beside(contrast: np.ndarray, photo: Any, sure: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The words that fit best beyond each of the sure ones and before it."""
    if not sure:
        return []
    ground = arrows.Ground(contrast, photo, 0.0)
    middle, reach = sum(BESIDE_M) / 2, (BESIDE_M[1] - BESIDE_M[0]) / 2
    out = []
    for a in sure:
        at = np.array([stencils.beside(a["at"], a["deg"], 0.0, y) for y in (-middle, middle)])
        out += [_lay(ground, b)
                for b in _search(ground, at, np.full(2, a["deg"]), WORDS, (BESIDE_ASIDE_M, reach), FIT_BESIDE - 0.05)]
    return out


def find(contrast: np.ndarray, raw: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]], field: Any,
         taken: list[Any]) -> list[dict[str, Any]]:
    """The words the photo shows: [{"id", "type": "word", "text", "sign" (WORDS), "centre": [e, n], "direction":
    [de, dn] (unit, the way its reader drives), "bearing_deg" (compass), "size": "short", "score" (its fit), "area_m2",
    "shape": [[outer, hole, ...] per letter]}], in EPSG:2180, from west to east. `contrast` is how far each pixel stands
    above the road beside it, `raw` its paint, `looked` the carriageway the photo shows, `taken` the ground of the signs
    already read."""
    tree = shapely.STRtree(taken) if taken else None
    sure = _keep(fits(contrast, raw, looked, photo, roads, field, taken), [], tree)
    sure += _keep(beside(contrast, photo, sure), sure, tree, beside=True)
    out = []
    for n, a in enumerate(sorted(sure, key=lambda a: tuple(a["at"]))):
        out.append({"id": f"word-{n}", "type": "word", "text": a["word"], "sign": WORDS[a["word"]],
                    "centre": np.round(a["at"], 3).tolist(),
                    "direction": np.round(stencils.unit(a["deg"]), 4).tolist(),
                    "bearing_deg": round(float((90.0 - a["deg"]) % 360.0), 1), "size": symbols.SHORT,
                    "score": round(a["fit"], 2), "area_m2": round(float(a["geom"].area), 2),
                    "shape": symbols.rings_of(a["geom"]), "source": "orthophoto", "guessed": False, "traced": True})
    return out
