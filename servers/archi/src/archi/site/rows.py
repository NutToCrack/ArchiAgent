"""Rows of blocks painted across the lanes, read block by block: the stop line at signals and crossings (P-14, made of
rectangles), the give-way line (P-13, of triangles) and the two edges of a cycle crossing (P-11, of squares).

Each is one shape repeated at one step, so it is read as the arrows and the zebras are: the regulation's drawing is
laid on the photo and either fits or not. Read as bars of thick paint, as they were before, the squares of a cycle
crossing ran together into a stop line that is not there, and a line of rectangles was drawn solid.

1. Blocks. The paint's height above the ground beside it, as a share of the brightest paint within a step of it, peaks
   in the middle of a block and falls off on every side. In shares, because a gap a quarter of a metre wide between
   two fresh blocks is itself brighter than worn paint.
2. Rows. Two peaks a step apart and a third in line with them, a step on or a few where a lane line or a car takes the
   blocks between, start a row, and it takes in the next one in line at either end for as long as there is one. The
   steps need not all be the same: P-14 begins anew in every lane. A band of paint half a metre wide across the lanes
   (bars.bands) is looked at for a row of its own, begun at every tenth of a step.
3. Shape. The ground about every block is compared with the drawings, each block moved along the row to where it fits
   best. All of them together say which sign it is, and each of them whether it is there. Between two blocks and past
   the ends the places a step on are asked for too, and one hidden or worn between two that are there is filled in,
   but for P-14. Triangles with a longer hole between them, and a poorer fit past it, are two rows (`_parts`).
4. Choice. `against` says what speaks against a row: too few blocks, uneven steps, a poor fit, no gaps between the
   blocks, a course along the lanes or a tram track and not across them. The fewer the blocks, the better they have to
   fit, together and each for itself. A row of squares counts with less when another runs beside it, or a zebra does, or
   a strip of red surfacing, and a row on a band with less still. Squares that begin anew now and again are the worn
   rectangles of a stop line, and so are a few with nothing beside them, but not beside such a strip. Of rows that share
   blocks the best is kept that nothing speaks against.
5. Ends. Past the end of a row lies the corner of a line, a kerb or a tree, and a block read there that is none is
   taken off (`_trimmed`). Last, so that a row is chosen by all that was seen of it.

What is deliberately left out: the mini triangles of cycle tracks, and what a row looked like past a car at its end.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon

from .zebras import ALONG_DEG, RAIL_M, RED_V, ROAD_REACH_M, Roads, on_line

# a block's outline about its middle, x along the row and y across it, and the step from one block to the next
BLOCKS: dict[str, tuple[float, tuple[tuple[float, float], ...]]] = {
    "P-11": (1.0, ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25))),
    "P-14": (1.0, ((-0.375, -0.25), (0.375, -0.25), (0.375, 0.25), (-0.375, 0.25))),
    "P-13": (0.75, ((-0.25, 0.35), (0.0, -0.35), (0.25, 0.35)))}
STEP_M = 0.05  # the ground about a block is looked at this often,
ALONG_M, ACROSS_M = 0.5, 0.6  # this far each way along the row and across it: to the next block, not into a zebra
MOVE_M = 0.2  # and a block is moved by up to this much to where it fits best
BLUR_M = 0.09  # the blur of a sharp edge of paint on the photo
PAINT_V = (0.08, 6.0, 30.0)  # paint stands this share of the ground's brightness above it, within these limits
PEAK_M, WIDE_M = 0.10, 0.45  # a block is a peak of the paint blurred by the one less the paint blurred by the other
PEAK_MIN = 0.06  # of at least this much,
PEAK_FALL = 0.75  # which falls to this share of itself half a metre off, in every direction
MIDDLE_M = 0.35  # a block's paint lies within this of its middle, and the next block's does not
SAME_M = 0.3  # middles nearer than this are one block's
START_MIN = 0.2  # a row starts from three peaks of at least this much,
STEPS_M = (0.6, 1.35)  # two of them this far apart
EVEN_M = 0.4  # and the third as far on, or one or two steps further, give or take this,
ALONG_COS = 0.9  # and not along the road, as the dashes of a lane line are
NEXT_M = 2.4  # the next block in line lies within this of the last one, or a whole number of steps on
NEXT_FAR_M = 4.3
STRAY_M = (0.10, 0.02)  # beside the row's line by no more than this and this much per metre
HOPE = 0.65  # two of the three correlating with the same drawing this well when looked at quickly
THERE = 0.55  # a block is there when it correlates with its drawing this well
OFF_STEP, MISSING = 0.25, 0.1  # what a gap out of step, or a block missing in step, takes off what the blocks bring
SQUARE_M = (0.39, 0.62)  # blocks this long along the row are squares, longer ones rectangles
LONE_SQUARE_M = 0.57  # and with neither another row nor a zebra beside them, longer ones than this are too
TRIANGLE_M = (0.18, 0.37)  # a triangle is this long along the row half way up
GAP_MIN = 0.25  # between two blocks this much of the paint is gone at least, or it is the edge of a shadow or a line
LIGHT = 2.0  # what stands out more than this many times the ground's brightness is sun between two shadows
FIT_MIN, OWN_MIN = 0.9, 0.7  # a row's blocks together correlate with it this well, and each for itself this well;
FIT_BESIDE, OWN_BESIDE = 0.84, 0.62  # a row of squares beside another one, or beside a zebra, this well,
OWN_LONE = 0.8  # one that stands alone this well,
THREE_BESIDE = 0.625  # and one of only three by both measures together;
THREE_MIN = 0.75  # three rectangles or triangles by both together,
FEW_MIN = 0.7  # and up to five
SHORT_M, SHORT_MIN = 0.67, 0.78  # rectangles shorter than this, as a shadow's edge or a lamp makes them, this well,
STUBBY_M, STUBBY_MIN = 0.62, 0.85  # and still shorter ones this well
FIT_TRIANGLES, OWN_TRIANGLES, BOTH_TRIANGLES = 0.85, 0.67, 0.61  # five triangles and more, which look like nothing else
FIT_CLEAR, OWN_CLEAR = 0.88, 0.84  # a row whose blocks are this good each for itself may fit this much worse
UNEVEN = 0.6  # a row with fewer of its steps whole than this is out of step now and again
GAP_BAND = 0.4  # on a band half a metre wide (bars.bands) with gaps this deep between its blocks, a row needs no more
FIT_BAND, OWN_BAND = 0.8, 0.6  # than this
LONE_FEW = 4  # squares no more than this with nothing beside them are a lane's stop line
APART_M = 0.4  # blocks of two rows nearer than this are the same
FILL_MAX = 2  # blocks in a row that may be worn away or under a car: more are an island
CLEAR_M = 0.3  # an end block is compared this far out from its middle: what lies past the row is not the row's,
WORSE = 0.12  # where it fits this much worse than the others do. The limits were set on 108 such ends of 41 Polish
#               photos looked at one by one (2026-12-31):
END_LIKE = 0.7  # a triangle looks this much like the others of its row (of 13 false ones none does, of 19 true ones 17),
END_PAINT = 0.2  # and of a square or a rectangle this share is as bright (of 13 false ones 5 are, of 55 true ones 53)
PAINT_FROM = 0.6  # as this much of the way from the asphalt to the paint of the blocks next to it
LEAN_MAX = 0.6  # a crossing runs at most this much askew: metres along the road per metre across it
ACROSS_MIN = 0.1  # at least this share of a row's blocks lies on a road that the row runs across
PAIR_DEG = 7.0  # the two edges of a cycle crossing run parallel within this,
PAIR_M = (1.0, 4.5)  # this far apart from middle to middle (1.8 m or 3 m and more between their outer sides)
ZEBRA_DEG, ZEBRA_M = 20.0, 4.5  # and a zebra beside one within these,
ZEBRA_END_M = 0.2  # but not as near as this: that is the ragged end of its stripes
RED_M, RED_END_M = (0.5, 0.9), 5.0  # red surfacing this far beside a row's middle line and no more of it so far out,
RED_ON, RED_OFF = 0.5, 0.2  # on at least this share of the row's length and at most that, is a cycle crossing's


@lru_cache(maxsize=1)
def _drawings() -> list[tuple[str, int, np.ndarray]]:
    """(sign, which way its triangles point, how strong the paint is about a block's middle once blurred, its neighbours
    in the row with it) for every drawing."""
    fine = STEP_M / 5
    g = np.arange(-1.2, 1.2, fine) + fine / 2
    x, y = (v.ravel() for v in np.meshgrid(g, g))
    out = []
    for sign, (step, ring) in BLOCKS.items():
        for way in (1, -1) if sign == "P-13" else (1,):
            row = shapely.union_all([Polygon([(px + k * step, way * py) for px, py in ring]) for k in (-1, 0, 1)])
            on = shapely.contains_xy(row, x, y).reshape(len(g), len(g)).astype(np.float32)
            on = ndimage.gaussian_filter(on, BLUR_M / fine)
            rows, cols = (np.round((_grid(m) + 1.2) / fine - 0.5).astype(int) for m in (ACROSS_M, ALONG_M))
            out.append((sign, way, on[np.ix_(rows, cols)]))
    return out


def _grid(half: float) -> np.ndarray:
    return np.arange(-half, half + STEP_M / 2, STEP_M)


class _Ground:
    """How far the photo's pixels stand above the ground beside them, read anywhere in EPSG:2180."""

    def __init__(self, above: np.ndarray, base: np.ndarray, photo: Any):
        self.above, self.base, self.photo = above, base, photo

    def about(self, at: np.ndarray, u: np.ndarray, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(per block what lies about its middle, as a share of its own paint; that paint's height), wider than the
        drawings by MOVE_M each way. `u` is the row's course, or each block's own; looked at `every` so many steps."""
        c, s = np.broadcast_to(u, at.shape).T[:, :, None, None]
        x, y = np.meshgrid(_grid(ALONG_M + MOVE_M)[::every], _grid(ACROSS_M + MOVE_M)[::every])
        p, (h, w) = self.photo, self.above.shape
        e = at[:, 0, None, None] + x * c - y * s
        n = at[:, 1, None, None] + x * s + y * c
        i, j = np.floor((p.n1 - n) / p.px_n).astype(np.int32), np.floor((e - p.e0) / p.px_e).astype(np.int32)
        inside = (i >= 0) & (j >= 0) & (i < h) & (j < w)
        cut = np.where(inside, self.above[np.where(inside, i, 0), np.where(inside, j, 0)], 0)
        k = int(round(MOVE_M / STEP_M / every))
        height = np.percentile(cut[:, k:-k, k:-k], 92, axis=(1, 2))
        return cut / np.maximum(height, 4.0)[:, None, None], height


def _peaks(ground: _Ground, domain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(where a block may have its middle, how clear a peak it is)."""
    photo, px = ground.photo, ground.photo.pixel
    most = ndimage.maximum_filter(ndimage.gaussian_filter(ground.above, 0.06 / px), int(round(1.3 / px)) | 1)
    share = ground.above / np.maximum(most, np.clip(3 * PAINT_V[0] * ground.base, 2 * PAINT_V[1], PAINT_V[2]))
    near = ndimage.gaussian_filter(share, PEAK_M / px)
    clear = near - ndimage.gaussian_filter(share, WIDE_M / px)
    i, j = np.nonzero((ndimage.maximum_filter(clear, max(3, int(round(0.45 / px)) | 1)) == clear)
                      & (clear >= PEAK_MIN) & domain)
    clear, top = clear[i, j], near[i, j]

    def at(ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
        return near[np.clip(np.round(ii).astype(int), 0, near.shape[0] - 1),
                    np.clip(np.round(jj).astype(int), 0, near.shape[1] - 1)]

    # a fresh block is flat on top, so its highest pixel may be any of them: move to the middle of what is about it
    r = int(MIDDLE_M / px)
    disc = [(di, dj) for di in range(-r, r + 1) for dj in range(-r, r + 1) if di * di + dj * dj <= (MIDDLE_M / px) ** 2]
    for _ in range(4):
        total, si, sj = 1e-9, 0.0, 0.0
        for di, dj in disc:
            w = np.maximum(at(i + di, j + dj) - 0.5 * top, 0)
            total, si, sj = total + w, si + w * di, sj + w * dj
        i, j = i + si / total, j + sj / total
    keep = np.ones(len(i), dtype=bool)
    for a in np.radians(np.arange(0, 180, 22.5)):
        di, dj = 0.5 / px * np.sin(a), 0.5 / px * np.cos(a)
        keep &= (at(i + di, j + dj) + at(i - di, j - dj)) / 2 < PEAK_FALL * top
    p, clear = photo.world(i[keep], j[keep]), clear[keep]
    if len(p) > 1:  # two peaks of one block have one middle
        order = np.argsort(-clear)
        p, clear, first = p[order], clear[order], np.ones(len(p), dtype=bool)
        pairs = cKDTree(p).query_pairs(SAME_M, output_type="ndarray")
        first[pairs.max(axis=1)] = False
        p, clear = p[first], clear[first]
    return p, clear


def _line(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The middle and the course of a line through points."""
    c = p.mean(axis=0)
    return c, np.linalg.svd(p - c)[2][0]


def _starts(p: np.ndarray, clear: np.ndarray, tree: cKDTree) -> list[tuple[int, int, int]]:
    """Three peaks in line, two of them a step apart and the third a step on from either, or two or three where a
    lane line or a car takes the blocks between; the clearest and most even first."""
    pairs = tree.query_pairs(STEPS_M[1], output_type="ndarray")
    pairs = pairs[(np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1) >= STEPS_M[0])
                  & (clear[pairs] >= START_MIN).all(axis=1)]
    out: dict[tuple[int, ...], tuple[Any, ...]] = {}
    for a, b in np.vstack([pairs, pairs[:, ::-1]]).tolist():
        step = float(np.hypot(*(p[b] - p[a])))
        u = (p[b] - p[a]) / step
        for c in tree.query_ball_point(p[b] + 2 * step * u, step + EVEN_M):
            v = p[c] - p[b]
            far = float(v @ u)
            if c in (a, b) or clear[c] < START_MIN or far <= 0 or abs(float(v[0] * u[1] - v[1] * u[0])) > 0.25 * far:
                continue
            on = max(1, round(far / step))
            off = abs(far - on * step)
            if on <= 3 and off < EVEN_M:
                start = (float(min(clear[a], clear[b], clear[c])) - off - 0.2 * (on - 1), a, b, c)
                key = tuple(sorted((a, b, c)))
                out[key] = max(out.get(key, start), start)
    return [q[1:] for q in sorted(out.values(), reverse=True)]


def _grown(p: np.ndarray, tree: cKDTree, start: tuple[int, int, int]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """The peaks of the row a start belongs to, in order, with the row's middle and course."""
    row = list(start)
    c, u = _line(p[row])
    u = u if (p[row[-1]] - p[row[0]]) @ u > 0 else -u
    step = float(np.linalg.norm(p[row[-1]] - p[row[0]])) / 2
    grew = True
    while grew and len(row) < 80:
        grew = False
        for ahead in (True, False):
            end, d = (p[row[-1]], u) if ahead else (p[row[0]], -u)
            best = None
            for k in tree.query_ball_point(end + d * NEXT_FAR_M / 2, NEXT_FAR_M / 2 + 0.1):
                v = p[k] - end
                t, aside = float(v @ d), abs(float((p[k] - c) @ np.array([-u[1], u[0]])))
                if k in row or t < 0.6 * step or aside > STRAY_M[0] + STRAY_M[1] * t \
                        or t > NEXT_M and abs(t / step - round(t / step)) > 0.15:
                    continue
                if best is None or t < best[0]:
                    best = (t, k)
            if best is not None:
                row = row + [best[1]] if ahead else [best[1]] + row
                grew = True
                c, n = _line(p[row])
                u = n if (p[row[-1]] - p[row[0]]) @ n > 0 else -n
    return row, c, u


def _correlated(cut: np.ndarray, every: int = 1) -> np.ndarray:
    """(blocks x drawings x moves across x moves along): how well each drawing fits each block when moved, a step at a
    time. `every` as the ground was looked at."""
    marks = np.stack([m[::every, ::every] for _, _, m in _drawings()])
    marks = marks - marks.mean(axis=(1, 2), keepdims=True)
    marks /= np.sqrt((marks ** 2).sum(axis=(1, 2)))[:, None, None]
    h, w = marks.shape[1:]
    windows = np.lib.stride_tricks.sliding_window_view(cut, (h, w), axis=(1, 2))  # blocks, dy, dx, h, w
    total, square = windows.sum(axis=(3, 4)), np.einsum("bdxhw,bdxhw->bdx", windows, windows)
    spread = np.sqrt(np.maximum(square - total ** 2 / (h * w), 1e-6))
    return np.einsum("bdxhw,mhw->bmdx", windows, marks, optimize=True) / spread[:, None]


def _promising(ground: _Ground, p: np.ndarray, starts: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """The starts with two blocks at least that look much like the same drawing, as one in ten does."""
    out = []
    for k in range(0, len(starts), 200):
        some = starts[k:k + 200]
        q = p[np.array(some)]
        u = q[:, 2] - q[:, 0]
        cut, _ = ground.about(q.reshape(-1, 2), np.repeat(u / np.linalg.norm(u, axis=1)[:, None], 3, axis=0), 2)
        r = _correlated(cut, 2).max(axis=(2, 3)).reshape(len(some), 3, -1)
        out += [s for s, fits in zip(some, ((r >= HOPE).sum(axis=1) >= 2).any(axis=1)) if fits]
    return out


def _best_moves(r: np.ndarray, k: int) -> tuple[int, np.ndarray, np.ndarray]:
    """(the move across the row all blocks share, each block's own along it, each one's fit there) of a drawing."""
    along = r[:, k].max(axis=2)
    dy = int(np.median(along, axis=0).argmax()) if len(r) > 2 else int(along.mean(axis=0).argmax())
    return dy, r[:, k, dy].argmax(axis=1), along[:, dy]


def _read(ground: _Ground, p: np.ndarray, c: np.ndarray, u: np.ndarray) -> dict[str, Any] | None:
    """The row these peaks are: its sign, its blocks along the line and how well they fit."""
    v, k = np.array([-u[1], u[0]]), int(round(MOVE_M / STEP_M))
    s = np.sort((p - c) @ u)
    cut, height = ground.about(c + s[:, None] * u, u)
    r = _correlated(cut)
    if ((r.max(axis=(2, 3)) >= THERE).sum(axis=0) < 3).all():
        return None
    h, w = _drawings()[0][2].shape
    tried = []
    for m, (sign, way, mark) in enumerate(_drawings()):
        dy, dx, each = _best_moves(r, m)
        moved = np.stack([q[dy:dy + h, x:x + w] for q, x in zip(cut, dx)])
        middle = np.median(moved[each >= np.median(each) - 0.05], axis=0)
        tried.append((float(np.corrcoef(middle.ravel(), mark.ravel())[0, 1]), m, sign, way, dy, dx, each, middle))
    best = max(tried, key=lambda t: t[0])
    if best[2] != "P-13":  # squares or rectangles: how long the blocks are says it better than the fit
        best = tried[[t[2] for t in tried].index("P-11" if _width(best[7]) <= SQUARE_M[1] else "P-14")]
    fit, m, sign, way, dy, dx, each, middle = best
    c = c + (dy - k) * STEP_M * v
    s = s + (dx - k) * STEP_M
    there = each >= THERE
    if there.sum() < 3:
        return None
    usual = float(np.median(height[there]))

    def look(places: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(where a block near each place fits best, how well, whether one is there)"""
        at = np.array(places)
        cuts, tall = ground.about(c + at[:, None] * u, u)
        q = _correlated(cuts)[:, m, k, k - 3:k + 4]
        return at + (q.argmax(axis=1) - 3) * STEP_M, q.max(axis=1), (q.max(axis=1) >= THERE) & (tall >= 0.25 * usual)

    blocks = sorted(zip(s[there].tolist(), each[there].tolist()))
    for _ in range(2):  # the places a step on: past the ends, and in the gaps
        step = _usual_step([x for x, _ in blocks], BLOCKS[sign][0])
        asked = [blocks[0][0] - step, blocks[-1][0] + step]
        for (a, _), (b, _) in zip(blocks[:-1], blocks[1:]):
            n = int(round((b - a) / step))
            asked += [a + (b - a) * q / n for q in range(1, n)] if n >= 2 else []
        x, f, there = look(asked)
        blocks = sorted(blocks + [(float(x[q]), float(f[q])) for q in np.flatnonzero(there)])
        apart = [blocks[0]]
        for b in blocks[1:]:
            if b[0] - apart[-1][0] >= 0.6 * step:
                apart.append(b)
            elif b[1] > apart[-1][1]:
                apart[-1] = b
        blocks = apart
        if not there[:2].any():
            break
    blocks = _in_step(blocks, step)
    if len(blocks) < 3:
        return None
    return _measured(ground, c, u, sign, way, step, *np.array(blocks).T)


def _measured(ground: _Ground, c: np.ndarray, u: np.ndarray, sign: str, way: int, step: float, x: np.ndarray,
              each: np.ndarray) -> dict[str, Any]:
    """What `against` asks of a row of three blocks or more: `x` where they are along it, `each` how well each fits."""
    k, (h, w) = int(round(MOVE_M / STEP_M)), _drawings()[0][2].shape
    cut, height = ground.about(c + x[:, None] * u, u)
    middle = np.median(cut[each >= np.median(each) - 0.05][:, k:k + h, k:k + w], axis=0)
    width = _width(middle)
    if sign != "P-13":
        sign = "P-11" if width <= SQUARE_M[1] else "P-14"
    mark = next(q for name, turn, q in _drawings() if (name, turn) == (sign, way))
    return {"sign": sign, "way": way, "fit": float(np.corrcoef(middle.ravel(), mark.ravel())[0, 1]),
            "own": float(np.median(each)), "each": each, "x": x, "c": c, "u": u, "step": step, "n": len(x),
            "even": float((_off_step(np.diff(x) / step) <= 0.13).mean()), "height": float(np.median(height)),
            "width": width, "gap": _gap(cut, x, step)}


def _parts(ground: _Ground, z: dict[str, Any]) -> list[dict[str, Any]]:
    """A give-way line cut at every hole longer than FILL_MAX blocks where what lies on one side of it fits clearly
    worse than on the other: past its end the dashes of an edge line fit a triangle here and there. Each part with
    three blocks or more is a row of its own. Triangles that fit as well past a hole are the same line, worn or under a
    car between; a stop line begins anew in every lane and a cycle crossing behind every island, so theirs stay
    whole."""
    holes = np.flatnonzero(np.round(np.diff(z["x"]) / z["step"]) > FILL_MAX + 1) + 1
    cuts = [k for k in holes if abs(np.median(z["each"][:k]) - np.median(z["each"][k:])) >= WORSE]
    if z["sign"] != "P-13" or not cuts:
        return [z]
    return [_measured(ground, z["c"], z["u"], z["sign"], z["way"], z["step"], x, each)
            for x, each in zip(np.split(z["x"], cuts), np.split(z["each"], cuts)) if len(x) >= 3]


def _trimmed(ground: _Ground, z: dict[str, Any]) -> dict[str, Any]:
    """A row without the blocks at its ends that are none, as long as three are left."""
    while z["n"] > 3:
        keep = next((s for s, end in ((slice(1, None), 0), (slice(None, -1), -1)) if not _end_there(ground, z, end)),
                    None)
        if keep is None:
            break
        sign = z["sign"]  # was settled by the whole row and what lies beside it
        z = {**z, **_measured(ground, z["c"], z["u"], sign, z["way"], z["step"], z["x"][keep], z["each"][keep])}
        z["sign"], z["at"] = sign, z["c"] + z["x"][:, None] * z["u"]
        z["line"] = LineString(z["at"][[0, -1]])
    return z


def _end_there(ground: _Ground, z: dict[str, Any], end: int) -> bool:
    """Whether the first (0) or the last (-1) block of a row is one. A kerb, a shadow or a car beside it makes a true
    one fit badly as well, so one that does is asked another question: a triangle whether it looks like the others in
    its row, a square or a rectangle whether any of it has the colour of the paint next to it."""
    rest = np.arange(1, z["n"]) if end == 0 else np.arange(z["n"] - 1)
    usual = float(np.median(z["each"][rest]))
    if z["each"][end] > usual - WORSE:
        return True
    at = z["at"]
    mark = next(q for sign, way, q in _drawings() if (sign, way) == (z["sign"], z["way"]))
    k, (h, w) = int(round(MOVE_M / STEP_M)), mark.shape
    if z["sign"] == "P-13":
        cut, _ = ground.about(at, z["u"])
        inner = _grid(ALONG_M) * (1 if end else -1) <= CLEAR_M
        like = np.median(cut[rest][z["each"][rest] >= usual - 0.05], axis=0)[k:k + h, k:k + w][:, inner].ravel()
        return max(float(np.corrcoef(cut[end][k:k + h, j:j + w][:, inner].ravel(), like)[0, 1])
                   for j in range(k - 3, k + 4)) >= END_LIKE
    near = rest[:3] if end == 0 else rest[-3:]
    ax, ay = np.meshgrid(_grid(ALONG_M), _grid(ACROSS_M))
    over = ax.ravel()[:, None] * z["u"] + ay.ravel()[:, None] * np.array([-z["u"][1], z["u"][0]])
    seen = ground.photo.rgb[_pixels(ground.photo, (at[[*near, end]][:, None] + over).reshape(-1, 2))]
    seen = seen.reshape(len(near) + 1, -1, 3).astype(np.float64)
    block, bare = mark.ravel() > 0.75, mark.ravel() < 0.08
    paint, road = (np.median(np.median(seen[:-1, part], axis=1), axis=0) for part in (block, bare))
    way = paint - road
    return float(((seen[-1, block] - road) @ way >= PAINT_FROM * (way @ way)).mean()) >= END_PAINT


def _gap(cut: np.ndarray, x: np.ndarray, step: float) -> float:
    """How much less paint stands out half way between two blocks a step apart than in their middles: all of it (1)
    between two fresh ones, none of it (0) in a solid line. 1 when no two are a step apart."""
    along, across = _grid(ALONG_M + MOVE_M), np.abs(_grid(ACROSS_M + MOVE_M)) <= 0.13
    bar = cut[:, across].mean(axis=1)
    middle = bar[:, np.abs(along) <= 0.2].mean(axis=1)
    between = bar[:, np.abs(along - step / 2) <= 0.08].mean(axis=1)[:-1]
    beside = np.flatnonzero(np.abs(np.diff(x) - step) <= 0.13 * step)
    if not len(beside):
        return 1.0
    return float(1 - np.median(between[beside] / np.maximum(np.minimum(middle[beside], middle[beside + 1]), 1e-6)))


def _width(middle: np.ndarray) -> float:
    """How long a row's blocks are along it: at half their height, on the blocks' middle one."""
    profile = np.median(middle[np.abs(_grid(ACROSS_M)) <= 0.13], axis=0)
    return float((profile >= (profile.max() + np.sort(profile)[:3].mean()) / 2).sum() * STEP_M)


def _usual_step(x: list[float], step: float) -> float:
    """From block to block, where nothing is missing between them."""
    gaps = np.diff(x)
    gaps = gaps[(gaps >= 0.75 * step) & (gaps <= 1.4 * step)]
    return float(np.median(gaps)) if len(gaps) >= 2 else step


def _off_step(steps: Any) -> Any:
    """How far a gap between two blocks, in steps, is from a whole number of them (one at least)."""
    return np.abs(steps - np.maximum(np.round(steps), 1))


def _in_step(blocks: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    """The blocks of a row that are there and in step. A line drawn on in the row's course, a shadow or a lone mark
    past a gap fits a drawing here and there as well, but costs more than it brings: the best chain leaves it out."""
    best: list[tuple[float, int]] = []  # what the best chain ending in each block brings, and the block before it
    for i, (x, fit) in enumerate(blocks):
        chain = (0.0, -1)
        for j in range(max(0, i - 4), i):
            steps = (x - blocks[j][0]) / step
            cost = OFF_STEP if _off_step(steps) > 0.13 else min(MISSING * (round(steps) - 1), OFF_STEP)
            chain = max(chain, (best[j][0] - cost, j))
        best.append((chain[0] + fit - THERE, chain[1]))
    k = max(range(len(best)), key=lambda i: best[i][0])
    out = []
    while k >= 0:
        out.append(blocks[k])
        k = best[k][1]
    return out[::-1]


def _on_band(ground: _Ground, band: dict[str, Any]) -> dict[str, Any] | None:
    """The row of blocks that a band of paint is: the best of those read from places a step apart along it, begun at
    every tenth of a step."""
    c, u, half = band["c"], band["u"], band["length"] / 2
    read = [_read(ground, c + np.arange(first, half + 1, 1.0)[:, None] * u, c, u)
            for first in np.arange(0, 1, 0.1) - half - 1]
    return max((z for z in read if z is not None), key=lambda z: z["n"] * z["fit"] * z["own"], default=None)


def _rows(ground: _Ground, domain: np.ndarray, lines: Roads, bands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every row of blocks that may be one of the signs, several of them with blocks in common."""
    p, clear = _peaks(ground, domain)
    found = [z for z in (_on_band(ground, b) for b in bands) if z is not None]
    tree = cKDTree(p)
    grown: list[set[int]] = [set() for _ in p]  # the rows read so far that each peak is in
    for n, start in enumerate(_promising(ground, p, _starts(p, clear, tree)) if len(p) >= 3 else ()):
        if set.intersection(*(grown[k] for k in start)) or _along(p[list(start)], lines):
            continue
        row, c, u = _grown(p, tree, start)
        z = _read(ground, p[row], c, u)
        if z is not None:
            found.append(z)
            for k in row:
                grown[k].add(n)
    found = [part for z in found for part in _parts(ground, z)]
    for z in found:
        z["at"] = z["c"] + z["x"][:, None] * z["u"]
    return found


def _apart(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The best where several rows share blocks, those with nothing against them first."""
    kept: list[dict[str, Any]] = []
    places = np.zeros((0, 2))
    for z in sorted(found, key=lambda z: (bool(z["against"]), -z["n"] * z["fit"] * z["own"])):
        if len(places):
            nearest = np.linalg.norm(z["at"][:, None] - places[None], axis=2).min(axis=1)
            if (nearest < APART_M).mean() > 0.34:
                continue
        kept.append(z)
        places = np.vstack([places, z["at"]])
    return kept


def against(z: dict[str, Any]) -> list[str]:
    """What speaks against a row being the sign it looks like; nothing for one that is. `z` is a row with "across" (the
    share of its blocks on a carriageway or a tram track it lies across), "track" (it runs along a track, as sleepers
    do) and "beside" (a row of squares with another one beside it, or a zebra, or red surfacing). The limits were set
    on some 600 rows of 36 Polish towns looked at one by one (2026-12-23)."""
    beside, squares, triangles, out = z["beside"], z["sign"] == "P-11", z["sign"] == "P-13", []
    n, fit, own, even, width = z["n"], z["fit"], z["own"], z["even"], z["width"]
    if z["band"] and z["gap"] >= GAP_BAND and z["across"] >= ACROSS_MIN:
        return [] if fit >= FIT_BAND and own >= OWN_BAND else ["fit"]
    both = fit * own
    fit_min, own_min, pale = FIT_MIN, OWN_MIN, PAINT_V[0]
    if beside:
        fit_min, own_min = FIT_BESIDE, OWN_BESIDE
    elif squares:
        own_min = OWN_LONE
    elif triangles and 5 <= n <= 25 and even >= 0.9 and both >= BOTH_TRIANGLES and z["height"] >= 0.1 * z["base"]:
        fit_min, own_min = FIT_TRIANGLES, OWN_TRIANGLES
    elif own >= OWN_CLEAR and n >= 5:
        fit_min = FIT_CLEAR
    if n == 3 and (both < THREE_BESIDE if beside else squares or both < THREE_MIN or even < 1):
        out.append("few")
    elif n <= 5 and not squares and not triangles \
            and both < (STUBBY_MIN if width < STUBBY_M else SHORT_MIN if width < SHORT_M else FEW_MIN):
        out.append("short" if width < SHORT_M else "few")
    if even < 0.5 and both < 0.8 or n <= 4 and even < 1 and both < FEW_MIN:
        out.append("uneven")
    if squares and width < SQUARE_M[0] or triangles and not TRIANGLE_M[0] <= width <= TRIANGLE_M[1]:
        out.append("width")
    if z["gap"] < GAP_MIN:
        out.append("solid")
    if z["height"] > LIGHT * z["base"]:
        out.append("light")
    if fit < fit_min or own < own_min:
        out.append("fit")
    if z["across"] < (0.5 if beside or z["track"] else ACROSS_MIN) and not (fit >= 0.95 and own >= 0.9 and n >= 5):
        out.append("along")
    if z["zebra"] < ZEBRA_END_M:
        out.append("zebra")
    # what is out of step now and again is clear paint at least; many blocks in step may be paler
    pale *= 2 if even < UNEVEN else 0.75 if n >= 8 and even >= 0.9 else 1
    if z["height"] < min(max(pale * z["base"], PAINT_V[1]), PAINT_V[2]):
        out.append("pale")
    return out


def _along(p: np.ndarray, lines: Roads) -> bool:
    """Whether three peaks run the way of every road near by."""
    at, d = shapely.Point(p.mean(axis=0)), p[2] - p[0]
    ways = [lines.lines[k] for k in lines.about(at, ROAD_REACH_M)]
    s = [g.project(at) for g in ways]
    u = [np.subtract(g.interpolate(min(q + 1.5, g.length)).coords[0], g.interpolate(max(q - 1.5, 0.0)).coords[0])
         for g, q in zip(ways, s)]
    return bool(u) and all(abs(float(d @ v)) > ALONG_COS * np.hypot(*d) * np.hypot(*v) for v in u)


def _alongside(a: np.ndarray, b: np.ndarray, most_deg: float) -> float | None:
    """How far apart two rows of points run side by side, over half of the shorter one at least; None when they do
    not."""
    u, w = a[-1] - a[0], b[-1] - b[0]
    la, lb = float(np.linalg.norm(u)), float(np.linalg.norm(w))
    if min(la, lb) < 1e-6 or abs(float(u @ w)) < np.cos(np.radians(most_deg)) * la * lb:
        return None
    u = u / la
    s = np.sort((b[[0, -1]] - a[0]) @ u)
    if min(la, s[1]) - max(0.0, s[0]) < 0.5 * min(la, lb):
        return None
    return abs(float((b.mean(axis=0) - a.mean(axis=0)) @ np.array([-u[1], u[0]])))


def _read_all(look: Any, road: np.ndarray, zebras: list[dict[str, Any]], photo: Any, roads: list[dict[str, Any]],
              bands: Any = ()) -> list[dict[str, Any]]:
    """Every row with what speaks against it ("against"), those with nothing against them first."""
    base, above = look.base, np.maximum(look.value - look.base, 0)
    rails = [LineString(np.asarray(r["line"], dtype=np.float64)[:, :2]) for r in roads
             if r.get("level") == "rail" and len(r.get("line", [])) >= 2]
    hulls = [shapely.multipoints(np.vstack(z["stripes"])).convex_hull for z in zebras]
    domain = ndimage.binary_dilation(road, iterations=int(0.6 / photo.pixel))
    for g in rails:  # in short pieces, whose bounds hold few pixels beside them
        points = shapely.get_coordinates(shapely.segmentize(g, 10.0))
        for a, b in zip(points[:-1], points[1:]):
            _fill(domain, LineString([a, b]).buffer(RAIL_M), photo, True)
    for h in hulls:  # stripes are no blocks, nor paint beside one
        _fill(domain, h.buffer(0.15), photo, False)
        _fill(above, h.buffer(0.05), photo, 0.0)
    ground = _Ground(above, base, photo)
    bands = [b for b in bands if not b["against"]]
    found = _rows(ground, domain, look.lines, bands)
    middles = [np.array([np.mean(r[:4], axis=0) for r in z["stripes"]]) for z in zebras]
    for z in found:
        line = LineString(z["at"][[0, -1]])
        i, j = _pixels(photo, z["at"])
        red = z["sign"] == "P-11" and _beside_red(z, photo)
        z.update(line=line, red=red, beside=red, track=_on_track(z, rails),
                 across=look.lines.across(z["at"], z["u"], rails),
                 band=any(line.intersection(b["shape"].buffer(0.2)).length > 0.5 * b["length"] for b in bands),
                 base=float(np.median(base[i, j])),
                 zebra=min((float(h.distance(line)) for h, m in zip(hulls, middles)
                            if _alongside(m, z["at"], ZEBRA_DEG) is not None), default=99.0))
        z["against"] = against(z)
    for z in found:
        if z["sign"] == "P-11":
            z["beside"] = z["red"] or z["zebra"] <= ZEBRA_M or any(
                o is not z and o["sign"] == "P-11" and not (o["against"] and not o["beside"])
                and PAIR_M[0] <= (_alongside(z["at"], o["at"], PAIR_DEG) or 0.0) <= PAIR_M[1] for o in found)
            lone = not z["beside"] and (z["width"] > LONE_SQUARE_M or z["n"] <= LONE_FEW)
            if lone or z["even"] < UNEVEN and not z["red"]:
                z["sign"], z["beside"] = "P-14", False  # worn rectangles; squares do not begin anew in every lane
            z["against"] = against(z)
    return [z if z["against"] else _trimmed(ground, z) for z in _apart(found)]


def _beside_red(z: dict[str, Any], photo: Any) -> bool:
    """Whether red surfacing runs along one side of a row, no wider than a cycle crossing's, and none along the
    other."""
    x, v, sides = np.arange(z["x"][0], z["x"][-1] + 0.01, 0.1), np.array([-z["u"][1], z["u"][0]]), []

    def share(far: Any) -> float:
        at = np.vstack([z["c"] + x[:, None] * z["u"] + d * v for d in np.atleast_1d(far)])
        c = photo.rgb[_pixels(photo, at)].astype(np.int16)
        return float((c[:, 0] - c[:, 1:].max(axis=1) >= RED_V).mean())

    for side in (1, -1):
        sides.append((share(side * np.linspace(*RED_M, 5)), share(side * RED_END_M)))
    (other, _), (on, past) = sorted(sides)
    return on >= RED_ON and other <= RED_OFF and past <= RED_OFF


def _on_track(z: dict[str, Any], rails: list[Any]) -> bool:
    """Whether most of a row's blocks lie on a tram track or a railway that it runs along."""
    on = np.zeros(len(z["at"]), dtype=bool)
    for g in rails:
        if g.distance(LineString(z["at"][[0, -1]])) < RAIL_M:
            near, cos = on_line(g, RAIL_M, z["at"], z["u"])
            on |= near & (cos >= np.cos(np.radians(ALONG_DEG)))
    return bool(on.mean() >= 0.5)


def _fill(layer: np.ndarray, shape: Any, photo: Any, value: Any) -> None:
    """Every pixel of a layer whose middle lies in a shape set to a value."""
    e0, n0, e1, n1 = shape.bounds
    x0, x1 = np.clip([int((e0 - photo.e0) / photo.px_e), int((e1 - photo.e0) / photo.px_e) + 1], 0, photo.w)
    y0, y1 = np.clip([int((photo.n1 - n1) / photo.px_n), int((photo.n1 - n0) / photo.px_n) + 1], 0, photo.h)
    if x1 > x0 and y1 > y0:
        e, n = photo.e0 + (np.arange(x0, x1) + 0.5) * photo.px_e, photo.n1 - (np.arange(y0, y1) + 0.5) * photo.px_n
        layer[y0:y1, x0:x1][shapely.contains_xy(shape, *np.meshgrid(e, n))] = value


def _pixels(photo: Any, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip(((photo.n1 - at[:, 1]) / photo.px_n).astype(int), 0, photo.h - 1)
    return i, np.clip(((at[:, 0] - photo.e0) / photo.px_e).astype(int), 0, photo.w - 1)


def _filled(z: dict[str, Any], road: np.ndarray, photo: Any) -> tuple[np.ndarray, np.ndarray]:
    """(the blocks' places along the row with those the photo shows no paint of, which of them these are): one or two
    missing between two that are there, in step with them and on the road, are worn away or under a car. Not so in a
    stop line, which begins anew in every lane: there a gap may be just a gap."""
    out = [(float(x), False) for x in z["x"]]
    for a, b in zip(z["x"][:-1], z["x"][1:]) if z["sign"] != "P-14" else ():
        n = int(round((b - a) / z["step"]))
        if 2 <= n <= FILL_MAX + 1 and abs((b - a) / n - z["step"]) <= 0.1 * z["step"]:
            x = a + (b - a) * np.arange(1, n) / n
            i, j = _pixels(photo, z["c"] + x[:, None] * z["u"])
            out += [(float(q), True) for q in x] if road[i, j].all() else []
    out.sort()
    return np.array([x for x, _ in out]), np.array([gone for _, gone in out])


def _rings(z: dict[str, Any], x: np.ndarray, along: np.ndarray) -> list[np.ndarray]:
    """The blocks at these places as rings in EPSG:2180. Their sides across the row run along the road (`along`), so
    on a crossing that runs askew they are not square to it."""
    v = np.array([-z["u"][1], z["u"][0]])
    lean = float(along @ z["u"]) / max(abs(float(along @ v)), 1e-9) * np.sign(float(along @ v))
    side = v + (lean * z["u"] if abs(lean) <= LEAN_MAX else 0.0)
    ring = [px * z["u"] + z["way"] * py * side for px, py in BLOCKS[z["sign"]][1]]
    return [z["c"] + q * z["u"] + np.array(ring) for q in x]


def _closed(ring: np.ndarray) -> list[list[float]]:
    return np.round(np.vstack([ring, ring[:1]]), 3).tolist()


def _edges(squares: list[dict[str, Any]], hulls: list[Any]) -> list[list[int]]:
    """Which rows of squares are the edges of one cycle crossing: those that run side by side with no zebra between
    them, the nearest first. An edge a car or an island cuts in two is two rows beside one."""
    apart = {}
    for i, a in enumerate(squares):
        for j, b in enumerate(squares[:i]):
            d = _alongside(a["at"], b["at"], PAIR_DEG)
            across = LineString([a["at"].mean(axis=0), b["at"].mean(axis=0)])
            fits = d is not None and PAIR_M[0] <= d <= PAIR_M[1] and not any(h.intersects(across) for h in hulls)
            apart[j, i] = None if d is None else d if fits else -1.0
    group = {k: [k] for k in range(len(squares))}
    for d, i, j in sorted((d, i, j) for (i, j), d in apart.items() if d is not None and d > 0):
        a, b = group[i], group[j]
        if a is not b and all((apart[min(p, q), max(p, q)] or 1.0) > 0 for p in a for q in b):
            a += b
            group.update({k: a for k in b})
    return [sorted(g) for k, g in group.items() if k == min(g)]


def find(look: Any, road: np.ndarray, zebras: list[dict[str, Any]], photo: Any, roads: list[dict[str, Any]],
         bands: Any = ()) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(cycle crossings, stop and give-way lines) made of blocks, west to east, in EPSG:2180, read from the same
    layers as the zebras (`look` is theirs, zebras.Look).

    A cycle crossing is held as a zebra is, with its squares in "stripes": {"id", "road", "centre", "length_m" (along
    the road, between the outer sides of its edges), "width_m" (across the road), "kind": "cycle", "sign": "P-11",
    "stripes", "filled", "added", "axis" (the road's course), "source", "guessed", "traced"}. A line is held as
    bars.find's are, "type": "dashed", with its "sign" (P-13 or P-14) and its blocks in "shape": [[ring], ...]."""
    found = [z for z in _read_all(look, road, zebras, photo, roads, bands) if not z["against"]]
    found.sort(key=lambda z: float(z["at"][:, 0].mean()))
    hulls = [shapely.multipoints(np.vstack(z["stripes"])).convex_hull for z in zebras]
    for z in found:
        z["places"], z["gone"] = _filled(z, road, photo)
        v, middle = np.array([-z["u"][1], z["u"][0]]), shapely.Point(z["at"].mean(axis=0))
        z["road"] = look.lines.owner(middle, v)
        z["along"] = v
        if z["sign"] == "P-11":  # a zebra beside it says best how the road runs there
            near = min(range(len(hulls)), key=lambda k: hulls[k].distance(z["line"])) if z["zebra"] <= ZEBRA_M else None
            z["along"] = look.lines.course(z["road"], middle, v) if near is None else np.array(zebras[near]["axis"])
        z["blocks"] = _rings(z, z["places"], z["along"])
    squares = [z for z in found if z["sign"] == "P-11"]
    crossings = []
    for group in _edges(squares, hulls):
        rows = [squares[k] for k in group]
        rings = [r for z in rows for r in z["blocks"]]
        gone = np.concatenate([z["gone"] for z in rows])
        points, u = np.vstack(rings), max(rows, key=lambda z: z["n"])["u"]
        crossings.append({
            "id": f"cycle-trace-{len(crossings)}", "road": rows[0]["road"], "kind": "cycle", "sign": "P-11",
            "centre": np.round(points.mean(axis=0), 3).tolist(), "width_m": round(float(np.ptp(points @ u)), 2),
            "length_m": round(float(np.ptp(points @ np.array([-u[1], u[0]]))), 2),
            "stripes": [_closed(r) for r in rings], "filled": np.flatnonzero(gone).tolist(), "added": int(gone.sum()),
            "axis": np.round(rows[0]["along"], 4).tolist(), "source": "orthophoto", "guessed": False, "traced": True})
    lines = []
    for z in found:
        if z["sign"] != "P-11":
            outline = np.array(BLOCKS[z["sign"]][1])
            a, b = (z["c"] + q * z["u"] for q in (z["places"][0] + outline[:, 0].min(),
                                                  z["places"][-1] + outline[:, 0].max()))
            lines.append({
                "id": f"stop-row-{len(lines)}", "road": z["road"], "type": "dashed", "kind": "stop_line",
                "sign": z["sign"], "line": np.round(np.array([a, b]), 3).tolist(),
                "span_m": look.lines.span(z["road"], a, b), "width_m": round(float(np.ptp(outline[:, 1])), 2),
                "shape": [[_closed(r)] for r in z["blocks"]], "added": int(z["gone"].sum()), "source": "orthophoto",
                "guessed": False, "traced": True})
    return crossings, lines
