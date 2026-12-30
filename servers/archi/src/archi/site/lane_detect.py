"""Lane markings seen on the orthophoto, and their combination with the lines calculated from OpenStreetMap tags.

Inside each carriageway (with a margin for misalignment) the bright, colourless pixels are paint. In the frame of the
road (distance along its centre line, offset across it) lane lines are peaks across the road that run along it;
a stop line is a short bar across it, and a zebra is a stretch of a few metres where paint reaches across the road
in stripes that run along it, 0.5 m wide and 0.5 m apart. Long gaps mean dashed, none means continuous.

What the photo cannot show is not read as paint-free: trees over the street, deep shadows and the lean of tall
facades are marked unseen, and a road less than MIN_COVERAGE seen is left to the calculated lines. A line found along a
calculated one takes its position and type (source "orthophoto", guessed false), its unseen stretches stay the
calculated line (guessed true); a calculated line the photo does not show stays; a line found alone is kept only if it
runs along the road for MIN_ALONE_M.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, Polygon, box

PIXEL_ALL_M = 0.10  # finer than this: lane lines too; up to PIXEL_BARS_M: zebra crossings and stop lines only
PIXEL_BARS_M = 0.25
MARGIN_M = 1.0  # carriageway widened for photos that do not line up
MIN_COVERAGE = 0.6
MIN_ALONE_M = 20.0
LEAN = 0.3  # a tall facade leans over the street by about this share of its height
LEAN_MIN_HEIGHT_M = 6.0
LEAN_MAX_M = 15.0
STEP_M = 0.25  # the road's centre line, sampled
S_BIN_M = 0.5
D_BIN_M = 0.05
# Paint across the road is read in finer cells along it, so that a stop line's edges and the length of a zebra
# come out to better than half a metre. The fine cell is S_BIN_M / k, k up to BAR_FINE and never finer than a
# pixel and a half.
BAR_FINE = 4
BAR_MIN_BIN_M = 0.125
WINDOW_M = 0.30  # across the road: the width a lane line is looked for in
PAINT_MIN_V = 175  # brightness 0-255, the least paint ever is
PAINT_ABOVE_ROAD = 45  # and brighter than the road surface around it by this on a dark road (ROAD_DARK_V), by
ROAD_DARK_V = 110  # proportionally less on a pale one, where the photo has less room left above the surface: paint
ROAD_V_SHARE = 0.5  # on pale concrete is still paint while the concrete is not. The surface is the median
SURFACE_M = 10.0  # brightness of a SURFACE_M stretch, longer than any marking, so that inside a zebra it is still road.
PAINT_MAX_SAT = 45  # max(rgb) - min(rgb)
DEEP_DARK_V = 25  # a pixel darker than this shows nothing (tree shade on the road, a black roof)
SHADE_V = 130  # on a surface up to this bright a blue pixel may be grey ground or white paint in open shade, which only
SHADE_RED = 0.28  # the sky lights: red is the weakest channel then, but no less than this share of the blue. A blue
#                   sign and the turquoise bays of the disabled have less red, or lie in the sun
DARK_V = 55
LINE_FILL = 0.30  # share of a window's pixels that is paint where a line stands
# A broken line holds only a fraction of the road's length - P-1 at 3 m painted and 9 m bare holds a quarter -
# so the share of paint cannot be the test for what is a line. It only says where to stop looking for peaks;
# whether a peak is paint is decided by the pattern along it, in _kind.
MIN_OCCUPIED = 0.20
MIN_APART_M = 2.2  # two lane boundaries cannot be closer than a lane is wide (lanes.MIN_LANE_M)
CONTINUOUS_FROM = 0.80
DASH_MIN_GAP_M = 1.5  # a broken line: a regular pattern of paint and gap, not paint with holes in it
DASH_MAX_GAP_M = 14.0
DASH_MAX_RUN_M = 5.0
END_TRIM_M = 3.0  # the ends of a road lie in junctions
BAR_SPAN = 0.4  # a bar across the road: paint over this share of its width (a zebra's stripes cover half of it)
ZEBRA_MIN_M = 3.0  # a zebra is at least this long along the road: 4 m by the standard, less where its edges are worn
ZEBRA_HOLE_M = 0.6  # a hole this long in the bar cells of a zebra (a manhole, a worn patch) does not end it
ZEBRA_STRIPES = 3  # and it shows at least this many stripes across the road,
STRIPE_MIN_M, STRIPE_MAX_M = 0.3, 0.9  # each about 0.5 m wide
STOP_MIN_M, STOP_MAX_M = 0.25, 0.8  # a stop line: one bar this long along the road
SERVICE_AGREE_M = 10.0  # on a service road a crossing read in the road's frame needs OpenStreetMap's within this
BESIDE_M = 3.0  # a calculated crossing this near a traced one is the same crossing
OVER_SHARE = 0.3  # and one that covers more than this of a cycle crossing the photo shows is not where it was put


def _frame(line: np.ndarray) -> dict[str, np.ndarray]:
    """The centre line sampled every STEP_M: points, unit tangents, distance along."""
    ls = LineString(line)
    n = max(2, int(ls.length / STEP_M) + 1)
    s = np.linspace(0.0, ls.length, n)
    pts = np.array([ls.interpolate(v).coords[0] for v in s])
    t = np.gradient(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return {"s": s, "pts": pts, "t": t, "length": ls.length}


def _mask(shapes: list[Any], box: tuple[int, int, int, int], to_px: Any) -> np.ndarray:
    """Polygons drawn into a boolean mask of a crop (x0, y0, x1, y1) of the image, their holes left out."""
    x0, y0, x1, y1 = box
    img = Image.new("1", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(img)
    at = lambda ring: [(px - x0, py - y0) for px, py in to_px(np.asarray(ring.coords))]
    holed = []
    for g in shapes:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type == "Polygon" and not p.is_empty:
                if p.interiors:
                    holed.append(p)
                else:
                    d.polygon(at(p.exterior), fill=1)
    mask = np.array(img, dtype=bool)
    for p in holed:  # each by itself: its hole must not wipe out what another shape covers
        own = Image.new("1", img.size, 0)
        d = ImageDraw.Draw(own)
        d.polygon(at(p.exterior), fill=1)
        for ring in p.interiors:
            d.polygon(at(ring), fill=0)
        mask |= np.asarray(own, dtype=bool)
    return mask


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    if not flags.any():
        return []
    edge = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def _at(frame: dict[str, np.ndarray], s: float) -> tuple[np.ndarray, np.ndarray]:
    """Point and unit tangent at a distance along the centre line, between its samples."""
    ss = frame["s"]
    i = int(np.clip(np.searchsorted(ss, s), 1, len(ss) - 1))
    span = ss[i] - ss[i - 1]
    f = float(np.clip(0.0 if span <= 0 else (s - ss[i - 1]) / span, 0.0, 1.0))
    p = frame["pts"][i - 1] * (1 - f) + frame["pts"][i] * f
    t = frame["t"][i - 1] * (1 - f) + frame["t"][i] * f
    n = float(np.linalg.norm(t))
    return p, (t / n if n > 1e-9 else frame["t"][i])


def _along(frame: dict[str, np.ndarray], s0: float, s1: float, d: float) -> np.ndarray | None:
    """The part of the centre line between two distances, shifted d to its left, as (n, 2) EPSG:2180.

    The ends are interpolated rather than snapped to the nearest sample: the centre line is sampled at
    length / (n - 1), which equals STEP_M only when the length is a whole number of steps, so a window one
    step wide used to catch a single sample on most roads - and every stop line and every crossing the photo
    found was thrown away."""
    s0, s1 = max(0.0, min(s0, s1)), min(float(frame["length"]), max(s0, s1))
    if s1 - s0 < 1e-6:
        return None
    inside = np.flatnonzero((frame["s"] > s0 + 1e-9) & (frame["s"] < s1 - 1e-9))
    seq = [_at(frame, s0)] + [(frame["pts"][i], frame["t"][i]) for i in inside] + [_at(frame, s1)]
    return np.array([p + np.array([-t[1], t[0]]) * d for p, t in seq])


class Photo:
    def __init__(self, path: Any, info: dict[str, Any]):
        self.rgb = np.asarray(Image.open(path).convert("RGB"))
        self.e0, self.n0, self.e1, self.n1 = info["bbox"]
        self.h, self.w = self.rgb.shape[:2]
        self.px_e = (self.e1 - self.e0) / self.w
        self.px_n = (self.n1 - self.n0) / self.h
        self.pixel = float(info.get("pixel_m") or self.px_e)
        self.coarse = [box(*b) for b in info.get("coarse", [])]  # filled from a coarser photo: nothing to read there

    def to_px(self, xy: np.ndarray) -> list[tuple[float, float]]:
        return [((e - self.e0) / self.px_e, (self.n1 - n) / self.px_n) for e, n in np.asarray(xy)[:, :2]]

    def world(self, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
        return np.column_stack([self.e0 + (jj + 0.5) * self.px_e, self.n1 - (ii + 0.5) * self.px_n])


def _classify(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bright, unseen, brightness) of a crop: colourless pixels bright enough to be paint anywhere, trees and
    deep shadow that hide the road, and the brightness itself, for the test against the road surface."""
    c = rgb.astype(np.int16)
    mx, mn = c.max(axis=2), c.min(axis=2)
    bright = (mx >= PAINT_MIN_V) & (mx - mn <= PAINT_MAX_SAT)
    green = (c[:, :, 1] > c[:, :, 0] + 8) & (c[:, :, 1] > c[:, :, 2] + 8)
    unseen = green | (mx < DARK_V)
    return bright & ~unseen, unseen, mx


def hides(rgb: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """The pixels that show nothing of a road: greenery, deep shade, and anything coloured but what open shade makes
    blue. `surface`: the brightness of the ground beside every pixel (lane_trace.surface_of)."""
    c = rgb.astype(np.int16)
    red, grn, blue = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    mx = c.max(axis=2)
    green = (grn > red + 8) & (grn > blue + 8)
    shade = (surface <= SHADE_V) & (blue >= grn) & (grn >= red) & (red >= SHADE_RED * blue)
    return green | (mx < DEEP_DARK_V) | ((mx - c.min(axis=2) > PAINT_MAX_SAT) & ~shade)


def _surface(v: np.ndarray, cell: np.ndarray, n: int) -> np.ndarray:
    """The road surface's brightness in each stretch of the road: the ROAD_V_SHARE quantile of the pixels there,
    which paint (a small share of any stretch SURFACE_M long) does not reach."""
    order = np.lexsort((v, cell))
    cell_sorted, v_sorted = cell[order], v[order]
    starts = np.searchsorted(cell_sorted, np.arange(n))
    ends = np.searchsorted(cell_sorted, np.arange(n), side="right")
    out = np.full(n, 0.0)
    has = ends > starts
    pick = starts + ((ends - starts) * ROAD_V_SHARE).astype(int)
    out[has] = v_sorted[np.minimum(pick[has], ends[has] - 1)]
    return out


def _read_road(photo: Photo, road: dict[str, Any], frame: dict[str, np.ndarray], leaning: list[Any]
               ) -> dict[str, Any] | None:
    """Everything the photo shows of one road, in the road's frame: counts of paint and of seen pixels in cells of
    S_BIN_M along by D_BIN_M across."""
    half = float(road["width_m"]) / 2 + MARGIN_M
    pts = frame["pts"]
    lo, hi = pts.min(axis=0) - half - 1, pts.max(axis=0) + half + 1
    j0, j1 = int(max(0, (lo[0] - photo.e0) // photo.px_e)), int(min(photo.w, (hi[0] - photo.e0) // photo.px_e + 1))
    i0, i1 = int(max(0, (photo.n1 - hi[1]) // photo.px_n)), int(min(photo.h, (photo.n1 - lo[1]) // photo.px_n + 1))
    if j1 - j0 < 4 or i1 - i0 < 4:
        return None
    crop = photo.rgb[i0:i1, j0:j1]
    bright, unseen, value = _classify(crop)
    if leaning:
        unseen |= _mask(leaning, (j0, i0, j1, i1), photo.to_px)
    # only the pixels near the line are placed along it: the box around a street that runs aslant is mostly houses
    ii, jj = np.nonzero(_mask([LineString(pts).buffer(2 * half + 2)], (j0, i0, j1, i1), photo.to_px))
    xy = photo.world(ii + i0, jj + j0)
    dist, idx = cKDTree(pts).query(xy)
    rel = xy - pts[idx]
    t = frame["t"][idx]
    d = rel[:, 0] * -t[:, 1] + rel[:, 1] * t[:, 0]
    s = frame["s"][idx] + rel[:, 0] * t[:, 0] + rel[:, 1] * t[:, 1]
    keep = (np.abs(d) <= half) & (s >= END_TRIM_M) & (s <= frame["length"] - END_TRIM_M)
    if keep.sum() < 50:
        return None
    s, d, ii, jj = s[keep], d[keep], ii[keep], jj[keep]
    seen = ~unseen[ii, jj]
    ns = max(1, int(np.ceil(frame["length"] / S_BIN_M)))
    nd = int(np.ceil(2 * half / D_BIN_M))
    k = int(np.clip(S_BIN_M // max(1.5 * photo.pixel, BAR_MIN_BIN_M), 1, BAR_FINE))
    bar_bin = S_BIN_M / k
    si = np.clip((s / S_BIN_M).astype(int), 0, ns - 1)
    # paint is what stands out against the road it is on, stretch by stretch along the road
    v = value[ii, jj]
    per = max(1, int(round(SURFACE_M / S_BIN_M)))
    block = si // per
    nb = (ns - 1) // per + 1
    surface = _surface(v[seen], block[seen], nb) if seen.any() else np.zeros(nb)
    above = PAINT_ABOVE_ROAD * np.clip((255 - surface) / (255 - ROAD_DARK_V), 0.0, 1.0)
    isp = bright[ii, jj] & (v >= surface[block] + above[block])
    sf = np.clip((s / bar_bin).astype(int), 0, ns * k - 1)
    di = np.clip(((d + half) / D_BIN_M).astype(int), 0, nd - 1)
    total = np.zeros((ns, nd))
    seen_n = np.zeros((ns, nd))
    paint_n = np.zeros((ns, nd))
    seen_f = np.zeros((ns * k, nd))
    paint_f = np.zeros((ns * k, nd))
    np.add.at(total, (si, di), 1)
    np.add.at(seen_n, (si, di), seen)
    np.add.at(paint_n, (si, di), isp & seen)
    np.add.at(seen_f, (sf, di), seen)
    np.add.at(paint_f, (sf, di), isp & seen)
    # the carriageway proper: how much of it the photo shows
    inside = np.abs(d) <= float(road["width_m"]) / 2
    coverage = float(seen[inside].mean()) if inside.any() else 0.0
    return {"half": half, "ns": ns, "nd": nd, "total": total, "seen": seen_n, "paint": paint_n, "coverage": coverage,
            "d_values": d[isp], "s_values": s[isp], "k": k, "bar_bin": bar_bin, "seen_f": seen_f, "paint_f": paint_f}


def _windows(r: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every cell, paint, seen and all pixels within WINDOW_M across (a moving sum along d)."""
    k = np.ones(max(1, int(round(WINDOW_M / D_BIN_M))))

    def smooth(a: np.ndarray) -> np.ndarray:
        return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, a)

    return smooth(r["paint"]), smooth(r["seen"]), smooth(r["total"])


def _shown(r: dict[str, Any], a: int = 0, b: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Of the fine cells a..b: (which hold paint, which the photo shows at all). A fine cell is smaller than a
    pixel across the road, so some columns of cells hold no pixel; they are not road without paint."""
    shown = r["seen_f"][a:b] > 0
    return (r["paint_f"][a:b] / np.maximum(r["seen_f"][a:b], 1) >= LINE_FILL) & shown, shown


def _bars(r: dict[str, Any], width: float) -> np.ndarray:
    """Fine cells along the road where paint reaches across it: a zebra's stripes, a stop line."""
    cols, shown = _shown(r)
    n_shown = shown.sum(axis=1)
    reach = cols.sum(axis=1) / np.maximum(n_shown, 1) * (2 * r["half"])  # metres of paint across what is shown
    return (reach >= BAR_SPAN * width) & (n_shown * D_BIN_M >= BAR_SPAN * width)


def _columns(cols: np.ndarray, shown: np.ndarray) -> np.ndarray:
    """The share of paint in each column across the road, over the cells given; a column no pixel falls in takes
    the value between the shown columns either side of it."""
    n_shown = shown.sum(axis=0)
    share = cols.sum(axis=0) / np.maximum(n_shown, 1)
    have = np.flatnonzero(n_shown)
    if 0 < len(have) < len(share):
        share = np.interp(np.arange(len(share)), have, share[have], left=0.0, right=0.0)
    return share


def _coarse(r: dict[str, Any], bars: np.ndarray) -> np.ndarray:
    """The fine bar cells as S_BIN_M cells: a cell with any bar in it."""
    return bars.reshape(r["ns"], r["k"]).any(axis=1)


def _kind(runs: list[tuple[int, int]], gaps: list[int], frac: float) -> str | None:
    """Broken or continuous, from the pattern of the paint rather than from how much of it there is.

    A broken line is regular: short dashes, gaps of a similar length between them. Paint that covers most of
    the road's length is a continuous line a car or a shadow interrupted. Anything else - a few scattered
    pieces at the same offset, which is what a queue of light-coloured cars or a tram rail looks like - is not
    reported, and the line calculated from the lane tags stands instead."""
    if len(gaps) >= 2:
        gap_m = float(np.median(gaps)) * S_BIN_M
        run_m = float(np.median([b - a for a, b in runs])) * S_BIN_M
        if DASH_MIN_GAP_M <= gap_m <= DASH_MAX_GAP_M and run_m <= DASH_MAX_RUN_M:
            return "dashed"
    return "continuous" if frac >= CONTINUOUS_FROM else None


def lines_of(r: dict[str, Any], frame: dict[str, np.ndarray], bars: np.ndarray,
             crossings: list[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    """Lane lines along the road: [{"d", "type", "s0", "s1", "seen": [(s0, s1)]}], from the peaks across it.
    A crossing is one stretch with no lane lines in it, from its first bar to its last: the gaps between the
    bars are not road the photo shows to be free of paint."""
    paint, seen, total = _windows(r)
    blocked = _coarse(r, bars)
    for z in crossings:
        blocked[int(z["s0"] / S_BIN_M):int(np.ceil(z["s1"] / S_BIN_M))] = True
    known = (total > 0) & (seen >= 0.5 * total) & (seen >= 6) & ~blocked[:, None]
    fill = np.where(seen > 0, paint / np.maximum(seen, 1), 0.0)
    occ = (fill >= LINE_FILL) & known
    n_known = known.sum(axis=0)
    n_occ = occ.sum(axis=0)
    share = np.where(n_known >= 8, n_occ / np.maximum(n_known, 1), 0.0)
    # peaks: local maxima of the share, far enough apart to be different lines
    order = np.argsort(-share)
    chosen: list[int] = []
    for c in order:
        if share[c] < MIN_OCCUPIED or n_occ[c] < 4:
            break
        if all(abs(c - o) * D_BIN_M >= MIN_APART_M for o in chosen):
            chosen.append(int(c))
    out = []
    for c in sorted(chosen):
        col = occ[:, c]
        idx = np.flatnonzero(col)
        runs = _runs(col)
        gaps = [b0 - a1 for (a0, a1), (b0, b1) in zip(runs[:-1], runs[1:])]
        frac = share[c]
        kind = _kind(runs, gaps, frac)
        if kind is None:
            continue
        # the line's offset: the centre of the paint around the peak, not of the cell
        near = np.abs(r["d_values"] - (c * D_BIN_M - r["half"] + D_BIN_M / 2)) <= WINDOW_M / 2
        s_near = r["s_values"][near]
        sel = (s_near >= idx.min() * S_BIN_M) & (s_near <= (idx.max() + 1) * S_BIN_M)
        d = float(np.mean(r["d_values"][near][sel])) if sel.any() else c * D_BIN_M - r["half"] + D_BIN_M / 2
        out.append({"d": d, "type": kind, "s0": float(idx.min() * S_BIN_M), "s1": float((idx.max() + 1) * S_BIN_M),
                    "known": [(a * S_BIN_M, b * S_BIN_M) for a, b in _runs(known[:, c])],
                    "share": float(frac), "gap_count": len(gaps)})
    return out


def _span(r: dict[str, Any], a: int, b: int) -> tuple[float, float]:
    """How far across the road the paint in cells a..b of it reaches: (d0, d1), the longest unbroken run.
    A stop line spans the lanes that stop, which on a two-way road is one half of it."""
    runs = _runs(_columns(*_shown(r, a, b)) > 0)
    if not runs:
        return -r["half"], r["half"]
    i0, i1 = max(runs, key=lambda ab: ab[1] - ab[0])
    return i0 * D_BIN_M - r["half"], i1 * D_BIN_M - r["half"]


def _stripes(r: dict[str, Any], a: int, b: int) -> list[tuple[float, float]]:
    """The stripes along the road in fine cells a..b: runs across the road of columns that are paint in most of the
    cells the photo shows, each between STRIPE_MIN_M and STRIPE_MAX_M wide, as (d0, d1)."""
    share = _columns(*_shown(r, a, b))
    out = []
    for i0, i1 in _runs(share > 0.5):
        if STRIPE_MIN_M <= (i1 - i0) * D_BIN_M <= STRIPE_MAX_M:
            out.append((i0 * D_BIN_M - r["half"], i1 * D_BIN_M - r["half"]))
    return out


def crossings_in(r: dict[str, Any], bars: np.ndarray) -> list[dict[str, Any]]:
    """Zebra crossings (bar cells for ZEBRA_MIN_M or more, striped across the road) and stop lines (a lone short
    bar). Bar cells closer than ZEBRA_HOLE_M are one stretch."""
    out, runs = [], _runs(bars)
    bin_m = r["bar_bin"]
    groups: list[list[tuple[int, int]]] = []
    for run in runs:
        if groups and (run[0] - groups[-1][-1][1]) * bin_m <= ZEBRA_HOLE_M:
            groups[-1].append(run)
        else:
            groups.append([run])
    for g in groups:
        a, b = g[0][0], g[-1][1]
        s0, s1 = a * bin_m, b * bin_m
        if s1 - s0 >= ZEBRA_MIN_M:
            stripes = _stripes(r, a, b)
            if len(stripes) >= ZEBRA_STRIPES:
                out.append({"kind": "zebra", "s0": s0, "s1": s1, "stripes": stripes})
        elif len(g) == 1 and STOP_MIN_M <= s1 - s0 <= STOP_MAX_M:
            d0, d1 = _span(r, a, b)
            out.append({"kind": "stop_line", "s0": s0, "s1": s1, "d0": d0, "d1": d1})
    return out


CHAIN_JOIN_M = 1.0  # a way's end this close to another's is the same street going on
CHAIN_COS = 0.866  # within 30 degrees of straight on
CHAIN_WIDTH_M = 1.0  # widths that differ more than this are different carriageways


def chains(roads: list[dict[str, Any]]) -> list[list[tuple[dict[str, Any], bool]]]:
    """The streets the photo is read along: chains of ways that continue one another, each as [(way, reversed)].

    OpenStreetMap splits a street wherever anything joins it - at the crossing node, the stop line, the bus
    stop - so a zebra often lies half on one piece and half on the next, and each half, trimmed at its end
    and short of three bars, is thrown away. Read along the whole street, it is one crossing. Two ways are
    joined where one's end lies at the other's, nothing else meets there, they run on within 30 degrees and
    their carriageways are the same width."""
    ways = [r for r in roads if r.get("level", "road") == "road" and r.get("brunnel", "") not in ("bridge", "tunnel")
            and len(r.get("line", [])) >= 2]
    ends: list[tuple[int, int, np.ndarray]] = []  # (way index, 0 start / 1 end, point)
    for i, r in enumerate(ways):
        pts = np.asarray(r["line"], dtype=np.float64)
        ends += [(i, 0, pts[0]), (i, 1, pts[-1])]
    if not ends:
        return []
    tree = cKDTree(np.array([p for _, _, p in ends]))
    link: dict[tuple[int, int], tuple[int, int]] = {}
    for k, (i, side, p) in enumerate(ends):
        near = [m for m in tree.query_ball_point(p, CHAIN_JOIN_M) if ends[m][0] != i]
        if len(near) != 1:
            continue  # a junction, or a loose end
        j, oside, _ = ends[near[0]]
        a, b = np.asarray(ways[i]["line"], dtype=np.float64), np.asarray(ways[j]["line"], dtype=np.float64)
        da = (a[-1] - a[-2]) if side == 1 else (a[0] - a[1])  # leaving way i through this end
        db = (b[1] - b[0]) if oside == 0 else (b[-2] - b[-1])  # entering way j through its end
        da, db = da / max(np.linalg.norm(da), 1e-9), db / max(np.linalg.norm(db), 1e-9)
        if float(da @ db) >= CHAIN_COS and abs(float(ways[i]["width_m"]) - float(ways[j]["width_m"])) <= CHAIN_WIDTH_M:
            link[(i, side)] = (j, oside)
    out, used = [], set()
    for i in range(len(ways)):
        if i in used:
            continue
        # walk back to the chain's start, then forward
        cur, side = i, 0
        seen = {i}
        while (cur, side) in link:
            nxt, oside = link[(cur, side)]
            if nxt in seen:
                break
            seen.add(nxt)
            cur, side = nxt, 1 - oside
        chain: list[tuple[dict[str, Any], bool]] = []
        cur_rev = side == 1  # the loose end is this way's end: the street runs through it backwards
        while True:
            used.add(cur)
            chain.append((ways[cur], cur_rev))
            exit_side = 0 if cur_rev else 1
            if (cur, exit_side) not in link:
                break
            nxt, oside = link[(cur, exit_side)]
            if nxt in used:
                break
            cur, cur_rev = nxt, oside == 1
        out.append(chain)
    return out


def _member_lines(lines: list[dict[str, Any]], s0: float, s1: float, length: float, rev: bool) -> list[dict[str, Any]]:
    """The chain's lines cut to one member way, in that way's own frame."""
    def conv(a: float, b: float) -> tuple[float, float]:
        a, b = max(a, s0) - s0, min(b, s1) - s0
        return (length - b, length - a) if rev else (a, b)

    out = []
    for m in lines:
        if m["s1"] <= s0 or m["s0"] >= s1:
            continue
        known = sorted(conv(a, b) for a, b in m["known"] if b > s0 and a < s1)
        a, b = conv(m["s0"], m["s1"])
        out.append({**m, "d": -m["d"] if rev else m["d"], "s0": a, "s1": b, "known": known})
    return out


def _member_crossings(found: list[dict[str, Any]], s0: float, s1: float, length: float, rev: bool
                      ) -> list[dict[str, Any]]:
    """The chain's crossings that lie on one member way, in that way's own frame."""
    def conv(a: float, b: float) -> tuple[float, float]:
        a, b = a - s0, b - s0
        return (length - b, length - a) if rev else (a, b)

    out = []
    for z in found:
        mid = (z["s0"] + z["s1"]) / 2
        if not s0 <= mid < s1:
            continue
        a, b = conv(z["s0"], z["s1"])
        entry = {**z, "s0": a, "s1": b}
        if rev and "stripes" in z:
            entry["stripes"] = sorted((-q, -p) for p, q in z["stripes"])
        if rev and "d0" in z:
            entry["d0"], entry["d1"] = -z["d1"], -z["d0"]
        out.append(entry)
    return out


def detect(path: Any, info: dict[str, Any], roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
           land: dict[str, Any] | None = None, mapped: list[dict[str, Any]] | None = None,
           crossings: list[list[float]] | None = None) -> dict[str, Any]:
    """What the photo shows of every carriageway: {"mode", "roads": {id: {"coverage", "lines", "crossings"}}}.
    The photo is read along whole streets (chains) and the result handed back to each way of them. `land` is
    the job's street land and greenery (street_land.json and greenery.json merged), for the road surface; `mapped`
    the car parks and bays OpenStreetMap has (parking.areas_of), `crossings` where it has a crossing
    (lanes.crossing_points)."""
    pixel = float(info.get("pixel_m") or 1.0)
    mode = "all" if pixel <= PIXEL_ALL_M else "bars" if pixel <= PIXEL_BARS_M else "none"
    report: dict[str, Any] = {"mode": mode, "pixel_m": pixel, "year": info.get("year"), "roads": {},
                              "crossing_points": crossings or []}
    if mode == "none":
        return report
    photo = Photo(path, info)
    if mode == "all":  # the lane lines come from the paint's own course (lane_trace); the frame reads the bars
        from . import blue_bays, lane_trace, parking, red_ground

        read = lane_trace.read_paint(photo, roads, buildings, land, crossings or [])
        blue = blue_bays.read(photo, read, roads, buildings, mapped or [])
        report["parking"] = parking.read(photo, roads, buildings, mapped or [], land, read["arrows"], read["hatching"],
                                         blue)
        report["coloured"] = blue["coloured"] + red_ground.read(photo, read, roads, buildings)
        traced = parking.clear(read["lines"], report["parking"], mapped, roads)  # the side of a bay is no lane line
        lane_trace.attach(traced, roads)
        report["traced"], report["gaps"] = traced, read["gaps"]  # the gaps are closed after the check (close_gaps)
        report["arrows"] = read["arrows"]
        report["field"] = read["field"]  # the direction field (flow.Field), for lanes.json's summary
        report["traced_crossings"] = read["zebras"] + read["cycle_crossings"]  # stripes and squares (zebras, rows)
        report["look"] = read["look"]  # and what says where the photo shows none (zebras.Look)
        report["symbols"] = read["symbols"] + blue["symbols"]  # bicycles, wheelchairs, words and painted limits
        report["traced_stops"] = read["stop_lines"]
        report["hatching"] = read["hatching"]  # the hatched areas (hatched.find)
        report["classifier"] = read["classifier"]  # what lane_class dropped before the chaining
    tall = list(photo.coarse)
    for b in buildings:
        h = float(b["top_h"]) - float(b["base_h"])
        if h >= LEAN_MIN_HEIGHT_M and len(b["footprint"]) >= 3:
            tall.append(Polygon(b["footprint"]).buffer(min(LEAN * h, LEAN_MAX_M)))
    for chain in chains(roads):
        pieces = []
        for way, rev in chain:
            pts = np.asarray(way["line"], dtype=np.float64)
            pieces.append(pts[::-1] if rev else pts)
        line = pieces[0] if len(pieces) == 1 else np.vstack([pieces[0]] + [p[1:] for p in pieces[1:]])
        street = {"id": "+".join(w["id"] for w, _ in chain), "width_m": chain[0][0]["width_m"], "line": line.tolist()}
        frame = _frame(line)
        if frame["length"] < 2 * END_TRIM_M + 4:
            continue
        near = [g for g in tall if g.distance(LineString(line)) < float(street["width_m"]) / 2 + MARGIN_M]
        r = _read_road(photo, street, frame, near)
        if r is None:
            continue
        found_lines: list[dict[str, Any]] = []
        found_cross: list[dict[str, Any]] = []
        if r["coverage"] >= MIN_COVERAGE:
            bars = _bars(r, float(street["width_m"]))
            found_cross = crossings_in(r, bars)
        s = 0.0
        for way, rev in chain:
            own = _frame(np.asarray(way["line"], dtype=np.float64))
            s0, s1 = s, s + own["length"]
            s = s1
            report["roads"][way["id"]] = {
                "coverage": round(r["coverage"], 3),
                "lines": _member_lines(found_lines, s0, s1, own["length"], rev),
                "crossings": _member_crossings(found_cross, s0, s1, own["length"], rev),
                "_frame": own, "_half": r["half"]}
    return report


def _piece(frame: dict[str, np.ndarray], s0: float, s1: float, d: float) -> list[list[float]] | None:
    pts = _along(frame, s0, s1, d)
    return None if pts is None else np.round(pts, 3).tolist()


def _entry(t: dict[str, Any], n: int) -> dict[str, Any]:
    """A traced line (lane_trace) as an entry of lanes.json."""
    return {"id": f"trace-{t.get('id', n)}", "road": t.get("road"), "type": t.get("type", "continuous"),
            "line": t["line"], "source": "orthophoto", "guessed": False, "traced": True, "width_m": t["width_m"],
            "painted_m": t["painted_m"], "strokes": t["strokes"], "gaps_m": t["gaps_m"],
            **{k: t[k] for k in ("flow", "sign", "dash_m", "gap_m", "dashes") if k in t}}


def _hull(crossing: dict[str, Any]) -> Any:
    """The ground a crossing covers."""
    return MultiPoint(np.vstack([np.asarray(r, dtype=np.float64)[:, :2] for r in crossing["stripes"]])).convex_hull


def crossings_with_traced(report: dict[str, Any], crossings: list[dict[str, Any]]
                          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """The crossings once the traced ones are in: those of `crossings` that a traced one replaces, or that the photo
    shows as plain ground, are gone. Returns them and the plain-ground ones (None where the photo was not asked)."""
    calculated = [(c, _hull(c)) for c in crossings]
    for z in report.get("traced_crossings") or []:
        hull = _hull(z)
        if z["kind"] == "cycle":  # the zebra beside it may be hidden and stays, but not on top of its squares
            calculated = [(c, g) for c, g in calculated if g.intersection(hull).area <= OVER_SHARE * hull.area]
            continue
        # it replaces the calculated ones it lies on or beside
        calculated = [(c, g) for c, g in calculated if g.distance(hull) > BESIDE_M
                      and np.hypot(c["centre"][0] - z["centre"][0], c["centre"][1] - z["centre"][1]) >= 6.0]
    look, no_zebra = report.get("look"), None
    if look is not None:  # one that OpenStreetMap has where the photo shows plain ground was never painted, or is gone
        bare = {id(c) for c, g in calculated if look.bare(g)}
        no_zebra = [{"id": c["id"], "centre": c["centre"]} for c, _ in calculated if id(c) in bare]
        calculated = [(c, g) for c, g in calculated if id(c) not in bare]
    return [c for c, _ in calculated] + list(report.get("traced_crossings") or []), no_zebra


def combine(report: dict[str, Any], roads: list[dict[str, Any]], lines: list[dict[str, Any]],
            crossings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """The calculated lines and crossings (lanes.build) with what the photo shows. Where the photo was read as a
    whole (mode "all") the lane lines of every road it shows are the traced ones (lane_trace), in the paint's own
    course, and that road's calculated lines are dropped; a road the photo does not show keeps its calculated
    lines. A crossing read there replaces the calculated one beside it, and a calculated one where the photo shows
    plain ground is left out. Lines read in the road frame (lines_of) replace a calculated one where they are seen;
    the rest of it stays, guessed. Returns (lines, crossings, a summary for lanes.json)."""
    by_road = {r["id"]: r for r in roads}
    out_lines: list[dict[str, Any]] = []
    out_cross = [c for c in crossings if c.get("source") != "orthophoto"]  # not what an older photo showed
    summary: dict[str, Any] = {"mode": report["mode"], "pixel_m": report["pixel_m"], "year": report["year"], "roads": {}}
    if "arrows" in report:
        # the directional arrows the paint shows (arrows.find), each with the standard's drawing laid on it, the
        # bicycles and wheelchairs (pictograms.find), the words (words.find) and the painted speed limits (limits.find)
        summary["symbols"] = report["arrows"] + list(report.get("symbols", []))
    if report.get("field") is not None:
        summary["flow"] = report["field"].summary()  # how much of the carriageway the direction field knows
    if report.get("classifier"):
        summary["classifier"] = report["classifier"]  # strokes the classifier (lane_class) kept out of the lines
    if "checked" in report:  # which witnesses the traced lines passed (lane_check), and what they rejected
        summary["checked"] = {**report["checked"], "left_out": [
            {**_entry(t, n), "length_m": t["length_m"], "why": t["why"]}
            for n, t in enumerate(report["checked"]["left_out"])]}
    calc_by_road: dict[str, list[dict[str, Any]]] = {}
    for x in lines:
        calc_by_road.setdefault(x["road"], []).append(x)
    handled = set()
    traced = report.get("traced")
    for rid, seen_road in report["roads"].items():
        frame, calc = seen_road["_frame"], calc_by_road.get(rid, [])
        used = 0
        pool = list(seen_road["lines"])
        for c in calc:
            handled.add(c["id"])
            if traced is not None and seen_road["coverage"] >= MIN_COVERAGE:
                continue  # the photo shows this road: its lines are the traced ones, whatever the tags say
            match = None
            if "offset_m" in c:
                near = [m for m in pool if abs(m["d"] - c["offset_m"]) <= 0.6]
                match = min(near, key=lambda m: abs(m["d"] - c["offset_m"])) if near else None
            if match is None:
                out_lines.append(c)  # not seen: the calculated line stays
                continue
            pool.remove(match)
            used += 1
            # seen stretches take the photo's position and type; the others stay the calculated line
            seen_runs = [(a, b) for a, b in match["known"] if b > match["s0"] and a < match["s1"]]
            cursor, parts = 0.0, []
            for a, b in sorted(seen_runs):
                a, b = max(a, match["s0"]), min(b, match["s1"])
                if a > cursor + 1.0:
                    parts.append((cursor, a, False))
                parts.append((a, b, True))
                cursor = b
            if cursor < frame["length"] - 1.0:
                parts.append((cursor, frame["length"], False))
            merged: list[list[Any]] = []
            for a, b, ok in parts:  # a stretch the photo shows belongs to the line only between its first and last paint
                if merged and merged[-1][2] == ok:
                    merged[-1][1] = b
                else:
                    merged.append([a, b, ok])
            for n, (a, b, ok) in enumerate(merged):
                # the whole line sits where the photo measured it: an even division of the carriageway is a
                # guess, so a stretch the photo missed follows the paint its neighbours showed rather than
                # stepping a few centimetres sideways and back
                pts = _piece(frame, a, b, match["d"])
                if pts is None:
                    continue
                if ok:
                    out_lines.append({"id": f"{c['id']}-{n}", "road": rid, "type": match["type"], "line": pts,
                                      "source": "orthophoto", "guessed": False, "offset_m": round(match["d"], 3),
                                      "part_of": c["id"], "from_m": round(a, 2)})
                else:
                    out_lines.append({**c, "id": f"{c['id']}-{n}", "line": pts, "offset_m": round(match["d"], 3),
                                      "part_of": c["id"], "from_m": round(a, 2)})
        for m in pool:  # found with no calculated line: kept when it runs along the road far enough
            if m["s1"] - m["s0"] >= MIN_ALONE_M:
                pts = _piece(frame, m["s0"], m["s1"], m["d"])
                if pts:
                    used += 1
                    out_lines.append({"id": f"lane-{rid}-seen-{round(m['d'] * 100)}", "road": rid, "type": m["type"],
                                      "line": pts, "source": "orthophoto", "guessed": False,
                                      "offset_m": round(m["d"], 3)})
        for z in seen_road["crossings"]:
            if traced is not None and seen_road["coverage"] >= MIN_COVERAGE:
                break  # the photo shows this road: its zebras and stop lines are the traced ones (bars)
            centre = _piece(frame, (z["s0"] + z["s1"]) / 2, (z["s0"] + z["s1"]) / 2 + STEP_M, 0.0)
            if centre is None:
                continue
            width = float(by_road[rid]["width_m"])
            if by_road[rid].get("kind") == "service":
                # bars across a service road are parking bays as often as not: the photo's crossing counts
                # there only where OpenStreetMap has one as well, and a stop line not at all
                beside = any(np.hypot(p[0] - centre[0][0], p[1] - centre[0][1]) < SERVICE_AGREE_M
                             for p in [c2["centre"] for c2 in crossings] + report.get("crossing_points", []))
                if z["kind"] != "zebra" or not beside:
                    continue
            if z["kind"] == "zebra":
                stripes = []
                last_i = len(frame["pts"]) - 1
                ia, ib = min(int(z["s0"] / STEP_M), last_i), min(int(z["s1"] / STEP_M), last_i)
                na = np.array([-frame["t"][ia][1], frame["t"][ia][0]])
                nb = np.array([-frame["t"][ib][1], frame["t"][ib][0]])
                pa, pb = frame["pts"][ia], frame["pts"][ib]
                for d0, d1 in z["stripes"]:  # each stripe runs along the road, from s0 to s1
                    ring = [pa + na * d0, pb + nb * d0, pb + nb * d1, pa + na * d1]
                    stripes.append(np.round(np.array(ring + [ring[0]]), 3).tolist())
                width = z["stripes"][-1][1] - z["stripes"][0][0]  # as far across as the paint reaches
                near = [k for k, c2 in enumerate(out_cross) if c2["road"] == rid and
                        np.hypot(c2["centre"][0] - centre[0][0], c2["centre"][1] - centre[0][1]) < 6.0]
                for k in reversed(near):
                    out_cross.pop(k)  # the photo's crossing replaces the calculated one beside it
                out_cross.append({"id": f"crossing-{rid}-seen-{int(z['s0'])}", "road": rid,
                                  "centre": [round(float(centre[0][0]), 3), round(float(centre[0][1]), 3)],
                                  "length_m": round(z["s1"] - z["s0"], 2), "width_m": round(width, 2), "kind": "zebra",
                                  "stripes": stripes, "source": "orthophoto", "guessed": False})
                used += 1
            else:  # a stop line: across the lanes that stop, as far as the paint reached
                mid = (z["s0"] + z["s1"]) / 2
                i = min(int(mid / STEP_M), len(frame["pts"]) - 1)
                nrm = np.array([-frame["t"][i][1], frame["t"][i][0]])
                d0 = max(float(z.get("d0", -width / 2)), -width / 2)
                d1 = min(float(z.get("d1", width / 2)), width / 2)
                a, b = frame["pts"][i] + nrm * d0, frame["pts"][i] + nrm * d1
                out_lines.append({"id": f"stop-{rid}-{int(z['s0'])}", "road": rid, "type": "continuous",
                                  "kind": "stop_line", "line": np.round(np.array([a, b]), 3).tolist(),
                                  "source": "orthophoto", "guessed": False, "span_m": [round(d0, 2), round(d1, 2)]})
                used += 1
        summary["roads"][rid] = {"coverage": seen_road["coverage"], "used": used,
                                 "photo": seen_road["coverage"] >= MIN_COVERAGE}
    out_lines += [c for c in lines if c["id"] not in handled]  # roads the photo did not cover
    out_cross, bare = crossings_with_traced(report, out_cross)
    if bare is not None:
        summary["no_zebra"] = bare
    out_lines += report.get("traced_stops") or []
    out_lines += [_entry(t, n) for n, t in enumerate(traced or [])]
    return out_lines, out_cross, summary
