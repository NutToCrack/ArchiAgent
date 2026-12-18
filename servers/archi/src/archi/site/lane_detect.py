"""Lane markings seen on the orthophoto, and their combination with the lines calculated from OpenStreetMap tags.

Inside each carriageway (with a margin for misalignment) the bright, colourless pixels are paint. In the frame of the
road (distance along its centre line, offset across it) lane lines are peaks across the road that run along it;
zebra crossings and stop lines are bars across it. Long gaps mean dashed, none means continuous.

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
from shapely.geometry import LineString, Polygon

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
WINDOW_M = 0.30  # across the road: the width a lane line is looked for in
PAINT_MIN_V = 175  # brightness 0-255
PAINT_MAX_SAT = 45  # max(rgb) - min(rgb)
DARK_V = 55
LINE_FILL = 0.30  # share of a window's pixels that is paint where a line stands
MIN_OCCUPIED = 0.15
CONTINUOUS_FROM = 0.80
END_TRIM_M = 3.0  # the ends of a road lie in junctions
BAR_SPAN = 0.5  # a bar across the road: paint over this share of its width
ZEBRA_BARS = 3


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
    """Polygons drawn into a boolean mask of a crop (x0, y0, x1, y1) of the image."""
    x0, y0, x1, y1 = box
    img = Image.new("1", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(img)
    for g in shapes:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type == "Polygon" and not p.is_empty:
                d.polygon([(px - x0, py - y0) for px, py in to_px(np.asarray(p.exterior.coords))], fill=1)
    return np.asarray(img, dtype=bool)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    if not flags.any():
        return []
    edge = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def _along(frame: dict[str, np.ndarray], s0: float, s1: float, d: float) -> np.ndarray | None:
    """The part of the centre line between two distances, shifted d to its left, as (n, 2) EPSG:2180."""
    sel = (frame["s"] >= s0 - 1e-9) & (frame["s"] <= s1 + 1e-9)
    if sel.sum() < 2:
        return None
    normal = np.column_stack([-frame["t"][sel, 1], frame["t"][sel, 0]])
    return frame["pts"][sel] + normal * d


class Photo:
    def __init__(self, path: Any, info: dict[str, Any]):
        self.rgb = np.asarray(Image.open(path).convert("RGB"))
        self.e0, self.n0, self.e1, self.n1 = info["bbox"]
        self.h, self.w = self.rgb.shape[:2]
        self.px_e = (self.e1 - self.e0) / self.w
        self.px_n = (self.n1 - self.n0) / self.h
        self.pixel = float(info.get("pixel_m") or self.px_e)

    def to_px(self, xy: np.ndarray) -> list[tuple[float, float]]:
        return [((e - self.e0) / self.px_e, (self.n1 - n) / self.px_n) for e, n in np.asarray(xy)[:, :2]]

    def world(self, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
        return np.column_stack([self.e0 + (jj + 0.5) * self.px_e, self.n1 - (ii + 0.5) * self.px_n])


def _classify(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(paint, unseen) masks of a crop: bright colourless pixels, and trees and deep shadow that hide the road."""
    c = rgb.astype(np.int16)
    mx, mn = c.max(axis=2), c.min(axis=2)
    paint = (mx >= PAINT_MIN_V) & (mx - mn <= PAINT_MAX_SAT)
    green = (c[:, :, 1] > c[:, :, 0] + 8) & (c[:, :, 1] > c[:, :, 2] + 8)
    unseen = green | (mx < DARK_V)
    return paint & ~unseen, unseen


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
    paint, unseen = _classify(crop)
    if leaning:
        unseen |= _mask(leaning, (j0, i0, j1, i1), photo.to_px)
    ii, jj = np.mgrid[i0:i1, j0:j1]
    xy = photo.world(ii.ravel(), jj.ravel())
    dist, idx = cKDTree(pts).query(xy)
    rel = xy - pts[idx]
    t = frame["t"][idx]
    d = rel[:, 0] * -t[:, 1] + rel[:, 1] * t[:, 0]
    s = frame["s"][idx] + rel[:, 0] * t[:, 0] + rel[:, 1] * t[:, 1]
    keep = (np.abs(d) <= half) & (s >= END_TRIM_M) & (s <= frame["length"] - END_TRIM_M)
    if keep.sum() < 50:
        return None
    s, d = s[keep], d[keep]
    seen = ~unseen.ravel()[keep]
    isp = paint.ravel()[keep]
    ns = max(1, int(np.ceil(frame["length"] / S_BIN_M)))
    nd = int(np.ceil(2 * half / D_BIN_M))
    si = np.clip((s / S_BIN_M).astype(int), 0, ns - 1)
    di = np.clip(((d + half) / D_BIN_M).astype(int), 0, nd - 1)
    total = np.zeros((ns, nd))
    seen_n = np.zeros((ns, nd))
    paint_n = np.zeros((ns, nd))
    np.add.at(total, (si, di), 1)
    np.add.at(seen_n, (si, di), seen)
    np.add.at(paint_n, (si, di), isp & seen)
    # the carriageway proper: how much of it the photo shows
    inside = np.abs(d) <= float(road["width_m"]) / 2
    coverage = float(seen[inside].mean()) if inside.any() else 0.0
    return {"half": half, "ns": ns, "nd": nd, "total": total, "seen": seen_n, "paint": paint_n, "coverage": coverage,
            "d_values": d[isp], "s_values": s[isp]}


def _windows(r: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every cell, paint, seen and all pixels within WINDOW_M across (a moving sum along d)."""
    k = np.ones(max(1, int(round(WINDOW_M / D_BIN_M))))

    def smooth(a: np.ndarray) -> np.ndarray:
        return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, a)

    return smooth(r["paint"]), smooth(r["seen"]), smooth(r["total"])


def _bars(r: dict[str, Any], width: float) -> np.ndarray:
    """Cells along the road where paint runs across it: a zebra's bar, a stop line."""
    cols = r["paint"] / np.maximum(r["seen"], 1) >= LINE_FILL
    reach = cols.sum(axis=1) * D_BIN_M
    return reach >= BAR_SPAN * width


def lines_of(r: dict[str, Any], frame: dict[str, np.ndarray], bars: np.ndarray) -> list[dict[str, Any]]:
    """Lane lines along the road: [{"d", "type", "s0", "s1", "seen": [(s0, s1)]}], from the peaks across it."""
    paint, seen, total = _windows(r)
    known = (total > 0) & (seen >= 0.5 * total) & (seen >= 6) & ~bars[:, None]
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
        if all(abs(c - o) * D_BIN_M >= 0.6 for o in chosen):
            chosen.append(int(c))
    out = []
    for c in sorted(chosen):
        col = occ[:, c]
        idx = np.flatnonzero(col)
        runs = _runs(col)
        gaps = [b0 - a1 for (a0, a1), (b0, b1) in zip(runs[:-1], runs[1:])]
        frac = share[c]
        kind = "continuous" if frac >= CONTINUOUS_FROM else "dashed" if len(runs) >= 2 and frac <= 0.75 else None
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


def crossings_in(r: dict[str, Any], bars: np.ndarray) -> list[dict[str, Any]]:
    """Zebra crossings (three bars or more, a bar and a gap about 0.5 m each) and stop lines (a lone bar)."""
    out, runs = [], _runs(bars)
    groups: list[list[tuple[int, int]]] = []
    for run in runs:
        if groups and (run[0] - groups[-1][-1][1]) * S_BIN_M <= 1.6:
            groups[-1].append(run)
        else:
            groups.append([run])
    for g in groups:
        s0, s1 = g[0][0] * S_BIN_M, g[-1][1] * S_BIN_M
        if len(g) >= ZEBRA_BARS:
            out.append({"kind": "zebra", "s0": s0, "s1": s1, "bars": [(a * S_BIN_M, b * S_BIN_M) for a, b in g]})
        elif len(g) == 1 and 0.25 <= s1 - s0 <= 0.8:
            out.append({"kind": "stop_line", "s0": s0, "s1": s1})
    return out


def detect(path: Any, info: dict[str, Any], roads: list[dict[str, Any]], buildings: list[dict[str, Any]]
           ) -> dict[str, Any]:
    """What the photo shows of every carriageway: {"mode", "roads": {id: {"coverage", "lines", "crossings"}}}."""
    pixel = float(info.get("pixel_m") or 1.0)
    mode = "all" if pixel <= PIXEL_ALL_M else "bars" if pixel <= PIXEL_BARS_M else "none"
    report: dict[str, Any] = {"mode": mode, "pixel_m": pixel, "year": info.get("year"), "roads": {}}
    if mode == "none":
        return report
    photo = Photo(path, info)
    tall = []
    for b in buildings:
        h = float(b["top_h"]) - float(b["base_h"])
        if h >= LEAN_MIN_HEIGHT_M and len(b["footprint"]) >= 3:
            tall.append(Polygon(b["footprint"]).buffer(min(LEAN * h, LEAN_MAX_M)))
    for road in roads:
        if road.get("level", "road") != "road" or road.get("brunnel", "") in ("bridge", "tunnel"):
            continue
        if len(road.get("line", [])) < 2:
            continue
        frame = _frame(np.asarray(road["line"], dtype=np.float64))
        if frame["length"] < 2 * END_TRIM_M + 4:
            continue
        near = [g for g in tall if g.distance(LineString(road["line"])) < float(road["width_m"]) / 2 + MARGIN_M]
        r = _read_road(photo, road, frame, near)
        if r is None:
            continue
        entry: dict[str, Any] = {"coverage": round(r["coverage"], 3), "lines": [], "crossings": []}
        if r["coverage"] >= MIN_COVERAGE:
            bars = _bars(r, float(road["width_m"]))
            entry["crossings"] = crossings_in(r, bars)
            if mode == "all":
                entry["lines"] = lines_of(r, frame, bars)
        report["roads"][road["id"]] = {**entry, "_frame": frame, "_half": r["half"]}
    return report


def _piece(frame: dict[str, np.ndarray], s0: float, s1: float, d: float) -> list[list[float]] | None:
    pts = _along(frame, s0, s1, d)
    return None if pts is None else np.round(pts, 3).tolist()


def combine(report: dict[str, Any], roads: list[dict[str, Any]], lines: list[dict[str, Any]],
            crossings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """The calculated lines and crossings (lanes.build) with what the photo shows: lines seen along a calculated one
    replace it where they are seen; the rest of it stays, guessed. Returns (lines, crossings, a summary for lanes.json)."""
    by_road = {r["id"]: r for r in roads}
    out_lines: list[dict[str, Any]] = []
    out_cross = list(crossings)
    summary: dict[str, Any] = {"mode": report["mode"], "pixel_m": report["pixel_m"], "year": report["year"], "roads": {}}
    calc_by_road: dict[str, list[dict[str, Any]]] = {}
    for x in lines:
        calc_by_road.setdefault(x["road"], []).append(x)
    handled = set()
    for rid, seen_road in report["roads"].items():
        frame, calc = seen_road["_frame"], calc_by_road.get(rid, [])
        used = 0
        pool = list(seen_road["lines"])
        for c in calc:
            handled.add(c["id"])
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
                pts = _piece(frame, a, b, match["d"] if ok else c["offset_m"])
                if pts is None:
                    continue
                if ok:
                    out_lines.append({"id": f"{c['id']}-{n}", "road": rid, "type": match["type"], "line": pts,
                                      "source": "orthophoto", "guessed": False, "offset_m": round(match["d"], 3)})
                else:
                    out_lines.append({**c, "id": f"{c['id']}-{n}", "line": pts})
        for m in pool:  # found with no calculated line: kept when it runs along the road far enough
            if m["s1"] - m["s0"] >= MIN_ALONE_M:
                pts = _piece(frame, m["s0"], m["s1"], m["d"])
                if pts:
                    used += 1
                    out_lines.append({"id": f"lane-{rid}-seen-{round(m['d'] * 100)}", "road": rid, "type": m["type"],
                                      "line": pts, "source": "orthophoto", "guessed": False,
                                      "offset_m": round(m["d"], 3)})
        for z in seen_road["crossings"]:
            centre = _piece(frame, (z["s0"] + z["s1"]) / 2, (z["s0"] + z["s1"]) / 2 + STEP_M, 0.0)
            if centre is None:
                continue
            width = float(by_road[rid]["width_m"])
            if z["kind"] == "zebra":
                stripes = []
                half = width / 2
                last_i = len(frame["pts"]) - 1
                for a, b in z["bars"]:
                    ia, ib = min(int(a / STEP_M), last_i), min(int(b / STEP_M), last_i)
                    nrm = np.array([-frame["t"][ia][1], frame["t"][ia][0]])
                    pa, pb = frame["pts"][ia], frame["pts"][ib]
                    ring = [pa - nrm * half, pa + nrm * half, pb + nrm * half, pb - nrm * half]
                    stripes.append(np.round(np.array(ring + [ring[0]]), 3).tolist())
                near = [k for k, c2 in enumerate(out_cross) if c2["road"] == rid and
                        np.hypot(c2["centre"][0] - centre[0][0], c2["centre"][1] - centre[0][1]) < 6.0]
                for k in reversed(near):
                    out_cross.pop(k)  # the photo's crossing replaces the calculated one beside it
                out_cross.append({"id": f"crossing-{rid}-seen-{int(z['s0'])}", "road": rid,
                                  "centre": [round(float(centre[0][0]), 3), round(float(centre[0][1]), 3)],
                                  "length_m": round(z["s1"] - z["s0"], 2), "width_m": round(width, 2), "kind": "zebra",
                                  "stripes": stripes, "source": "orthophoto", "guessed": False})
                used += 1
            else:  # a stop line: a line across the carriageway
                mid = (z["s0"] + z["s1"]) / 2
                i = min(int(mid / STEP_M), len(frame["pts"]) - 1)
                nrm = np.array([-frame["t"][i][1], frame["t"][i][0]])
                a, b = frame["pts"][i] - nrm * width / 4, frame["pts"][i] + nrm * width / 4
                out_lines.append({"id": f"stop-{rid}-{int(z['s0'])}", "road": rid, "type": "continuous",
                                  "kind": "stop_line", "line": np.round(np.array([a, b]), 3).tolist(),
                                  "source": "orthophoto", "guessed": False})
                used += 1
        summary["roads"][rid] = {"coverage": seen_road["coverage"], "used": used,
                                 "photo": seen_road["coverage"] >= MIN_COVERAGE}
    out_lines += [c for c in lines if c["id"] not in handled]  # roads the photo did not cover
    return out_lines, out_cross, summary
