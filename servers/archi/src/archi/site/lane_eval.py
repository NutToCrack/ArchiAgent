"""How well the lane markings of a job match the street: metrics against labelled ground truth, and a check
against the orthophoto alone where there is no ground truth.

Against ground truth (a corrected lanes.json for a window of the site), the measures the road-extraction and
lane-mapping literature uses:

- Completeness, correctness and quality of Wiedemann, Heipke and Mayer (1997): the share of the reference length
  within BUFFER_M of a drawn line, the share of the drawn length within BUFFER_M of a reference line, and the two
  combined, TP / (TP + FP + FN), each in metres of line. Reported for lane lines and for stop lines separately, and
  for lane lines by the kind of road, since a 4 m service link through a junction never scores whatever the
  photo reader does.
- Lateral error of the matched drawn length: RMS, median and 95th percentile of the distance to the reference.
- GEO precision, recall and F1 of the lane-graph papers (He and Balakrishnan 2022; Yao et al. 2023): both sets
  sampled every GEO_STEP_M, a sample counts when the other set has one within BUFFER_M.
- Type accuracy on the matched length: dashed against continuous, with the confusion.
- Endpoint error: for each reference line end, the nearest drawn line end of the same kind, so that a line
  running on into the junction box shows here even when its length lies within the buffer elsewhere.
- Paint in no-paint areas: metres of drawn lines inside the reference's "no_paint" rings (junction boxes, bare
  carriageway), the error an eye notices first, kept apart from correctness.
- Crossings by count: zebras matched by centre within MATCH_CROSSING_M, with the IoU of their stripes; stop lines
  matched by midpoint.

Against the photo alone (paint_check): under every drawn marking, is there paint, and how far across the road
is the nearest paint; and paint on the carriageway that no drawn marking explains, as a list of patches with
their position. A sanity check that catches a marking in the wrong place or of the wrong shape without anyone
labelling, not a benchmark: it shares the photo reader's view of what paint is, so what the reader misses
(pale concrete, worn paint, a shadowed line) it misses too.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from . import lane_detect as LD
from . import lane_trace
from . import markings

BUFFER_M = 0.30  # a drawn line within this of the reference is the same line (a 30 cm buffer at 5 cm pixels)
GEO_STEP_M = 0.25  # the lane-graph papers resample both graphs to 25 cm
MATCH_CROSSING_M = 1.0  # a zebra or stop line is found when its centre lies within this of the reference's
ENDPOINT_FAR_M = 5.0  # a reference line end with no drawn end within this has none
MIN_PIECE_M = 0.5  # a clipped scrap shorter than this is not scored
# the photo check
CORRIDOR_M = 0.15  # paint within this across the road of a drawn line is under it
SEARCH_M = 1.0  # and the nearest paint within this is what the line should have been on
PATCH_MIN_LENGTH_M = 2.0  # unexplained paint counts as a patch when it is at least this long
PATCH_MIN_AREA_M2 = 0.3  # and this big (a manhole rim is smaller)
EXPLAINED_M = 0.30  # paint within this of a drawn marking is explained by it
LineSet = list[dict[str, Any]]


# --- geometry -----------------------------------------------------------------------------------------------


def _geom(entry: dict[str, Any]) -> LineString | None:
    pts = np.asarray(entry.get("line", []), dtype=np.float64)
    if len(pts) < 2:
        return None
    g = LineString(pts[:, :2])
    return g if g.length > 1e-6 else None


def clip(entries: LineSet, window: tuple[float, float, float, float] | None) -> LineSet:
    """The entries inside the window, each cut to it; a line that leaves and comes back becomes two."""
    if window is None:
        return [e for e in entries if _geom(e) is not None]
    frame = box(*window)
    out: LineSet = []
    for e in entries:
        g = _geom(e)
        if g is None:
            continue
        cut = g.intersection(frame)
        parts = [cut] if isinstance(cut, LineString) else list(cut.geoms) if isinstance(cut, MultiLineString) else []
        for k, part in enumerate(parts):
            if part.length >= MIN_PIECE_M:
                out.append({**e, "id": e["id"] if len(parts) == 1 else f"{e['id']}-w{k}",
                            "line": np.asarray(part.coords).tolist()})
    return out


def clip_crossings(crossings: LineSet, window: tuple[float, float, float, float] | None) -> LineSet:
    if window is None:
        return list(crossings)
    e0, n0, e1, n1 = window
    return [c for c in crossings if c.get("centre") and e0 <= c["centre"][0] <= e1 and n0 <= c["centre"][1] <= n1]


def _stop(entry: dict[str, Any]) -> bool:
    return entry.get("kind") == "stop_line"


def _union(entries: LineSet) -> Any:
    geoms = [g for g in (_geom(e) for e in entries) if g is not None]
    return shapely.union_all(geoms) if geoms else LineString()


def _length(entries: LineSet) -> float:
    return float(sum(g.length for g in (_geom(e) for e in entries) if g is not None))


def _samples(entries: LineSet, step: float = GEO_STEP_M) -> tuple[np.ndarray, np.ndarray]:
    """Points every step along the entries, and the index of the entry each belongs to."""
    pts, owner = [], []
    for k, e in enumerate(entries):
        g = _geom(e)
        if g is None:
            continue
        n = max(2, int(g.length / step) + 1)
        for s in np.linspace(0.0, g.length, n):
            pts.append(g.interpolate(s).coords[0])
            owner.append(k)
    if not pts:
        return np.zeros((0, 2)), np.zeros(0, dtype=int)
    return np.asarray(pts, dtype=np.float64), np.asarray(owner, dtype=int)


# --- the measures ---------------------------------------------------------------------------------------------


def coverage(drawn: LineSet, reference: LineSet, buffer: float = BUFFER_M) -> dict[str, float]:
    """Wiedemann's completeness, correctness and quality, in metres of line.

    matched_drawn: drawn length within the buffer of the reference; matched_reference: reference length within
    the buffer of the drawn. correctness = matched_drawn / drawn, completeness = matched_reference / reference,
    quality = matched_drawn / (drawn + reference - matched_reference)."""
    d_len, r_len = _length(drawn), _length(reference)
    d_union, r_union = _union(drawn), _union(reference)
    md = float(d_union.intersection(r_union.buffer(buffer)).length) if d_len and r_len else 0.0
    mr = float(r_union.intersection(d_union.buffer(buffer)).length) if d_len and r_len else 0.0
    denom = d_len + r_len - mr
    return {"drawn_m": round(d_len, 2), "reference_m": round(r_len, 2),
            "matched_drawn_m": round(md, 2), "matched_reference_m": round(mr, 2),
            "correctness": round(md / d_len, 4) if d_len else None,
            "completeness": round(mr / r_len, 4) if r_len else None,
            "quality": round(md / denom, 4) if denom > 0 else None}


def lateral(drawn: LineSet, reference: LineSet, buffer: float = BUFFER_M, step: float = GEO_STEP_M
            ) -> dict[str, float | None]:
    """Of the drawn samples within the buffer of the reference: RMS, median and p95 of their distance to it."""
    pts, _ = _samples(drawn, step)
    r_union = _union(reference)
    if not len(pts) or r_union.is_empty:
        return {"rms_m": None, "median_m": None, "p95_m": None, "samples": 0}
    dist = np.array([r_union.distance(Point(p)) for p in pts])
    near = dist[dist <= buffer]
    if not len(near):
        return {"rms_m": None, "median_m": None, "p95_m": None, "samples": 0}
    return {"rms_m": round(float(np.sqrt(np.mean(near ** 2))), 4), "median_m": round(float(np.median(near)), 4),
            "p95_m": round(float(np.percentile(near, 95)), 4), "samples": int(len(near))}


def geo(drawn: LineSet, reference: LineSet, radius: float = BUFFER_M, step: float = GEO_STEP_M
        ) -> dict[str, float | None]:
    """GEO precision, recall and F1: samples every step; a drawn sample is right when a reference sample lies
    within the radius, a reference sample is found when a drawn one does."""
    d, _ = _samples(drawn, step)
    r, _ = _samples(reference, step)
    if not len(d) or not len(r):
        return {"precision": None if not len(d) else 0.0, "recall": None if not len(r) else 0.0, "f1": None,
                "drawn_samples": int(len(d)), "reference_samples": int(len(r))}
    hit_d = cKDTree(r).query(d, distance_upper_bound=radius)[0] <= radius
    hit_r = cKDTree(d).query(r, distance_upper_bound=radius)[0] <= radius
    p, rc = float(hit_d.mean()), float(hit_r.mean())
    f1 = 2 * p * rc / (p + rc) if p + rc > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(rc, 4), "f1": round(f1, 4),
            "drawn_samples": int(len(d)), "reference_samples": int(len(r))}


def types(drawn: LineSet, reference: LineSet, buffer: float = BUFFER_M, step: float = GEO_STEP_M
          ) -> dict[str, Any]:
    """On the matched drawn length, does the type (dashed, continuous) agree with the nearest reference line?"""
    d, owner = _samples(drawn, step)
    r, r_owner = _samples(reference, step)
    if not len(d) or not len(r):
        return {"accuracy": None, "confusion": {}, "samples": 0}
    dist, idx = cKDTree(r).query(d, distance_upper_bound=buffer)
    hit = dist <= buffer
    confusion: dict[str, int] = {}
    right = 0
    for k in np.flatnonzero(hit):
        mine = str(drawn[owner[k]].get("type"))
        theirs = str(reference[r_owner[idx[k]]].get("type"))
        key = f"{theirs}->{mine}"
        confusion[key] = confusion.get(key, 0) + 1
        right += mine == theirs
    n = int(hit.sum())
    return {"accuracy": round(right / n, 4) if n else None, "confusion": confusion, "samples": n}


def endpoints(drawn: LineSet, reference: LineSet, far: float = ENDPOINT_FAR_M, buffer: float = BUFFER_M
              ) -> dict[str, Any]:
    """For each end of a reference line, the distance to the nearest end of a drawn line lying on that reference
    line (within the buffer of it, so the end of a neighbouring lane line does not count): median and p95 of
    those within `far`, and how many have no drawn end that close (the line was not drawn, or runs on into a
    box). A drawn line that runs on past the reference end by 5 m scores 5 m here."""
    refs = [g for g in (_geom(e) for e in reference) if g is not None]
    ends_d = [g.coords[i] for g in (_geom(e) for e in drawn) if g is not None for i in (0, -1)]
    n_ends = 2 * len(refs)
    if not refs:
        return {"median_m": None, "p95_m": None, "within_1m": None, "missing": 0, "reference_ends": 0}
    if not ends_d:
        return {"median_m": None, "p95_m": None, "within_1m": 0.0, "missing": n_ends, "reference_ends": n_ends}
    ends_d = np.asarray(ends_d)
    dist = []
    for g in refs:
        # a drawn end counts for this line when it lies within the buffer of the line's course, extended by
        # `far` at both ends so that an overrun into the junction box is still on the line
        course = _extended(g, far)
        ok = np.array([course.distance(Point(p)) <= buffer for p in ends_d])
        for end in (np.asarray(g.coords[0]), np.asarray(g.coords[-1])):
            dist.append(float(np.min(np.linalg.norm(ends_d[ok] - end, axis=1))) if ok.any() else np.inf)
    dist = np.asarray(dist)
    near = dist[dist <= far]
    return {"median_m": round(float(np.median(near)), 3) if len(near) else None,
            "p95_m": round(float(np.percentile(near, 95)), 3) if len(near) else None,
            "within_1m": round(float((dist <= 1.0).mean()), 4), "missing": int((dist > far).sum()),
            "reference_ends": n_ends}


def _extended(g: LineString, by: float) -> LineString:
    """The line continued straight on at both ends by `by` metres."""
    c = np.asarray(g.coords)
    t0 = c[0] - c[1]
    t1 = c[-1] - c[-2]
    t0 = t0 / max(np.linalg.norm(t0), 1e-9)
    t1 = t1 / max(np.linalg.norm(t1), 1e-9)
    return LineString(np.vstack([c[0] + t0 * by, c, c[-1] + t1 * by]))


def no_paint(drawn: LineSet, rings: list[list[list[float]]]) -> dict[str, float]:
    """Metres of drawn line inside the reference's no-paint rings (junction boxes, bare carriageway)."""
    polys = [Polygon(np.asarray(r, dtype=np.float64)[:, :2]) for r in rings if len(r) >= 3]
    polys = [p.buffer(0) for p in polys if not p.is_empty]
    if not polys:
        return {"inside_m": 0.0, "area_m2": 0.0}
    area = shapely.union_all(polys)
    inside = float(_union(drawn).intersection(area).length) if drawn else 0.0
    return {"inside_m": round(inside, 2), "area_m2": round(float(area.area), 1)}


def _stripes_union(c: dict[str, Any]) -> Any:
    polys = [Polygon(np.asarray(r, dtype=np.float64)[:, :2]).buffer(0) for r in c.get("stripes", []) if len(r) >= 3]
    return shapely.union_all(polys) if polys else Polygon()


def crossings(drawn: LineSet, reference: LineSet, radius: float = MATCH_CROSSING_M, kind: str = "zebra"
              ) -> dict[str, Any]:
    """Zebras (or cycle crossings, kind "cycle") matched one to one by centre within the radius, nearest first:
    precision, recall, F1 by count, and the mean IoU of the matched ones' stripes."""
    d = [c for c in drawn if c.get("kind") == kind and c.get("centre")]
    r = [c for c in reference if c.get("kind") == kind and c.get("centre")]
    pairs = sorted(((np.hypot(a["centre"][0] - b["centre"][0], a["centre"][1] - b["centre"][1]), i, j)
                    for i, a in enumerate(d) for j, b in enumerate(r)), key=lambda t: t[0])
    used_d: set[int] = set()
    used_r: set[int] = set()
    ious = []
    for dist, i, j in pairs:
        if dist > radius:
            break
        if i in used_d or j in used_r:
            continue
        used_d.add(i)
        used_r.add(j)
        a, b = _stripes_union(d[i]), _stripes_union(r[j])
        if not a.is_empty and not b.is_empty:
            ious.append(a.intersection(b).area / a.union(b).area)
    tp = len(used_d)
    p = tp / len(d) if d else None
    rc = tp / len(r) if r else None
    f1 = 2 * p * rc / (p + rc) if p and rc else (0.0 if (d or r) else None)
    return {"drawn": len(d), "reference": len(r), "matched": tp,
            "precision": None if p is None else round(p, 4), "recall": None if rc is None else round(rc, 4),
            "f1": None if f1 is None else round(f1, 4),
            "stripe_iou": round(float(np.mean(ious)), 4) if ious else None}


def stop_lines(drawn: LineSet, reference: LineSet, radius: float = MATCH_CROSSING_M) -> dict[str, Any]:
    """Stop lines matched one to one by midpoint within the radius: precision, recall, F1 by count."""

    def mids(entries: LineSet) -> list[np.ndarray]:
        return [np.asarray(g.interpolate(0.5, normalized=True).coords[0]) for g in (_geom(e) for e in entries)
                if g is not None]

    d, r = mids([e for e in drawn if _stop(e)]), mids([e for e in reference if _stop(e)])
    pairs = sorted(((float(np.hypot(*(a - b))), i, j) for i, a in enumerate(d) for j, b in enumerate(r)),
                   key=lambda t: t[0])
    used_d: set[int] = set()
    used_r: set[int] = set()
    for dist, i, j in pairs:
        if dist > radius:
            break
        if i not in used_d and j not in used_r:
            used_d.add(i)
            used_r.add(j)
    tp = len(used_d)
    p = tp / len(d) if d else None
    rc = tp / len(r) if r else None
    f1 = 2 * p * rc / (p + rc) if p and rc else (0.0 if (d or r) else None)
    return {"drawn": len(d), "reference": len(r), "matched": tp,
            "precision": None if p is None else round(p, 4), "recall": None if rc is None else round(rc, 4),
            "f1": None if f1 is None else round(f1, 4)}


def score(drawn: dict[str, Any], reference: dict[str, Any], roads: list[dict[str, Any]] | None = None,
          window: tuple[float, float, float, float] | None = None) -> dict[str, Any]:
    """Every measure of a lanes.json (drawn) against a labelled one (reference) inside the window, which defaults
    to the reference's own "window". Lane lines and stop lines are scored apart; lane lines also by road kind."""
    window = window or (tuple(reference["window"]) if reference.get("window") else None)
    d_all = clip(drawn.get("lines", []), window)
    r_all = clip(reference.get("lines", []), window)
    d_lines, r_lines = [e for e in d_all if not _stop(e)], [e for e in r_all if not _stop(e)]
    d_stop, r_stop = [e for e in d_all if _stop(e)], [e for e in r_all if _stop(e)]
    d_cross, r_cross = (clip_crossings(x.get("crossings", []), window) for x in (drawn, reference))
    kinds = {r["id"]: r.get("kind") or r.get("level") or "?" for r in roads or []}
    by_kind: dict[str, Any] = {}
    for kind in sorted({kinds.get(e.get("road"), "?") for e in d_lines + r_lines}):
        by_kind[kind] = coverage([e for e in d_lines if kinds.get(e.get("road"), "?") == kind],
                                 [e for e in r_lines if kinds.get(e.get("road"), "?") == kind])
    return {
        "window": list(window) if window else None,
        "buffer_m": BUFFER_M,
        "lines": {"coverage": coverage(d_lines, r_lines), "lateral": lateral(d_lines, r_lines),
                  "geo": geo(d_lines, r_lines), "types": types(d_lines, r_lines),
                  "endpoints": endpoints(d_lines, r_lines), "by_road_kind": by_kind},
        "stop_lines": {"coverage": coverage(d_stop, r_stop), "lateral": lateral(d_stop, r_stop),
                       "count": stop_lines(d_all, r_all)},
        "no_paint": no_paint(d_all, reference.get("no_paint", [])),
        "zebras": crossings(d_cross, r_cross), "cycle_crossings": crossings(d_cross, r_cross, kind="cycle"),
    }


# --- against the photo alone ----------------------------------------------------------------------------------


def _paint_pixels(photo: LD.Photo, street: dict[str, Any], frame: dict[str, np.ndarray], leaning: list[Any],
                  mask: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any] | None:
    """The paint pixels of one street, with where each lies: (e, n), s along, d across, and the crop they came
    from, so that patches can be found in the raster. With `mask`, the tracer's (paint, looked) of the whole
    photo (lane_trace.paint_mask) are cropped, so the check sees the paint the tracer sees, in shadow too;
    without it, the road-frame reader's own classification."""
    half = float(street["width_m"]) / 2 + LD.MARGIN_M
    pts = frame["pts"]
    lo, hi = pts.min(axis=0) - half - 1, pts.max(axis=0) + half + 1
    j0, j1 = int(max(0, (lo[0] - photo.e0) // photo.px_e)), int(min(photo.w, (hi[0] - photo.e0) // photo.px_e + 1))
    i0, i1 = int(max(0, (photo.n1 - hi[1]) // photo.px_n)), int(min(photo.h, (photo.n1 - lo[1]) // photo.px_n + 1))
    if j1 - j0 < 4 or i1 - i0 < 4:
        return None
    crop = photo.rgb[i0:i1, j0:j1]
    if mask is None:
        bright, unseen, value = LD._classify(crop)
        if leaning:
            unseen |= LD._mask(leaning, (j0, i0, j1, i1), photo.to_px)
    else:
        unseen = ~mask[1][i0:i1, j0:j1]
    ii, jj = np.mgrid[i0:i1, j0:j1]
    xy = photo.world(ii.ravel(), jj.ravel())
    dist, idx = cKDTree(pts).query(xy)
    rel = xy - pts[idx]
    t = frame["t"][idx]
    d = rel[:, 0] * -t[:, 1] + rel[:, 1] * t[:, 0]
    s = frame["s"][idx] + rel[:, 0] * t[:, 0] + rel[:, 1] * t[:, 1]
    on = (np.abs(d) <= half) & (s >= 0) & (s <= frame["length"])
    seen = ~unseen.ravel() & on
    if seen.sum() < 50:
        return None
    if mask is not None:
        paint = mask[0][i0:i1, j0:j1].ravel() & seen
    else:
        ns = max(1, int(np.ceil(frame["length"] / LD.S_BIN_M)))
        si = np.clip((s / LD.S_BIN_M).astype(int), 0, ns - 1)
        v = value.ravel()
        per = max(1, int(round(LD.SURFACE_M / LD.S_BIN_M)))
        block = si // per
        nb = (ns - 1) // per + 1
        surface = LD._surface(v[seen], block[seen], nb)
        above = LD.PAINT_ABOVE_ROAD * np.clip((255 - surface) / (255 - LD.ROAD_DARK_V), 0.0, 1.0)
        paint = bright.ravel() & seen & (v >= surface[block] + above[block])
    inside = np.abs(d) <= float(street["width_m"]) / 2
    return {"box": (j0, i0, j1, i1), "shape": crop.shape[:2], "paint": paint.reshape(crop.shape[:2]),
            "seen": seen.reshape(crop.shape[:2]), "inside": inside.reshape(crop.shape[:2]),
            "xy": xy, "s": s, "d": d, "half": half}


def _marking_shapes(lines: LineSet, crossings: LineSet, roads_by_id: dict[str, dict[str, Any]], buffer: float,
                    parking: LineSet = ()) -> list[Any]:
    """Every drawn marking as the area it covers, widened by the buffer: lines as ribbons, crossings as stripes and
    squares, stop lines made of blocks as those."""
    shapes = []
    for e in lines:
        if e.get("shape"):
            shapes += [Polygon(rings[0]).buffer(buffer) for rings in e["shape"]]
            continue
        g = _geom(e)
        if g is None:
            continue
        width = markings.line_width(markings.kind_of(e), roads_by_id.get(e.get("road")))
        shapes.append(g.buffer(width / 2 + buffer, cap_style="flat"))
    for c in crossings:
        u = _stripes_union(c)
        if not u.is_empty:
            shapes.append(u.buffer(buffer))
    for p in parking:
        half = markings.PARKING_M.get(p.get("sign"), markings.LINE_M) / 2
        shapes += [LineString(x["line"]).buffer(half + buffer, cap_style="flat") for x in p.get("lines", [])]
    return shapes


def paint_check(photo: LD.Photo, roads: list[dict[str, Any]], buildings: list[dict[str, Any]],
                lines: LineSet, crossings: LineSet, land: dict[str, Any] | None = None, parking: LineSet = ()
                ) -> dict[str, Any]:
    """The drawn markings against the paint the photo reader sees, street by street, with no ground truth.

    For every lane line and stop line, sampled every GEO_STEP_M: is there paint within CORRIDOR_M across the
    road, and where is the nearest paint within SEARCH_M (its offset, signed, is what the line is off by). A
    continuous line should be under paint along its whole length, a broken line along the share its pattern
    paints, a stop line all along, or as far as its blocks reach; the share of samples under paint comes out per
    type. Then every paint pixel on the carriageway that lies farther than EXPLAINED_M from any drawn marking,
    grouped into patches; the ones at least PATCH_MIN_LENGTH_M long are listed as unexplained, with their centre
    and length, longest first.
    "lines" gives the same per drawn line, worst first, so that a line through a bare junction box stands out
    where the site's average would hide it."""
    roads_by_id = {r["id"]: r for r in roads}
    tall = []
    for b in buildings:
        h = float(b["top_h"]) - float(b["base_h"])
        if h >= LD.LEAN_MIN_HEIGHT_M and len(b["footprint"]) >= 3:
            tall.append(Polygon(b["footprint"]).buffer(min(LD.LEAN * h, LD.LEAN_MAX_M)))
    shapes = _marking_shapes(lines, crossings, roads_by_id, EXPLAINED_M, parking)
    marking_tree = shapely.STRtree(shapes) if shapes else None
    mask = lane_trace.paint_mask(photo, roads, buildings, land)[:2]

    per_type: dict[str, dict[str, Any]] = {}
    per_line: list[dict[str, Any]] = []
    offsets: dict[str, list[float]] = {}
    patches: list[dict[str, Any]] = []
    paint_total = 0.0
    paint_explained = 0.0
    streets_read = 0
    for chain in LD.chains(roads):
        pieces = []
        for way, rev in chain:
            pts = np.asarray(way["line"], dtype=np.float64)
            pieces.append(pts[::-1] if rev else pts)
        line = pieces[0] if len(pieces) == 1 else np.vstack([pieces[0]] + [p[1:] for p in pieces[1:]])
        street = {"id": "+".join(w["id"] for w, _ in chain), "width_m": chain[0][0]["width_m"], "line": line.tolist()}
        frame = LD._frame(line)
        if frame["length"] < 2 * LD.END_TRIM_M + 4:
            continue
        near = [g for g in tall if g.distance(LineString(line)) < float(street["width_m"]) / 2 + LD.MARGIN_M]
        r = _paint_pixels(photo, street, frame, near, mask)
        if r is None:
            continue
        streets_read += 1
        ids = {w["id"] for w, _ in chain}
        paint_xy = r["xy"][r["paint"].ravel()]
        paint_sd = np.column_stack([r["s"][r["paint"].ravel()], r["d"][r["paint"].ravel()]])
        tree = cKDTree(paint_xy) if len(paint_xy) else None
        centre_tree = cKDTree(frame["pts"])
        # the drawn markings of these ways, sample by sample
        for e in lines:
            if e.get("road") not in ids:
                continue
            g = _geom(e)
            if g is None:
                continue
            kind = ("block_line" if e.get("shape") else "stop_line") if _stop(e) else str(e.get("type"))
            slot = per_type.setdefault(kind, {"samples": 0, "under_paint": 0, "paint_near": 0, "lines": 0})
            slot["lines"] += 1
            mine_offsets: list[float] = []
            n = max(2, int(g.length / GEO_STEP_M) + 1)
            own = {"id": e["id"], "road": e.get("road"), "kind": kind, "length_m": round(g.length, 1),
                   "samples": n, "under_paint": 0, "paint_near": 0,
                   "centre": [round(float(v), 1) for v in g.interpolate(0.5, normalized=True).coords[0]]}
            per_line.append(own)
            for s in np.linspace(0.0, g.length, n):
                p = np.asarray(g.interpolate(s).coords[0])
                slot["samples"] += 1
                if tree is None:
                    continue
                hits = tree.query_ball_point(p, SEARCH_M)
                if not hits:
                    continue
                slot["paint_near"] += 1
                own["paint_near"] += 1
                # the offset across the marking: positive to its left, measured in the street's frame
                if _stop(e):
                    dist = np.linalg.norm(paint_xy[hits] - p, axis=1)
                    off = float(dist.min())
                else:  # the nearest paint beside this sample, across the road, in the street's frame
                    s_mine, d_mine = _frame_coords(frame, centre_tree, p)
                    sp = paint_sd[hits]
                    close = sp[np.abs(sp[:, 0] - s_mine) <= GEO_STEP_M]
                    if not len(close):
                        continue
                    diffs = close[:, 1] - d_mine
                    off = float(diffs[np.argmin(np.abs(diffs))])
                offsets.setdefault(kind, []).append(off)
                mine_offsets.append(off)
                if abs(off) <= CORRIDOR_M:
                    slot["under_paint"] += 1
                    own["under_paint"] += 1
            own["under_paint_share"] = round(own["under_paint"] / n, 3)
            own["offset_median_m"] = round(float(np.median(np.abs(mine_offsets))), 3) if mine_offsets else None
        # paint on the carriageway no marking explains
        on_road = r["paint"] & r["inside"]
        paint_total += float(on_road.sum())
        if not on_road.any():
            continue
        covered = np.zeros_like(on_road)
        if marking_tree is not None:
            j0, i0, j1, i1 = r["box"]
            crop_box = box(photo.e0 + j0 * photo.px_e, photo.n1 - i1 * photo.px_n,
                           photo.e0 + j1 * photo.px_e, photo.n1 - i0 * photo.px_n)
            near_shapes = [shapes[k] for k in marking_tree.query(crop_box)]
            if near_shapes:
                covered = LD._mask(near_shapes, (j0, i0, j1, i1), photo.to_px)
        paint_explained += float((on_road & covered).sum())
        left = on_road & ~covered
        if not left.any():
            continue
        labels, n = ndimage.label(left, structure=np.ones((3, 3)))
        if not n:
            continue
        areas = ndimage.sum(left, labels, index=np.arange(1, n + 1)) * photo.px_e * photo.px_n
        keep = np.flatnonzero(areas >= PATCH_MIN_AREA_M2) + 1
        if not len(keep):
            continue
        flat = labels.ravel()
        for lab in keep:
            where = np.flatnonzero(flat == lab)
            s_vals, d_vals = r["s"][where], r["d"][where]
            length = float(s_vals.max() - s_vals.min())
            span = float(d_vals.max() - d_vals.min())
            extent = max(length, span)
            if extent < PATCH_MIN_LENGTH_M:
                continue
            c = r["xy"][where].mean(axis=0)
            patches.append({"street": street["id"], "centre": [round(float(c[0]), 2), round(float(c[1]), 2)],
                            "length_m": round(extent, 1), "along_m": round(length, 1), "across_m": round(span, 1),
                            "offset_m": round(float(d_vals.mean()), 2), "area_m2": round(float(areas[lab - 1]), 2),
                            "shape": "across" if span > 2 * length else "along" if length > 2 * span else "patch"})
    for kind, slot in per_type.items():
        offs = np.abs(np.asarray(offsets.get(kind, [])))
        slot["under_paint_share"] = round(slot["under_paint"] / slot["samples"], 4) if slot["samples"] else None
        slot["paint_near_share"] = round(slot["paint_near"] / slot["samples"], 4) if slot["samples"] else None
        slot["offset_median_m"] = round(float(np.median(offs)), 3) if len(offs) else None
        slot["offset_p95_m"] = round(float(np.percentile(offs, 95)), 3) if len(offs) else None
    patches.sort(key=lambda p: -p["length_m"])
    pixel_area = photo.px_e * photo.px_n
    per_line.sort(key=lambda x: x["under_paint_share"])
    return {"streets_read": streets_read, "markings": per_type, "lines": per_line,
            "paint_on_carriageway_m2": round(paint_total * pixel_area, 1),
            "paint_explained_share": round(paint_explained / paint_total, 4) if paint_total else None,
            "unexplained_patches": patches,
            "unexplained_m": round(float(sum(p["length_m"] for p in patches)), 1)}


def _frame_coords(frame: dict[str, np.ndarray], centre_tree: cKDTree, p: np.ndarray) -> tuple[float, float]:
    """A point in the street's frame: distance along the centre line, and signed distance across it (positive
    to the left), as _paint_pixels measures the pixels."""
    i = int(centre_tree.query(p)[1])
    rel = p - frame["pts"][i]
    t = frame["t"][i]
    return float(frame["s"][i] + rel[0] * t[0] + rel[1] * t[1]), float(rel[0] * -t[1] + rel[1] * t[0])
