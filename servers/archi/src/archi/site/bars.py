"""Zebra crossings (P-10) and stop lines (P-12) read from the thick paint, each where and how it is painted.

A zebra's stripes are the one marking that runs across the road in a regular rhythm: bars 0.5 m wide along the
road, 4 m long or more, one every metre, kerb to kerb; a stop line is a lone bar 0.5 m wide across the lanes that
stop. Both are thicker than any lane line, so they are what lines_only cuts away before the lines are thinned,
and here that thick paint is read on its own. Each thick patch is fitted with its own rectangle (the axes of its
pixels), which gives its length, width, fill and course, so a crossing at a junction is read where it lies and
turned the way it is painted, not placed from the OpenStreetMap way's centre line, which a crossing at a wide
junction is offset from and turned against. Stripes that run parallel, overlap along their course and lie a
metre apart across it are grouped, and a group of ZEBRA_STRIPES or more is a zebra; a bar that belongs to no
group, runs across the lanes' course (the direction field says which way that is) and is as long as the lanes
that stop is a stop line.

What is deliberately left out: give-way lines of triangles (P-13, P-14), which are not bars; a bar on a square
or a car park, which lies off the carriageway; and a bar's exact shape, which is its rectangle here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import LineString, Polygon

CORE_M = 0.19  # paint with half width over this is thick: a 0.5 m bar blurs to 0.6, a 0.24 m line to 0.3
SWELL_M = 0.15  # what the paint mask adds to a bar's width and length (the blur, the closing of its edge)
GROW_M = 0.2  # the thick core grown back by this is the bar, without the lane line that touches it
STRIPE_W_M = (0.3, 0.85)  # a bar's width: 0.5 m by the standard, blurred and worn
STRIPE_L_M = (2.0, 9.0)  # a zebra's stripe runs 4 m or more along the road, 2.5 at the least in a town; a stop
STOP_L_M = (2.0, 16.0)  # line runs across the lanes that stop, one or several
ZEBRA_EDGE_M = 2.0  # a broken thick line within this of a zebra is the cycle crossing's edge (P-11) beside it: a
# stop line is solid and stands at least 2 m before the zebra
DOT_CORE_M = 0.25  # a bar put together from three or more pieces whose cores are this short in the median is a
# row of 0.5 m squares (the edge of a cycle crossing, P-11; a square's core is 0.12 m), not a worn stop line,
# whose pieces are 0.6 m and longer with cores over 0.25
FILL = 0.55  # paint over the rectangle: a bar fills its rectangle, a car's rim or an arrow does not
ON_ROAD = 0.7  # the share of a bar's pixels on the carriageway the photo shows
PITCH_M = 1.0  # stripe to stripe across the zebra: 1 m by the standard (0.5 paint, 0.5 gap)
PITCH_TOL_M = 0.35  # give or take, and one stripe may be worn away between two (twice the pitch)
PARALLEL_DEG = 15.0  # stripes of one zebra run parallel within this
OVERLAP = 0.5  # and overlap along their course by this share of their mean length
ZEBRA_STRIPES = 3  # a zebra shows at least this many stripes
FIELD_AGREE_DEG = 30.0  # the field's course stands in for the road's only within this of it
ACROSS_DEG = 55.0  # a stop line runs at least this far off the lanes' course
ACROSS_COHERENCE = 0.4  # where the field knows the course that well; otherwise the nearest road's course decides
ALONE_M = 1.5  # a stop line has no parallel bar within this: two stripes left of a worn zebra are not one
JOIN_ACROSS_M = 0.3  # pieces of one bar lie within this of each other's course
JOIN_ALONG_M = 1.2  # with at most this much worn away between them
JOIN_SHORT_M = 0.6  # a piece shorter than this has no course of its own to agree with
ROAD_REACH_M = 12.0  # the road a crossing belongs to lies within this of its centre
EXTEND_PAINT = 0.2  # a continued stripe shows at least this share of paint (a worn one, one cut by a rail)
EXTEND_PAINT_SURE = 0.5  # or this much, which is a stripe wherever it lies (a paved tram stop is no road)
EXTEND_ACROSS = 0.6  # and that paint spans this share of the stripe's width: a lane line along the gap does not
EXTEND_UNSEEN = 0.6  # or is hidden: this share of it under what the photo cannot see through (a car, deep
# shade: dark, coloured, green), which paving past the kerb is not, even where the road vote took the paving in
EXTEND_ENVELOPE = 0.7  # either way this share of it lies within the carriageway's envelope: the road the photo
ENVELOPE_CLOSE_M = 3.0  # shows closed over anything up to twice this across (a car at the kerb, a shadow)
HIDDEN_RUN = 3  # stripes added on a side under hidden ground in a row at most: a car hides two or three, and
# a pavement at a junction's corner, which the closing takes in, must not get a zebra
EXTEND_MAX = 12  # stripes added at one end of a zebra at most: a 12 m carriageway
ROW_REACH_M = 6.0  # a stripe not surely painted lies in a row (its own line, this much longer each way) that
ROW_ROAD = 0.3  # shows this share of road: a car at the kerb has road either side of it along the kerb, the
# pavement past the kerb has none, whatever width OpenStreetMap gives the road
TAKEN = 0.3  # a stripe over this share of itself on another zebra's stripe is that zebra's: the walk stops there
EXTEND_SEEK_M = (0.0, -0.15, 0.15, -0.3, 0.3)  # the next stripe is looked for this far off its pitch, since
# the pitch read from four stripes drifts off the painted ones in a few more


def _fit(pts: np.ndarray) -> dict[str, Any]:
    """A rectangle on the points' own axes: centre, unit long axis, length, width, and its four corners."""
    c = pts.mean(axis=0)
    q = pts - c
    cov = q.T @ q / max(len(pts), 1)
    w, v = np.linalg.eigh(cov)
    u = v[:, int(np.argmax(w))]
    n = np.array([-u[1], u[0]])
    along, across = q @ u, q @ n
    a0, a1 = along.min(), along.max()
    # the width from the mean distance off the axis (a quarter of the width for a filled rectangle), which a
    # bulge where a lane line crosses the bar hardly moves, where the extent would take the bulge whole
    b = 2 * float(np.abs(across).mean())
    ring = np.array([c + u * a0 - n * b, c + u * a1 - n * b, c + u * a1 + n * b, c + u * a0 + n * b])
    return {"centre": c, "axis": u, "normal": n, "length": float(a1 - a0), "width": 2 * b, "ring": ring}


def thick_bars(paint: np.ndarray, looked: np.ndarray, photo: Any) -> list[dict[str, Any]]:
    """Every patch of thick paint on the carriageway fitted with its rectangle, in EPSG:2180, with its fill."""
    px = photo.pixel
    dt = ndimage.distance_transform_edt(paint)
    core = dt > CORE_M / px
    if not core.any():
        return []
    # each core is a bar of its own, fitted on the core alone: a lane line that touches or crosses the bar is
    # not core, so it neither joins two stripes nor widens one. The core lies CORE_M inside the paint's edge all
    # round, so the bar is the core's rectangle grown by that; its paint is what lies within GROW_M of the core
    cores, n = ndimage.label(core, structure=np.ones((3, 3), dtype=int))
    dist, (ni, nj) = ndimage.distance_transform_edt(~core, return_indices=True)
    labels = np.where(paint & (dist <= GROW_M / px), cores[ni, nj], 0)
    pieces = []
    for k, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        ii, jj = np.nonzero(labels[sl] == k)
        ii += sl[0].start
        jj += sl[1].start
        if len(ii) < 20:
            continue
        in_core = core[ii, jj]
        pieces.append((photo.world(ii[in_core], jj[in_core]), len(ii), float(looked[ii, jj].mean())))
    out = []
    for pts, n_paint, on_road, piece_lengths in _merged(pieces, px):
        if on_road < ON_ROAD or len(pts) < 2:
            continue
        fit = _fit(pts)
        fit["pieces"] = len(piece_lengths)
        fit["piece_core_m"] = float(np.median(piece_lengths))  # on the core: a 0.5 m square leaves 0.12 m
        fit["length"] += 2 * CORE_M + px - SWELL_M
        fit["width"] += 2 * CORE_M + px - SWELL_M
        c, u, n_ = fit["centre"], fit["axis"], fit["normal"]
        fit["ring"] = np.array([c + u * a * fit["length"] / 2 + n_ * b * fit["width"] / 2
                                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        area = n_paint * px * px
        fit["fill"] = area / max(fit["length"] * fit["width"], 1e-9)
        fit["area"] = area
        fit["on_road"] = on_road
        out.append(fit)
    return out


def _merged(pieces: list[tuple[np.ndarray, int, float]], px: float
            ) -> list[tuple[np.ndarray, int, float, list[float]]]:
    """Pieces of one bar put back together: a worn stop line or a stripe a car's shadow cuts reads as several
    patches in a row. Two pieces that run the same way (PARALLEL_DEG), lie within JOIN_ACROSS_M of each other's
    course and have at most JOIN_ALONG_M between their ends along it are one bar. Each bar comes with its
    points, its paint's pixel count, its share on the carriageway and the lengths of its pieces (on the core)."""
    fits = [(_fit(p), p, n_paint, on) for p, n_paint, on in pieces if len(p) >= 2]
    n = len(fits)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_par = np.cos(np.radians(PARALLEL_DEG))
    for i in range(n):
        a = fits[i][0]
        for j in range(i + 1, n):
            b = fits[j][0]
            rel = b["centre"] - a["centre"]
            if float(np.hypot(*rel)) > (a["length"] + b["length"]) / 2 + JOIN_ALONG_M + 1.0:
                continue
            if abs(float(a["axis"] @ b["axis"])) < cos_par and max(a["length"], b["length"]) > JOIN_SHORT_M:
                continue  # a speck has no course of its own; two real pieces must share one
            long_axis = a if a["length"] >= b["length"] else b
            across = abs(float(rel @ long_axis["normal"]))
            along = abs(float(rel @ long_axis["axis"])) - (a["length"] + b["length"]) / 2
            if across <= JOIN_ACROSS_M and along <= JOIN_ALONG_M:
                parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    out = []
    for members in groups.values():
        pts = np.vstack([fits[i][1] for i in members])
        n_paint = sum(fits[i][2] for i in members)
        on = float(sum(fits[i][3] * fits[i][2] for i in members) / max(n_paint, 1))
        out.append((pts, n_paint, on, [fits[i][0]["length"] for i in members]))
    return out


def find(paint: np.ndarray, looked: np.ndarray, photo: Any, roads: list[dict[str, Any]], field: Any = None
         ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(zebras, stop lines) from the thick paint. A zebra: {"id", "road", "centre", "length_m" (along the road),
    "width_m" (across it, from the first stripe to the last), "kind": "zebra", "stripes": [ring, ...] (each
    stripe's rectangle, closed), "axis": [de, dn] (along the stripes), "source": "orthophoto", "guessed": False,
    "traced": True}. A stop line: {"id", "road", "type": "continuous", "kind": "stop_line", "line": [a, b],
    "source", "guessed", "traced", "span_m": [d0, d1] (offsets from the road's line, left positive), "width_m"}.
    Both in EPSG:2180."""
    bars = thick_bars(paint, looked, photo)
    stripes = [b for b in bars if STRIPE_W_M[0] <= b["width"] <= STRIPE_W_M[1]
               and STRIPE_L_M[0] <= b["length"] <= STRIPE_L_M[1] and b["fill"] >= FILL]
    groups = _group(stripes)
    geoms = [(r, LineString(np.asarray(r["line"], dtype=np.float64)[:, :2])) for r in roads
             if r.get("level") == "road" and len(r.get("line", [])) >= 2]
    tree = shapely.STRtree([g for _, g in geoms]) if geoms else None

    def road_of(c: np.ndarray) -> tuple[str | None, np.ndarray | None, np.ndarray | None]:
        """The nearest road's id, its course there and the foot of the point on it."""
        if tree is None:
            return None, None, None
        p = shapely.Point(c)
        k = int(tree.nearest(p))
        r, g = geoms[k]
        if g.distance(p) > ROAD_REACH_M:
            return None, None, None
        at = g.project(p)
        a0, a1 = g.interpolate(max(0.0, at - 1.0)), g.interpolate(min(g.length, at + 1.0))
        t = np.array([a1.x - a0.x, a1.y - a0.y])
        foot = g.interpolate(at)
        return r["id"], t / max(float(np.linalg.norm(t)), 1e-9), np.array([foot.x, foot.y])

    zebras = []
    in_zebra = set()
    for g in groups:
        if len(g) < ZEBRA_STRIPES:
            continue
        members = [stripes[i] for i in g]
        in_zebra.update(id(m) for m in members)
        axis = members[0]["axis"]
        for m in members[1:]:  # one way along the stripes for all
            if float(m["axis"] @ axis) < 0:
                m["axis"], m["normal"] = -m["axis"], -m["normal"]
        axis = np.mean([m["axis"] for m in members], axis=0)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        normal = np.array([-axis[1], axis[0]])
        centre = np.mean([m["centre"] for m in members], axis=0)
        offs = sorted(float((m["centre"] - centre) @ normal) for m in members)
        width = offs[-1] - offs[0] + float(np.median([m["width"] for m in members]))
        road, _, _ = road_of(centre)
        order = np.argsort([float((m["centre"] - centre) @ normal) for m in members])
        rings = [np.round(np.vstack([members[i]["ring"], members[i]["ring"][:1]]), 3).tolist() for i in order]
        zebras.append({"id": f"crossing-trace-{len(zebras)}", "road": road,
                       "centre": np.round(centre, 3).tolist(),
                       "length_m": round(float(np.median([m["length"] for m in members])), 2),
                       "width_m": round(width, 2), "kind": "zebra", "stripes": rings,
                       "axis": np.round(axis, 4).tolist(), "source": "orthophoto", "guessed": False, "traced": True})
    stops = []
    stripe_tree = shapely.STRtree([Polygon(r[:4]) for z in zebras for r in z["stripes"]]) if zebras else None
    cos_across = np.cos(np.radians(ACROSS_DEG))
    centres = np.array([b["centre"] for b in bars]) if bars else np.zeros((0, 2))
    cos_par = np.cos(np.radians(PARALLEL_DEG))
    for b in bars:
        if id(b) in in_zebra or not (STRIPE_W_M[0] <= b["width"] <= STRIPE_W_M[1]) or b["fill"] < FILL:
            continue
        if not (STOP_L_M[0] <= b["length"] <= STOP_L_M[1]) or (b["pieces"] >= 3 and b["piece_core_m"] < DOT_CORE_M):
            continue
        if b["pieces"] >= 3 and stripe_tree is not None and len(stripe_tree.query(
                shapely.LineString([b["centre"] - b["axis"] * b["length"] / 2, b["centre"] + b["axis"] * b["length"] / 2]),
                predicate="dwithin", distance=ZEBRA_EDGE_M)):
            continue  # a broken thick line along a zebra's end is the edge of the cycle crossing beside it
        road, course, foot = road_of(b["centre"])
        if road is None:
            continue
        # where the line reaches across its road, as offsets from the road's line (left positive, as the lane
        # lines carry theirs), for the lines it cuts
        left = np.array([-course[1], course[0]])
        if field is not None and float(field.coherence_at(b["centre"][None, :])[0]) >= ACROSS_COHERENCE:
            v = field.orientation_at(b["centre"][None, :])[0]
            # the field refines the road's course where it agrees with it; at a junction's mouth the crossing
            # road blends into the field, and a line across the approach would look oblique to that blend
            if v.any() and abs(float(v @ course)) >= np.cos(np.radians(FIELD_AGREE_DEG)):
                course = v
        if course is None or abs(float(b["axis"] @ course)) > cos_across:
            continue
        near = [o for o, c in zip(bars, centres) if o is not b and abs(float((c - b["centre"]) @ b["normal"])) <= ALONE_M
                and abs(float(o["axis"] @ b["axis"])) >= cos_par
                and abs(float((c - b["centre"]) @ b["axis"])) <= (o["length"] + b["length"]) / 2]
        if near:
            continue
        a = b["centre"] - b["axis"] * b["length"] / 2
        e = b["centre"] + b["axis"] * b["length"] / 2
        span = sorted(float((q - foot) @ left) for q in (a, e))
        stops.append({"id": f"stop-trace-{len(stops)}", "road": road, "type": "continuous", "kind": "stop_line",
                      "line": np.round(np.array([a, e]), 3).tolist(), "source": "orthophoto", "guessed": False,
                      "traced": True, "span_m": [round(span[0], 2), round(span[1], 2)],
                      "width_m": round(b["width"], 2), "pieces": [b["pieces"], round(b["piece_core_m"], 2)]})
    return zebras, stops


def extend(zebras: list[dict[str, Any]], paint: np.ndarray, looked: np.ndarray, unseen: np.ndarray, photo: Any,
           roads: list[dict[str, Any]] = ()) -> None:
    """Each zebra continued, stripe by stripe at its own pitch, over the stripes the reader missed: a stripe
    worn down to a few flecks, one cut by a tram rail into pieces too short to fit, one under a car. A gap of
    two pitches inside the zebra gets its missing stripe, and from each end the next stripe is added while it
    passes (looked for at its pitch and EXTEND_SEEK_M either side, the most painted place taken, which
    re-anchors the walk): it shows paint over EXTEND_PAINT_SURE of itself, spanning its width (EXTEND_ACROSS), wherever it
    lies (`paint` is the paint anywhere the photo shows it, since a zebra's last stripes on a paved tram stop lie
    off the road mask); or it lies within the carriageway's envelope (EXTEND_ENVELOPE of it in the road surface
    closed over ENVELOPE_CLOSE_M, so a car on the road is inside it and the pavement beside it is not, or in the
    road's own width as OpenStreetMap gives it, so a car at the kerb is too), in a row that shows road past the
    stripe's ends (ROW_ROAD of its line ROW_REACH_M longer each way: a car at the kerb has road either side of
    it, the pavement past the kerb has none), and shows paint (EXTEND_PAINT of it, spanning its width) or is
    hidden (EXTEND_UNSEEN of it under what the photo cannot see through, `unseen`: a car, deep shade; paving
    past the kerb is seen, however the road vote took it), hidden ones HIDDEN_RUN in a row at most.
    The first stripe that fails ends the zebra on that side, and so does one over another zebra's stripe (TAKEN
    of it: a crossing read as two zebras, where it bends or a pole cuts it, is continued by each up to the
    other); at most EXTEND_MAX are added on a side. Of two added stripes over each other, the zebra read from
    more stripes keeps its own. Added stripes are listed in the zebra's "filled" (their indices in "stripes")
    and counted in "added"; its width and centre follow."""
    from . import lane_detect as LD
    if not zebras:
        return
    h, w = paint.shape
    r = ENVELOPE_CLOSE_M / photo.pixel
    grown = ndimage.distance_transform_edt(~looked) <= r
    envelope = ndimage.distance_transform_edt(grown) > r
    strips = [LineString(np.asarray(x["line"], dtype=np.float64)[:, :2]).buffer(float(x["width_m"]) / 2)
              for x in roads if x.get("level") == "road" and x.get("width_m") and len(x.get("line", [])) >= 2]
    if strips:
        envelope |= LD._mask(strips, (0, 0, w, h), photo.to_px)
    read = [(k, Polygon(np.asarray(r[:4], dtype=np.float64))) for k, z in enumerate(zebras) for r in z["stripes"]]
    read_tree = STRtree([g for _, g in read])

    def taken(ring: np.ndarray, k: int) -> bool:
        """Whether the stripe lies over another zebra's read stripe."""
        g = Polygon(ring)
        for i in read_tree.query(g):
            if read[i][0] != k and read[i][1].intersection(g).area > TAKEN * g.area:
                return True
        return False

    def share(ring: np.ndarray, mask: np.ndarray) -> float:
        """The share of the stripe, as far as the photo shows it, where `mask` holds."""
        px_ring = np.asarray(photo.to_px(ring))
        x0, y0 = np.maximum(np.floor(px_ring.min(axis=0)).astype(int) - 1, 0).tolist()
        x1, y1 = np.minimum(np.ceil(px_ring.max(axis=0)).astype(int) + 1, (w, h)).tolist()
        if x1 <= x0 or y1 <= y0:
            return 0.0
        m = LD._mask([Polygon(ring)], (x0, y0, x1, y1), photo.to_px)
        return float(mask[y0:y1, x0:x1][m].mean()) if m.any() else 0.0

    results: list[tuple[int, list[tuple[float, np.ndarray, bool]]]] = []
    for k, z in enumerate(zebras):
        # in the zebra's own frame about its centre: the axis is stored rounded, and a unit vector off by a
        # hundred-thousandth, times coordinates of 400 000 m, would put a stripe metres away
        axis = np.asarray(z["axis"], dtype=np.float64)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        normal = np.array([-axis[1], axis[0]])
        origin = np.asarray(z["centre"], dtype=np.float64)
        rings = [np.asarray(r[:4], dtype=np.float64) - origin for r in z["stripes"]]
        centres = [r.mean(axis=0) for r in rings]
        length = float(z["length_m"])
        width = float(np.median([abs(float((r[3] - r[0]) @ normal)) for r in rings]))
        width = max(STRIPE_W_M[0], min(STRIPE_W_M[1], width))
        offs = np.array([float(c @ normal) for c in centres])
        order = np.argsort(offs)
        gaps = np.diff(offs[order])
        near = gaps <= PITCH_M + PITCH_TOL_M
        pitch = float(np.median(gaps[near])) if near.any() else PITCH_M
        mid = float(np.median([float(c @ axis) for c in centres]))  # where the stripes' middles sit along the axis

        def stripe_at(off: float, long: float = length) -> np.ndarray:
            c = origin + axis * mid + normal * off
            return np.array([c - axis * long / 2 - normal * width / 2, c + axis * long / 2 - normal * width / 2,
                             c + axis * long / 2 + normal * width / 2, c - axis * long / 2 + normal * width / 2])

        def passes(off: float) -> tuple[str | None, float]:
            """("painted", "hidden" or None, the share of the stripe at `off` painted)."""
            ring = stripe_at(off)
            px_ring = np.asarray(photo.to_px(ring))
            x0, y0 = (np.floor(px_ring.min(axis=0)).astype(int) - 1).tolist()
            x1, y1 = (np.ceil(px_ring.max(axis=0)).astype(int) + 1).tolist()
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                return None, 0.0
            m = LD._mask([Polygon(ring)], (x0, y0, x1, y1), photo.to_px)
            if m.sum() < 4:
                return None, 0.0
            on = paint[y0:y1, x0:x1] & m
            painted = float(on.sum()) / float(m.sum())
            spans = False
            if painted >= EXTEND_PAINT:
                pi, pj = np.nonzero(on)
                across = photo.world(pi + y0, pj + x0) @ normal
                spans = float(np.ptp(across)) >= EXTEND_ACROSS * width
            if painted >= EXTEND_PAINT_SURE and spans:
                return "painted", painted
            if float(envelope[y0:y1, x0:x1][m].mean()) < EXTEND_ENVELOPE \
                    or share(stripe_at(off, length + 2 * ROW_REACH_M), looked) < ROW_ROAD:
                return None, painted
            if painted >= EXTEND_PAINT and spans:
                return "painted", painted
            return ("hidden" if float(unseen[y0:y1, x0:x1][m].mean()) >= EXTEND_UNSEEN else None), painted

        def seek(off: float) -> tuple[float, np.ndarray, str | None]:
            """The stripe at `off` or near it: the most painted place that passes."""
            best = (off, stripe_at(off), None, -1.0)
            for d in EXTEND_SEEK_M:
                how, painted = passes(off + d)
                if how is not None and (best[2] is None or painted > best[3]):
                    best = (off + d, stripe_at(off + d), how, painted)
            return best[0], best[1], best[2]

        new: list[tuple[float, np.ndarray]] = []
        for a, b in zip(order[:-1], order[1:]):  # the gaps inside
            if abs(offs[b] - offs[a] - 2 * pitch) <= PITCH_TOL_M:
                off, ring, how = seek((offs[a] + offs[b]) / 2)
                if how is not None and not taken(ring, k):
                    new.append((off, ring))
        for sign in (-1.0, 1.0):  # and the ends
            off = offs[order[0]] if sign < 0 else offs[order[-1]]
            hidden = 0
            for _ in range(EXTEND_MAX):
                off, ring, how = seek(off + sign * pitch)
                hidden = hidden + 1 if how == "hidden" else 0
                if how is None or hidden > HIDDEN_RUN or taken(ring, k):
                    break
                new.append((off, ring))
        if new:
            results.append((k, [(o, r + origin, False) for o, r in zip(offs, rings)] + [(o, r, True) for o, r in new]))
    kept: list[Polygon] = [g for _, g in read]
    for k, all_ in sorted(results, key=lambda t: -len(zebras[t[0]]["stripes"])):
        z = zebras[k]
        width = float(np.median([abs(float((r[3] - r[0]) @ np.array([-z["axis"][1], z["axis"][0]])))
                                 for _, r, _ in all_]))
        own: list[tuple[float, np.ndarray, bool]] = []
        for off, ring, added in all_:
            g = Polygon(ring)
            if added:
                tree = STRtree(kept)
                if any(kept[i].intersection(g).area > TAKEN * g.area for i in tree.query(g)):
                    continue
                kept.append(g)
            own.append((off, ring, added))
        own.sort(key=lambda t: t[0])
        z["stripes"] = [np.round(np.vstack([r, r[:1]]), 3).tolist() for _, r, _ in own]
        z["filled"] = [i for i, (_, _, added) in enumerate(own) if added]
        z["added"] = len(z["filled"])
        z["width_m"] = round(float(own[-1][0] - own[0][0]) + width, 2)
        z["centre"] = np.round(np.mean([r.mean(axis=0) for _, r, _ in own], axis=0), 3).tolist()


def _group(stripes: list[dict[str, Any]]) -> list[list[int]]:
    """Stripes linked into zebras: parallel within PARALLEL_DEG, PITCH_M apart across their course (or twice
    that, over a stripe worn away), overlapping along it by OVERLAP; the groups are the connected sets of such
    pairs."""
    n = len(stripes)
    if not n:
        return []
    cos_par = np.cos(np.radians(PARALLEL_DEG))
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = stripes[i]
        for j in range(i + 1, n):
            b = stripes[j]
            if abs(float(a["axis"] @ b["axis"])) < cos_par:
                continue
            rel = b["centre"] - a["centre"]
            across = abs(float(rel @ a["normal"]))
            along = abs(float(rel @ a["axis"]))
            if min(abs(across - PITCH_M), abs(across - 2 * PITCH_M)) > PITCH_TOL_M \
                    or along > (1 - OVERLAP) * (a["length"] + b["length"]) / 2:
                continue
            parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())
