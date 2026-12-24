"""Road markings as painted surfaces, split by the kind of marking they are.

lanes.json holds markings as centre lines and as the rings of a zebra's stripes. Paint, though, has width: a line
drawn with no width is a hairline in Blender and Twinmotion, nothing at all to a slicer, and one undifferentiated
layer in CAD. So every marking is built here as a **ribbon**: a centre line laid on the ground, widened to the
width the marking really has, as a strip of triangles that follows the camber of the road.

One primitive does all of them, because a zebra's stripe is a ribbon too: its ring is a rectangle whose long axis
runs along the road, so the ring is turned back into a centre line and a width (`ring_axis`).

Widths and patterns follow the Polish marking standard (Załącznik 2 to the regulation on the technical conditions
for road signs and signals, Dz.U. 2019 poz. 2311), in SIGNS: a broken line P-1a is 4 m of paint and 8 m bare,
P-1b 2 and 4, P-1c 2 and 2 at 0.24 m wide, the guide lines P-1d and P-1e 1 and 1; P-2a and P-2b are continuous
at 0.12 and 0.24 m; the edge lines P-7a to P-7d the same at the carriageway's edge; P-4 is two P-2a lines 0.12 m
apart, P-3a and P-3b a continuous line and a broken one (4 m of paint and 2 m bare, or 1 and 1), P-5 two broken ones,
all of 0.12 m and as far apart, and each of the two is a line of its own here. P-12 stop line: 0.50 m. P-10 zebra
crossing: the bar's own width, as drawn in lanes.json (0.50 m). The lines of parking bays (P-18, P-20) are 0.12 m, the
dashed edge of a parking strip (P-19) 0.24 m. A line with no sign (one calculated from the tags) is P-1b or P-2a,
widened to 0.24 m on a motorway, an expressway or a trunk road.

What is painted as a shape and not as a line is a polygon in lanes.json already, and is triangulated as it is
(`surface`): the arrows, symbols and words, the squares of a cycle crossing (P-11), the rectangles and triangles that
the conditional stop line (P-14) and the give-way line (P-13) are made of, and the hatched areas (P-21), whose stripes
and border are one shape with holes. The ring of a painted speed limit (B-33) is not white, so it has a layer of its
own. So has each colour the ground is painted with as a whole: red for bicycles, blue on the bays for the disabled.

A broken line is cut into real dashes. A line traced from the orthophoto carries the dashes the photo saw
(`dashes`, along the line) and is cut there; a calculated line is cut to its sign's pattern, matching the
ARCHI_LANE linetype the DXF writers use, so the same marking reads the same in the 2D plan and in the model.

Everything here works in the local metric frame cad.py already uses, and takes centre lines that cad.py has
draped on the terrain.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely

# The layers markings go on, widest paint last so a stop line wins where it meets a lane line. The ground painted as a
# whole lies under all of them.
GROUND_KINDS = {"red": "marking_cycleway", "blue": "marking_disabled"}  # by the "colour" of a lanes.json entry
KINDS = ("marking_cycleway", "marking_disabled", "marking_parking", "marking_hatching", "marking_continuous",
         "marking_dashed", "marking_stop_line", "marking_crossing", "marking_symbol", "marking_red")

LINE_M = 0.12           # P-1, P-2 on an ordinary road
WIDE_LINE_M = 0.24      # P-1, P-2 where traffic is fast
STOP_LINE_M = 0.50      # P-12
DASH_M, GAP_M = 2.0, 4.0  # P-1b, as the ARCHI_LANE linetype draws it
FAST = ("motorway", "trunk")
MIN_RUN_M = 0.25        # a dash shorter than this is not worth a surface
DOUBLE_APART_M = 0.12   # P-3, P-4, P-5: the clear width between the two lines

# the signs a lane line can be: (dash m, gap m, width m); a continuous line has no dash and no gap
SIGNS = {"P-1a": (4.0, 8.0, 0.12), "P-1b": (2.0, 4.0, 0.12), "P-1c": (2.0, 2.0, 0.24), "P-1d": (1.0, 1.0, 0.12),
         "P-1e": (1.0, 1.0, 0.24), "P-2a": (None, None, 0.12), "P-2b": (None, None, 0.24),
         "P-3a": (4.0, 2.0, 0.12), "P-3b": (1.0, 1.0, 0.12), "P-4": (None, None, 0.12), "P-5": (4.0, 2.0, 0.12),
         "P-6": (4.0, 2.0, 0.12),
         "P-7a": (1.0, 1.0, 0.24), "P-7b": (None, None, 0.24), "P-7c": (1.0, 1.0, 0.12), "P-7d": (None, None, 0.12)}
EDGE_SIGNS = ("P-7a", "P-7b", "P-7c", "P-7d")
# double lines: each of the two is a line with the pair's sign, and the pattern above is that of a broken one
DOUBLE_SIGNS = ("P-3a", "P-3b", "P-4", "P-5")
PARKING_M = {"P-18": 0.12, "P-19": 0.24}  # the paint's width around parking bays, and at the edge of a parking strip

NAMES = {"marking_continuous": "Continuous lane lines", "marking_dashed": "Broken lane lines",
         "marking_stop_line": "Stop and give-way lines", "marking_crossing": "Zebra and cycle crossings",
         "marking_symbol": "Arrows, symbols and words", "marking_parking": "Parking bays",
         "marking_hatching": "Hatched areas", "marking_red": "Rings of painted speed limits",
         "marking_cycleway": "Red ground of cycle lanes and crossings",
         "marking_disabled": "Blue ground of bays for the disabled"}


def kind_of(entry: dict[str, Any]) -> str:
    """Which marking layer one lanes.json line belongs on."""
    if entry.get("kind") == "stop_line":
        return "marking_stop_line"
    return "marking_continuous" if entry.get("type") == "continuous" else "marking_dashed"


def line_width(kind: str, road: dict[str, Any] | None, sign: str | None = None) -> float:
    """The paint width of a marking, in metres: its sign's, or the road's class where it has no sign."""
    if kind == "marking_stop_line":
        return STOP_LINE_M
    if sign in SIGNS:
        return SIGNS[sign][2]
    if road is not None and (road.get("kind") in FAST or road.get("expressway")):
        return WIDE_LINE_M
    return LINE_M


def pattern_of(sign: str | None) -> tuple[float, float]:
    """(dash, gap) of a broken line's sign, the ARCHI_LANE pattern for one with no sign."""
    if sign in SIGNS and SIGNS[sign][0] is not None:
        return SIGNS[sign][0], SIGNS[sign][1]
    return DASH_M, GAP_M


def dash_runs_at(pts: np.ndarray, dashes: list[list[float]], offset: float = 0.0) -> list[np.ndarray]:
    """A centre line cut into the dashes the photo saw: `dashes` are [from, to] along the line the piece was
    cut from, and `offset` is where this piece starts on it."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return []
    s = _length(pts)
    total = float(s[-1])
    out = []
    for d0, d1 in dashes:
        a, b = max(float(d0) - offset, 0.0), min(float(d1) - offset, total)
        if b - a >= MIN_RUN_M:
            inner = s[(s > a) & (s < b)]
            out.append(_at(pts, s, np.concatenate([[a], inner, [b]])))
    return out


def _length(pts: np.ndarray) -> np.ndarray:
    """Distance along a polyline at each of its points."""
    step = np.hypot(*np.diff(np.asarray(pts, dtype=np.float64)[:, :2], axis=0).T)
    return np.concatenate([[0.0], np.cumsum(step)])


def _at(pts: np.ndarray, s: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Points along a polyline at given distances, keeping every coordinate it has (x, y and z)."""
    return np.column_stack([np.interp(where, s, pts[:, k]) for k in range(pts.shape[1])])


def dash_runs(pts: np.ndarray, dash: float = DASH_M, gap: float = GAP_M,
              phase: float = 0.0) -> list[np.ndarray]:
    """A centre line cut into the painted runs of a broken line, each still following the ground.

    The pattern starts half a gap in, so a dash does not begin exactly at a junction, and every run keeps the
    polyline's own vertices as well as its two ends, so a dash on a bend stays on the bend.

    `phase` is how far into the pattern this piece starts. One lane line reaches the model as several pieces,
    cut where the photo stopped showing it, and without a phase every piece would begin its dashes afresh - a
    line of regular dashes with the rhythm broken at each join.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return []
    s = _length(pts)
    total = float(s[-1])
    period = dash + gap
    start = gap / 2 - (float(phase) % period)
    out = []
    while start < total:
        a, b = max(start, 0.0), min(start + dash, total)
        if b - a >= MIN_RUN_M:
            inner = s[(s > a) & (s < b)]
            out.append(_at(pts, s, np.concatenate([[a], inner, [b]])))
        start += period
    return out


def phase_of(entry: dict[str, Any]) -> float:
    """How far into the dash pattern a line piece starts: its distance along the line it was cut from."""
    return float(entry.get("from_m") or 0.0)


def ring_axis(ring: np.ndarray) -> tuple[np.ndarray, float] | None:
    """A zebra stripe's rectangle turned back into (its centre line along the road, the stripe's width).

    lanes.py and lane_detect.py both write a stripe as four corners going round it, the first two along one long
    edge and the last two back along the other, so the axis runs between the midpoints of the two short sides.
    """
    ring = np.asarray(ring, dtype=np.float64)
    if len(ring) >= 5 and np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    if len(ring) != 4:
        return None
    a, b, c, d = ring
    axis = np.array([(a + d) / 2, (b + c) / 2])
    width = float((np.linalg.norm(d - a) + np.linalg.norm(c - b)) / 2)
    if width <= 1e-6 or np.linalg.norm(axis[1] - axis[0]) <= 1e-6:
        return None
    return axis, width


def ribbon(pts: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray] | None:
    """A centre line widened into a strip of triangles: (vertices, faces).

    The strip is built in plan and keeps each point's own height, so it follows the camber and the slope of the
    road it is painted on. Corners are mitred by averaging the directions either side, which is right for the
    gentle bends a road marking makes and never folds back on them.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2 or width <= 0:
        return None
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])
    keep = np.concatenate([[True], np.hypot(*np.diff(pts[:, :2], axis=0).T) > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        return None
    seg = np.diff(pts[:, :2], axis=0)
    seg /= np.linalg.norm(seg, axis=1, keepdims=True)
    tang = np.vstack([seg[:1], (seg[:-1] + seg[1:]), seg[-1:]])
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-tang[:, 1], tang[:, 0]]) * (width / 2)
    left = pts.copy()
    right = pts.copy()
    left[:, :2] += normal
    right[:, :2] -= normal
    verts = np.vstack([left, right])
    n = len(pts)
    i = np.arange(n - 1)
    faces = np.vstack([np.column_stack([i, i + n, i + n + 1]),
                       np.column_stack([i, i + n + 1, i + 1])])
    return verts, faces


def surface(poly: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """A polygon, holes and all, as triangles: (vertices in plan, faces). An arrow or a symbol is a shape, not
    a ribbon, so it is triangulated as it is (a constrained Delaunay keeps its edges and its holes)."""
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return None
    tris = shapely.constrained_delaunay_triangles(poly)
    index: dict[tuple[float, float], int] = {}
    verts: list[tuple[float, float]] = []
    faces = []
    for t in getattr(tris, "geoms", [tris]):
        if t.geom_type != "Polygon":
            continue
        face = []
        for x, y in list(t.exterior.coords)[:3]:
            key = (round(float(x), 5), round(float(y), 5))
            if key not in index:
                index[key] = len(verts)
                verts.append(key)
            face.append(index[key])
        if len(set(face)) == 3:
            faces.append(face)
    if not faces:
        return None
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def outline(pts: np.ndarray, width: float) -> np.ndarray | None:
    """The closed ring around a ribbon, for the 2D plan and for DXF polylines."""
    built = ribbon(pts, width)
    if built is None:
        return None
    verts = built[0]
    n = len(verts) // 2
    ring = np.vstack([verts[:n], verts[n:][::-1]])
    return np.vstack([ring, ring[:1]])
