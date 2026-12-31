"""Kerbs moved out to the paint the photo shows, where the roads as drawn are narrower than it.

A carriageway is a line of OpenStreetMap widened, with one kerb radius for every corner (roads.py). A stop line, a
zebra or a lane line traced on the photo says where the road really reaches, and one that ends past the kerb would hang
over the pavement. For every such piece of paint, the furthest out first:

1. Corner. The smallest radius between roads.FILLET_M and FILLET_MAX_M that brings it onto the road, at that one corner.
2. Street. Else the stretch of street beside it is widened, on that side only and by no more than WIDEN_MAX_M, and
   narrows again over TAPER_M at both ends; with a wider corner too where neither is enough alone.
3. Neither. Paint further out than that is no reason to move a kerb: a lay-by, a bus bay, a street that is drawn wrong.
   Nothing changes there, and the street and the distance are reported.

A stop line or a crossing is moved to as a whole or not at all, a lane line wherever it leaves the road. Only paint
traced on the photo counts, none that is guessed. What is added is kept on the road it belongs to ("widened", polygons
in EPSG:2180), so whatever draws the roads through roads.carriageways has the same outline. It is worked out when a job
is loaded and never written to roads.json. A survey's own outlines (Lombardy) stay as they are.
"""

from __future__ import annotations

from typing import Any, Iterator, NamedTuple

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from ..i18n import tr
from . import lane_detect, markings
from . import roads as road_shapes

FILLET_MAX_M, FILLET_STEP_M = 8.0, 0.5
WIDEN_MAX_M, TAPER_M = 0.5, 5.0
STICKS_M = 0.02  # paint nearer to the road than this is on it
SPARE_M = 0.05  # the kerb runs this far past the paint: the models draw it as straight as that (cad.STRAIGHT_M)
REPORT_M = 0.05  # paint this far out that cannot be brought in is reported
CORNER_SHARE = 0.6  # a rounded corner adds no more than this share of its radius squared: more fills an island
LAP_M = 0.05  # and laps this far over the road, or rounding its points leaves slivers between the two
NEAR_M = 40.0  # as much of the roads is looked at about a piece of paint


def fitted(roads: list[dict[str, Any]], lanes: dict[str, Any] | None, land: dict[str, Any] | None = None
           ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(the roads, those by paint that sticks out with "widened" on them; the paint left off the road: {"street", "id",
    "distance_m"}, the furthest first)."""
    if not lanes or road_shapes.polygons_shape((land or {}).get("carriageways", [])).area > 0:
        return roads, []
    by_id = {r["id"]: r for r in roads if r.get("id") and road_shapes.engraved(r) and len(r.get("line", [])) >= 2}
    paint = [(x, by_id[x["road"]], shapes) for x, whole, shapes in _paint(lanes, by_id)
             if x.get("road") in by_id for shapes in ([shapes] if whole else [[s] for s in shapes])]
    if not paint:
        return roads, []
    fit = _Fit(roads)
    waiting = [(fit.out(shapes), n) for n, (_, _, shapes) in enumerate(paint)]
    left: dict[str, dict[str, Any]] = {}
    for far, n in sorted((w for w in waiting if w[0] > STICKS_M), key=lambda w: (-w[0], w[1])):
        x, road, shapes = paint[n]
        if fit.bring_in(shapes, road):
            continue
        far = fit.out(shapes)  # what was added for its neighbours may have helped
        if far > REPORT_M and far > left.get(x["id"], {"distance_m": 0.0})["distance_m"]:
            left[x["id"]] = {"street": _street_name(road, roads), "id": x["id"], "distance_m": round(far, 2)}
    out = [{**r, "widened": fit.added[r["id"]]} if r.get("id") in fit.added else r for r in roads]
    return out, sorted(left.values(), key=lambda q: -q["distance_m"])


def notes(off_road: list[dict[str, Any]]) -> list[str]:
    """The one issue that says which streets have paint past their kerbs, and how far; none when there is none."""
    far: dict[str, float] = {}
    for x in off_road:
        far[x["street"]] = max(far.get(x["street"], 0.0), x["distance_m"])
    named = [f"{street} ({m:.2f} m)" for street, m in sorted(far.items(), key=lambda q: -q[1])]
    return [tr("site.off_road", list=", ".join(named))] if named else []


def _street_name(road: dict[str, Any], roads: list[dict[str, Any]]) -> str:
    """A road's name; for one without, its id and the nearest street with one."""
    if road.get("name"):
        return str(road["name"])
    line = LineString(road["line"])
    named = [(line.distance(LineString(r["line"])), str(r["name"])) for r in roads
             if r.get("name") and len(r.get("line", [])) >= 2]
    return f"{road['id']} / {min(named)[1]}" if named else str(road["id"])


def _paint(lanes: dict[str, Any], by_id: dict[str, Any]) -> Iterator[tuple[dict[str, Any], bool, list[Polygon]]]:
    """(entry, whether it is moved to as a whole, its paint) for all that was traced on the photo."""
    def real(x: dict[str, Any]) -> bool:
        return bool(x.get("traced")) and not x.get("guessed")

    def polygon(ring: Any) -> Polygon:
        return Polygon(np.asarray(ring, dtype=np.float64)[:, :2]).buffer(0)

    for x in filter(real, lanes.get("lines", [])):
        line, stop = np.asarray(x["line"], dtype=np.float64)[:, :2], x.get("kind") == "stop_line"
        if x.get("shape"):
            shapes = [polygon(rings[0]) for rings in x["shape"]]
        elif len(line) >= 2:
            runs = markings.dash_runs_at(line, x["dashes"]) if x.get("dashes") else [line]
            width = markings.line_width(markings.kind_of(x), by_id.get(x.get("road", "")), x.get("sign"))
            shapes = [LineString(run).buffer(width / 2, cap_style="flat") for run in runs]
        else:
            continue
        yield x, stop, [s for s in shapes if not s.is_empty]
    for x in filter(real, lanes.get("crossings", [])):
        gone = set(x.get("filled", []))
        yield x, True, [polygon(r) for k, r in enumerate(x.get("stripes", [])) if k not in gone]


class _Fit:
    """The roads as drawn, and what has been added to them."""

    def __init__(self, roads: list[dict[str, Any]]):
        lines = [(LineString(line), w) for line, w in road_shapes._lines(roads, "road", False) if len(line) >= 2]
        self.shape = road_shapes.carriageways(roads)
        self.meet = road_shapes.junctions([g for g, _ in lines], [w for _, w in lines])
        self.added: dict[str, list[Any]] = {}
        self.streets = []
        for chain in lane_detect.chains([r for r in roads if road_shapes.engraved(r)]):
            pts = [np.asarray(r["line"], dtype=np.float64)[:, :2][::-1 if back else 1] for r, back in chain]
            line = LineString(np.vstack([pts[0], *(p[1:] for p in pts[1:])]))
            ends = [shapely.line_locate_point(line, shapely.points(p[-1])) for p in pts[:-1]]
            self.streets.append(_Street(line, np.array(ends), np.array([float(r["width_m"]) / 2 for r, _ in chain]),
                                        {r.get("id") for r, _ in chain}))

    def out(self, shapes: list[Any], shape: Any = None) -> float:
        """How far the paint reaches past the road."""
        shape = self.shape if shape is None else shape
        past = [s for s in shapes if not shape.covers(s)]
        points = [shapely.points(shapely.get_coordinates(s.difference(shape))) for s in past]
        return max((float(shapely.distance(p, shape).max(initial=0.0)) for p in points), default=0.0)

    def bring_in(self, shapes: list[Any], road: dict[str, Any]) -> bool:
        """Adds as little as brings the paint onto the road, if the limits allow it."""
        if self.out(shapes) <= STICKS_M:
            return True
        paint = shapely.union_all([s.buffer(SPARE_M, join_style="mitre") for s in shapes])
        about = shapely.box(*paint.buffer(NEAR_M).bounds)
        shape = self.shape.intersection(about)
        corners = [self._corner(shape, about, paint, r)
                   for r in np.arange(road_shapes.FILLET_M + FILLET_STEP_M, FILLET_MAX_M + 1e-9, FILLET_STEP_M)]
        for corner in corners:
            if corner and self.out([paint], shapely.union_all([shape, *corner])) <= STICKS_M:
                return self._add(corner, road)
        for corner in [[], *corners]:
            strips = self._widened(shapely.union_all([shape, *corner]), paint, road)
            if strips is not None:
                return self._add(corner + strips, road)
        return False

    def _corner(self, shape: Any, about: Any, paint: Any, radius: float) -> list[Any]:
        """What a kerb of this radius adds at the corners the paint sticks out of."""
        zone = [p.buffer(0.75 * w + 2 * radius, quad_segs=8) for p, w in self.meet if about.contains(p)]
        zone = shapely.union_all([z for z in zone if z.intersects(paint)])
        if zone.is_empty:
            return []
        closed = shape.buffer(radius, quad_segs=12).buffer(-radius, quad_segs=12).intersection(zone)
        past = paint.difference(shape)
        corners = [g for g in shapely.get_parts(closed.difference(shape)) if g.geom_type == "Polygon"
                   and g.intersection(past).area > 1e-4 and g.area <= CORNER_SHARE * radius ** 2]
        return [g.union(g.buffer(LAP_M, quad_segs=2).intersection(shape)) for g in corners]

    def _widened(self, shape: Any, paint: Any, road: dict[str, Any]) -> list[Any] | None:
        """The strips along the street, its own first, that bring what sticks out of `shape` onto the road; None when
        they would be too wide."""
        strips = []
        for part in shapely.get_parts(paint.difference(shape)):
            if self.out([part], shape) <= STICKS_M:
                continue
            points = shapely.points(shapely.get_coordinates(part))
            tried = []
            for street in self.streets:
                if street.line.distance(part) > street.halves.max() + WIDEN_MAX_M:
                    continue
                s = shapely.line_locate_point(street.line, points)
                far = float((shapely.distance(points, street.line) - street.half(s)).max())
                if far <= WIDEN_MAX_M + SPARE_M:
                    strip = street.strip(float(s.min()), float(s.max()), min(far, WIDEN_MAX_M), part)
                    if self.out([part], shapely.union_all([shape, strip])) <= SPARE_M:  # the paint itself is on it
                        tried.append((road["id"] not in street.ids, far, len(tried), strip))
            if not tried:
                return None
            strips.append(min(tried)[3])
        return strips

    def _add(self, shapes: list[Any], road: dict[str, Any]) -> bool:
        self.shape = shapely.union_all([self.shape, *shapes])
        for g in shapes:
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon":
                    self.added.setdefault(road["id"], []).append(
                        [np.round(np.asarray(r.coords), 3).tolist() for r in (p.exterior, *p.interiors)])
        return True


class _Street(NamedTuple):
    """Ways that go on as one street."""
    line: LineString
    ends: np.ndarray  # how far along it each way but the last ends
    halves: np.ndarray  # and half the width of each
    ids: set[Any]

    def half(self, s: np.ndarray) -> np.ndarray:
        return self.halves[np.searchsorted(self.ends, s)]

    def strip(self, s0: float, s1: float, by: float, part: Any) -> Any:
        """From the middle line to `by` past the kerb between two places along it, on the side `part` is on, and back
        to the kerb over TAPER_M at both ends."""
        line, end = self.line, self.line.length
        a, b = max(s0 - TAPER_M, 0.0), min(s1 + TAPER_M, end)
        turns = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(line)))
        s = np.unique(np.concatenate([np.linspace(a, b, max(int((b - a) / 0.5), 2) + 1), [s0, s1],
                                      turns[(turns > a) & (turns < b)]]))
        p, ahead, behind = (shapely.get_coordinates(shapely.line_interpolate_point(line, q))
                            for q in (s, np.minimum(s + 0.05, end), np.maximum(s - 0.05, 0.0)))
        d = (ahead - behind) / np.maximum(np.linalg.norm(ahead - behind, axis=1), 1e-9)[:, None]
        v = np.column_stack([-d[:, 1], d[:, 0]])
        middle = np.array(part.centroid.coords[0])
        k = int(np.argmin(np.linalg.norm(p - middle, axis=1)))
        side = 1.0 if (middle - p[k]) @ v[k] >= 0 else -1.0
        share = np.clip(1 - np.maximum(s0 - s, s - s1) / TAPER_M, 0, 1)
        edge = p + side * (self.half(s) + by * share)[:, None] * v
        return Polygon(np.vstack([p, edge[::-1]])).buffer(0)
