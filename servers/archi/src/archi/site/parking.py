"""Parking on the orthophoto: rows of bays (P-18, P-20) and the edges of parking strips (P-19), as a layer of their own.

Public data says where people park, not how the ground there is marked. OpenStreetMap has most car parks as areas
(amenity=parking: 357 of them in the 36 Polish towns this was built on) and, in one town of three, some bays one by one
(amenity=parking_space); BDOT10k has only the largest car parks, and no city was found that offers its bays as open
data. So the maps say where to look, and the photo says what is painted there:

- **Rows of bays** (bays.py) are read in the mapped car parks and, asking for more, on the ground beside the streets,
  where the maps often have none.
- **Bays with a blue ground** (blue_bays.py), the ones kept for the disabled, are read by that ground, beside the
  streets as well as in the car parks.
- **The edges of parking strips** (strips.py) are read along the streets.
- **A bay OpenStreetMap maps by itself** is drawn as mapped, and marked guessed, where no row was read: people map them
  to about 0.3 m, and most of the bays the photo cannot show (cars on them, pavers darker than the ground) are theirs.

What is read here is taken out of the lane lines (clear): the side of a bay is no lane line, and lane_trace, which
follows any thin paint along a street, brings a good many of them. So is all else it follows within a car park: there it
is hatching, the cross of a single bay, the solar panels on a roof over the cars or the cars themselves.

lanes.json holds the result under "parking", an entry for each row, strip or group of mapped bays, with its lines:
{"id", "sign", "source", "guessed", "bays", "lines": [{"line", "part": "side" | "along" | "tick" | "cross" | "edge",
"guessed", "dashes"}]}. A guessed line is one the photo hides (a car stands on it) or only the map has.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import polygonize, substring

from . import bays, strips
from . import geo as grids
from .turned import course_of, off, polygons

WORKERS = min(6, os.cpu_count() or 1)  # pieces of ground read at once: array arithmetic runs side by side
CLOSED = ("underground", "multi-storey", "rooftop", "garage", "garage_boxes", "carports", "sheds")  # no bays to see,
UNPAVED = ("unpaved", "ground", "dirt", "earth", "mud", "sand", "gravel", "fine_gravel", "pebblestone", "compacted",
           "grass", "woodchips")  # and nothing here to paint them on
BAYS_MIN = 2  # side by side in a row, or it is none

# where to look
AREA_MARGIN_M = 1.5  # a mapped car park is drawn to the nearest metre or so
AREA_MIN_M2 = 25.0
PIECES_FROM_M2 = 3000.0  # a large car park is read in pieces, so that each has its own directions,
PIECE_M, OVERLAP_M = 45.0, 8.0  # of this size, overlapping by a bay and a half
BESIDE_M = 14.0  # beside a street: this far from its centre line,
BESIDE_PIECE_M = 36.0  # in pieces of this length
BESIDE_MIN_M2 = 60.0
STREETS_NOT = ("motorway", "trunk")
LANES = 0.15  # a row there is lane lines where this share of it lies on a carriageway they run along,
FOOTPATH = 0.6  # and the slabs of a pavement where a mapped footpath follows it over this share of its length
ROOF_M = 0.3
ARROW_M = 0.15  # an arrow across the end of an aisle lies as far off the last bay as the next line would
HATCHED_M = 0.25  # what lies further than this inside a hatched area is no line of a bay or a strip, though its stripes
#                   may stand as evenly; its border may bound the last bay
BACK_M = 0.25  # the line two rows share is read this close to itself from both
MARK_AREA, MARK_BESIDE = 0.5, 1.0  # the least mark (bays.mark) of a row in a mapped car park, and beside a street

# bays from the map
MAPPED_OVER = 0.3  # a mapped bay under this share of a row read from the paint is that row's
MAPPED_M2 = (4.0, 80.0)  # a bay, up to one for a coach
SIDE_MIN_M = 1.2
SAME_M, SAME_DEG = 0.45, 15.0  # two sides this close and this parallel are one line
EDGE_M = 0.8  # a bay with a strip's edge along its side stands in that strip, where only the edge is painted

LINE_CLEAR_M = 0.35  # a lane line this near the lines read here over this share of its length is one of them
LINE_SHARE = 0.5
INSIDE_M, INSIDE_SHARE = 0.8, 0.5  # and so is one this far inside a car park, off its streets, over the second share


def areas_of(elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The car parks and the single bays OpenStreetMap maps, from Overpass elements: [{"id", "kind": "car_park" |
    "bay", "ring"}, with "holes" where it has any, and "for" where a bay is kept for someone (disabled, charging,
    ...)], in EPSG:2180."""
    out = []
    for e in elements:
        tags = e.get("tags", {})
        if tags.get("amenity") not in ("parking", "parking_space") or tags.get("parking") in CLOSED \
                or tags.get("surface") in UNPAVED:
            continue
        bay = tags["amenity"] == "parking_space"
        kept = tags.get("parking_space", "normal") if bay else "normal"
        shapes = _outlines(e)
        for k, (ring, *holes) in enumerate(shapes):
            out.append({"id": f"{e['type']}-{e['id']}" + (f"-{k}" if len(shapes) > 1 else ""),
                        "kind": "bay" if bay else "car_park", **({"for": kept} if kept != "normal" else {}),
                        "ring": ring, **({"holes": holes} if holes else {})})
    return out


def _outlines(element: dict[str, Any]) -> list[list[Any]]:
    """The areas of an Overpass way or multipolygon relation, each as its outer ring and the holes in it. The rings of
    a relation may come in several ways, joined at their ends."""
    def points(geometry: Any) -> list[list[float]]:
        if not geometry or not all(geometry):
            return []
        x, y = grids.to_2180(np.array([p["lat"] for p in geometry]), np.array([p["lon"] for p in geometry]))
        return np.round(np.column_stack([x, y]), 2).tolist()

    if element.get("type") == "way":
        ring = points(element.get("geometry"))
        return [[ring]] if len(ring) >= 4 else []
    rings: dict[str, list[Any]] = {"outer": [], "inner": []}
    for m in element.get("members", []):
        line = points(m.get("geometry"))
        if m.get("role") in rings and len(line) >= 2:
            rings[m["role"]].append(LineString(line))
    holes = list(polygonize(rings["inner"]))
    return [[np.asarray(p.exterior.coords).tolist(),
             *(np.asarray(h.exterior.coords).tolist() for h in holes if p.contains(h.representative_point()))]
            for p in polygonize(rings["outer"])]


# --------------------------------------------------------------------------------------------- where to look


def _shape(ring: Any, holes: Any = ()) -> Any:
    return shapely.make_valid(Polygon(ring, holes))


def _line(x: dict[str, Any]) -> LineString:
    return LineString(np.asarray(x["line"], dtype=np.float64)[:, :2])


def _tiles(shape: Any) -> list[Any]:
    """A large shape in overlapping pieces."""
    if shape.area <= PIECES_FROM_M2:
        return polygons(shape, AREA_MIN_M2)
    x0, y0, x1, y1 = shape.bounds
    nx, ny = max(1, round((x1 - x0) / PIECE_M)), max(1, round((y1 - y0) / PIECE_M))
    out = []
    for i in range(nx):
        for j in range(ny):
            tile = box(x0 + (x1 - x0) * i / nx - OVERLAP_M, y0 + (y1 - y0) * j / ny - OVERLAP_M,
                       x0 + (x1 - x0) * (i + 1) / nx + OVERLAP_M, y0 + (y1 - y0) * (j + 1) / ny + OVERLAP_M)
            out += polygons(shape.intersection(tile), AREA_MIN_M2)
    return out


def _car_parks(mapped: list[dict[str, Any]], land: dict[str, Any] | None) -> list[tuple[str, Any]]:
    """The car parks the maps have: OpenStreetMap's, and those of BDOT10k (street_land.json) it lacks."""
    out = [(a["id"], _shape(a["ring"], a.get("holes", ()))) for a in mapped if a["kind"] == "car_park"]
    known = shapely.union_all([s for _, s in out]).buffer(AREA_MARGIN_M)
    for k, rings in enumerate((land or {}).get("parking", [])):
        if len(rings[0]) >= 4:
            rest = _shape(rings[0], rings[1:]).difference(known)
            if rest.area >= AREA_MIN_M2:
                out.append((f"bdot-{k}", rest))
    return out


def _beside(roads: list[dict[str, Any]], ground: Any) -> list[tuple[Any, float]]:
    """The ground beside the streets, in pieces: [(the piece, the street's course there)]. Each is looked at once,
    from the wider street."""
    out, done = [], []
    streets = [r for r in roads if r.get("level", "road") == "road" and not r.get("brunnel")
               and r.get("kind") not in STREETS_NOT and len(r.get("line", [])) >= 2]
    for r in sorted(streets, key=lambda r: -float(r["width_m"])):
        line = _line(r)
        if line.length < 8.0:
            continue
        near = shapely.union_all([d for d in done if d.distance(line) < 2 * BESIDE_M])
        n = max(1, round(line.length / BESIDE_PIECE_M))
        for k in range(n):
            part = substring(line, line.length * k / n, line.length * (k + 1) / n)
            shape = part.buffer(BESIDE_M, cap_style="flat").intersection(ground).difference(near)
            course = course_of(part.coords[0], part.coords[-1])
            out += [(p, course) for p in polygons(shape, BESIDE_MIN_M2)]
        done.append(line.buffer(BESIDE_M - 4.0, cap_style="flat"))
    return out


def _not_bays(row: bays.Row, roads: list[dict[str, Any]], lines: list[LineString], tree: STRtree) -> bool:
    """Is a row found beside a street the street's lanes, or the joints between the slabs of its pavement?"""
    hull = row.hull()
    mids = row.lines().mean(axis=1)
    length, along = float(np.hypot(*(mids[-1] - mids[0]))), 0.0
    for k in tree.query(hull.buffer(15.0)):
        road, line = roads[int(k)], lines[int(k)]
        if road.get("level") == "path":
            inside = line.intersection(hull.buffer(0.5))
            pieces = [g for g in getattr(inside, "geoms", [inside]) if g.geom_type == "LineString" and g.length > 1.0]
            along += sum(g.length for g in pieces if off(course_of(g.coords[0], g.coords[-1]), row.course) < 25.0)
        elif road.get("level", "road") == "road":
            if line.buffer(float(road["width_m"]) / 2).intersection(hull).area >= LANES * hull.area:
                s = line.project(hull.centroid)
                a, b = (line.interpolate(min(max(s + e, 0.0), line.length)).coords[0] for e in (-2.0, 2.0))
                if off(course_of(a, b), row.frame.deg) < bays.ACROSS_DEG:
                    return True
    return along >= FOOTPATH * length


# --------------------------------------------------------------------------------------------- what was read


def lines_in(parts: list[tuple[np.ndarray, str, bool]], frame: Any) -> list[dict[str, Any]]:
    """Lines for an entry, cut off where the photo ends."""
    out = []
    for pts, part, guessed in parts:
        inside = LineString(pts).intersection(frame)
        for g in getattr(inside, "geoms", [inside]):
            if g.geom_type == "LineString" and g.length > 0.1:
                out.append({"line": np.round(np.asarray(g.coords), 3).tolist(), "part": part, "guessed": guessed})
    return out


def _row_entry(row: bays.Row, where: str | None, frame: Any, hatched: Any = Polygon(), blue: Any = Polygon()
               ) -> dict[str, Any] | None:
    """A row of bays as an entry of lanes.json. Left out are the lines that would stand on plainly bare ground, or
    for the most part in a hatched area, and any that is alone between two of those: one line bounds no bay. So is what
    it has within the `blue` bays: they are read by themselves (blue_bays.py), and are seldom as wide as the others."""
    x, y = row.x, row.y(row.x)
    known = [state != "open" and LineString(line).intersection(hatched).length <= row.length / 2
             for state, line in zip(row.state, row.lines())]
    runs: list[list[int]] = []  # of lines with a bay between each and the next: first and last
    for k in range(len(x) - 1):
        if known[k] and known[k + 1]:
            if runs and runs[-1][1] == k:
                runs[-1][1] = k + 1
            else:
                runs.append([k, k + 1])
    world = row.frame.world
    mids = world((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1] + row.a + row.b) / 2)
    theirs = shapely.contains_xy(blue, mids[:, 0], mids[:, 1])
    count = sum(not theirs[k] for a, b in runs for k in range(a, b))
    if max((b - a for a, b in runs), default=0) < BAYS_MIN or not count:
        return None
    parts: list[tuple[np.ndarray, str, bool]] = []
    for k in [k for a, b in runs for k in range(a, b + 1)]:
        if LineString(row.lines()[k]).intersection(blue).length > row.length / 2:
            continue
        state = row.state[k]
        ends = y[k] + np.array([row.a - row.low, row.a, row.b, row.b + row.high])
        at = world(np.full(4, x[k]), ends)
        if state == "hidden":
            parts.append((at[[0, 3]], "side", True))
        else:
            parts += [(at[[i, i + 1]], "side", i != 1) for i in range(3) if ends[i + 1] - ends[i] > 0.1]
        for t in row.ticks:
            s = np.array([-bays.TICK_M, bays.TICK_M]) / np.hypot(1.0, row.slope)
            parts.append((world(x[k] + s, y[k] + row.slope * s + t), "tick", state == "hidden"))
    parts += [(world(x[[a, b]], y[[a, b]] + t), "along", False) for t in row.along for a, b in runs]
    crossed = [c for c in row.crossed if not theirs[c[0]]]
    for k, lo, hi in crossed:
        parts += [(world(x[[k, k + 1]], y[[k, k + 1]] + np.array(e)), "cross", False) for e in ((lo, hi), (hi, lo))]
    lines = lines_in(parts, frame.difference(hatched))
    if not lines:
        return None
    middle = row.lines().reshape(-1, 2).mean(axis=0)
    return {"id": f"bays-{middle[0]:.0f}-{middle[1]:.0f}", "sign": "P-18", "source": "orthophoto", "guessed": False,
            "bays": count, "apart_m": round(row.apart, 2),
            "length_m": round(row.length + row.low + row.high, 2),
            **({"reserved": len(crossed)} if crossed else {}), **({"car_park": where} if where else {}),
            "mark": round(bays.mark(row), 1), "lines": lines}


def _once_along(rows: list[dict[str, Any]]) -> None:
    """The line between two rows that stand back to back is read with both of them, and drawn with the first."""
    drawn: list[Any] = []
    for row in rows:
        kept = []
        for x in row["lines"]:
            if x["part"] != "along":
                kept.append(x)
                continue
            line = LineString(x["line"])
            rest = line.difference(shapely.union_all([d.buffer(BACK_M) for d in drawn])) if drawn else line
            kept += [{**x, "line": np.round(np.asarray(g.coords), 3).tolist()} for g in getattr(rest, "geoms", [rest])
                     if g.geom_type == "LineString" and g.length >= SIDE_MIN_M]
            drawn.append(line)
        row["lines"] = kept


def _strip_entry(edge: dict[str, Any], hatched: Any = Polygon()) -> dict[str, Any] | None:
    """The edge of a parking strip as an entry: its dashes the photo shows, and those it hides. Of the dashes in a
    hatched area nothing is left, nor of an edge that has too few others."""
    line, half = LineString(edge["line"]), strips.DASH_M / 2
    dashes = [(w, seen) for w, seen in edge["dashes"] if not hatched.contains(line.interpolate(w))]
    if sum(seen for _, seen in dashes) < strips.DASHES:
        return None
    if len(dashes) < len(edge["dashes"]):
        start = max(0.0, dashes[0][0] - half)
        line = substring(line, start, min(line.length, dashes[-1][0] + half))
        dashes = [(w - start, seen) for w, seen in dashes]
    pts = np.round(np.asarray(line.coords), 3).tolist()
    lines = []
    for shown in (True, False):
        runs = [[round(max(0.0, w - half), 2), round(min(line.length, w + half), 2)]
                for w, seen in dashes if seen == shown]
        if runs:
            lines.append({"line": pts, "part": "edge", "guessed": not shown, "dashes": runs})
    middle = line.interpolate(0.5, normalized=True)
    return {"id": f"strip-{middle.x:.0f}-{middle.y:.0f}", "sign": "P-19", "source": "orthophoto", "guessed": False,
            "length_m": round(line.length, 1), "lines": lines}


# --------------------------------------------------------------------------------------------- bays from the map


def _sides(shape: Any) -> list[np.ndarray]:
    c = np.asarray(shape.simplify(0.25).exterior.coords)[:, :2]
    return [np.array([a, b]) for a, b in zip(c[:-1], c[1:]) if np.hypot(*(b - a)) >= SIDE_MIN_M]


def one_line(a: np.ndarray, b: np.ndarray) -> bool:
    """Do two sides lie on one another, over half of the shorter one or more?"""
    if off(course_of(*a), course_of(*b)) > SAME_DEG:
        return False
    if np.hypot(*(a[1] - a[0])) > np.hypot(*(b[1] - b[0])):
        a, b = b, a
    short = LineString(a)
    return short.intersection(LineString(b).buffer(SAME_M)).length >= 0.5 * short.length


def from_map(mapped: list[dict[str, Any]], frame: Any, rows: Any = Polygon(), edges: Any = LineString()
             ) -> list[dict[str, Any]]:
    """The bays OpenStreetMap maps one by one, where no row was read (`rows`: the ground of those that were) and no
    strip's edge (`edges`) runs along them: an entry for each group that stands side by side, all of it guessed.

    A mapped bay is a closed ring, but its open end is not painted. So of bays in a group only the sides they share
    are drawn, and those parallel to them at the group's ends; of a bay that stands alone, usually one kept for
    someone, the whole ring."""
    found = []
    for a in mapped:
        shape = _shape(a["ring"]) if a["kind"] == "bay" else None
        if shape is None or shape.geom_type != "Polygon" or not MAPPED_M2[0] <= shape.area <= MAPPED_M2[1]:
            continue
        if shape.intersection(rows).area >= MAPPED_OVER * shape.area or not shape.intersects(frame):
            continue
        if shape.exterior.intersection(edges.buffer(EDGE_M)).length >= 2.0:
            continue
        found.append((a, _sides(shape)))
    sides = [(n, s) for n, (_, own) in enumerate(found) for s in own]
    if not sides:
        return []
    tree = STRtree([LineString(s) for _, s in sides])
    group = list(range(len(found)))

    def root(n: int) -> int:
        while group[n] != n:
            n = group[n]
        return n

    shared: dict[int, list[np.ndarray]] = {}
    for n, s in sides:
        for k in tree.query(LineString(s).buffer(SAME_M)):
            m, other = sides[int(k)]
            if m != n and one_line(s, other):
                shared.setdefault(n, []).append(s)
                group[root(n)] = root(m)
                break
    out = []
    for r in sorted({root(n) for n in range(len(found))}):
        members = [n for n in range(len(found)) if root(n) == r]
        drawn: list[np.ndarray] = []
        for n in members:
            own = shared.get(n)
            if own:
                main = course_of(*max(own, key=lambda s: np.hypot(*(s[1] - s[0]))))
                own = own + [s for s in found[n][1] if off(course_of(*s), main) <= SAME_DEG]
            for s in own or found[n][1]:
                if not any(one_line(s, d) for d in drawn):
                    drawn.append(s)
        lines = lines_in([(s, "side", True) for s in drawn], frame)
        if lines:
            kept = sorted({found[n][0]["for"] for n in members if "for" in found[n][0]})
            out.append({"id": f"bays-osm-{found[members[0]][0]['id']}", "sign": "P-18", "source": "osm",
                        "guessed": True, "bays": len(members), **({"for": kept} if kept else {}), "lines": lines})
    return out


# --------------------------------------------------------------------------------------------- the whole site


def read(photo: Any, roads: list[dict[str, Any]], buildings: list[dict[str, Any]], mapped: list[dict[str, Any]],
         land: dict[str, Any] | None = None, painted: list[dict[str, Any]] | None = None,
         hatching: list[dict[str, Any]] | None = None, blue: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The parking of a site, as entries of lanes.json. `mapped` is areas_of's list, `land` the job's
    street_land.json, `painted` the arrows and `hatching` the hatched areas read before (arrows.find, hatched.find),
    which are no lines of bays; `blue` what was read of the blue bays (blue_bays.read), which belong here too."""
    frame = box(photo.e0, photo.n0, photo.e1, photo.n1)
    roofs = shapely.union_all([_shape(b["footprint"]).buffer(ROOF_M) for b in buildings if len(b["footprint"]) >= 3])
    marks = [MultiPoint(a["outline"]).convex_hull.buffer(ARROW_M) for a in painted or [] if a.get("outline")]
    ground = shapely.union_all([frame]).difference(shapely.union_all([roofs, *photo.coarse, *marks]))
    jobs: list[tuple[Any, Any, float, float | None]] = []
    places = []
    for where, shape in _car_parks(mapped, land):
        whole = shape.buffer(AREA_MARGIN_M).intersection(ground)
        places.append((where, whole))
        jobs += [(p, whole, MARK_AREA, None) for p in _tiles(whole)]
    beyond = ground.difference(shapely.union_all([w for _, w in places]))
    jobs += [(p, p.buffer(10.0).intersection(beyond), MARK_BESIDE, course) for p, course in _beside(roads, beyond)]
    jobs.sort(key=lambda j: -j[0].area)
    ways = [r for r in roads if len(r.get("line", [])) >= 2 and r.get("brunnel") != "tunnel"]
    lines = [_line(r) for r in ways]
    tree = STRtree(lines)

    def read_rows(job: tuple[Any, Any, float, float | None]) -> list[bays.Row]:
        found = bays.rows_of(photo, *job)
        return found if job[3] is None else [r for r in found if not _not_bays(r, ways, lines, tree)]

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [r for got in pool.map(read_rows, jobs) for r in got]
        edges = strips.find(photo, roads, roofs, frame, pool.map)
    rows = bays.once(rows, lambda r: r.worth)
    hatched = shapely.union_all([Polygon(rings[0], rings[1:]).buffer(-HATCHED_M) for a in hatching or []
                                 for rings in a["outline"]])
    blue = blue or {"parking": [], "coloured": []}
    painted_blue = shapely.union_all([Polygon(rings[0], rings[1:]) for g in blue["coloured"] for rings in g["outline"]])
    out = []
    for r in rows:
        middle = Point(r.lines().reshape(-1, 2).mean(axis=0))
        entry = _row_entry(r, next((w for w, s in places if s.intersects(middle)), None), frame, hatched,
                           painted_blue.buffer(-HATCHED_M))
        if entry is not None:
            out.append(entry)
    _once_along(out)
    out += [s for s in (_strip_entry(e, hatched) for e in edges) if s is not None]
    drawn = [np.array(x["line"]) for p in out for x in p["lines"] if x["part"] in ("side", "along")]
    out += [{**p, "lines": [x for x in p["lines"] if x["part"] == "cross"  # the row beside them has their sides too
                            or not any(one_line(np.array(x["line"]), d) for d in drawn)]} for p in blue["parking"]]
    out += from_map(mapped, frame, shapely.union_all([r.hull() for r in rows] + [painted_blue]),
                    shapely.union_all([LineString(e["line"]) for e in edges]))
    return out


def clear(traced: list[dict[str, Any]], parking: list[dict[str, Any]], mapped: list[dict[str, Any]] | None = None,
          roads: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The traced lane lines without those that are lines of parking: the ones read here, and all within the car parks
    OpenStreetMap maps (`mapped`), save on a street that crosses one. BDOT10k's car parks do not count for that: they
    reach out over the streets beside them."""
    near = shapely.union_all([LineString(x["line"]) for p in parking for x in p["lines"]]).buffer(LINE_CLEAR_M)
    inside = [_shape(a["ring"], a.get("holes", ())).buffer(-INSIDE_M) for a in mapped or [] if a["kind"] == "car_park"]
    streets = [_line(r).buffer(float(r["width_m"]) / 2, cap_style="flat") for r in roads or []
               if r.get("level", "road") == "road" and r.get("kind") != "service"]
    inside = shapely.union_all(inside).difference(shapely.union_all(streets))
    shapely.prepare([near, inside])
    return [t for t, g in ((t, _line(t)) for t in traced) if g.intersection(near).length < LINE_SHARE * g.length
            and g.intersection(inside).length < INSIDE_SHARE * g.length]


def _ground_of(entry: dict[str, Any]) -> Any:
    return MultiPoint(np.vstack([np.asarray(x["line"])[:, :2] for x in entry["lines"]])).convex_hull.buffer(0.3)


def merge(old: dict[str, Any] | None, parking: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Entries a person edited ("edited": true) stay; what was read anew on their ground gives way to them."""
    kept = [p for p in (old or {}).get("parking", []) if p.get("edited")]
    if not kept:
        return parking
    ids, own = {p["id"] for p in kept}, [_ground_of(p) for p in kept if p.get("lines")]
    out = []
    for p in parking:
        here = _ground_of(p)
        if p["id"] not in ids and not any(here.intersection(o).area > bays.OVER * min(here.area, o.area) for o in own):
            out.append(p)
    return kept + out
