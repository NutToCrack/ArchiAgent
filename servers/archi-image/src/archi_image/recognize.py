"""What a floor plan is made of, read from its lines: walls, openings, rooms, stairs and grid axes.

Plain code, no model. A plan is drawn to conventions that have not changed in a century, and those conventions
are measurable: a wall is a pair of parallel heavy strokes six to sixty centimetres apart, a door is a gap with
a quarter-circle hinged on one jamb, a window is a gap bridged by thin lines, a room is a closed region of the
wall graph with its name written inside, a stair is a run of evenly spaced treads. None of that needs a neural
network; it needs the scale, which `sheets.py` works out, and thresholds in real metres rather than pixels.

Everything here reports how it knows. A thickness measured between two strokes is measured; a wall height is
never in a plan at all and must come from a section or from the architect, so nothing here invents one. The
caller writes the guesses into the model and the report; this module only says which values it did not find.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from .dxfread import Entity

# --- what a drawing may hold, in real metres ---------------------------------------------------------------
MIN_SEGMENT_M = 0.25  # shorter than this is a tick, a hatch stroke or a symbol, not a wall face
WALL_THICKNESS_M = (0.06, 0.60)  # a glazed partition to a cellar wall of a tenement
BEARING_M = 0.24  # at or above this a wall is load-bearing, below it a partition
MIN_OVERLAP_M = 0.5  # two strokes must run alongside each other at least this far to be one wall
PARALLEL_DEG = 2.5
SNAP_M = 0.35  # wall axes closer than this at their ends are one corner
OPENING_M = (0.55, 4.0)  # a door to a shopfront
DOOR_RADIUS_M = (0.55, 1.5)  # the leaf's swing
MIN_ROOM_M2 = 1.2
TREAD_M = (0.22, 0.38)
STEP_WIDTH_M = (0.7, 2.0)
AXIS_CIRCLE_M = (0.2, 1.2)
THIN_PEN_MM = 0.2  # a stroke drawn this thin is a grid axis, a dimension, a hatch or a window bar, never a wall



@dataclass
class Wall:
    axis: np.ndarray  # (2, 2): the two ends of the wall's centre line, in metres
    thickness_m: float
    bearing: bool
    faces: tuple[int, int] = (-1, -1)  # which strokes it was read from

    @property
    def length_m(self) -> float:
        return float(np.hypot(*(self.axis[1] - self.axis[0])))

    def as_dict(self) -> dict[str, Any]:
        return {"axis": [[round(float(v), 3) for v in p] for p in self.axis],
                "thickness_m": round(self.thickness_m, 3), "bearing": self.bearing,
                "length_m": round(self.length_m, 3)}


@dataclass
class Opening:
    wall: int
    kind: str  # door | window | opening
    at_m: float  # from the wall axis's first end
    width_m: float
    swing: str = ""  # left | right, for a door whose arc was read
    guessed: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"wall": self.wall, "kind": self.kind, "at_m": round(self.at_m, 3),
                "width_m": round(self.width_m, 3), "swing": self.swing, "guessed": self.guessed}


@dataclass
class Room:
    outline: np.ndarray
    area_m2: float
    name: str = ""
    label_area_m2: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"outline": [[round(float(v), 3) for v in p] for p in self.outline],
                "area_m2": round(self.area_m2, 2), "name": self.name,
                "label_area_m2": self.label_area_m2}


@dataclass
class Recognized:
    walls: list[Wall]
    openings: list[Opening]
    rooms: list[Room]
    stairs: list[dict[str, Any]]
    axes: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"walls": [w.as_dict() for w in self.walls], "openings": [o.as_dict() for o in self.openings],
                "rooms": [r.as_dict() for r in self.rooms], "stairs": self.stairs, "axes": self.axes,
                "notes": self.notes}

    @property
    def counts(self) -> dict[str, int]:
        return {"walls": len(self.walls), "openings": len(self.openings), "rooms": len(self.rooms),
                "stairs": len(self.stairs), "axes": len(self.axes),
                "doors": sum(1 for o in self.openings if o.kind == "door"),
                "windows": sum(1 for o in self.openings if o.kind == "window"),
                "named_rooms": sum(1 for r in self.rooms if r.name)}


# --- segments ----------------------------------------------------------------------------------------------


@dataclass
class Segment:
    """One straight stroke in metres, with the pen it was drawn with."""

    a: np.ndarray
    b: np.ndarray
    weight_mm: float
    layer: str

    @property
    def length(self) -> float:
        return float(np.hypot(*(self.b - self.a)))

    @property
    def angle(self) -> float:
        """Direction in degrees, folded to 0-180: a stroke has no front and back."""
        return math.degrees(math.atan2(*(self.b - self.a)[::-1])) % 180.0

    @property
    def unit(self) -> np.ndarray:
        d = self.b - self.a
        n = np.hypot(*d)
        return d / n if n else np.array([1.0, 0.0])


def segments(entities: Iterable[Entity], to_m: float) -> list[Segment]:
    """Every straight stroke of the drawing, in metres, long enough to mean something."""
    out: list[Segment] = []
    for e in entities:
        if e.kind != "line" or len(e.points) < 2:
            continue
        pts = np.asarray(e.points, dtype=float) * to_m
        ring = np.vstack([pts, pts[:1]]) if e.closed and len(pts) > 2 else pts
        for a, b in zip(ring[:-1], ring[1:]):
            seg = Segment(a, b, e.weight_mm, e.layer)
            if seg.length >= MIN_SEGMENT_M:
                out.append(seg)
    return out


def _angle_gap(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _overlap(one: Segment, other: Segment) -> tuple[float, float, float]:
    """How far two parallel strokes run alongside each other: (overlap, start, end) along `one`."""
    u = one.unit
    t0, t1 = 0.0, one.length
    s0 = float(np.dot(other.a - one.a, u))
    s1 = float(np.dot(other.b - one.a, u))
    lo, hi = min(s0, s1), max(s0, s1)
    start, end = max(t0, lo), min(t1, hi)
    return max(0.0, end - start), start, end


def _distance(one: Segment, other: Segment) -> float:
    """Perpendicular distance between two parallel strokes, at the middle of their overlap."""
    n = np.array([-one.unit[1], one.unit[0]])
    return abs(float(np.dot(other.a - one.a, n)) + float(np.dot(other.b - one.a, n))) / 2.0


# --- walls -------------------------------------------------------------------------------------------------


def wall_candidates(segs: Sequence[Segment], ignore: set[int]) -> list[int]:
    """The strokes a wall may be drawn with: not already spoken for, and not drawn with a thin pen.

    Pen weight is the drawing's own statement about what a line is. Where the vectorizer could not tell (weight
    0) the stroke stays a candidate, because refusing it would lose the wall.
    """
    return [i for i, seg in enumerate(segs)
            if i not in ignore and not (0.0 < seg.weight_mm < THIN_PEN_MM)]


def walls(segs: Sequence[Segment], only: Sequence[int] | None = None) -> tuple[list[Wall], set[int]]:
    """Wall axes from pairs of parallel strokes, and which strokes they used.

    Greedy and deterministic: the closest pair that still has room becomes a wall, so a wall drawn with a face
    shared between two rooms is not counted twice. A stroke that pairs with nothing stays a stroke — it may be
    a line of a stair, a kerb on a site plan or a drawing frame, and guessing would cost more than it saves.
    """
    order = sorted(range(len(segs)) if only is None else list(only), key=lambda i: -segs[i].length)
    pairs: list[tuple[float, float, int, int, float, float]] = []
    for ii, i in enumerate(order):
        for j in order[ii + 1:]:
            one, other = segs[i], segs[j]
            if _angle_gap(one.angle, other.angle) > PARALLEL_DEG:
                continue
            gap = _distance(one, other)
            if not WALL_THICKNESS_M[0] <= gap <= WALL_THICKNESS_M[1]:
                continue
            over, start, end = _overlap(one, other)
            if over < MIN_OVERLAP_M:
                continue
            pairs.append((gap, -over, i, j, start, end))
    pairs.sort()
    used: set[int] = set()
    out: list[Wall] = []
    for gap, neg_over, i, j, start, end in pairs:
        if i in used or j in used:
            continue
        one = segs[i]
        n = np.array([-one.unit[1], one.unit[0]])
        side = np.dot(segs[j].a - one.a, n)
        off = n * (gap / 2.0) * (1.0 if side > 0 else -1.0)
        axis = np.array([one.a + one.unit * start + off, one.a + one.unit * end + off])
        out.append(Wall(axis, gap, gap >= BEARING_M, (i, j)))
        used |= {i, j}
    return merge_collinear(out), used


def merge_collinear(items: list[Wall]) -> list[Wall]:
    """Two axes in one line that touch are one wall: a plan draws a wall in as many strokes as it likes."""
    out: list[Wall] = []
    for wall in sorted(items, key=lambda w: -w.length_m):
        joined = False
        for kept in out:
            if abs(kept.thickness_m - wall.thickness_m) > 0.03:
                continue
            k = Segment(kept.axis[0], kept.axis[1], 0.0, "")
            w = Segment(wall.axis[0], wall.axis[1], 0.0, "")
            if _angle_gap(k.angle, w.angle) > PARALLEL_DEG or _distance(k, w) > 0.03:
                continue
            u = k.unit
            ts = [0.0, k.length, float(np.dot(wall.axis[0] - kept.axis[0], u)),
                  float(np.dot(wall.axis[1] - kept.axis[0], u))]
            lo, hi = min(ts), max(ts)
            if lo > k.length + SNAP_M or hi < -SNAP_M:  # same line, but far apart: two walls
                continue
            kept.axis = np.array([kept.axis[0] + u * lo, kept.axis[0] + u * hi])
            joined = True
            break
        if not joined:
            out.append(wall)
    return out


# --- openings ----------------------------------------------------------------------------------------------


def openings(walls_in: Sequence[Wall], segs: Sequence[Segment], arcs: Sequence[Entity],
             to_m: float) -> list[Opening]:
    """Gaps in a wall, and what the drawing says they are.

    A gap is found on the wall's own faces: where both faces stop and start again, the wall is open. What kind
    of opening it is comes from what was drawn in the gap — a swing arc is a door, thin lines across are a
    window, nothing is an opening and stays one.
    """
    out: list[Opening] = []
    for index, wall in enumerate(walls_in):
        u = Segment(wall.axis[0], wall.axis[1], 0.0, "").unit
        n = np.array([-u[1], u[0]])
        covered: list[tuple[float, float]] = []
        for seg in segs:
            if 0.0 < seg.weight_mm < THIN_PEN_MM:  # the bars of a window lie in the wall and close no gap
                continue
            if _angle_gap(Segment(wall.axis[0], wall.axis[1], 0.0, "").angle, seg.angle) > PARALLEL_DEG:
                continue
            off = abs(float(np.dot(seg.a - wall.axis[0], n)))
            if abs(off - wall.thickness_m / 2) > 0.03:  # a face of this wall, not something inside it
                continue
            t0 = float(np.dot(seg.a - wall.axis[0], u))
            t1 = float(np.dot(seg.b - wall.axis[0], u))
            covered.append((min(t0, t1), max(t0, t1)))
        for start, end in _gaps(covered, wall.length_m):
            width = end - start
            if not OPENING_M[0] <= width <= OPENING_M[1]:
                continue
            middle = wall.axis[0] + u * (start + width / 2)
            kind, swing = _opening_kind(middle, width, wall, u, n, segs, arcs, to_m)
            guessed = [] if kind != "opening" else ["kind"]
            out.append(Opening(index, kind, start + width / 2, width, swing, guessed))
    return out


def _gaps(covered: list[tuple[float, float]], length: float) -> list[tuple[float, float]]:
    """The stretches of a wall that no face covers."""
    if not covered:
        return []
    spans = sorted(covered)
    merged: list[list[float]] = [list(spans[0])]
    for lo, hi in spans[1:]:
        if lo <= merged[-1][1] + 0.02:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out = []
    for one, other in zip(merged[:-1], merged[1:]):
        out.append((one[1], other[0]))
    return [(max(0.0, a), min(length, b)) for a, b in out if b > a]


def _opening_kind(middle: np.ndarray, width: float, wall: Wall, u: np.ndarray, n: np.ndarray,
                  segs: Sequence[Segment], arcs: Sequence[Entity], to_m: float) -> tuple[str, str]:
    for arc in arcs:
        centre = np.array(arc.centre, dtype=float) * to_m
        radius = arc.radius * to_m
        if not DOOR_RADIUS_M[0] <= radius <= DOOR_RADIUS_M[1]:
            continue
        along = float(np.dot(centre - middle, u))
        across = float(np.dot(centre - middle, n))
        if abs(along) > width / 2 + 0.25 or abs(across) > wall.thickness_m / 2 + 0.25:
            continue
        # the hinge is the arc's centre, so the leaf swings away from the jamb it sits on
        side = "left" if along < 0 else "right"
        return "door", side
    for seg in segs:  # a window is drawn as thin lines bridging the gap, along the wall
        if seg.weight_mm and seg.weight_mm > 0.3:
            continue
        along = float(np.dot((seg.a + seg.b) / 2 - middle, u))
        across = float(np.dot((seg.a + seg.b) / 2 - middle, n))
        if abs(along) < width / 2 and abs(across) <= wall.thickness_m / 2 + 0.02 and seg.length <= width + 0.1:
            return "window", ""
    return "opening", ""


# --- rooms -------------------------------------------------------------------------------------------------


def rooms(walls_in: Sequence[Wall], labels: Sequence[Entity], to_m: float) -> list[Room]:
    """Closed regions of the wall graph, named by the label inside them.

    The axes are snapped together at their ends first: a plan's lines meet by eye, not by coordinates, and a
    region that leaks through a corner gap is not a room.
    """
    if not walls_in:
        return []
    lines = [LineString(_extend(w.axis, SNAP_M)) for w in walls_in]
    graph = unary_union(MultiLineString(lines))
    # the room an architect measures is the clear one, between the wall faces, which is also what a printed
    # area on the drawing states; the axes only say where the regions are
    bodies = unary_union([LineString(w.axis).buffer(w.thickness_m / 2, cap_style=2, join_style=2)
                          for w in walls_in])
    out: list[Room] = []
    for face in polygonize(graph):
        clear = face.difference(bodies)
        if clear.is_empty:
            continue
        parts = list(getattr(clear, "geoms", [clear]))
        biggest = max(parts, key=lambda g: g.area)
        if biggest.area < MIN_ROOM_M2:
            continue
        outline = np.array(biggest.exterior.coords)[:-1]
        room = Room(outline, float(biggest.area))
        _name_room(room, biggest, labels, to_m)
        out.append(room)
    return out


def _extend(axis: np.ndarray, by: float) -> np.ndarray:
    """An axis run on a little at both ends, so corners that miss by a line's width still close.

    Lengthening is safer than pulling the ends together: two axes that cross already node where they cross,
    and moving an end to meet its neighbour can pull it off the wall it belongs to.
    """
    u = axis[1] - axis[0]
    n = np.hypot(*u)
    if n <= 0:
        return axis
    u = u / n
    return np.array([axis[0] - u * by, axis[1] + u * by])


AREA_UNITS = ("m2", "m²", "m^2")


def _name_room(room: Room, face: Any, labels: Sequence[Entity], to_m: float) -> None:
    inside = [t for t in labels if face.contains(Point(np.array(t.points[0], dtype=float) * to_m))]
    names = [t.text.strip() for t in inside if not _area_value(t.text)]
    areas = [_area_value(t.text) for t in inside if _area_value(t.text)]
    if names:
        room.name = max(names, key=len)
    if areas:
        room.label_area_m2 = round(float(areas[0]), 2)


def _area_value(text: str) -> float | None:
    """The area a label states, when it states one: '12,45 m2'."""
    low = text.strip().lower().replace(",", ".")
    if not any(u in low for u in AREA_UNITS):
        return None
    for unit in AREA_UNITS:
        low = low.replace(unit, " ")
    for token in low.split():
        try:
            value = float(token)
        except ValueError:
            continue
        if value > 0:
            return value
    return None


# --- stairs and axes -----------------------------------------------------------------------------------------


def stairs(segs: Sequence[Segment], ignore: set[int]) -> tuple[list[dict[str, Any]], set[int]]:
    """Runs of evenly spaced short parallel strokes: treads, and the strokes they used.

    Read before the walls, not after. A flight's treads are a quarter of a metre apart, which is also a
    partition's thickness, so whichever is read second would otherwise take the other's lines; a run of five
    equally spaced strokes of the same length is a stair and nothing else, which makes it the safer one to
    settle first.
    """
    free = [i for i in range(len(segs)) if i not in ignore
            and STEP_WIDTH_M[0] <= segs[i].length <= STEP_WIDTH_M[1]]
    out: list[dict[str, Any]] = []
    taken: set[int] = set()
    for i in free:
        if i in taken:
            continue
        base = segs[i]
        n = np.array([-base.unit[1], base.unit[0]])
        run = [(float(np.dot(base.a - base.a, n)), i)]
        for j in free:
            if j == i or j in taken:
                continue
            other = segs[j]
            if _angle_gap(base.angle, other.angle) > PARALLEL_DEG:
                continue
            if abs(other.length - base.length) > 0.35:
                continue
            across = float(np.dot(other.a - base.a, n))
            along = abs(float(np.dot((other.a + other.b) / 2 - (base.a + base.b) / 2, base.unit)))
            if abs(across) > 12.0 or along > base.length / 2:
                continue
            run.append((across, j))
        run.sort()
        gaps = np.diff([t for t, _ in run]) if len(run) > 2 else np.array([])
        gaps = gaps[np.abs(gaps) > 1e-6]
        if len(gaps) < 3 or not (TREAD_M[0] <= float(np.median(np.abs(gaps))) <= TREAD_M[1]):
            continue
        if float(np.std(np.abs(gaps))) > 0.06:  # evenly spaced, or it is hatching
            continue
        taken |= {j for _, j in run}
        mid = np.mean([[*((segs[j].a + segs[j].b) / 2)] for _, j in run], axis=0)
        out.append({"at": [round(float(v), 3) for v in mid], "steps": len(run),
                    "tread_m": round(float(np.median(np.abs(gaps))), 3),
                    "width_m": round(float(base.length), 3),
                    "direction": [round(float(v), 3) for v in n]})
    return out, taken


def axes(entities: Sequence[Entity], labels: Sequence[Entity], to_m: float) -> list[dict[str, Any]]:
    """Grid axes: a circled label at the end of a long thin line. Used to register storeys over each other."""
    out: list[dict[str, Any]] = []
    for e in entities:
        if e.kind != "circle":
            continue
        radius = e.radius * to_m
        if not AXIS_CIRCLE_M[0] <= radius <= AXIS_CIRCLE_M[1]:
            continue
        centre = np.array(e.centre, dtype=float) * to_m
        near = [t for t in labels
                if float(np.hypot(*(np.array(t.points[0], dtype=float) * to_m - centre))) <= radius * 1.2]
        if not near:
            continue
        out.append({"label": near[0].text.strip(), "at": [round(float(v), 3) for v in centre],
                    "radius_m": round(radius, 3)})
    return out


# --- the whole sheet -------------------------------------------------------------------------------------


def axis_strokes(segs: Sequence[Segment], found_axes: Sequence[dict[str, Any]]) -> set[int]:
    """The long lines the grid axes are drawn with: they run the length of the building and must not pair with
    a wall face beside them."""
    out: set[int] = set()
    for axis in found_axes:
        at = np.array(axis["at"], dtype=float)
        for i, seg in enumerate(segs):
            line = LineString([seg.a, seg.b])
            if line.distance(Point(at)) <= axis["radius_m"] * 1.5:
                out.add(i)
    return out


def read_plan(entities: Sequence[Entity], to_m: float) -> Recognized:
    """Everything this module can read from one plan sheet, in metres.

    The order matters: grid axes, then stairs, then walls on what is left, then the openings in those walls and
    the rooms between them. Each step hands the next one fewer strokes to misread.
    """
    segs = segments(entities, to_m)
    arcs = [e for e in entities if e.kind == "arc"]
    labels = [e for e in entities if e.kind == "text" and len(e.points)]
    found_axes = axes(entities, labels, to_m)
    spoken_for = axis_strokes(segs, found_axes)
    found_stairs, stair_used = stairs(segs, spoken_for)
    found, used = walls(segs, wall_candidates(segs, spoken_for | stair_used))
    found_openings = openings(found, segs, arcs, to_m)
    found_rooms = rooms(found, labels, to_m)
    notes = []
    if not found:
        notes.append("no-walls")
    for room in found_rooms:
        if room.label_area_m2 and abs(room.label_area_m2 - room.area_m2) / room.label_area_m2 > 0.03:
            notes.append(f"area-differs:{room.name or 'room'}")
    return Recognized(found, found_openings, found_rooms, found_stairs, found_axes, notes)
