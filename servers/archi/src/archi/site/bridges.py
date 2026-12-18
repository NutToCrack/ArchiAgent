"""Bridges and viaducts: decks across the gap the elevation model leaves under them.

The national elevation model (NMT) is bare ground: laser points on bridge decks are taken out, so an overpass
comes out as two embankments with the road below running through between them. OpenStreetMap marks the ways on
bridges (brunnel=bridge, see osm.py); this module turns them into decks:

- Outline: each bridge line widened to its width plus the deck's edges (kerbs, barriers, footways). Where it
  meets the ground the deck reaches END_REACH_M onto the embankment it rests on; where it joins another bridge
  line it ends square, so the two overlap round a bend.
- Height: where a deck meets the ground at an end (an abutment), its top is the highest ground just beyond that
  end, along the road: the top of the embankment. Between ends it is interpolated by inverse distance, which
  along one straight bridge is linear. Bridges joined end to end (OpenStreetMap splits a bridge where its tags
  change, and tiles cut it) form one deck, and an end that meets another bridge is no abutment.
- Clearance: where a road, railway or path passes beneath, the deck rises to clear it by the usual headroom
  (CLEAR_M) and falls from there at 5 %, but never climbs from an abutment more steeply than a ramp can (10 %,
  steps steeper). An overpass whose approach ramps OpenStreetMap counts as bridge gets its crest instead of a
  straight line between two low ends, and a footway mapped beside the road on the same bridge stays level with it.
  Headroom is worked out on the real ground, not on a model's contour steps (which can make a cutting shallower
  than it is), and the deck rises above its line between the abutments by as much as the real one has to.
- Water: where a deck crosses a water area or a waterway it also rises to a crest over it. The water level is the
  ground at the water's edge on the line; the clearance grows with the crossing (WATER_BASE_M plus WATER_PER_M
  for each metre of water) up to a limit by class (WATER_MAX_M), and a stream or ditch line gets its class's
  clearance. The ramps' grade limit still caps how high a short bridge can climb from its abutments.
- Measured decks: GUGiK's surface model (NMPT) includes bridge decks. fetch_site_data samples it along bridge
  lines (deck_heights.json); where those samples cover most of a deck and are plausible (not below the
  abutments, not far above the computed deck) they give the deck's top, and the rules above are the fallback.
- Rail: a railway deck is smoothed to one grade of at most RAIL_GRADE, so it comes out level where the real one is,
  not bumpy where the ground at its abutments is noisy; it still rises to clear what passes beneath.
- A deck whose ends both lie outside the area has no measured height. It still stands, as a placeholder: flat,
  as high as the ways beneath it need, or a road's headroom above the highest ground under it.
- Piers (pier_plan): the elevation model has no piers either. A print needs one wherever a deck ends in the air,
  as where a tile seam cuts it, and every so often along a span too long to bridge without supports; spans are
  split evenly, with each pier moved to where it stands clear of the roads below if there is such a place.

The caller decides what is too low to be a deck (a road over a culvert is just a road) and builds the solids.
Everything works in the caller's frame: lines are given in metres (EPSG:2180) with a function into the frame,
and the ground is sampled in the frame's units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import manifold3d as mf
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point

from ..model import mfx
from .roads import PRIVATE_SERVICE

DECK_EDGE_M = {"road": 1.0, "rail": 0.5, "path": 0.5}  # added on each side of the way for the deck's edges
DECK_M = 1.5  # a deck's depth with its beams
ABUTMENT_LEN_M = 3.0  # an abutment under a deck end reaches this far along the deck
ABUTMENT_M = 6.0  # an embankment's top is looked for this far beyond the end of a deck
END_REACH_M = 1.0  # a deck reaches this far past the end of its line onto the embankment
TOUCH_M = 0.5  # a bridge line's end this close to another bridge line continues it: no abutment there
LEVEL_ORDER = ("road", "rail", "path")
CLEAR_M = {"road": 4.7, "rail": 6.0, "path": 2.5}  # headroom a deck leaves over a way beneath it
GRADE = 0.05  # a deck falls from its crest at up to this grade, unless its abutments need it steeper
NODE_M = 0.05  # ways with a point this close where they cross share a node: they meet, neither passes beneath
MAX_GRADE = 0.10  # no ramp is steeper: a way beneath closer to an abutment than this allows gets less headroom
STEPS_GRADE = 1.0  # steps climb up to 45 degrees
SIDE_M = 1.0  # centrelines whose decks come this close run side by side: one surface across them
WATER_BASE_M = 2.5  # headroom over water: this, plus WATER_PER_M for each metre of water crossed ...
WATER_PER_M = 0.04
WATER_MAX_M = {"river": 12.0, "canal": 5.0, "lake": 5.0, "default": 3.0}  # ... up to this, by class of water
WATERWAY_M = {"river": 6.0, "canal": 4.0, "stream": 2.5, "drain": 1.0, "ditch": 1.0}  # a waterway drawn as a line
RAIL_GRADE = 0.02  # a rail deck's steepest grade
MEASURED_SHARE = 0.6  # a measured deck needs samples near this share of its profile points
MEASURED_NEAR_M = 2.5  # a profile point takes the measured samples this close
MEASURED_BELOW_M = 1.5  # a measured deck is plausible no lower than its abutments less this ...
MEASURED_ABOVE_M = 25.0  # ... and no higher than the computed deck plus this
PROFILE_STEP_M = 1.0  # the profile is worked out this often along the centrelines


@dataclass
class Deck:
    """One connected deck, in the caller's frame."""

    outline: Any  # shapely (Multi)Polygon
    chains: list[np.ndarray]  # centrelines, bridge lines joined end to end
    half_width: list[float]  # per chain: half the deck's width
    ends: np.ndarray  # (n, 2) abutments: chain ends that meet no other bridge
    end_h: np.ndarray  # (n,) height of the deck's top at each end; NaN where the ground there is unknown
    end_true: np.ndarray = field(default_factory=lambda: np.zeros(0))  # the same on the real ground (find_decks)
    roads: list[int] = field(default_factory=list)  # indices into the road list
    kind: str = "road"  # road, rail or path: the first of these the deck carries
    cross: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # where ways pass beneath
    cross_h: np.ndarray = field(default_factory=lambda: np.zeros(0))  # the top the deck needs over each, real
    flat_h: float = math.nan  # a placeholder's height, for a deck with no abutment in the area
    samples: Any = None  # (n, 3) surface-model samples near the deck: x, y, top (find_decks' measured)
    measured_by: str = ""  # "surface model" when the top comes from samples (_measure)
    profile: Any = None  # (linear interpolator or None, KD-tree of its points, the top at each): see _profile

    @property
    def estimated(self) -> bool:
        """No abutment lies in the area: the deck is a placeholder at flat_h."""
        return not bool(np.isfinite(self.end_h).any())

    @property
    def usable(self) -> bool:
        """Some height is known: an abutment, or ground under the deck."""
        return not self.estimated or math.isfinite(self.flat_h)

    def top(self, pts: np.ndarray, offset: float = 0.0) -> np.ndarray:
        """The deck's top at points (n, 2), plus offset: linear between the profile's points, so it has no step
        a pier or the ground beneath could poke through; the nearest point's height beyond them."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        linear, tree, h = self.profile
        v = linear(pts) if linear is not None else np.full(len(pts), np.nan)
        miss = ~np.isfinite(v)
        if miss.any():
            v[miss] = h[tree.query(pts[miss])[1]]
        return v + offset


def is_bridge(road: dict[str, Any], levels: tuple[str, ...] = LEVEL_ORDER) -> bool:
    return (road.get("brunnel") == "bridge" and road.get("level", "road") in levels
            and len(road.get("line") or []) >= 2
            and not (road.get("level", "road") == "road" and road.get("service", "") in PRIVATE_SERVICE))


def layer_of(road: dict[str, Any]) -> int:
    """OpenStreetMap's layer of a bridge: 1 unless tagged otherwise."""
    try:
        return int(road.get("layer") or 1)
    except (TypeError, ValueError):
        return 1


def outlines(roads: list[dict[str, Any]]) -> list[tuple[int, Any]]:
    """Deck outlines in metres for drawing, ending square at the bridge ends: (OpenStreetMap layer, outline),
    lowest layer first."""
    by_layer: dict[int, list[Any]] = {}
    for r in roads:
        if is_bridge(r):
            half = float(r.get("width_m", 4.0)) / 2 + DECK_EDGE_M[r.get("level", "road")]
            by_layer.setdefault(layer_of(r), []).append(
                LineString(np.asarray(r["line"], dtype=np.float64)).buffer(half, cap_style="flat", quad_segs=4))
    return [(k, shapely.union_all(v)) for k, v in sorted(by_layer.items())]


def _deck_level(roads: list[dict[str, Any]], idx: list[int]) -> str:
    levels = {roads[i].get("level", "road") for i in idx}
    return next((lv for lv in LEVEL_ORDER if lv in levels), "road")


def find_decks(roads: list[dict[str, Any]], levels: tuple[str, ...], to_frame: Callable[[np.ndarray], np.ndarray],
               units_per_m: float, ground_at: Callable[[np.ndarray], np.ndarray], height_per_m: float = 1.0,
               true_at: Callable[[np.ndarray], np.ndarray] | None = None, water: list | None = None,
               measured: np.ndarray | None = None) -> list[Deck]:
    """Decks of the bridges among the roads (roads.json entries) whose level is in levels.

    to_frame maps (n, 2) EPSG:2180 metres to the frame; units_per_m is the frame's scale; ground_at gives the
    ground's height at (n, 2) frame points, NaN outside the area, in units of which height_per_m make a metre.
    true_at gives the real ground's height the same way, where ground_at gives a model's (in contour steps, say;
    by default the two are one): headroom over the ways beneath is worked out on it. End heights come straight
    from the ground: the caller adds whatever its road surfaces sit below or above it. Headroom counts a real
    deck's depth (DECK_M), so a top stands where the real one does even where a print makes the deck thicker.
    water: water_shapes' list, for the headroom over rivers and lakes. measured: (n, 3) points (x, y in the frame,
    the deck's top in its height units) sampled from the surface model; a deck they cover takes its top from them.
    """
    depth = DECK_M * height_per_m
    true_at = ground_at if true_at is None else true_at
    picked = [i for i, r in enumerate(roads) if is_bridge(r, levels)]
    if not picked:
        return []
    lines = {i: to_frame(np.asarray(roads[i]["line"], dtype=np.float64)) for i in picked}
    half = {i: (float(roads[i].get("width_m", 4.0)) / 2 + DECK_EDGE_M[roads[i].get("level", "road")]) * units_per_m
            for i in picked}
    touch = TOUCH_M * units_per_m
    index = shapely.STRtree([LineString(lines[i]) for i in picked])

    def reach(i: int, p: np.ndarray) -> float:
        near = index.query(Point(p).buffer(touch), predicate="intersects")
        return half[i] if any(picked[j] != i for j in near) else min(half[i], END_REACH_M * units_per_m)

    shapes = {i: LineString(_extended(lines[i], reach(i, lines[i][0]), reach(i, lines[i][-1]))).buffer(
        half[i], cap_style="flat", join_style="round", quad_segs=4) for i in picked}
    outline = shapely.union_all(list(shapes.values()))
    parts = list(getattr(outline, "geoms", [outline]))

    # centrelines: joined where they meet end to end, split where they cross or branch
    merged = shapely.line_merge(shapely.union_all([LineString(lines[i]) for i in picked]))
    chains = [g for g in getattr(merged, "geoms", [merged]) if isinstance(g, LineString) and g.length > 0]
    ends, dirs = [], []
    for k, c in enumerate(chains):
        if c.is_ring:
            continue
        others = MultiLineString([o for j, o in enumerate(chains) if j != k]) if len(chains) > 1 else None
        coords = np.asarray(c.coords)
        for at_start in (True, False):
            p = coords[0] if at_start else coords[-1]
            if others is not None and others.distance(Point(p)) < touch:
                continue
            back = c.interpolate(min(2.0 * units_per_m, c.length / 2) if at_start else
                                 max(c.length - 2.0 * units_per_m, c.length / 2))
            d = p - np.asarray(back.coords[0])
            n = float(np.hypot(*d))
            ends.append(p)
            dirs.append(d / n if n > 1e-12 else np.zeros(2))
    ends_a = np.asarray(ends, dtype=np.float64).reshape(-1, 2)
    dirs_a = np.asarray(dirs, dtype=np.float64).reshape(-1, 2)
    t = np.linspace(0.0, ABUTMENT_M * units_per_m, 13)
    samples = (ends_a[:, None, :] + dirs_a[:, None, :] * t[None, :, None]).reshape(-1, 2)

    def beyond(at: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """The highest ground just beyond each end, NaN where none is known."""
        if not len(ends_a):
            return np.zeros(0)
        h = np.asarray(at(samples), dtype=np.float64).reshape(len(ends_a), len(t))
        with np.errstate(all="ignore"):
            return np.where(np.isfinite(h).any(axis=1), np.nanmax(np.where(np.isfinite(h), h, -np.inf), axis=1),
                            np.nan)

    end_h = beyond(ground_at)
    end_true = beyond(true_at) if true_at is not ground_at else end_h
    end_true = np.where(np.isfinite(end_true), end_true, end_h)

    below = _ways_below(roads, to_frame)
    decks = []
    for part in parts:
        grown = part.buffer(1e-6 * units_per_m)
        mine = [k for k, c in enumerate(chains) if grown.intersects(c.interpolate(0.5, normalized=True))]
        idx = [i for i in picked if grown.intersects(Point(lines[i][len(lines[i]) // 2]))
               or grown.contains(Point(lines[i][0]))]
        in_part = np.array([grown.contains(Point(p)) for p in ends_a], dtype=bool) if len(ends_a) else np.zeros(0, bool)
        hw = []
        for k in mine:
            mid = chains[k].interpolate(0.5, normalized=True)
            near = [half[i] for i in idx if LineString(lines[i]).distance(mid) < touch] or [half[i] for i in idx]
            hw.append(max(near) if near else 0.0)
        deck = Deck(outline=part, chains=[np.asarray(chains[k].coords) for k in mine], half_width=hw,
                    ends=ends_a[in_part], end_h=end_h[in_part], end_true=end_true[in_part], roads=idx,
                    kind=_deck_level(roads, idx))
        ways = [(LineString(lines[i]), STEPS_GRADE if roads[i].get("subclass") == "steps" else MAX_GRADE)
                for i in idx]
        if measured is not None and len(measured):
            box_ = np.array(part.bounds)
            near = (measured[:, 0] >= box_[0] - 3 * units_per_m) & (measured[:, 0] <= box_[2] + 3 * units_per_m) \
                & (measured[:, 1] >= box_[1] - 3 * units_per_m) & (measured[:, 1] <= box_[3] + 3 * units_per_m)
            deck.samples = measured[near]
        _clearance(deck, [chains[k] for k in mine], ways, below, ground_at, true_at, units_per_m, height_per_m,
                   depth, water)
        decks.append(deck)
    return decks


def _extended(line: np.ndarray, at_start: float, at_end: float) -> np.ndarray:
    """The line carried on straight past its ends by these lengths."""
    line = np.asarray(line, dtype=np.float64)
    out = [line]
    for i, j, d, first in ((0, 1, at_start, True), (-1, -2, at_end, False)):
        v = line[i] - line[j]
        n = float(np.hypot(*v))
        if d > 0 and n > 1e-12:
            p = (line[i] + v / n * d)[None, :]
            out = [p] + out if first else out + [p]
    return np.vstack(out)


def _ways_below(roads: list[dict[str, Any]], to_frame: Callable[[np.ndarray], np.ndarray]
                ) -> tuple[Any, list[LineString], list[str]]:
    """Ways on the ground (no bridge, no tunnel) a deck may pass over: an index, their lines, their levels."""
    lines, kinds = [], []
    for r in roads:
        lv = r.get("level", "road")
        if lv in CLEAR_M and r.get("brunnel", "") not in ("bridge", "tunnel") and len(r.get("line") or []) >= 2:
            lines.append(LineString(to_frame(np.asarray(r["line"], dtype=np.float64))))
            kinds.append(lv)
    return (shapely.STRtree(lines) if lines else None), lines, kinds


def water_shapes(cover: dict[str, Any] | None, to_frame: Callable[[np.ndarray], np.ndarray]) -> list[tuple[Any, str, str]]:
    """Water as (shape in the frame, "area" or "line", class) from osm.json: areas as polygons, waterways as lines."""
    out: list[tuple[Any, str, str]] = []
    for a in (cover or {}).get("areas", []):
        if a.get("layer") != "water" or a.get("brunnel") in ("tunnel", "bridge") or not a.get("rings"):
            continue
        rings = [to_frame(np.asarray(r, dtype=np.float64)) for r in a["rings"]]
        if len(rings[0]) >= 4:
            shape = shapely.make_valid(shapely.geometry.Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]))
            out.append((shape, "area", str(a.get("class", ""))))
    for w in (cover or {}).get("waterways", []):
        if w.get("brunnel") in ("tunnel", "culvert", "bridge") or len(w.get("line") or []) < 2:
            continue
        out.append((LineString(to_frame(np.asarray(w["line"], dtype=np.float64))), "line", str(w.get("class", ""))))
    return out


def water_crossings(centre: Any, water: list[tuple[Any, str, str]], units_per_m: float
                    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Where a deck's centrelines cross water: (middle, the line's two ends at the water's edge, clearance in
    metres). A waterway line gives its crossing point and its class's clearance."""
    out = []
    if not water:
        return out
    tree = shapely.STRtree([w[0] for w in water])
    for j in tree.query(centre):
        shape, kind, cls = water[int(j)]
        hit = centre.intersection(shape)
        for g in getattr(hit, "geoms", [hit]):
            if g.is_empty:
                continue
            if kind == "line":
                if g.geom_type != "Point":
                    continue
                q = np.asarray(g.coords[0])
                out.append((q, np.vstack([q, q]), WATERWAY_M.get(cls, WATERWAY_M["stream"])))
            elif g.geom_type == "LineString" and g.length > 0:
                c = np.asarray(g.coords)
                width = g.length / units_per_m
                top = WATER_MAX_M.get(cls, WATER_MAX_M["default"])
                out.append((np.asarray(g.interpolate(0.5, normalized=True).coords[0]), c[[0, -1]],
                            min(top, WATER_BASE_M + WATER_PER_M * width)))
    return out


def _level_rail(top: np.ndarray, pts: np.ndarray, chain_of: np.ndarray, deck: Deck, tree: Any, along: Any,
                height_per_m: float, units_per_m: float) -> np.ndarray:
    """A rail deck's top as one grade of at most RAIL_GRADE on each centreline (the least-squares line through
    the profile, its slope limited), raised where the deck must clear a way beneath, and falling from there at
    RAIL_GRADE: level where the real deck is, not following the ground at noisy abutments."""
    from scipy.sparse.csgraph import dijkstra

    per_m = RAIL_GRADE * height_per_m / units_per_m
    out = top.copy()
    for k in np.unique(chain_of):
        i = np.flatnonzero(chain_of == k)
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts[i], axis=0).T))]
        if len(i) < 2 or s[-1] <= 0:
            continue
        slope = np.polyfit(s, top[i], 1)[0] if len(i) > 2 else (top[i[-1]] - top[i[0]]) / s[-1]
        slope = float(np.clip(slope, -per_m, per_m))
        out[i] = np.mean(top[i] - slope * s) + slope * s
    if len(deck.cross):
        _, at = tree.query(deck.cross)
        dist = np.atleast_2d(dijkstra(along, directed=False, indices=at))
        out = np.maximum(out, (deck.cross_h[:, None] - per_m * dist).max(axis=0))
    return out


def _measure(deck: Deck, pts: np.ndarray, top: np.ndarray, units_per_m: float) -> np.ndarray:
    """The deck's top from the surface model's samples (Deck.samples) where they cover the deck and are
    plausible (not below the abutments, not far above the computed deck); otherwise the computed top."""
    from scipy.spatial import cKDTree

    samples = deck.samples
    if samples is None or not len(samples):
        return top
    near = cKDTree(samples[:, :2]).query_ball_point(pts, MEASURED_NEAR_M * units_per_m)
    have = np.array([len(n) > 0 for n in near])
    if have.mean() < MEASURED_SHARE:
        return top
    got = np.array([np.median(samples[n, 2]) if n else np.nan for n in near])
    lowest = np.nanmin(deck.end_true) if np.isfinite(deck.end_true).any() else -np.inf
    if np.nanmedian(got) < lowest - MEASURED_BELOW_M * units_per_m \
            or np.nanmax(got - top) > MEASURED_ABOVE_M * units_per_m:
        return top
    idx = np.arange(len(got))
    deck.measured_by = "surface model"
    from scipy.ndimage import median_filter

    along = np.interp(idx, idx[have], got[have])  # between samples (and past the last): along the measured ones
    return median_filter(along, size=7, mode="nearest")  # a few stray cells (a lamp post, a kerb) are no step


def _clearance(deck: Deck, chains: list[LineString], ways: list[tuple[LineString, float]],
               below: tuple[Any, list[LineString], list[str]],
               ground_at: Callable[[np.ndarray], np.ndarray], true_at: Callable[[np.ndarray], np.ndarray],
               units_per_m: float, height_per_m: float, depth: float, water: list | None = None) -> None:
    """Where ways pass beneath the deck, the top it needs over them on the real ground; a placeholder's height,
    on the model's, when no abutment of the deck lies in the area. Water beneath counts as a way: its level is
    the ground at its edge, and the deck needs the headroom of water_crossings over that."""
    tree, lines, kinds = below
    pts, need, level = [], [], []
    if tree is not None and chains:
        centre = shapely.union_all(chains)
        mine = np.vstack([np.asarray(c.coords) for c in chains])
        near_end = ABUTMENT_M * units_per_m
        same = NODE_M * units_per_m
        for j in tree.query(deck.outline):
            way = lines[int(j)]
            coords = np.asarray(way.coords)
            ends = coords[[0, -1]]
            hit = centre.intersection(way)
            for g in getattr(hit, "geoms", [hit]):
                if g.is_empty:
                    continue
                q = np.asarray(g.coords[0] if g.geom_type == "Point" else g.centroid.coords[0])
                if len(deck.ends) and np.min(np.hypot(*(deck.ends - q).T)) < near_end:
                    continue  # a way meeting the deck at its abutment, not passing beneath
                if np.min(np.hypot(*(ends - q).T)) < TOUCH_M * units_per_m:
                    continue  # a way that ends at the deck joins it
                if np.min(np.hypot(*(coords - q).T)) < same and np.min(np.hypot(*(mine - q).T)) < same:
                    continue  # a shared node: the ways meet at grade, as at a pedestrian crossing
                pts.append(q)
                need.append(CLEAR_M[kinds[int(j)]])
                level.append(None)
    if chains and water:
        for q, edge, clear in water_crossings(shapely.union_all(chains), water, units_per_m):
            if len(deck.ends) and np.min(np.hypot(*(deck.ends - q).T)) < ABUTMENT_M * units_per_m:
                continue  # water at the abutment: the bank, not a crossing
            pts.append(q)
            need.append(clear)
            level.append(edge)
    if pts:
        q = np.asarray(pts)
        g = np.asarray(ground_at(q), dtype=np.float64)
        real = np.asarray(true_at(q), dtype=np.float64) if true_at is not ground_at else g
        for k, edge in enumerate(level):  # the water's level: the lower of the ground at the edges of the water
            if edge is not None:
                e = np.asarray(true_at(edge), dtype=np.float64)
                if np.isfinite(e).any():
                    real[k] = float(np.nanmin(e))
                    g[k] = float(np.nanmin(np.asarray(ground_at(edge), dtype=np.float64)))
        ok = np.isfinite(g) & np.isfinite(real)
        need_h = np.asarray(need)[ok] * height_per_m + depth
        deck.cross = q[ok]
        deck.cross_h = real[ok] + need_h
        if deck.estimated and ok.any():
            deck.flat_h = float(np.max(g[ok] + need_h))
    if deck.estimated and not np.isfinite(deck.flat_h):
        if chains:
            under = np.vstack([sample_chain(np.asarray(c.coords), 2.0 * units_per_m)[1] for c in chains])
            g = np.asarray(ground_at(under), dtype=np.float64)
            if np.isfinite(g).any():
                deck.flat_h = float(np.nanmax(g)) + CLEAR_M["road"] * height_per_m + depth
    _profile(deck, chains, ways, units_per_m, height_per_m)


def _profile(deck: Deck, chains: list[LineString], ways: list[tuple[LineString, float]], units_per_m: float,
             height_per_m: float) -> None:
    """The deck's top at points along its centrelines, with distances taken along the deck, not straight across.

    Points every PROFILE_STEP_M along the centrelines make a graph, linked along each centreline and across to
    the points of other centrelines whose decks run side by side with it or meet it (a footway mapped beside the
    road on the same bridge is one surface with it). Every point gets the inverse-distance mean of the
    abutments' heights, distances along the graph (so along one bridge it is linear), or the placeholder's
    height; it rises to clear each way beneath, falling from there at GRADE; and it stays as low as a ramp
    climbing from any abutment can reach (ways: each bridge line with the steepest grade it climbs, MAX_GRADE or
    steps' STEPS_GRADE). So the deck meets the ground at its abutments, and a way beneath right by one gets less
    headroom, as in an underpass. The rise and the ramps are worked out on the real ground (end_true, cross_h)
    and added to the line between the model's abutments (end_h); a placeholder stays flat.

    Each point's height also stands at its way's deck edges, across it, and at the square ends past its last
    points; Deck.top interpolates linearly between them all, so a deck is level across its width and blends
    between ways that run side by side.
    """
    from scipy.interpolate import LinearNDInterpolator
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import QhullError, cKDTree

    if not chains:
        deck.profile = (None, cKDTree(np.zeros((1, 2))), np.array([deck.flat_h]))
        return
    step = PROFILE_STEP_M * units_per_m
    way_tree = shapely.STRtree([w for w, _ in ways])
    way_grade = np.array([g for _, g in ways] or [MAX_GRADE])
    xy, chain_of, rows, cols, run, slope = [], [], [], [], [], []
    n = 0
    for k, c in enumerate(chains):
        s = np.linspace(0.0, c.length, max(2, int(math.ceil(c.length / step)) + 1))
        xy.append(shapely.get_coordinates(shapely.line_interpolate_point(c, s)))
        i = np.arange(n, n + len(s))
        rows.append(i[:-1]), cols.append(i[1:]), run.append(np.diff(s))
        mid = shapely.line_interpolate_point(c, (s[:-1] + s[1:]) / 2)
        if ways:
            at, on = way_tree.query_nearest(mid)
            grade = np.full(len(mid), MAX_GRADE)
            grade[at[::-1]] = way_grade[on[::-1]]  # of ways equally near, the first
        else:
            grade = np.full(len(mid), MAX_GRADE)
        slope.append(grade)
        chain_of.append(np.full(len(s), k))
        n += len(s)
    pts, chain_of = np.vstack(xy), np.concatenate(chain_of)
    hw = np.asarray(deck.half_width, dtype=np.float64)[chain_of]
    tree = cKDTree(pts)
    side = SIDE_M * units_per_m
    pairs = tree.query_pairs(2.0 * float(hw.max()) + side, output_type="ndarray")
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        d = np.hypot(*(pts[a] - pts[b]).T)
        across = (chain_of[a] != chain_of[b]) & (d <= hw[a] + hw[b] + side)
        rows.append(a[across]), cols.append(b[across]), run.append(d[across])
        slope.append(np.full(int(across.sum()), MAX_GRADE))
    r, c, length, g = (np.concatenate(v) for v in (rows, cols, run, slope))
    length = np.maximum(length, 1e-9)  # an explicit zero would be no edge

    def graph(w: np.ndarray) -> Any:
        return coo_matrix((w, (r, c)), shape=(n, n)).tocsr()

    along = graph(length)
    known = np.isfinite(deck.end_h)
    if known.any():
        h, real = deck.end_h[known], deck.end_true[known]
        _, at = tree.query(deck.ends[known])
        dist = np.atleast_2d(dijkstra(along, directed=False, indices=at))
        unlinked = ~np.isfinite(dist).any(axis=0)  # a part no centreline links to an abutment: straight across
        if unlinked.any():
            e = deck.ends[known]
            dist[:, unlinked] = np.hypot(pts[None, unlinked, 0] - e[:, None, 0], pts[None, unlinked, 1] - e[:, None, 1])
        w = 1.0 / np.maximum(dist, 1e-9)
        w /= w.sum(axis=0)
        line, line_true = h @ w, real @ w
        climb = np.atleast_2d(dijkstra(graph(length * g * height_per_m / units_per_m), directed=False, indices=at))
        need = line_true
        if len(deck.cross):
            _, at = tree.query(deck.cross)
            dist = np.atleast_2d(dijkstra(along, directed=False, indices=at))
            need = np.maximum(need, (deck.cross_h[:, None] - GRADE * height_per_m / units_per_m * dist).max(axis=0))
        need = np.minimum(need, (real[:, None] + climb).min(axis=0))
        top = line + (need - line_true)
    else:
        top = np.full(n, deck.flat_h)
    if deck.kind == "rail" and known.any():
        top = _level_rail(top, pts, chain_of, deck, tree, along, height_per_m, units_per_m)
    top = _measure(deck, pts, top, units_per_m)

    # the same heights at the deck's edges and past its ends, for a surface level across each way
    first = np.r_[True, chain_of[1:] != chain_of[:-1]]
    last = np.r_[chain_of[1:] != chain_of[:-1], True]
    ahead = np.where(last[:, None], pts, np.roll(pts, -1, axis=0))
    behind = np.where(first[:, None], pts, np.roll(pts, 1, axis=0))
    tan = ahead - behind
    tan /= np.maximum(np.hypot(*tan.T), 1e-12)[:, None]
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
    copies, source = [pts + nrm * hw[:, None], pts - nrm * hw[:, None]], [np.arange(n), np.arange(n)]
    reach = np.minimum(hw, END_REACH_M * units_per_m)
    for at, sign in ((first, -1.0), (last, 1.0)):
        i = np.flatnonzero(at)
        e = pts[i] + sign * tan[i] * reach[i, None]
        copies += [e, e + nrm[i] * hw[i, None], e - nrm[i] * hw[i, None]]
        source += [i, i, i]
    copies, source = np.vstack(copies), np.concatenate(source)
    # a copy stays only where its own point is the nearest: where it lands among another way's points (at a
    # junction, or where ways overlap), those set the height, and a copy at a slightly different one would
    # wrinkle the deck
    _, nearest = tree.query(copies)
    own = chain_of[nearest] == chain_of[source]
    xy_all = np.vstack([pts, copies[own]])
    h_all = np.concatenate([top, top[source[own]]])
    try:
        linear = LinearNDInterpolator(xy_all, h_all)
    except (QhullError, ValueError):  # all on one line: nearest point only
        linear = None
    deck.profile = (linear, cKDTree(xy_all), h_all)


def sample_chain(chain: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points every `step` along a centreline: (arc length, points, unit tangents)."""
    line = LineString(chain)
    n = max(2, int(math.ceil(line.length / step)) + 1)
    s = np.linspace(0.0, line.length, n)
    pts = np.array([line.interpolate(x).coords[0] for x in s])
    tan = np.gradient(pts, axis=0)
    tan /= np.maximum(np.hypot(tan[:, 0], tan[:, 1]), 1e-12)[:, None]
    return s, pts, tan


def pier_plan(s: np.ndarray, up: np.ndarray, piece: np.ndarray, free: np.ndarray, max_span: float,
              keep_in: float) -> list[tuple[int, str, int]]:
    """Where piers go along one centreline, as (sample index, why, across), why being "seam", "end" or "span".

    s: arc length of each sample; up: the deck there clears the ground; piece: which tile the sample lies on
    (-1 outside the model), so a change is a seam or the model's edge; free: a pier there stands off the roads
    below. A run of samples in the air on one tile is a span. Where it ends without ground under it, a pier holds
    it: "seam" where a seam or the model's edge cuts the deck (across: the sample on the other side, the run's
    last sample being the index), "end" at the end of the centreline, keep_in back from it (across: -1). A span
    longer than max_span is split evenly by "span" piers, each moved to the nearest free sample within half a span.
    """
    out: list[tuple[int, str, int]] = []
    n = len(s)
    i = 0
    while i < n:
        if not up[i] or piece[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and up[j + 1] and piece[j + 1] == piece[i]:
            j += 1
        a, b = float(s[i]), float(s[j])
        for first, k, nb in ((True, i, i - 1), (False, j, j + 1)):
            if 0 <= nb < n and not up[nb] and piece[nb] == piece[k]:
                continue  # ground under the deck next to the run
            if 0 <= nb < n:
                out.append((k, "seam", nb))
            else:
                at = min(a + keep_in, b) if first else max(b - keep_in, a)
                out.append((int(np.clip(np.searchsorted(s, at), i, j)), "end", -1))
            if first:
                a = min(a + keep_in, b)
            else:
                b = max(b - keep_in, a)
        length = b - a
        if length > max_span:
            spans = int(math.ceil(length / max_span))
            window = length / spans / 2
            run = np.arange(i, j + 1)
            for m in range(1, spans):
                target = a + m * length / spans
                near = run[np.abs(s[run] - target) <= window]
                near = near[np.argsort(np.abs(s[near] - target), kind="stable")]
                ok = near[free[near]]
                pick = int(ok[0]) if len(ok) else int(run[np.argmin(np.abs(s[run] - target))])
                out.append((pick, "span", -1))
        i = j + 1
    return out


def deck_solid(outline: mf.CrossSection, top: Callable[[np.ndarray], np.ndarray], thickness: float,
               step: float) -> mf.Manifold:
    """A deck: the outline extruded to the given thickness, bent so its top follows top(x, y)."""

    def bend(v: np.ndarray) -> np.ndarray:
        v = np.array(v, dtype=np.float64)
        v[:, 2] += top(v[:, :2]) - thickness
        return v

    return outline.extrude(thickness).refine_to_length(step).warp_batch(bend)


def pier_solid(foot: mf.CrossSection, top: Callable[[np.ndarray], np.ndarray], bottom: float, into: float,
               step: float) -> mf.Manifold:
    """A pier: the foot extruded from bottom up to into below the deck's top, its top following top(x, y), so it
    reaches into a sloping deck all across."""

    def bend(v: np.ndarray) -> np.ndarray:
        v = np.array(v, dtype=np.float64)
        v[:, 2] = bottom + v[:, 2] * (top(v[:, :2]) - into - bottom)
        return v

    return foot.extrude(1.0).refine_to_length(step).warp_batch(bend)


def abutment_feet(deck: Deck, reach: float) -> list[Any]:
    """The footprint of an abutment under each end of a deck that meets the ground: the deck's outline within
    reach of the end, so its sides stand under the deck's own edges."""
    feet = []
    for p, h in zip(deck.ends, deck.end_h):
        if not np.isfinite(h):
            continue
        foot = deck.outline.intersection(Point(p).buffer(reach, quad_segs=8))
        parts = [g for g in getattr(foot, "geoms", [foot]) if g.geom_type == "Polygon" and g.area > 1e-6]
        if parts:
            feet.append(shapely.union_all(parts))
    return feet


def to_cross_section(shape: Any) -> mf.CrossSection:
    """A shapely (Multi)Polygon as a manifold CrossSection, holes kept."""
    rings = []
    for g in getattr(shape, "geoms", [shape]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        rings.append(np.asarray(g.exterior.coords)[:-1])
        rings += [np.asarray(r.coords)[:-1] for r in g.interiors]
    return mfx.even_odd(rings)
