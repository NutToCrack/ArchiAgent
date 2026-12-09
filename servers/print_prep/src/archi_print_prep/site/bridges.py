"""Bridges and viaducts: decks across the gap the elevation model leaves under them.

The national elevation model (NMT) is bare ground: laser points on bridge decks are taken out, so an overpass
comes out as two embankments with the road below running through between them. OpenStreetMap marks the ways on
bridges (brunnel=bridge, see osm.py); this module turns them into decks:

- Outline: each bridge line widened to its width plus the deck's edges (kerbs, barriers, footways), with square
  ends, so a deck reaches a little onto the embankment it rests on.
- Height: where a deck meets the ground at an end (an abutment), its top is the highest ground just beyond that
  end, along the road: the top of the embankment. Between ends it is interpolated by inverse distance, which
  along one straight bridge is linear. Bridges joined end to end (OpenStreetMap splits a bridge where its tags
  change, and tiles cut it) form one deck, and an end that meets another bridge is no abutment.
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

from .roads import PRIVATE_SERVICE

DECK_EDGE_M = {"road": 1.0, "rail": 0.5, "path": 0.5}  # added on each side of the way for the deck's edges
DECK_M = 1.5  # a deck's depth with its beams
ABUTMENT_M = 6.0  # an embankment's top is looked for this far beyond the end of a deck
TOUCH_M = 0.5  # a bridge line's end this close to another bridge line continues it: no abutment there
LEVEL_ORDER = ("road", "rail", "path")


@dataclass
class Deck:
    """One connected deck, in the caller's frame."""

    outline: Any  # shapely (Multi)Polygon
    chains: list[np.ndarray]  # centrelines, bridge lines joined end to end
    half_width: list[float]  # per chain: half the deck's width
    ends: np.ndarray  # (n, 2) abutments: chain ends that meet no other bridge
    end_h: np.ndarray  # (n,) height of the deck's top at each end; NaN where the ground there is unknown
    roads: list[int] = field(default_factory=list)  # indices into the road list
    kind: str = "road"  # road, rail or path: the first of these the deck carries

    @property
    def known(self) -> bool:
        return bool(np.isfinite(self.end_h).any())

    def top(self, pts: np.ndarray, offset: float = 0.0) -> np.ndarray:
        """The deck's top at points (n, 2): inverse-distance interpolation of the abutments, plus offset."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        ok = np.isfinite(self.end_h)
        ends, h = self.ends[ok], self.end_h[ok]
        d = np.hypot(pts[:, None, 0] - ends[None, :, 0], pts[:, None, 1] - ends[None, :, 1])
        w = 1.0 / np.maximum(d, 1e-9)
        return (w @ h) / w.sum(axis=1) + offset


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
               units_per_m: float, ground_at: Callable[[np.ndarray], np.ndarray]) -> list[Deck]:
    """Decks of the bridges among the roads (roads.json entries) whose level is in levels.

    to_frame maps (n, 2) EPSG:2180 metres to the frame; units_per_m is the frame's scale; ground_at gives the
    ground's height at (n, 2) frame points, NaN outside the area. End heights come straight from the ground:
    the caller adds whatever its road surfaces sit below or above it.
    """
    picked = [i for i, r in enumerate(roads) if is_bridge(r, levels)]
    if not picked:
        return []
    lines = {i: to_frame(np.asarray(roads[i]["line"], dtype=np.float64)) for i in picked}
    half = {i: (float(roads[i].get("width_m", 4.0)) / 2 + DECK_EDGE_M[roads[i].get("level", "road")]) * units_per_m
            for i in picked}
    shapes = {i: LineString(lines[i]).buffer(half[i], cap_style="square", join_style="round", quad_segs=4)
              for i in picked}
    outline = shapely.union_all(list(shapes.values()))
    parts = list(getattr(outline, "geoms", [outline]))

    # centrelines: joined where they meet end to end, split where they cross or branch
    merged = shapely.line_merge(shapely.union_all([LineString(lines[i]) for i in picked]))
    chains = [g for g in getattr(merged, "geoms", [merged]) if isinstance(g, LineString) and g.length > 0]
    touch = TOUCH_M * units_per_m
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
    end_h = np.full(len(ends_a), np.nan)
    if len(ends_a):
        t = np.linspace(0.0, ABUTMENT_M * units_per_m, 13)
        samples = ends_a[:, None, :] + dirs_a[:, None, :] * t[None, :, None]
        h = np.asarray(ground_at(samples.reshape(-1, 2)), dtype=np.float64).reshape(len(ends_a), len(t))
        with np.errstate(all="ignore"):
            end_h = np.where(np.isfinite(h).any(axis=1), np.nanmax(np.where(np.isfinite(h), h, -np.inf), axis=1),
                             np.nan)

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
        decks.append(Deck(outline=part, chains=[np.asarray(chains[k].coords) for k in mine], half_width=hw,
                          ends=ends_a[in_part], end_h=end_h[in_part], roads=idx, kind=_deck_level(roads, idx)))
    return decks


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


def to_cross_section(shape: Any) -> mf.CrossSection:
    """A shapely (Multi)Polygon as a manifold CrossSection, holes kept."""
    rings = []
    for g in getattr(shape, "geoms", [shape]):
        if g.is_empty or g.geom_type != "Polygon":
            continue
        rings.append(np.asarray(g.exterior.coords)[:-1])
        rings += [np.asarray(r.coords)[:-1] for r in g.interiors]
    rings = [r for r in rings if len(r) >= 3]
    return mf.CrossSection(rings, mf.FillRule.EvenOdd) if rings else mf.CrossSection()
