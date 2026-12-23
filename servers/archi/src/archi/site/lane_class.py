"""Which thin strokes are lane-line paint and which are something else: lettering (BUS, STOP), the symbols of a
cycle lane, the remains of an arrow or a zebra, a parking bay's marks, a kerb's bright edge. The chaining joins
whatever strokes lie in a row, so a stroke that is no lane line makes a short false line or bends a real one.

No site has been labelled, so the classifier learns from the pipeline's own confident reads (weak labels):
- lane: a stroke in a chain of CHAIN_MIN strokes or of CHAIN_LONG_M, or of LANE_LONG_M by itself, running along the
  direction field where the field is sure of its course (within LANE_DEG, coherence LANE_COHERENCE at least);
- symbol: a stroke inside an arrow or a zebra's stripe (within INSIDE_M), a stripe of a hatched area
  that runs across the field (HATCH_OFF_DEG), or a stroke OFF_DEG or more off a course every source agrees on
  (coherence OFF_COHERENCE).
Every other stroke is read by its K nearest labelled strokes in feature space (length, width, straightness,
angle to the field, the field's coherence, brightness against its sides, asphalt beside it, how many strokes
crowd it within NEAR_M and how many of those cross it), the vote balanced between the classes, and dropped when
DROP_SHARE of the balanced vote says symbol, where the field is sure of its course: in a junction box the
examples do not reach, and a guide line's short dashes there look like nothing else. The symbol-labelled
strokes are dropped too. With no labelled site, how often the vote is right is unmeasured (lane_eval score will
say once a kit is corrected); it is kept so strict that on the three development sites it drops a handful of
strokes each, and what it changes is counted in lanes.json.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon

K = 15  # labelled neighbours each unlabelled stroke is read by
DROP_SHARE = 0.9  # dropped when the balanced vote says symbol by this share
MIN_LABELLED = 30  # with fewer labelled strokes of either class no vote is taken; the rules alone apply
NEAR_M = 3.0  # the crowd around a stroke: the strokes whose middles lie within this of its middle
CROSS_DEG = 45.0  # a neighbour this far off the stroke's own course crosses it (lettering, a symbol's parts)
CHAIN_MIN = 3  # a chain of this many strokes, or this long, is a lane line beyond doubt
CHAIN_LONG_M = 15.0
LANE_LONG_M = 5.0  # and so is one stroke this long, where the field is sure of its course and it follows that
LANE_DEG = 12.0  # within this of the field's course, where the field is sure (LANE_COHERENCE): a lane stroke
LANE_COHERENCE = 0.6
OFF_DEG = 45.0  # this far off a course every source agrees on (OFF_COHERENCE): no lane stroke
OFF_COHERENCE = 0.8
HATCH_OFF_DEG = 25.0  # a hatched stroke this far off the field is a symbol example; one along it may be a lane
# line between two others (the lines about a tram track), which the hatching rule cannot tell from a stripe
INSIDE_M = 0.3  # a stroke that lies within this of an arrow or a zebra for INSIDE_SHARE of its length is that
INSIDE_SHARE = 0.6  # symbol's own paint; a lane line that only runs up to one, or across it, is not


def features(strokes: list[dict[str, Any]], field: Any) -> np.ndarray:
    """One row per stroke: [log length, width, straightness, angle to the field / 90, coherence, own brightness
    over its sides', asphalt share on the poorer side, strokes within NEAR_M, crossing strokes within NEAR_M]."""
    n = len(strokes)
    if not n:
        return np.zeros((0, 9))
    mids = np.array([s["pts"][len(s["pts"]) // 2] for s in strokes])
    chords = np.array([s["pts"][-1] - s["pts"][0] for s in strokes])
    chord_len = np.linalg.norm(chords, axis=1)
    dirs = chords / np.maximum(chord_len, 1e-9)[:, None]
    lengths = np.array([s["length_m"] for s in strokes])
    widths = np.array([s["width_m"] for s in strokes])
    straight = chord_len / np.maximum(lengths, 1e-9)
    if field is not None:
        course = field.orientation_at(mids)
        coherence = field.coherence_at(mids)
    else:
        course = np.zeros((n, 2))
        coherence = np.zeros(n)
    has = np.linalg.norm(course, axis=1) > 0.5
    cosang = np.abs((dirs * course).sum(axis=1))
    angle = np.where(has, np.degrees(np.arccos(np.clip(cosang, 0.0, 1.0))), 45.0)
    contrast = np.zeros(n)
    asphalt = np.zeros(n)
    for i, s in enumerate(strokes):
        sd = s["sides"]
        own = float(np.median(sd["own_v"])) if sd["own_v"] else 0.0
        beside = sd["side_v"][0] + sd["side_v"][1]
        contrast[i] = own - (float(np.median(beside)) if beside else own)
        shares = [sd["hits"][k] / sd["total"][k] if sd["total"][k] else 1.0 for k in (0, 1)]
        asphalt[i] = min(shares)
    tree = cKDTree(mids)
    crowd = np.zeros(n)
    crossing = np.zeros(n)
    cos_cross = np.cos(np.radians(CROSS_DEG))
    for i, near in enumerate(tree.query_ball_point(mids, NEAR_M)):
        others = [j for j in near if j != i]
        crowd[i] = len(others)
        crossing[i] = sum(1 for j in others if abs(float(dirs[i] @ dirs[j])) < cos_cross)
    return np.column_stack([np.log(np.maximum(lengths, 0.1)), widths, straight, angle / 90.0, coherence,
                            contrast / 100.0, asphalt, np.log1p(crowd), np.log1p(crossing)])


def weak_labels(strokes: list[dict[str, Any]], field: Any, chains: list[list[tuple[int, bool, Any]]],
                symbols: list[Polygon]) -> np.ndarray:
    """+1 for a stroke the pipeline is sure is lane paint, -1 for one it is sure is not, 0 for the rest."""
    n = len(strokes)
    labels = np.zeros(n, dtype=int)
    if not n:
        return labels
    mids = np.array([s["pts"][len(s["pts"]) // 2] for s in strokes])
    chords = np.array([s["pts"][-1] - s["pts"][0] for s in strokes])
    dirs = chords / np.maximum(np.linalg.norm(chords, axis=1), 1e-9)[:, None]
    if field is not None:
        course = field.orientation_at(mids)
        coherence = field.coherence_at(mids)
    else:
        course = np.zeros((n, 2))
        coherence = np.zeros(n)
    has = np.linalg.norm(course, axis=1) > 0.5
    angle = np.degrees(np.arccos(np.clip(np.abs((dirs * course).sum(axis=1)), 0.0, 1.0)))
    sure = has & (coherence >= LANE_COHERENCE)
    labels[sure & (angle <= LANE_DEG) & (np.array([s["length_m"] for s in strokes]) >= LANE_LONG_M)] = 1
    for members in chains:
        ks = [k for k, _, _ in members]
        ends = np.vstack([strokes[k]["pts"] for k in ks])
        span = float(np.linalg.norm(ends.max(axis=0) - ends.min(axis=0)))
        if len(ks) < CHAIN_MIN and span < CHAIN_LONG_M:
            continue
        for k in ks:
            if not sure[k] or angle[k] <= LANE_DEG:
                labels[k] = 1
    off = has & (coherence >= OFF_COHERENCE) & (angle >= OFF_DEG)
    labels[off] = -1
    labels[inside(strokes, symbols)] = -1
    return labels


def inside(strokes: list[dict[str, Any]], shapes: list[Polygon]) -> np.ndarray:
    """Which strokes lie in one of the shapes, or within INSIDE_M of it, for INSIDE_SHARE of their length."""
    out = np.zeros(len(strokes), dtype=bool)
    if strokes and shapes:
        near = shapely.unary_union([p.buffer(INSIDE_M) for p in shapes])
        shapely.prepare(near)
        lines = np.array([LineString(s["pts"]) for s in strokes], dtype=object)
        touching = np.flatnonzero(shapely.intersects(near, lines))
        within = shapely.length(shapely.intersection(lines[touching], near))
        out[touching[within >= INSIDE_SHARE * shapely.length(lines[touching])]] = True
    return out


def off_course(strokes: list[dict[str, Any]], field: Any, degrees: float) -> np.ndarray:
    """Which strokes lie at least `degrees` off the field's course where the field is sure of it
    (LANE_COHERENCE); True as well where the field knows nothing."""
    n = len(strokes)
    if not n:
        return np.zeros(0, dtype=bool)
    if field is None:
        return np.ones(n, dtype=bool)
    mids = np.array([s["pts"][len(s["pts"]) // 2] for s in strokes])
    chords = np.array([s["pts"][-1] - s["pts"][0] for s in strokes])
    dirs = chords / np.maximum(np.linalg.norm(chords, axis=1), 1e-9)[:, None]
    course = field.orientation_at(mids)
    sure = (np.linalg.norm(course, axis=1) > 0.5) & (field.coherence_at(mids) >= LANE_COHERENCE)
    angle = np.degrees(np.arccos(np.clip(np.abs((dirs * course).sum(axis=1)), 0.0, 1.0)))
    return ~sure | (angle >= degrees)


def symbol_shapes(arrows: list[dict[str, Any]], crossings: list[dict[str, Any]], lines: list[dict[str, Any]] = ()
                  ) -> list[Polygon]:
    """The ground the arrows cover (their hulls: what lies in the bend of one is no lane line either), the stripes
    and squares of the crossings, and the blocks of the stop and give-way lines (rows.find), as polygons."""
    out = []
    for a in arrows:
        ring = a.get("outline") or []
        if len(ring) >= 3:
            out.append(Polygon(ring).convex_hull)
    painted = [ring for z in crossings for ring in z.get("stripes", [])]
    painted += [rings[0] for x in lines for rings in x.get("shape", [])]
    out += [Polygon(ring) for ring in painted if len(ring) >= 3]
    return [p for p in out if p.is_valid and not p.is_empty]


def classify(strokes: list[dict[str, Any]], hatched: list[dict[str, Any]], field: Any,
             chains: list[list[tuple[int, bool, Any]]], symbols: list[Polygon]) -> dict[str, Any]:
    """{"keep": [bool per stroke], "labels": the weak labels, "votes": the symbol share per stroke (NaN where
    labelled or no vote was taken), "summary": the counts for lanes.json}. The hatched strokes, which the
    tracer left out already, are symbol examples for the vote."""
    n = len(strokes)
    labels = weak_labels(strokes, field, chains, symbols)
    hatched = [s for s, off in zip(hatched, off_course(hatched, field, HATCH_OFF_DEG)) if off]
    rows = features(strokes + hatched, field)
    lab_all = np.concatenate([labels, -np.ones(len(hatched), dtype=int)])
    votes = np.full(n, np.nan)
    keep = labels >= 0
    sure = rows[:n, 4] >= LANE_COHERENCE
    n_lane, n_sym = int((lab_all > 0).sum()), int((lab_all < 0).sum())
    voted = 0
    if n_lane >= MIN_LABELLED and n_sym >= MIN_LABELLED and (labels == 0).any():
        labelled = lab_all != 0
        x = rows[labelled]
        centre, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-9] = 1.0
        tree = cKDTree((x - centre) / scale)
        kind = lab_all[labelled]
        unl = np.flatnonzero(labels == 0)
        _, idx = tree.query((rows[unl] - centre) / scale, k=min(K, len(x)))
        idx = np.atleast_2d(idx)
        for i, nb in zip(unl, idx):
            kinds = kind[nb]
            sym = float((kinds < 0).sum()) / n_sym
            lane = float((kinds > 0).sum()) / n_lane
            votes[i] = sym / (sym + lane) if sym + lane > 0 else 0.0
            if votes[i] >= DROP_SHARE and sure[i]:
                keep[i] = False
                voted += 1
    return {"keep": keep.tolist(), "labels": labels, "votes": votes,
            "summary": {"strokes": n, "lane_examples": int((labels > 0).sum()),
                        "symbol_examples": int((labels < 0).sum()) + len(hatched),
                        "dropped_by_rule": int((labels < 0).sum()), "dropped_by_vote": voted,
                        "voted": bool(n_lane >= MIN_LABELLED and n_sym >= MIN_LABELLED)}}
