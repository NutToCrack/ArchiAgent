"""Detailed bridges for the CAD export: one parametric template per structure type, from open data only.

A bridge's parameters live in 00-gis/bridges.json (see Params), one entry per bridge, so Claude or the user can
correct them after looking at the orthophoto or Mapillary photos, and the next export uses the edited file. Entries
are never overwritten: an export adds the bridges the file lacks, with defaults, and marks every default as guessed
(`guessed`), as buildings with a guessed height are marked.

Open data gives a deck's width and what it carries (OpenStreetMap, through OpenFreeMap tiles) and its height
(GUGiK's surface model, bridges.py). It does not give the structure type: OpenFreeMap's tiles carry no
`bridge:structure`, and the public Overpass servers turn automated clients away. So a bridge starts as a beam; the
type, and the pylons of a cable-stayed or the towers of a suspension bridge, are set in bridges.json.

Parts are separate solids, each of a kind of its own (a layer in every format):
  deck (bridges.py), sidewalks, railings, piers, abutments (cad.py), pylons, cables, superstructure (arch ribs,
  truss members, suspension cables).
Nothing here uses Google imagery: it is neither fetched nor analysed.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString

from . import bridges as deck_shapes

TYPES = ("beam", "arch", "truss", "cable-stayed", "suspension")
KINDS = ("bridge_sidewalks", "bridge_railings", "piers", "pylons", "cables", "superstructure")

SIDEWALK_RISE_M = 0.15  # a sidewalk stands this far above the carriageway
SIDEWALK_MIN_DECK_M = 9.0  # a road deck narrower than this carries no sidewalks of its own
SIDEWALK_M = 1.5
RAILING_M = 1.1  # the height of a railing above the walking surface
RAILING_T_M = 0.1
CABLE_R_M = 0.08
HANGER_R_M = 0.04
PIER_SPAN_M = {"beam": 40.0, "truss": 60.0}  # piers along a span longer than this; the other types need none
PIER_LEN_M = 2.0
PIER_CLEAR_M = 2.5  # no pier under a deck closer than this to the ground
PYLON_LEG_R_M = 0.7
PYLON_RISE = 0.22  # a default pylon stands this share of the span above the deck
CABLE_STEP_M = 12.0
ARCH_RISE = 1 / 6  # a default arch rises this share of its span
SAG = 1 / 10  # a suspension cable's sag, as a share of the span between towers
HANGER_STEP_M = 10.0
PANEL_M = 6.0  # a truss's panel length


def key_of(chain: np.ndarray, origin: tuple[float, float]) -> str:
    """A bridge's name in bridges.json: from where its main line runs (EPSG:2180, whole 5 m and 10 m), not from
    OpenStreetMap numbering, which changes with every fetch."""
    c = np.asarray(chain, dtype=np.float64) + origin
    mid = c[len(c) // 2]
    length = float(np.hypot(*np.diff(c, axis=0).T).sum())
    text = f"{round(mid[0] / 5) * 5}:{round(mid[1] / 5) * 5}:{round(length / 10) * 10}"
    return "b" + hashlib.sha1(text.encode()).hexdigest()[:8]


def default_params(deck: deck_shapes.Deck, chain: np.ndarray) -> dict[str, Any]:
    """What a bridge is when nothing says otherwise: a beam with the sidewalks and railings its kind usually has."""
    width = 2.0 * max(deck.half_width) if deck.half_width else 7.0
    walks = deck.kind == "road" and width >= SIDEWALK_MIN_DECK_M
    length = float(np.hypot(*np.diff(chain, axis=0).T).sum())
    return {
        "type": "beam", "name": "", "carries": deck.kind, "length_m": round(length, 1), "width_m": round(width, 2),
        "sidewalk_m": SIDEWALK_M if walks else 0.0, "railing_m": RAILING_M if deck.kind != "rail" else 0.0,
        "pier_span_m": PIER_SPAN_M["beam"],
        "guessed": ["type", "sidewalk_m", "railing_m", "pier_span_m"],
        "source": "defaults; OpenStreetMap gives the width and what the bridge carries",
    }


def with_type_defaults(p: dict[str, Any], length: float) -> dict[str, Any]:
    """The parameters of the bridge's type that the entry lacks, marked as guessed."""
    out, guessed = dict(p), list(p.get("guessed", []))

    def need(name: str, value: Any) -> None:
        if name not in out:
            out[name] = value
            guessed.append(name)

    t = out.get("type", "beam")
    if t == "cable-stayed":
        need("pylons", [{"s_m": round(0.5 * length, 1), "height_m": round(max(15.0, PYLON_RISE * length), 1),
                         "shape": "A"}])
        need("cable_step_m", CABLE_STEP_M)
    elif t == "suspension":
        need("pylons", [{"s_m": round(0.2 * length, 1), "height_m": round(SAG * 0.6 * length + 8.0, 1), "shape": "H"},
                        {"s_m": round(0.8 * length, 1), "height_m": round(SAG * 0.6 * length + 8.0, 1), "shape": "H"}])
        need("hanger_step_m", HANGER_STEP_M)
    elif t == "arch":
        need("rise_m", round(ARCH_RISE * length, 1))
        need("hanger_step_m", HANGER_STEP_M)
    elif t == "truss":
        need("truss_height_m", round(min(8.0, max(3.0, length / 10)), 1))
    out["guessed"] = list(dict.fromkeys(guessed))
    return out


# ----------------------------------------------------------------------------- meshes


def _arrays(m: Any) -> tuple[np.ndarray, np.ndarray]:
    mesh = m.to_mesh()
    return (np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3], np.asarray(mesh.tri_verts, dtype=np.int64))


def _rods(segments: list[tuple[np.ndarray, np.ndarray]], radius: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Cylinders between pairs of 3D points, as one mesh."""
    import trimesh

    parts = [trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=8)
             for a, b in segments if float(np.linalg.norm(np.asarray(b) - np.asarray(a))) > 1e-3]
    if not parts:
        return None
    m = trimesh.util.concatenate(parts)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def _frame(chain: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s, pts, tan = deck_shapes.sample_chain(chain, step)
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
    return s, pts, nrm


def _at(s_all: np.ndarray, pts: np.ndarray, nrm: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([np.interp(s, s_all, pts[:, 0]), np.interp(s, s_all, pts[:, 1])]),
            np.array([np.interp(s, s_all, nrm[:, 0]), np.interp(s, s_all, nrm[:, 1])]))


def build(deck: deck_shapes.Deck, chain: np.ndarray, p: dict[str, Any], ground_at: Any, area: Any
          ) -> dict[str, list[dict[str, Any]]]:
    """The parts of a bridge, from its parameters: {kind: [{"name", "vertices", "faces"}, ...]}.

    chain: the main centreline, in the frame's metres; ground_at gives the ground's height at (n, 2) points; area
    is a manifold CrossSection everything is cut to (the clip, or the grid's box)."""
    parts: dict[str, list[dict[str, Any]]] = {k: [] for k in KINDS}
    top = deck.top
    hw = max(deck.half_width) if deck.half_width else 3.5
    s_all, pts, nrm = _frame(chain)
    length = float(s_all[-1])
    outline = deck.outline
    centre = LineString(chain)

    def add(kind: str, name: str, arrays: tuple[np.ndarray, np.ndarray] | None) -> None:
        if arrays is not None and len(arrays[1]):
            parts[kind].append({"name": name, "vertices": arrays[0], "faces": arrays[1]})

    def solid(shape: Any, rise: float, thick: float, name: str, kind: str, step: float = 2.0) -> None:
        if shape is None or shape.is_empty:
            return
        cs = deck_shapes.to_cross_section(shape) ^ area
        if cs.is_empty():
            return
        m = deck_shapes.deck_solid(cs, lambda q, r=rise: top(q) + r, thick, step=step)
        add(kind, name, _arrays(m))

    walk = float(p.get("sidewalk_m", 0.0) or 0.0)
    inset = 0.25  # the railing and the sidewalk's outer edge sit this far inside the deck's edge
    if walk > 0 and hw - inset > walk:
        inner = centre.buffer(hw - inset - walk, cap_style="flat")
        walks = outline.buffer(-inset).difference(inner)
        solid(walks, SIDEWALK_RISE_M, SIDEWALK_RISE_M, "Sidewalks", "bridge_sidewalks")
    rail = float(p.get("railing_m", 0.0) or 0.0)
    if rail > 0:
        base = SIDEWALK_RISE_M if walk > 0 else 0.0
        for side in (1, -1):
            edge = centre.offset_curve(side * (hw - inset - RAILING_T_M)) if hw > inset + 0.5 else None
            if edge is not None and not edge.is_empty:
                line = edge if edge.geom_type == "LineString" else max(edge.geoms, key=lambda g: g.length)
                solid(line.buffer(RAILING_T_M / 2, cap_style="flat"), base + rail, rail,
                      f"Railing {'left' if side > 0 else 'right'}", "bridge_railings")

    # piers under long beam and truss spans, and under the approach spans of the others
    span = float(p.get("pier_span_m") or 0.0)
    if span > 0 and length > span:
        n = int(math.ceil(length / span))
        for k in range(1, n):
            q, nr = _at(s_all, pts, nrm, length * k / n)
            g = float(np.nanmin(ground_at(np.array([q]))))
            under = float(top(np.array([q]))[0]) - deck_shapes.DECK_M
            if not np.isfinite(g) or under - g < PIER_CLEAR_M:
                continue
            t = np.array([nr[1], -nr[0]])
            w = 0.6 * hw
            foot = shapely.geometry.Polygon([q - t * PIER_LEN_M / 2 - nr * w, q + t * PIER_LEN_M / 2 - nr * w,
                                             q + t * PIER_LEN_M / 2 + nr * w, q - t * PIER_LEN_M / 2 + nr * w])
            cs = deck_shapes.to_cross_section(foot) ^ area
            if cs.is_empty():
                continue
            m = deck_shapes.pier_solid(cs, top, g - 0.3, deck_shapes.DECK_M, step=2.0)
            add("piers", f"Pier {k}", _arrays(m))

    kind = p.get("type", "beam")
    deck_z = lambda q: float(top(np.array([q]))[0])  # noqa: E731

    def p3(q: np.ndarray, z: float) -> np.ndarray:
        return np.array([q[0], q[1], z])

    def edge(s: float, side: float, lift: float = 0.0) -> np.ndarray:
        q, nr = _at(s_all, pts, nrm, s)
        e = q + nr * side * (hw - inset)
        return p3(e, deck_z(e) + lift)

    if kind in ("cable-stayed", "suspension"):
        pylons = p.get("pylons") or []
        tops = []
        for i, py in enumerate(pylons):
            s0, h = float(py["s_m"]), float(py["height_m"])
            q, nr = _at(s_all, pts, nrm, s0)
            z0 = deck_z(q)
            g = float(np.nanmin(ground_at(np.array([q]))))
            foot = z0 - deck_shapes.DECK_M if not np.isfinite(g) else min(g, z0 - deck_shapes.DECK_M) - 0.3
            shape = py.get("shape", "A")
            apex = p3(q, z0 + h)
            legs = []
            side_x = hw * (0.9 if shape == "H" else 0.7)
            for side in (1, -1):
                base = p3(q + nr * side * side_x, foot)
                top_pt = apex if shape == "A" else p3(q + nr * side * side_x, z0 + h)
                legs.append((base, top_pt))
            if shape == "H":
                legs.append((p3(q + nr * side_x, z0 + 0.85 * h), p3(q - nr * side_x, z0 + 0.85 * h)))
            elif shape == "I":
                legs = [(p3(q, foot), apex)]
            add("pylons", f"Pylon {i + 1}", _rods(legs, PYLON_LEG_R_M))
            tops.append((s0, h, z0, shape))
        cables: list[tuple[np.ndarray, np.ndarray]] = []
        if kind == "cable-stayed":
            step = float(p.get("cable_step_m") or CABLE_STEP_M)
            for s0, h, z0, shape in tops:
                reach = min(0.4 * length, 6 * h)
                for direction in (1, -1):
                    ss = np.arange(step, reach, step)
                    for j, d in enumerate(ss):
                        s = s0 + direction * d
                        if not 0 < s < length:
                            continue
                        z_anchor = z0 + h * (0.95 - 0.35 * j / max(1, len(ss) - 1))  # a fan: the far cables lower
                        q0, nr0 = _at(s_all, pts, nrm, s0)
                        for side in (1, -1):
                            cables.append((p3(q0, z_anchor), edge(s, side, 0.0)))
            add("cables", "Stay cables", _rods(cables, CABLE_R_M))
        else:
            if len(tops) >= 2:
                (sa, ha, za, _), (sb, hb, zb, _) = tops[0], tops[-1]
                sag = SAG * (sb - sa)
                step = float(p.get("hanger_step_m") or HANGER_STEP_M)
                for side in (1, -1):
                    ca, cb = edge(sa, side), edge(sb, side)
                    ca[2], cb[2] = za + ha, zb + hb
                    span_pts, hangers = [], []
                    for s in np.arange(sa, sb + 1e-6, 2.0):
                        u = (s - sa) / (sb - sa)
                        z = ca[2] + (cb[2] - ca[2]) * u - 4 * sag * u * (1 - u)
                        e = edge(s, side)
                        span_pts.append(np.array([e[0], e[1], z]))
                    add("superstructure", f"Main cable {'left' if side > 0 else 'right'}",
                        _rods(list(zip(span_pts[:-1], span_pts[1:])), 0.25))
                    for s in np.arange(sa + step, sb - 1e-6, step):
                        e = edge(s, side)
                        u = (s - sa) / (sb - sa)
                        z = ca[2] + (cb[2] - ca[2]) * u - 4 * sag * u * (1 - u)
                        hangers.append((np.array([e[0], e[1], z]), e))
                    add("cables", f"Hangers {'left' if side > 0 else 'right'}", _rods(hangers, HANGER_R_M))
    elif kind == "arch":
        rise = float(p.get("rise_m") or ARCH_RISE * length)
        step = float(p.get("hanger_step_m") or HANGER_STEP_M)
        for side in (1, -1):
            rib, hangers = [], []
            for s in np.arange(0.0, length + 1e-6, 2.0):
                e = edge(min(s, length), side)
                u = s / length
                rib.append(np.array([e[0], e[1], e[2] + 4 * rise * u * (1 - u)]))
            add("superstructure", f"Arch rib {'left' if side > 0 else 'right'}", _rods(list(zip(rib[:-1], rib[1:])), 0.4))
            for s in np.arange(step, length - 1e-6, step):
                e = edge(s, side)
                u = s / length
                hangers.append((np.array([e[0], e[1], e[2] + 4 * rise * u * (1 - u)]), e))
            add("cables", f"Hangers {'left' if side > 0 else 'right'}", _rods(hangers, HANGER_R_M))
    elif kind == "truss":
        h = float(p.get("truss_height_m") or 5.0)
        members = []
        for side in (1, -1):
            n = max(1, int(round(length / PANEL_M)))
            xs = np.linspace(0.0, length, n + 1)
            low = [edge(s, side) for s in xs]
            high = [e + np.array([0, 0, h]) for e in low]
            members += list(zip(low[:-1], low[1:])) + list(zip(high[:-1], high[1:])) + list(zip(low, high))
            members += [(low[i], high[i + 1]) if i % 2 == 0 else (high[i], low[i + 1]) for i in range(n)]
        add("superstructure", "Truss members", _rods(members, 0.15))
    return parts
