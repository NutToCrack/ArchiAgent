"""Solid stop lines (P-12), laid on the photo as the regulation draws them: a band of paint half a metre wide across the
lanes that stop.

Read as any thick paint across the lanes, as they were before, nine in ten were something else: the gap between two
parked cars, a kerb, the parapet of a bridge, a van's front, the arm of a traffic light. P-12 goes with a STOP sign and
is rare; what stands at traffic lights is a row of blocks (P-14, rows.py).

1. Patches. Paint thicker than any lane line, each patch with the axes of its pixels, the pieces of one bar put back
   together. A patch only says where to look.
2. Bands. The photo's profile across the patch is compared with the drawing at every step along it, and the band is
   followed both ways to where its paint ends. A wide lane line and a double one look much like a band once blurred, so
   their drawings are laid on it as well.
3. Choice. `against` says what speaks against a band: another drawing fits better, other ground on its other side, a
   colour, a place inside a carriageway that it runs along, too short or too long.
4. Blocks. A row of blocks half a metre wide is such a band too, with a gap in every metre: rows.find reads it from the
   band. What find() gives are the bands without gaps that have no row, no crossing, no arrow and no other band on them
   or beside them.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString

from . import masks
from .markings import STOP_LINE_M
from .rows import BLUR_M, LIGHT, PAINT_V

CORE_M = 0.19  # paint with half width over this is thick: a 0.5 m bar blurs to 0.6, a 0.24 m line to 0.3
GROW_M = 0.2  # the thick core grown back by this is the patch, without the lane line that touches it
PATCH_WIDTH_M = (0.15, 1.0)  # a patch this wide and this long is looked at
PATCH_LENGTH_M = 1.5
ON_ROAD = 0.7  # the share of a patch's pixels on the carriageway the photo shows
PARALLEL_DEG = 15.0  # pieces of one bar run parallel within this
JOIN_ACROSS_M = 0.3  # and lie within this of each other's course
JOIN_ALONG_M = 1.2  # with at most this much worn away between them
JOIN_SHORT_M = 0.6  # a piece shorter than this has no course of its own to agree with

STEP_M = 0.05  # the photo about a band is looked at this often,
ALONG_M = 17.0  # this far each way along it from the middle of a patch
ACROSS_M, SWAY_M = 0.8, 0.15  # and this far across, its middle off the axis by up to this much
DRAWN = {"band": ((-0.25, 0.25),), "wide line": ((-0.12, 0.12),), "double line": ((-0.18, -0.06), (0.06, 0.18)),
         "double line apart": ((-0.24, -0.12), (0.12, 0.24))}
MIDDLE_M, BESIDE_M = 0.15, 0.45  # paint lies within the one of the middle, and nothing but ground beyond the other
THERE, HALF = 0.75, 0.5  # there is band where the drawing fits this well, and better than a wide line's, and the paint
# stands out this share of its height
MEND_M, PIECE_M = 0.35, 0.4  # over a gap as short as this it goes on, and past a longer one in a piece this long
FIT_MIN, OWN_MIN = 0.9, 0.85  # a band's middle profile correlates with the drawing this well, and a usual step of it,
OTHER_MORE = 0.02  # and the other drawings no better than by this
SOLID_MIN, ROW_MIN = 0.7, 0.4  # this share of a line's length does, and this share of a row of blocks
GAP_MAX = 0.4  # with more of the paint gone than this at one place in every metre it is a row of blocks,
GROUND_M = 1.3  # seen against the usual ground of this much of it: one half may lie in the shade
SIDES_MIN = 0.85  # the ground on its two sides is as bright within this
ROAD_MIN = 0.9  # and is carriageway
TINT_MAX = 15.0  # paint is white: it stands out of the ground alike in red, green and blue.
SHADE_V = 100.0  # But ground darker than this has only the sky's light, in which white is blue, by COLD_MAX at the
COLD_MAX, WARM_MAX = 40.0, 10.0  # most, and what is warmer than its ground by WARM_MAX is a strip of sun
LENGTH_M = (2.1, 20.0)  # across the lanes that stop, one or several; a van's front is 2 m
ACROSS_MIN = 0.4  # the share of it on a carriageway that it lies across
EDGE_MIN = 0.55  # at the mouth of a side street it lies along the main road, this far out from the middle to the edge
PAST_M, PAST_MAX = (0.3, 2.3), 0.5  # with paint on more than this share of the way past both of its ends, line or band,
# it is a part of something longer: a parapet, a kerb
STRIPE_M, STRIPE_DEG = 2.0, 20.0  # within these of a zebra it is a stripe more (the one between them may be worn away),
ALONE_M = 1.5  # and so it is with another band as near as this
READ_SHARE, READ_M = 0.4, 0.25  # a band with this much of its length on a crossing or a row, or this near, is theirs


def _fit(pts: np.ndarray) -> dict[str, Any]:
    """A rectangle on the points' own axes: centre, unit long axis, normal, length and width."""
    c = pts.mean(axis=0)
    q = pts - c
    w, v = np.linalg.eigh(q.T @ q / max(len(pts), 1))
    u = v[:, int(np.argmax(w))]
    n = np.array([-u[1], u[0]])
    along = q @ u
    # the width from the mean distance off the axis (a quarter of the width for a filled rectangle), which a
    # bulge where a lane line crosses the bar hardly moves, where the extent would take the bulge whole
    return {"centre": c, "axis": u, "normal": n, "length": float(np.ptp(along)),
            "width": 4 * float(np.abs(q @ n).mean())}


def patches(paint: np.ndarray, looked: np.ndarray, photo: Any) -> list[dict[str, Any]]:
    """Every patch of thick paint on the carriageway with the rectangle of its core, in EPSG:2180."""
    px = photo.pixel
    core = masks.depth(paint, CORE_M / px) > CORE_M / px
    if not core.any():
        return []
    # a lane line that touches or crosses the bar is no core, so it neither joins two stripes nor widens one
    cores, _ = ndimage.label(core, structure=np.ones((3, 3), dtype=int))
    labels = np.where(paint, masks.spread(cores, GROW_M / px), 0)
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
    return [_fit(pts) for pts, on_road in _merged(pieces) if on_road >= ON_ROAD and len(pts) >= 2]


def _merged(pieces: list[tuple[np.ndarray, int, float]]) -> list[tuple[np.ndarray, float]]:
    """Pieces of one bar put back together: a worn stop line or one a shadow cuts reads as several patches in a
    row. Two pieces that run the same way (PARALLEL_DEG), lie within JOIN_ACROSS_M of each other's course and have at
    most JOIN_ALONG_M between their ends along it are one bar. Each bar comes with its points and its share on the
    carriageway."""
    fits = [(_fit(p), p, n_paint, on) for p, n_paint, on in pieces if len(p) >= 2]
    parent = list(range(len(fits)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_par = np.cos(np.radians(PARALLEL_DEG))
    for i, (a, *_) in enumerate(fits):
        for j in range(i + 1, len(fits)):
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
    for i in range(len(fits)):
        groups.setdefault(root(i), []).append(i)
    return [(np.vstack([fits[i][1] for i in members]),
             float(np.average([fits[i][3] for i in members], weights=[fits[i][2] for i in members])))
            for members in groups.values()]


def _across() -> np.ndarray:
    """The places looked at across a band, from its axis."""
    return np.arange(-ACROSS_M - SWAY_M, ACROSS_M + SWAY_M + STEP_M / 2, STEP_M)


@lru_cache(maxsize=1)
def _drawings() -> dict[str, np.ndarray]:
    """How strong the paint of each drawing is across it once blurred, less its mean and of length one."""
    fine = STEP_M / 5
    y = np.arange(-1.5, 1.5, fine) + fine / 2
    out = {}
    for name, stripes in DRAWN.items():
        on = np.sum([(y > a) & (y < b) for a, b in stripes], axis=0, dtype=float)
        mark = np.interp(_across()[_places(0)], y, ndimage.gaussian_filter1d(on, BLUR_M / fine))
        mark -= mark.mean()
        out[name] = mark / np.linalg.norm(mark)
    return out


def _places(move: int) -> slice:
    """Which of the places across are ACROSS_M each way of the axis moved by `move` steps."""
    k = int(round(SWAY_M / STEP_M))
    return slice(k + move, len(_across()) - k + move)


def _alike(profiles: np.ndarray, mark: np.ndarray) -> np.ndarray:
    """How well profiles (their last axis) correlate with a drawing."""
    p = profiles - profiles.mean(axis=-1, keepdims=True)
    return p @ mark / np.maximum(np.linalg.norm(p, axis=-1), 1e-6)


def _stretch(on: np.ndarray, middle: slice) -> tuple[int, int] | None:
    """(first, last) step of the band: the longest piece about the patch's middle, and at either end the next one in
    line as long as there is one."""
    ends = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]]))).reshape(-1, 2)
    pieces: list[list[int]] = []
    for a, b in ends.tolist():
        if pieces and (a - pieces[-1][1]) * STEP_M <= MEND_M:
            pieces[-1][1] = b
        else:
            pieces.append([a, b])
    pieces = [p for p in pieces if (p[1] - p[0]) * STEP_M >= PIECE_M]
    held = [min(b, middle.stop) - max(a, middle.start) for a, b in pieces]
    if not held or max(held) <= 0:
        return None
    k = m = int(np.argmax(held))
    while k > 0 and (pieces[k][0] - pieces[k - 1][1]) * STEP_M <= JOIN_ALONG_M:
        k -= 1
    while m < len(pieces) - 1 and (pieces[m + 1][0] - pieces[m][1]) * STEP_M <= JOIN_ALONG_M:
        m += 1
    return pieces[k][0], pieces[m][1] - 1


def _gap(level: np.ndarray) -> float:
    """How much less a band's paint stands out at places a metre apart than between them, wherever that is most: all
    of it (1) in a row of fresh blocks, none of it (0) in a solid line."""
    s, end = np.arange(len(level)) * STEP_M, (len(level) - 1) * STEP_M
    out = 0.0
    for first in np.arange(0.3, 1.3, STEP_M):
        places = np.arange(first, end - 0.3 + 1e-9, 1.0)
        off = np.abs((s - first + 0.5) % 1.0 - 0.5)  # from the nearest of them
        if len(places):
            held = np.median([level[np.abs(s - q) <= 0.08].mean() for q in places])
            out = max(out, 1 - float(held) / max(float(np.median(level[off >= 0.25])), 1.0))
    return out


def _look(c: np.ndarray, u: np.ndarray, t: np.ndarray, bright: np.ndarray, photo: Any) -> dict[str, np.ndarray]:
    """What the photo shows at every step `t` along an axis: how well the band's drawing fits across it ("own") and the
    wide line's ("narrow"), how far off the axis the band's fits best ("off"), the ground on the lighter and the darker
    side ("high", "low"), how far the middle stands out of the lighter one ("height"), the profile across, and the
    pixels ("i", "j") with whether they are on the photo."""
    y, marks, k = _across(), _drawings(), int(round(SWAY_M / STEP_M))
    v = np.array([-u[1], u[0]])
    at = c + t[:, None, None] * u + y[None, :, None] * v
    i = np.floor((photo.n1 - at[..., 1]) / photo.px_n).astype(int)
    j = np.floor((at[..., 0] - photo.e0) / photo.px_e).astype(int)
    inside = (i >= 0) & (j >= 0) & (i < photo.h) & (j < photo.w)
    i, j = np.where(inside, i, 0), np.where(inside, j, 0)
    cut = ndimage.uniform_filter1d(np.where(inside, bright[i, j], 0).astype(np.float32), 3, axis=0)
    moved = np.stack([cut[:, _places(m)] for m in range(-k, k + 1)])  # moves x steps along x places across
    fit = _alike(moved, marks["band"])
    best = fit.argmax(axis=0)
    profile = moved[best, np.arange(len(t))]
    middle, left, right = _parts()
    sides = np.median(profile[:, left], axis=1), np.median(profile[:, right], axis=1)
    level = profile[:, middle].mean(axis=1)
    return {"own": fit.max(axis=0), "narrow": _alike(moved, marks["wide line"]).max(axis=0), "off": (best - k) * STEP_M,
            "low": np.minimum(*sides), "high": np.maximum(*sides), "level": level, "height": level - np.maximum(*sides),
            "profile": profile, "i": i[:, _places(0)], "j": j[:, _places(0)], "inside": inside.all(axis=1)}


def _parts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which places across are the band's middle, and which the ground to its left and to its right."""
    y = _across()[_places(0)]
    return np.abs(y) <= MIDDLE_M, y >= BESIDE_M, y <= -BESIDE_M


def _band(patch: dict[str, Any], bright: np.ndarray, road: np.ndarray, photo: Any) -> dict[str, Any] | None:
    """The band of paint a patch is part of, from one end to the other, with how like the drawing it is."""
    c, u, length = patch["centre"], patch["axis"], patch["length"] + 2 * CORE_M
    t = np.arange(-ALONG_M, ALONG_M + STEP_M / 2, STEP_M)
    for turn in range(3):
        x = _look(c, u, t, bright, photo)
        about = slice(*np.searchsorted(t, (-length / 2, length / 2)))
        sure = x["own"][about] >= THERE
        if sure.sum() * STEP_M < PIECE_M:
            return None
        on = (x["own"] >= np.maximum(THERE, x["narrow"])) & x["inside"] \
            & (x["height"] >= HALF * np.median(x["height"][about][sure]))
        ends = _stretch(on, about)
        if ends is None:
            return None
        a, b = ends
        if turn < 2:  # the axis through the middles of the paint
            s = a + np.flatnonzero(on[a:b + 1])
            tilt, off = np.polyfit(t[s], x["off"][s], 1)
            v, turned = np.array([-u[1], u[0]]), u + tilt * np.array([-u[1], u[0]])
            c, u, length = c + off * v + (t[a] + t[b]) / 2 * turned, turned / np.hypot(1.0, tilt), t[b] - t[a]
    s = slice(a, b + 1)
    height = float(np.median(x["height"][s][on[s]]))
    usual = np.median(x["profile"][s][on[s]], axis=0)
    fits = {name: float(_alike(usual, mark)) for name, mark in _drawings().items()}
    middle, left, right = _parts()
    i, j = x["i"][s], x["j"][s]
    colour = photo.rgb[i, j].astype(np.float32)
    apart = np.median(colour[:, middle], axis=(0, 1)) - np.median(colour[:, left | right], axis=(0, 1))
    painted = (np.maximum(x["own"], x["narrow"]) >= THERE) & (x["height"] >= 0.4 * height)
    near, far = (int(round(d / STEP_M)) for d in PAST_M)
    past = [q.mean() if len(q) else 0.0 for q in (painted[max(a - far, 0):max(a - near, 0)], painted[b + near:b + far])]
    return {"c": c + (t[a] + t[b]) / 2 * u, "u": u, "length": float(t[b] - t[a] + STEP_M), "fit": fits.pop("band"),
            "other": max(fits.values()), "own": float(np.median(x["own"][s])), "solid": float(on[s].mean()),
            "height": height, "base": float(np.median(x["high"][s])), "past": float(min(past)),
            "gap": _gap(x["level"][s] - ndimage.median_filter(x["high"][s], int(GROUND_M / STEP_M))),
            "tint": float(np.ptp(apart)), "warm": float(apart[0] - apart[2]),
            "sides": float(np.median(x["low"][s] / np.maximum(x["high"][s], 1.0))),
            "road": float(min(road[i, j][:, left].mean(), road[i, j][:, right].mean()))}


def against(z: dict[str, Any], hulls: list[tuple[Any, dict[str, Any]]] = ()) -> list[str]:
    """What speaks against a band being half-metre paint across the lanes; nothing for one that is. `hulls` are the
    zebras' outlines, each with its zebra: beside one and along its stripes a band is a stripe more. The limits were
    set on the lines at 72 STOP signs of twelve Polish cities, and on all thick paint of 36 towns (2026-12-23)."""
    out = []
    if not LENGTH_M[0] <= z["length"] <= LENGTH_M[1]:
        out.append("length")
    if z["fit"] < FIT_MIN or z["own"] < OWN_MIN or z["solid"] < ROW_MIN:
        out.append("fit")
    if z["other"] > z["fit"] + OTHER_MORE:
        out.append("lane line")
    if z["sides"] < SIDES_MIN:
        out.append("edge")
    if z["road"] < ROAD_MIN:
        out.append("off the road")
    shade = z["base"] <= SHADE_V
    if z["tint"] > (COLD_MAX if shade and z["warm"] < 0 else TINT_MAX) or shade and z["warm"] > WARM_MAX:
        out.append("colour")
    if z["height"] < min(max(PAINT_V[0] * z["base"], PAINT_V[1]), PAINT_V[2]):
        out.append("pale")
    if z["height"] > LIGHT * z["base"]:
        out.append("light")
    if z["past"] > PAST_MAX:
        out.append("goes on")
    if z["across"] < ACROSS_MIN or z["edge"] < EDGE_MIN:
        out.append("along")
    if any(_parallel(z["u"], np.asarray(c["axis"])) and _beside(z, h, STRIPE_M) for h, c in hulls):
        out.append("stripe")
    return out


def _parallel(u: np.ndarray, v: np.ndarray) -> bool:
    return abs(float(u @ v)) >= np.cos(np.radians(STRIPE_DEG))


def _beside(z: dict[str, Any], shape: Any, reach: float) -> bool:
    """Whether a shape lies within reach on either side of a band, along half of it at least and not past its ends."""
    p = shapely.get_coordinates(z["shape"].buffer(reach, cap_style="flat").intersection(shape))
    return len(p) > 0 and float(np.ptp(p @ z["u"])) > 0.5 * z["length"]


def _crosses(c: np.ndarray, u: np.ndarray, length: float, lines: Any) -> float:
    """The share of a band that lies on a carriageway it runs across."""
    return lines.across(c + np.linspace(-0.45, 0.45, max(3, int(length / 0.5)))[:, None] * length * u, u)


def bands(paint: np.ndarray, looked: np.ndarray, bright: np.ndarray, road: np.ndarray, zebras: list[dict[str, Any]],
          lines: Any, photo: Any) -> list[dict[str, Any]]:
    """Every band of paint half a metre wide that lies across a road and on no zebra, with what speaks against it
    ("against"), the longest first: solid stop lines, rows of blocks and the stripes of a zebra that was not read.
    `lines` is the roads' (zebras.Roads)."""
    hulls = [(shapely.multipoints(np.vstack(z["stripes"])).convex_hull, z) for z in zebras]
    read = shapely.union_all([h for h, _ in hulls])
    shapely.prepare(read)
    found = []
    for patch in patches(paint, looked, photo):
        length = patch["length"] + 2 * CORE_M
        if length < PATCH_LENGTH_M or not PATCH_WIDTH_M[0] <= patch["width"] + 2 * CORE_M <= PATCH_WIDTH_M[1] \
                or read.intersects(shapely.Point(patch["centre"])) \
                or _crosses(patch["centre"], patch["axis"], length, lines) < ACROSS_MIN / 2:
            continue
        z = _band(patch, bright, road, photo)
        if z is None:
            continue
        z["line"] = np.array([z["c"] - z["u"] * z["length"] / 2, z["c"] + z["u"] * z["length"] / 2])
        z["shape"] = LineString(z["line"])
        z["across"], z["edge"] = _crosses(z["c"], z["u"], z["length"], lines), lines.within(z["c"], z["u"])
        z["against"] = against(z, hulls)
        found.append(z)
    kept: list[dict[str, Any]] = []
    for z in sorted(found, key=lambda z: (bool(z["against"]), -z["length"])):  # two patches may be parts of one band
        if not any(o["shape"].distance(z["shape"]) < READ_M
                   and z["shape"].intersection(o["shape"].buffer(READ_M)).length > 0.5 * z["length"] for o in kept):
            kept.append(z)
    return kept


def find(found: list[dict[str, Any]], crossings: list[dict[str, Any]], rows: list[dict[str, Any]], arrows: list[Any],
         lines: Any) -> list[dict[str, Any]]:
    """The solid stop lines among the bands: {"id", "road", "type": "continuous", "kind": "stop_line", "sign": "P-12",
    "line": [a, b], "source", "guessed", "traced", "span_m": [d0, d1] (offsets from the road's line, left positive),
    "width_m"}, in EPSG:2180. The paint of the crossings (zebras.Look.find, rows.find), of the lines made of blocks
    (`rows`, rows.find) and of the `arrows` (their shapes) is no solid line, and neither is one of several bands side by
    side."""
    read = [shapely.multipoints(np.vstack(z["stripes"])).convex_hull for z in crossings]
    read += [LineString(x["line"]).buffer(x["width_m"] / 2) for x in rows]
    taken = shapely.union_all(read + list(arrows)).buffer(READ_M)
    shapely.prepare(taken)
    free = [z for z in found if z["shape"].intersection(taken).length <= READ_SHARE * z["length"]]
    stops: list[dict[str, Any]] = []
    for z in free:
        if z["against"] or z["solid"] < SOLID_MIN or z["gap"] > GAP_MAX:
            continue
        if any(o is not z and o["fit"] >= FIT_MIN and _parallel(z["u"], o["u"]) and _beside(z, o["shape"], ALONE_M)
               for o in free):
            continue
        a, b = z["line"]
        road = lines.owner(shapely.Point(z["c"]), np.array([-z["u"][1], z["u"][0]]))
        stops.append({"id": f"stop-trace-{len(stops)}", "road": road, "type": "continuous", "kind": "stop_line",
                      "sign": "P-12", "line": np.round(z["line"], 3).tolist(), "source": "orthophoto",
                      "guessed": False, "traced": True, "span_m": lines.span(road, a, b), "width_m": STOP_LINE_M})
    return stops
