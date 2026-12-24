"""Ground painted red for bicycles on the carriageway - crossings of cycle ways (P-11), cycle lanes, the boxes before a
stop line - and the red between the stripes of some zebras, read from the orthophoto.

Paint is redder than the road by a fifth or more where it is fresh and by a tenth where it is worn (coloured.tones), but
so is a good deal that is no paint: cars, roofs, brick paving, a hedge in autumn. So a piece of red ground on a
carriageway, or where a cycle way crosses one, needs something that says it is painted:

- the squares of a crossing (P-11, rows.py) lie on it or beside it, or it reaches up to a zebra (zebras.py);
- or it looks painted: a long band, a strip narrower than a car, or a patch of one even tone;
- or it is near a piece that is painted, as what is left of a band beyond a car.

What is much yellower than the road is brick or sand; what is about as red all around is paving; what is as long and as
wide as a car, and of more than one tone, is a car.

Its shape. The photo's blur carries the paint 10 to 15 cm beyond its edge, so the outline runs where the red has fallen
to half. What sticks out of a band's sides, a red car or a person, is not on any straight run in the band and is cut
off. Pieces in line are one band with something standing on it, unless what lies between them is of one tone and grey:
that is bare road or an island (71 % of it or more in 14 of the 15 real gaps looked at, and no more than 60 % under
cars, buses and the shade of leaves). A straight band gets four corners, anything else straight edges. Where it is red
between the squares of a crossing as well, the red reaches under them. That is measured by the red between its two rows,
which is as worn: of 37 crossings, 22 have 0.31 of it or less between their squares and 15 half of it or more. A zebra
with red between its stripes stands on red as a whole.

On 36 photos, each of another Polish town, 5 and 10 cm a pixel, this reads 112 pieces of ground, 2,540 m2; every one was
looked at and is paint. Of 110 that were marked by hand before, it misses two, of 7 m2 each. Left out are small faded
pieces with nothing beside them, and what is less than a tenth redder than the road. An end under a tree can come out
ragged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, MultiPoint, Polygon, box

from . import coloured, masks, symbols
from . import lane_detect as LD
from .coloured import CELL_M

# what is red
BLUR = 1.5  # cells
RED, YELLOW = 9.0, 12.0  # so much redder than the road, and no yellower than this: bricks, sand
MEND_M, THIN_M = 0.3, 0.4  # gaps twice this wide are closed, and what is not twice this wide is left out
AREA_M2 = 2.5
ON_ROAD = 0.25  # this share of a piece lies on the carriageway or on a cycle way that crosses it,
ROAD_MORE_M, CYCLE_M = 0.5, 2.0  # with this much around either
HOLE_M2 = 12.0  # a hole up to this size is a car standing on it
# a band as long as this many of its widths is what lies on straight runs in it, looked for in steps of so many degrees
RUN_FROM, RUN_DEG = 2.5, 5.0
RUN_M, RUN_SHARE = 7.0, 0.6  # as long as this, or as this share of it, and if they leave this share of it

ROOF_RED, ROOF_SHARE = 0.6, 0.15  # a roof as red as this share of it goes on around it, over the second share

# which of it is painted for bicycles
YELLOW_LEAST, YELLOW_MOST = -25.0, 4.0  # paint is this little yellower than the road, most cars and paving more,
BESIDE_M, BESIDE_RED = (0.35, 1.0), 0.25  # the ground this far off it is no redder than this share of it
ROW_SHARE = 0.5  # this share of it lies on a row of squares (P-11), or of the row on it
ZEBRA_M, AREA_BESIDE_M2 = 1.0, 5.5  # or it lies this near a zebra, and is no patch
# or it is painted by its own looks, with this share of it on the carriageway, no wider and no more uneven than this:
BAND_ROAD, WIDE_M, UNEVEN = 0.4, 4.0, 0.5
LONG_M = 8.0  # a band this long,
STRIP_M, STRIP_LONG = 1.5, 2.7  # a strip narrower than a car, and longer than wide by this,
PATCH_UNEVEN, PATCH_RED, PATCH_M2 = 0.25, 15.0, 6.0  # or a patch with neither windows nor a bonnet in it
NEAR_M = 4.0  # or it is this near a piece that is
CAR_M, CAR_UNEVEN = ((1.5, 2.7), (3.3, 5.5)), 0.6  # of the size of a car, and of more than one tone

# the pieces of one band
OFF_M, GAP_M = 0.6, 12.0  # no further out than this from the sides of the longer one, and this far from one another
GAP_ANY_M, PLAIN = 0.6, 0.62  # joined over any gap so short, or where no more of it than this is plain, road or island:
PLAIN_LIGHT, PLAIN_COLOUR = 12.0, 20.0  # of one brightness to within this, and with no more colour than this

# its outline
RIM_M, RIM_RED = 0.3, 0.5  # so near its edge the paint ends where it is less red than this share of what lies beside
SIMPLE_M, EDGE_M = 0.25, 1.2  # corners by this much, and edges long enough to be laid anew
EDGE_OFF_M = 0.35  # by the points of the outline this near them
CORNER_M = 1.0  # two of them meet this near where the outline has them meet
REDRAWN = 0.15  # no more of the ground changes by all this
# one straight band with four corners
BAND_LONG = 2.6  # so much longer than half its width
BAND_SAME = 0.82  # and its ground is the same over this share

LANE_LONG = 1.4  # a cycle lane is so much longer along the street than across it, and what is not crosses it

# the ground between the stripes of a zebra is painted when it is so red, over this share of it
BETWEEN_RED, BETWEEN_SHARE = 7.0, 0.7
ZEBRA_RIM_M = 0.1  # and the red reaches this far beyond them
# the ground between the squares of a row, so near one another: this red, and as red as this share of what is beside it
SQUARES_M, SQUARES_RED, SQUARES_SHARE = 1.6, 5.5, 0.38
TOUCH_M, ONE_ROW_M = 0.3, 1.0  # a piece this near goes with it; one row of squares, no wider than this, is no band
SQUARE_EDGE_M = 0.12  # the photo's blur carries the white of a square so far beyond it


def _red(t: coloured.Tones, roofs: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(what is red, how red and how yellow each cell is, without the grain of the photo)."""
    red, yellow = (ndimage.gaussian_filter(a, BLUR) for a in (t.red, t.yellow))
    m = (red >= RED) & (yellow <= YELLOW) & ~t.mask(roofs)
    return coloured.opened(coloured.closed(m, MEND_M / CELL_M), THIN_M / CELL_M), red, yellow


def _on_runs(m: np.ndarray, thick: float) -> np.ndarray:
    """A band without what sticks out of its sides (a red car, a shadow's edge): the part of it that lies on straight
    runs within it. `thick` is its width in metres."""
    long = m.sum() * CELL_M ** 2 / thick
    if long < RUN_FROM * thick:
        return m
    small = m[:m.shape[0] // 2 * 2, :m.shape[1] // 2 * 2]
    small = np.pad(small.reshape(small.shape[0] // 2, 2, small.shape[1] // 2, 2).mean(axis=(1, 3)) >= 0.5, 1)
    n = round(min(RUN_M, RUN_SHARE * long) / (2 * CELL_M)) // 2
    k, on = np.arange(-n, n + 1), np.zeros_like(small)
    for a in np.radians(np.arange(0.0, 180.0, RUN_DEG)):
        run = np.zeros((2 * n + 1, 2 * n + 1), dtype=bool)
        run[np.rint(k * np.sin(a)).astype(int) + n, np.rint(k * np.cos(a)).astype(int) + n] = True
        on |= ndimage.binary_opening(small, run[run.any(axis=1)][:, run.any(axis=0)])
    out = np.zeros_like(m)
    out[:small.shape[0] * 2 - 4, :small.shape[1] * 2 - 4] = np.kron(on[1:-1, 1:-1], np.ones((2, 2), dtype=bool))
    out = m & masks.within(out, 2.0)
    return out if out.sum() >= RUN_SHARE * m.sum() else m


def _outline(own: np.ndarray, i0: int, j0: int, t: coloured.Tones) -> Any:
    """The largest part of a mask as a polygon, a car's hole in it filled."""
    shape = coloured.outline(own, i0, j0, t)
    shape = max(getattr(shape, "geoms", [shape]), key=lambda g: g.area)
    return Polygon(shape.exterior, [h for h in shape.interiors if Polygon(h).area > HOLE_M2])


def _pieces(t: coloured.Tones, road: np.ndarray, cycle: np.ndarray, roofs: list[Any]) -> list[dict[str, Any]]:
    """Every piece of red ground on the carriageway (the cells `road`) or on a cycle way (`cycle`), with what tells
    paint from the rest: "red" and "yellow", its middle tones; "uneven", how far apart its tones lie, as a share of its
    red; "beside", how red the ground around it is; "road", its share on the carriageway; "wide" and "long" of its
    rectangle, "along" the longer side's direction; "thick", the width of its band; "trimmed", its shape up to where it
    is half as red. A piece of a roof that reaches beyond its building is none."""
    m, red, yellow = _red(t, roofs)
    roof = t.mask(roofs)
    lab, n = ndimage.label(m)
    size = np.bincount(lab.ravel(), minlength=n + 1) * CELL_M ** 2
    there, on = (np.bincount(lab[a], minlength=n + 1) * CELL_M ** 2 for a in (road | cycle, road))
    out = []
    pad = int(round(BESIDE_M[1] / CELL_M)) + 2
    for k, s in enumerate(ndimage.find_objects(lab), 1):
        if size[k] < AREA_M2 or there[k] < ON_ROAD * size[k]:
            continue
        i0, j0 = max(0, s[0].start - pad), max(0, s[1].start - pad)
        part = slice(i0, s[0].stop + pad), slice(j0, s[1].stop + pad)
        own = lab[part] == k
        depth = ndimage.distance_transform_edt(np.pad(own, 1))[1:-1, 1:-1]
        own = _on_runs(own, 2 * CELL_M * float(np.percentile(depth[own], 90)))
        depth = ndimage.distance_transform_edt(np.pad(own, 1))[1:-1, 1:-1]
        away = ndimage.distance_transform_edt(~own) * CELL_M
        core = own & (depth * CELL_M > 0.25) if (depth * CELL_M > 0.25).sum() >= 30 else own
        tone = red[part][core]
        around = (away >= BESIDE_M[0]) & (away <= BESIDE_M[1])
        mid = float(np.median(tone))
        if (around & roof[part] & (red[part] >= ROOF_RED * mid)).sum() > ROOF_SHARE * around.sum():
            continue
        shape = _outline(own, i0, j0, t)
        most = ndimage.maximum_filter(np.where(own, red[part], 0.0), size=2 * round(RIM_M / CELL_M) + 1)
        trimmed = own & ((depth * CELL_M > RIM_M) | (red[part] >= RIM_RED * most))
        trimmed = own & coloured.closed(trimmed, MEND_M / CELL_M)  # white squares lie on the edge of many
        frame = np.asarray(shape.minimum_rotated_rectangle.exterior.coords)
        a, b = frame[1] - frame[0], frame[2] - frame[1]
        if np.hypot(*a) > np.hypot(*b):
            a, b = b, a
        out.append({"shape": shape, "trimmed": _outline(trimmed, i0, j0, t), "area": shape.area,
                    "red": mid, "yellow": float(np.median(yellow[part][core])),
                    "uneven": float(np.percentile(tone, 85) - np.percentile(tone, 15)) / max(mid, 1.0),
                    "beside": float(np.median(red[part][around])), "road": float(on[k] / size[k]),
                    "wide": float(np.hypot(*a)), "long": float(np.hypot(*b)), "along": b / np.hypot(*b),
                    "thick": 2 * CELL_M * float(np.percentile(depth[own], 90))})
    return out


def _is_car(p: dict[str, Any]) -> bool:
    return all(a <= p[k] <= b for k, (a, b) in zip(("wide", "long"), CAR_M)) and p["uneven"] > CAR_UNEVEN


def _in_line(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Are two pieces parts of one band: near one another, and the shorter between the sides of the other drawn on?"""
    long, short = (a, b) if a["long"] >= b["long"] else (b, a)
    if long["long"] < 1.5 * long["wide"] or a["shape"].distance(b["shape"]) > GAP_M:
        return False
    across = np.array([-long["along"][1], long["along"][0]])
    own, its = (np.asarray(p["shape"].exterior.coords) @ across for p in (long, short))
    off = OFF_M + 0.05 * long["shape"].centroid.distance(short["shape"].centroid)
    return bool(own.min() - off <= its.min() and its.max() <= own.max() + off)


def _painted(pieces: list[dict[str, Any]], zebras: list[Any], rows: list[Any]) -> list[dict[str, Any]]:
    """The pieces that are painted for bicycles, each with "by", what says so: `rows` of squares on it, one of the
    `zebras` beside it, its own shape and tone, or a piece beside it that is painted."""
    out = []
    for p in pieces:
        if p["yellow"] < YELLOW_LEAST or _is_car(p):
            continue
        around = p["shape"].buffer(TOUCH_M)
        p["alone"] = p["beside"] <= BESIDE_RED * p["red"]
        plain = p["alone"] and p["road"] >= BAND_ROAD and p["yellow"] <= YELLOW_MOST and p["thick"] <= WIDE_M
        if any(around.intersection(r).area >= ROW_SHARE * min(p["area"], r.area) for r in rows):
            p["by"] = "squares"
        elif p["alone"] and p["area"] >= AREA_BESIDE_M2 and any(p["shape"].distance(z) <= ZEBRA_M for z in zebras):
            p["by"] = "zebra"
        elif plain and p["uneven"] <= UNEVEN and p["area"] >= LONG_M * p["thick"]:
            p["by"] = "band"
        elif plain and p["uneven"] <= UNEVEN and p["wide"] <= STRIP_M and p["long"] >= STRIP_LONG * p["wide"]:
            p["by"] = "strip"
        elif plain and p["uneven"] <= PATCH_UNEVEN and p["red"] >= PATCH_RED and p["area"] >= PATCH_M2:
            p["by"] = "patch"
        out.append(p)
    sure, k = [p for p in out if "by" in p], 0
    while k < len(sure):
        for p in out:
            if "by" not in p and p["alone"] and p["road"] >= BAND_ROAD \
                    and p["shape"].distance(sure[k]["shape"]) <= NEAR_M:
                p["by"] = "near"
                sure.append(p)
        k += 1
    return sure


# --------------------------------------------------------------------------------------------- its outline


def _cells_in(t: coloured.Tones, ground: Any) -> tuple[np.ndarray, np.ndarray]:
    """The cells (rows, columns) of a ground."""
    if ground.is_empty:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    e0, n0, e1, n1 = ground.bounds
    lo, hi = np.floor(t.cell([e0, n1])).astype(int), np.ceil(t.cell([e1, n0])).astype(int)
    x, y = np.meshgrid(np.arange(max(lo[0], 0), min(hi[0] + 1, t.red.shape[1])),
                       np.arange(max(lo[1], 0), min(hi[1] + 1, t.red.shape[0])))
    world = t.world(np.stack([x, y], axis=-1))
    on = shapely.contains_xy(ground, world[..., 0], world[..., 1])
    return y[on], x[on]


def _plain(t: coloured.Tones, ground: Any) -> float:
    """The share of a ground that is of one tone and grey: bare road, or the paving of an island. A car has windows, a
    bus a colour."""
    at = _cells_in(t, ground)
    if not len(at[0]):
        return 1.0
    light = t.light[1][at]
    return float(((np.abs(light - np.median(light)) < PLAIN_LIGHT) & (np.abs(t.red[at]) < PLAIN_COLOUR)
                  & (np.abs(t.yellow[at]) < PLAIN_COLOUR)).mean())


def _joined(t: coloured.Tones, pieces: list[dict[str, Any]]) -> list[tuple[Any, list[dict[str, Any]]]]:
    """[(the ground, the pieces it was joined from)]: pieces of one band with the ground between them, where something
    stands on that."""
    grounds = [(p["shape"], [p]) for p in pieces]
    k = 0
    while k < len(grounds):
        here, own = grounds[k]
        for n in range(k + 1, len(grounds)):
            other, its = grounds[n]
            gap = here.distance(other)
            if gap > GAP_M or not any(_in_line(a, b) for a in own for b in its):
                continue
            ends = [a.intersection(b.buffer(gap + 1.0)) for a, b in ((here, other), (other, here))]
            between = shapely.union_all(ends).convex_hull.difference(shapely.union_all([here, other]).buffer(0.1))
            if any(between.intersects(g.buffer(-0.3)) for m, (g, _) in enumerate(grounds) if m not in (k, n)):
                continue  # a third lies between them
            parts = [g for g in getattr(between, "geoms", [between]) if g.geom_type == "Polygon" and g.area > 0.05]
            if gap <= GAP_ANY_M or sum(g.area * _plain(t, g) for g in parts) <= PLAIN * sum(g.area for g in parts):
                whole = shapely.union_all([here, other, shapely.union_all(ends).convex_hull]).buffer(0)
                if whole.geom_type == "Polygon":
                    grounds[k] = (Polygon(whole.exterior), own + its)
                    del grounds[n]
                    k -= 1  # once more, as the longer one may reach another
                    break
        k += 1
    return grounds


def _fitted_all(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a point, a direction): the straight line most of these points lie on."""
    middle = points.mean(axis=0)
    way = np.linalg.svd(points - middle)[2][0]
    for _ in range(12):
        off = (points - middle) @ np.array([-way[1], way[0]])
        weight = 1.0 / (1.0 + (off / 0.1) ** 2)
        middle = (points * weight[:, None]).sum(axis=0) / weight.sum()
        way = np.linalg.svd((points - middle) * np.sqrt(weight)[:, None])[2][0]
    return middle, way


def _fitted(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a point, a direction): the straight line through the points of a ragged edge from a to b, whatever sticks out
    of it."""
    d = (b - a) / np.hypot(*(b - a))
    along, off = (points - a) @ d, (points - a) @ np.array([-d[1], d[0]])
    near = (np.abs(off) <= EDGE_OFF_M) & (along >= 0) & (along <= np.hypot(*(b - a)))
    along, off = along[near], off[near]
    weight = np.ones(len(off))
    lean = shift = 0.0
    if len(off) >= 6:
        for _ in range(6):
            lean, shift = np.polyfit(along, off, 1, w=weight)
            weight = 1.0 / np.sqrt(1.0 + ((off - lean * along - shift) / 0.08) ** 2)
    way = d + lean * np.array([-d[1], d[0]])
    return a + shift * np.array([-d[1], d[0]]), way / np.hypot(*way)


def _ends(points: np.ndarray, u: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """(a point, a direction): the line a band along `u` ends at, on its far side for a `sign` of 1. It may be
    slanted."""
    v = np.array([-u[1], u[0]])
    along, off = (points @ u) * sign, points @ v
    low, high = np.percentile(off, [4, 96])
    middle, wide = (low + high) / 2, high - low
    bins = np.linspace(middle - 0.3 * wide, middle + 0.3 * wide, 9)
    tips = np.array([[(a + b) / 2, along[(off >= a) & (off < b)].max()] for a, b in zip(bins[:-1], bins[1:])
                     if ((off >= a) & (off < b)).any()])
    lean = 0.0
    if len(tips) >= 6:
        lean = float(np.median([(q[1] - p[1]) / (q[0] - p[0]) for n, p in enumerate(tips) for q in tips[n + 1:]]))
        lean = lean if abs(lean) <= 1.2 else 0.0
    reach = float(np.median(tips[:, 1] - lean * (tips[:, 0] - middle)))
    way = v + lean * sign * u
    return u * reach * sign + v * middle, way / np.hypot(*way)


def _band(shape: Any) -> Any:
    """A piece of ground as one straight band with four corners, whatever stands on it or has bitten a piece out of its
    edge; None where it is none."""
    frame = np.asarray(shape.minimum_rotated_rectangle.exterior.coords)
    u, v = frame[1] - frame[0], frame[2] - frame[1]
    if np.hypot(*u) < np.hypot(*v):
        u, v = v, u
    long, wide = np.hypot(*u), np.hypot(*v)
    if long < BAND_LONG * wide / 2 or long < 2.0:
        return None
    edge, centre = shape.exterior, frame[:4].mean(axis=0)
    points = np.array([edge.interpolate(s).coords[0] for s in np.arange(0.0, edge.length, 0.1)]) - centre
    u = u / long
    for _ in range(4):  # the direction, from its two sides
        along, off = points @ u, points @ np.array([-u[1], u[0]])
        low, high = np.percentile(off, [5, 95])
        inner = (along > np.percentile(along, 5) + 0.4) & (along < np.percentile(along, 95) - 0.4)
        sides = [points[inner & own] for own in (off < (low + high) / 2, off >= (low + high) / 2)]
        if min(len(p) for p in sides) < 10:
            return None
        lines = [_fitted_all(p) for p in sides]
        ways = [d if d @ u > 0 else -d for _, d in lines]
        u = (ways[0] + ways[1]) / np.hypot(*(ways[0] + ways[1]))
    ends = [_ends(points, u, sign) for sign in (-1.0, 1.0)]
    corners = []
    for (p, d), (q, e) in ((lines[0], ends[0]), (lines[0], ends[1]), (lines[1], ends[1]), (lines[1], ends[0])):
        cross = d[0] * e[1] - d[1] * e[0]
        if abs(cross) < 0.3:
            return None
        corners.append(centre + p + d * (((q - p)[0] * e[1] - (q - p)[1] * e[0]) / cross))
    done = Polygon(np.array(corners))
    if not done.is_valid or done.intersection(shape).area < BAND_SAME * done.union(shape).area:
        return None
    return done


def _straight(shape: Any) -> Any:
    """A piece of ground with straight edges and sharp corners instead of the cells' steps and rounded corners. A curved
    edge becomes a run of short straight ones."""
    plain, edge = shape.simplify(SIMPLE_M), shape.exterior
    ring = np.asarray(plain.exterior.coords)[:-1]
    points = np.array([edge.interpolate(s).coords[0] for s in np.arange(0.0, edge.length, 0.1)])
    sides = [(a, b) for a, b in zip(ring, np.roll(ring, -1, axis=0)) if np.hypot(*(b - a)) >= EDGE_M]
    if len(sides) < 3:
        return plain
    lines = [_fitted(points, a, b) for a, b in sides]
    out: list[np.ndarray] = []
    for k, ((_, end), (start, _)) in enumerate(zip(sides, sides[1:] + sides[:1])):
        (p, d), (q, e) = lines[k], lines[(k + 1) % len(lines)]
        cross = d[0] * e[1] - d[1] * e[0]
        meet = p + d * (((q - p)[0] * e[1] - (q - p)[1] * e[0]) / cross) if abs(cross) > 0.2 else None
        if meet is not None and max(np.hypot(*(meet - end)), np.hypot(*(meet - start))) <= CORNER_M:
            out.append(meet)
        else:
            ends = [p + d * ((end - p) @ d), q + e * ((start - q) @ e)]
            out += [np.mean(ends, axis=0)] if np.hypot(*(ends[1] - ends[0])) < EDGE_M / 2 else ends
    done = Polygon(np.array(out))
    if not done.is_valid or done.symmetric_difference(shape).area > REDRAWN * shape.area + 0.5:
        return plain
    return done


def _between(t: coloured.Tones, bare: Any, least: float) -> bool:
    """Is the ground between the stripes of a zebra, or between the squares of a row, painted red?"""
    at = _cells_in(t, bare)
    if len(at[0]) < 30:
        return False
    return bool(np.median(t.yellow[at]) <= YELLOW_MOST and (t.red[at] >= least).mean() >= BETWEEN_SHARE)


def _runs(crossing: dict[str, Any]) -> list[list[Any]]:
    """The squares of a crossing (P-11), its two rows together, in a group for each stretch without a gap: an island
    parts them."""
    rings = [np.asarray(s)[:, :2] for s in crossing["stripes"]]
    way = rings[0][1] - rings[0][0]  # a square's first side runs along its row
    at = np.array([r[:4].mean(axis=0) @ way / np.hypot(*way) for r in rings])
    order = np.argsort(at)
    parts = np.split(order, np.flatnonzero(np.diff(at[order]) > SQUARES_M) + 1)
    return [[Polygon(rings[k]) for k in part] for part in parts]


def _gaps(squares: list[Any]) -> Any:
    """The ground between the squares of a row, each with its nearest one."""
    at, out = np.array([s.centroid.coords[0] for s in squares]), []
    for i, a in enumerate(at):
        away = np.hypot(*(at - a).T)
        away[i] = np.inf
        j = int(np.argmin(away))
        if away[j] <= SQUARES_M:
            out.append(shapely.union(squares[i], squares[j]).convex_hull)
    return shapely.union_all(out).difference(shapely.union_all(squares).buffer(SQUARE_EDGE_M))


def _red_beside(t: coloured.Tones, squares: list[Any], gaps: Any, on: list[dict[str, Any]]) -> float | None:
    """How red the paint beside the squares of a crossing is. Between two rows it is as worn as it is between their
    squares; a single row is measured by the pieces `on` it, and says nothing without one."""
    hull = shapely.union_all(squares).convex_hull
    if _framed(hull)["wide"] <= ONE_ROW_M:
        return max((p["red"] for p in on), default=None)
    at = _cells_in(t, hull.difference(shapely.union_all([gaps, *squares]).buffer(1.5 * SQUARE_EDGE_M)))
    return float(np.median(t.red[at])) if len(at[0]) else 0.0


# --------------------------------------------------------------------------------------------- as lanes.json has it


def _framed(shape: Any) -> dict[str, Any]:
    """The measures of a ground that `_in_line` asks for."""
    frame = np.asarray(shape.minimum_rotated_rectangle.exterior.coords)
    a, b = sorted((frame[1] - frame[0], frame[2] - frame[1]), key=lambda v: np.hypot(*v))
    return {"shape": shape, "area": shape.area, "wide": float(np.hypot(*a)), "long": float(np.hypot(*b)),
            "along": b / np.hypot(*b), "thick": shape.area / float(np.hypot(*b))}


def _across(ground: Any, streets: list[tuple[Any, Any]]) -> bool:
    """Does it cross the street it lies on, and not follow it? If it lies on none, it does: it was found by what stands
    beside it."""
    middle = ground.centroid
    on = [line for line, strip in streets if strip.contains(middle)]
    if not on:
        return True
    line = min(on, key=lambda g: g.distance(middle))
    at = line.project(middle)
    a, b = (np.asarray(line.interpolate(s).coords[0]) for s in (max(0.0, at - 2.0), min(line.length, at + 2.0)))
    way = (b - a) / np.hypot(*(b - a))
    ring = np.asarray(ground.exterior.coords) - a
    return bool(np.ptp(ring @ way) < LANE_LONG * np.ptp(ring @ np.array([-way[1], way[0]])))


def find(t: coloured.Tones, roads: list[dict[str, Any]], roofs: list[Any], zebras: list[dict[str, Any]],
         rows: list[dict[str, Any]]) -> list[tuple[Any, str]]:
    """[(the ground, what it is of)]: "crossing", a zebra on red; "cycle_crossing" across a street; "cycle_lane" along
    one. `zebras` and `rows` are the crossings read before: the stripes of P-10, the squares of P-11."""
    ways = [(LineString(np.asarray(r["line"])[:, :2]), r) for r in roads
            if r.get("level", "road") == "road" and r.get("brunnel") != "tunnel" and len(r["line"]) >= 2]
    streets = [(g, g.buffer(float(r["width_m"]) / 2 + ROAD_MORE_M, cap_style="flat")) for g, r in ways]
    cycle = [LineString(np.asarray(r["line"])[:, :2]).buffer(CYCLE_M) for r in roads
             if r.get("subclass") == "cycleway" and r.get("brunnel") != "tunnel" and len(r["line"]) >= 2]
    stripes, squares = [[Polygon(s) for s in z["stripes"]] for z in zebras], [run for r in rows for run in _runs(r)]
    hulls, edges = ([shapely.union_all(g).convex_hull for g in groups] for groups in (stripes, squares))
    cycle += [h.buffer(CYCLE_M) for h in edges]  # over the tracks of a tram, say
    found = _painted(_pieces(t, t.mask([strip for _, strip in streets]), t.mask(cycle), roofs), hulls, edges)
    for p in found:
        p["shape"] = p["trimmed"]
    out = []
    for own, hull in zip(stripes, hulls):
        if _between(t, hull.buffer(-0.15).difference(shapely.union_all(own).buffer(0.18)), BETWEEN_RED):
            ground = hull.buffer(ZEBRA_RIM_M, join_style="mitre")
            found = [p for p in found if p["shape"].intersection(ground).area < p["area"] / 2]
            out.append((ground, "crossing"))
    for own, hull in zip(squares, edges):  # where it is red between the squares as well, the red reaches over them
        on, gaps = [p for p in found if p["shape"].distance(hull) <= TOUCH_M], _gaps(own)
        beside = _red_beside(t, own, gaps, on)
        if beside is not None and _between(t, gaps, max(SQUARES_RED, SQUARES_SHARE * beside)):
            whole = shapely.union_all([hull] + [p["shape"] for p in on]).buffer(TOUCH_M).buffer(-TOUCH_M)
            if whole.geom_type == "Polygon":
                found = [p for p in found if not any(p is o for o in on)] + [{**_framed(whole), "red": SQUARES_RED}]
    for ground, _ in _joined(t, found):
        ground = _band(ground) or _straight(ground)
        out.append((ground, "cycle_crossing" if _across(ground, streets) else "cycle_lane"))
    return out


def read(photo: Any, read_before: dict[str, Any], roads: list[dict[str, Any]], buildings: list[dict[str, Any]]
         ) -> list[dict[str, Any]]:
    """The red ground of a site as lanes.json holds it, under "coloured". `read_before` is lane_trace.read_paint's
    reading."""
    roofs = [Polygon(b["footprint"]) for b in buildings if len(b["footprint"]) >= 3]
    frame, out = box(photo.e0, photo.n0, photo.e1, photo.n1), []
    for ground, of in find(read_before["tones"], roads, roofs + list(photo.coarse), read_before["zebras"],
                           read_before["cycle_crossings"]):
        ground = ground.intersection(frame)
        if ground.area < AREA_M2:
            continue
        middle = ground.centroid
        out.append({"id": f"red-{middle.x:.0f}-{middle.y:.0f}", "colour": "red", "of": of,
                    "outline": symbols.rings_of(ground), "area_m2": round(ground.area, 1), "source": "orthophoto",
                    "guessed": False, "traced": True})
    return out
