"""The site family: where the building stands on its plot and what is around it."""

from __future__ import annotations

import re

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, box

from archi.i18n import tr

from ..rules import Rule
from . import Context, Finding, check, finding, unchecked

TOL_M = 0.01
REACH_M = 100.0  # how far a wall "looks" for the boundary it faces


def _faced(wpoly, footprint, boundary):
    """The part of `boundary` that the wall is turned towards: what its outward shadow reaches. The rule speaks of
    a building turned with a wall towards the boundary, so a wall running square to a boundary does not face it."""
    rect = wpoly.minimum_rotated_rectangle
    pts = np.asarray(rect.exterior.coords)[:4]
    sides = [pts[(i + 1) % 4] - pts[i] for i in range(2)]
    u = max(sides, key=np.linalg.norm)
    u = u / (np.linalg.norm(u) or 1.0)
    n = np.array([-u[1], u[0]])
    c = np.asarray(wpoly.centroid.coords[0])
    probe = 1.0
    inward = footprint.distance(Point(c + n * probe)) < footprint.distance(Point(c - n * probe))
    if inward:
        n = -n
    shadow = shapely.convex_hull(shapely.union(wpoly, shapely.affinity.translate(wpoly, *(n * REACH_M))))
    faced = boundary.intersection(shadow)
    return None if faced.is_empty else faced


def _plot_or_unchecked(rule: Rule, ctx: Context) -> Finding | None:
    if ctx.site.plot is None:
        return unchecked(rule, ctx, "plot", tr("compliance.no_plot"))
    return None


@check("site.boundary_distance")
def boundary_distance(rule: Rule, ctx: Context) -> Finding:
    missing = _plot_or_unchecked(rule, ctx)
    if missing:
        return missing
    site, model, t, p = ctx.site, ctx.model, ctx.transform, rule.params
    walls = model.external_walls()
    if not walls:
        return unchecked(rule, ctx, "external walls",
                         tr("compliance.massing_no_walls") if model.is_massing else tr("compliance.no_external_walls"))
    nb = site.neighbour_boundary
    if nb is None or nb.is_empty:
        return finding(rule, ctx, "pass", tr("compliance.boundary_none"))
    narrow = bool((ctx.derived.get("narrow") or {}).get("narrow"))
    from_opening = p.get("measure_from") == "opening_edge"
    shape = ctx.site_shape()
    details = []
    for wall in walls:
        wpoly = t.poly(wall.poly)
        kind = "openings" if wall.has_openings else "blind"
        required = float(p["with_openings_m"] if kind == "openings" else p["blind_m"])
        faced = _faced(wpoly, shape, nb)
        if faced is None:  # turned towards the road, or towards nothing within reach
            details.append({"guid": wall.guid, "wall": wall.label(), "storey": model.storey_name(wall.storey_guid),
                            "kind": kind, "faces_boundary": False, "measured_m": None, "required_m": required,
                            "ok": True})
            continue
        d_wall = float(wpoly.distance(faced))
        relaxed = False
        if kind == "openings":
            measured = (min(float(t.poly(o.poly).distance(faced)) for o in wall.openings if o.counts)
                        if from_opening else d_wall)
            ok = measured >= required - TOL_M
        else:
            measured = d_wall
            ok = measured >= required - TOL_M
            if not ok and narrow and p.get("narrow_blind_m") is not None:
                relaxed = measured <= 0.05 or measured >= float(p["narrow_blind_m"]) - TOL_M
                ok = relaxed
        details.append({"guid": wall.guid, "wall": wall.label(), "storey": model.storey_name(wall.storey_guid),
                        "kind": kind, "faces_boundary": True, "measured_m": round(measured, 2),
                        "required_m": required, "ok": ok, **({"relaxed_narrow_plot": True} if relaxed else {})})
    facing = [d for d in details if d["faces_boundary"]]
    if not facing:
        return finding(rule, ctx, "pass", tr("compliance.boundary_none"), details=details)
    failing = [d for d in facing if not d["ok"]]
    worst = min(failing or facing, key=lambda d: d["measured_m"] - d["required_m"])
    notes = []
    if any(d.get("relaxed_narrow_plot") for d in details):
        notes.append(tr("compliance.narrow_relaxed", m=float(p["narrow_blind_m"])))
    on_plot = shape.intersection(site.plot).area / shape.area if shape.area else 0.0
    if on_plot < 0.999:
        notes.append(tr("compliance.off_plot", share=round(100 * on_plot)))
    if failing:
        message = tr("compliance.boundary_short", n=len(failing), wall=worst["wall"], measured=worst["measured_m"],
                     required=worst["required_m"], kind=tr(f"compliance.wall_{worst['kind']}"))
        return finding(rule, ctx, "fail", message, measured=worst["measured_m"], required=worst["required_m"],
                       where=worst["wall"], details=details, notes=notes)
    return finding(rule, ctx, "pass", tr("compliance.boundary_ok", n=len(facing), min=worst["measured_m"]),
                   measured=worst["measured_m"], required=worst["required_m"], where=worst["wall"], details=details,
                   notes=notes)


@check("site.narrow_plot")
def narrow_plot(rule: Rule, ctx: Context) -> Finding:
    missing = _plot_or_unchecked(rule, ctx)
    if missing:
        return missing
    info = ctx.derived.get("narrow") or {}
    if "narrow" not in info:
        return unchecked(rule, ctx, "plot", tr("compliance.no_plot"))
    side = float(rule.params.get("side_m", 16.0))
    if info.get("method") == "width":
        measured = info.get("width_m")
        message = tr("compliance.narrow_width" if info["narrow"] else "compliance.not_narrow_width",
                     width=measured, side=side)
    else:
        measured = info.get("largest_square_m")
        message = tr("compliance.narrow_square" if info["narrow"] else "compliance.not_narrow_square",
                     square=measured, side=side)
    return finding(rule, ctx, "pass", message, measured=measured, required=side,
                   details=[{"narrow": info["narrow"], "method": info.get("method")}])


@check("site.forest_distance")
def forest_distance(rule: Rule, ctx: Context) -> Finding:
    site, min_m = ctx.site, float(rule.params["min_m"])
    shape = ctx.site_shape()
    if site.forest is None:
        e0, n0, e1, n1 = site.bbox
        seen = box(e0 + min_m, n0 + min_m, e1 - min_m, n1 - min_m)
        if not seen.contains(shape):
            return unchecked(rule, ctx, "site area", tr("compliance.forest_unseen", m=min_m))
        return finding(rule, ctx, "pass", tr("compliance.forest_none", m=min_m), required=min_m)
    d = round(float(shape.distance(site.forest)), 2)
    status = "fail" if d < min_m - TOL_M else "pass"
    key = "compliance.forest_short" if status == "fail" else "compliance.forest_ok"
    return finding(rule, ctx, status, tr(key, measured=d, required=min_m, source=site.forest_source or "?"),
                   measured=d, required=min_m)


@check("site.road_setback")
def road_setback(rule: Rule, ctx: Context) -> Finding:
    site, p = ctx.site, rule.params
    shape = ctx.site_shape()
    built_up = bool(ctx.facts.get("built_up_area", True))
    table = p["built_up_m"] if built_up else p["outside_m"]
    given = ctx.facts.get("road_categories") or {}
    by_kind = {k.lower(): v for k, v in p["category_by_kind"].items()}
    far = max(float(v) for v in table.values()) + 5.0
    details = []
    for r in site.roads:
        if r.get("level") in p["skip_levels"] or str(r.get("kind", "")).lower() in p["skip_levels"] or not r.get("line"):
            continue
        width = float(r.get("width_m") or 5.0)
        carriageway = LineString(r["line"]).buffer(width / 2, cap_style="flat")
        d = float(shape.distance(carriageway))
        if d > far:
            continue
        name = r.get("name") or r.get("kind") or str(r.get("id", ""))
        category = given.get(str(r.get("id", ""))) or given.get(r.get("name") or "")
        guessed = category is None
        if guessed:
            category = by_kind.get(str(r.get("kind", "")).lower(), p["default_category"])
        required = float(table.get(category, table[p["default_category"]]))
        details.append({"road": name, "category": category, "category_guessed": guessed, "measured_m": round(d, 2),
                        "required_m": required, "ok": d >= required - TOL_M})
    if not details:
        return finding(rule, ctx, "pass", tr("compliance.road_none"))
    failing = [d for d in details if not d["ok"]]
    worst = min(failing or details, key=lambda d: d["measured_m"] - d["required_m"])
    notes = [tr("compliance.road_category_guessed")] if any(d["category_guessed"] for d in details) else []
    notes.append(tr("compliance.built_up" if built_up else "compliance.outside_built_up"))
    if failing:
        message = tr("compliance.road_short", road=worst["road"], measured=worst["measured_m"],
                     required=worst["required_m"], category=worst["category"])
        return finding(rule, ctx, "fail", message, measured=worst["measured_m"], required=worst["required_m"],
                       where=worst["road"], details=details, notes=notes)
    return finding(rule, ctx, "pass", tr("compliance.road_ok", n=len(details), min=worst["measured_m"]),
                   measured=worst["measured_m"], required=worst["required_m"], where=worst["road"], details=details,
                   notes=notes)


@check("site.rainwater")
def rainwater(rule: Rule, ctx: Context) -> Finding:
    if ctx.facts.get("rainwater_on_plot") is True:
        return finding(rule, ctx, "pass", tr("compliance.rainwater_fact"))
    patterns = [re.compile(pat, re.I) for pat in rule.params.get("name_patterns", [])]
    found = []
    for el in ctx.model.ifc.elements:
        if el.ifc_class in ("IfcTank", "IfcDistributionChamberElement") or any(p.search(el.name or "") for p in patterns):
            found.append(el.name or el.ifc_class)
    if found:
        return finding(rule, ctx, "pass", tr("compliance.rainwater_found", names=", ".join(sorted(set(found))[:4])),
                       details=[{"element": n} for n in found[:20]])
    return unchecked(rule, ctx, "rainwater_on_plot", tr("compliance.rainwater_none"))
