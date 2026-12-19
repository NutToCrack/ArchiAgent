"""The limits family: the plan's figures, from the project when the user confirmed them, else from the general
plan read at the plot. The rules here only compare; the definitions the plan uses are its own, which the report
says every time."""

from __future__ import annotations

from archi.i18n import tr

from ..rules import Rule
from . import Context, Finding, check, finding, unchecked


def _limit(rule: Rule, ctx: Context) -> tuple[dict | None, Finding | None]:
    key = rule.params["limit_key"]
    lim = ctx.limits.get(key)
    if lim is None:
        return None, unchecked(rule, ctx, key, tr("compliance.no_limit", name=tr(f"compliance.limit_name.{key}")))
    return lim, None


def _source_note(lim: dict) -> str:
    if lim.get("source") == "project":
        return tr("compliance.limit_from_project")
    return tr("compliance.limit_from_plan", zone=lim.get("zone") or "?",
              status=tr(f"compliance.plan_{lim.get('status') or 'draft'}"))


def _built_on_plot(ctx: Context) -> float:
    shape, plot = ctx.site_shape(), ctx.site.plot
    return float(shape.intersection(plot).area)


@check("limits.site_coverage")
def site_coverage(rule: Rule, ctx: Context) -> Finding:
    lim, missing = _limit(rule, ctx)
    if missing:
        return missing
    if ctx.site.plot is None:
        return unchecked(rule, ctx, "plot", tr("compliance.no_plot"))
    built = _built_on_plot(ctx)
    plot_area = float(ctx.site.plot.area)
    pct = round(100 * built / plot_area, 1)
    status = "fail" if pct > float(lim["value"]) + 0.05 else "pass"
    message = tr("compliance.coverage", measured=pct, required=float(lim["value"]), area=round(built), plot=round(plot_area))
    return finding(rule, ctx, status, message, measured=pct, required=float(lim["value"]), notes=[_source_note(lim)],
                   details=[{"built_m2": round(built, 1), "plot_m2": round(plot_area, 1)}])


@check("limits.intensity")
def intensity(rule: Rule, ctx: Context) -> Finding:
    lim, missing = _limit(rule, ctx)
    if missing:
        return missing
    if ctx.site.plot is None:
        return unchecked(rule, ctx, "plot", tr("compliance.no_plot"))
    model, p = ctx.model, rule.params
    notes = [_source_note(lim)]
    details = []
    if model.is_massing:
        storey_m = float(p.get("massing_storey_m", 3.0))
        gfa = 0.0
        for b in model.blocks:
            storeys = max(1, round(b["height_m"] / storey_m))
            gfa += b["area_m2"] * storeys
            details.append({"block": b["name"], "storeys": storeys, "area_m2": b["area_m2"]})
        notes.append(tr("compliance.massing_storeys", m=storey_m))
    else:
        ground = ctx.derived.get("ground_h")
        below = float(p.get("below_ground_m", 1.5))
        gfa, left_out = 0.0, 0
        for guid, area in model.storey_areas.items():
            storey = next((s for s in model.storeys if s.guid == guid), None)
            level = ctx.transform.z(storey.elevation_m) if storey is not None else None
            if ground is not None and level is not None and level < ground - below:
                left_out += 1
                details.append({"storey": storey.name, "area_m2": area, "counted": False})
                continue
            gfa += area
            details.append({"storey": storey.name if storey else "", "area_m2": area, "counted": True})
        if left_out:
            notes.append(tr("compliance.storeys_below_ground", n=left_out))
    plot_area = float(ctx.site.plot.area)
    ratio = round(gfa / plot_area, 3)
    status = "fail" if ratio > float(lim["value"]) + 0.005 else "pass"
    message = tr("compliance.intensity", measured=ratio, required=float(lim["value"]), gfa=round(gfa), plot=round(plot_area))
    return finding(rule, ctx, status, message, measured=ratio, required=float(lim["value"]), notes=notes, details=details)


@check("limits.height")
def height(rule: Rule, ctx: Context) -> Finding:
    lim, missing = _limit(rule, ctx)
    if missing:
        return missing
    h = ctx.derived.get("height_m")
    if h is None:
        return unchecked(rule, ctx, "ground", tr("compliance.no_ground"))
    notes = [_source_note(lim), tr("compliance.height_definition")]
    if ctx.derived.get("ground_source") == "footprint":
        notes.append(tr("compliance.height_no_door"))
    if ctx.model.top_left_out:
        notes.append(tr("compliance.height_left_out", classes=", ".join(ctx.model.top_left_out)))
    status = "fail" if h > float(lim["value"]) + 0.01 else "pass"
    message = tr("compliance.height", measured=round(h, 2), required=float(lim["value"]),
                 group=ctx.derived.get("height_group", "?"))
    return finding(rule, ctx, status, message, measured=round(h, 2), required=float(lim["value"]), notes=notes)


@check("limits.biologically_active")
def biologically_active(rule: Rule, ctx: Context) -> Finding:
    lim, missing = _limit(rule, ctx)
    if missing:
        return missing
    if ctx.site.plot is None:
        return unchecked(rule, ctx, "plot", tr("compliance.no_plot"))
    plot_area = float(ctx.site.plot.area)
    built = _built_on_plot(ctx)
    most = round(100 * (plot_area - built) / plot_area, 1)
    required = float(lim["value"])
    notes = [_source_note(lim)]
    if most < required:
        return finding(rule, ctx, "fail", tr("compliance.bio_impossible", most=most, required=required),
                       measured=most, required=required, notes=notes)
    given = ctx.facts.get("biologically_active_m2")
    if isinstance(given, (int, float)) and not isinstance(given, bool):
        pct = round(100 * float(given) / plot_area, 1)
        status = "fail" if pct < required - 0.05 else "pass"
        return finding(rule, ctx, status, tr("compliance.bio_measured", measured=pct, required=required),
                       measured=pct, required=required, notes=notes)
    return unchecked(rule, ctx, "biologically_active_m2", tr("compliance.bio_needs", most=most, required=required),
                     measured=most, required=required, notes=notes)
