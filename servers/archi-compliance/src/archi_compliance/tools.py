"""The two calls: check a model against the rules, and say what the rules are.

check_compliance reads the model once, finds the site it stands on and the facts the user confirmed, runs every
applicable rule of the edition, caps each finding by the rule's verification state, and writes the job's
05-checks/<time>/ folder. What comes back to the chat is counts with the unchecked rules first, the worst
findings, and what to confirm; the report has every rule with its paragraph and its measured value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from archi import projects
from archi.config import ArchiError, Deadline, env_limits, jobs_dir
from archi.core import ToolOutput, _rel
from archi.i18n import current as current_lang, tr
from archi.jobs import (EXPORT_DIR, JOB_ID_RE, RESERVED, ensure_job_for_source, find_exports, job_dir, require_ifc,
                        sha256)
from archi.site.tools import GIS_DIR

from . import facts as gate
from . import fit, report, semantic, sitedata
from . import rules as ruleset
from .checks import Context, Finding, run, unchecked

CAD_DIR = "cad"
WORST_SHOWN = 3
UNCHECKED_SHOWN = 6
CONFIRM_SHOWN = 6
LIMIT_ALIASES = {
    "height_m": "max_height_m", "max_height": "max_height_m", "height": "max_height_m",
    "intensity": "max_intensity", "max_intensity": "max_intensity",
    "coverage_pct": "max_site_coverage_pct", "site_coverage_pct": "max_site_coverage_pct", "coverage": "max_site_coverage_pct",
    "biologically_active_pct": "min_biologically_active_pct", "bio_active_pct": "min_biologically_active_pct",
    "min_biologically_active_pct": "min_biologically_active_pct",
}


# ----------------------------------------------------------------------------- what to check


def _job_of(src: Path) -> str | None:
    try:
        rel = src.resolve().relative_to(jobs_dir()).parts
    except ValueError:
        return None
    if len(rel) >= 3 and rel[1] in (EXPORT_DIR, CAD_DIR) and JOB_ID_RE.match(rel[0]) and rel[0] not in RESERVED:
        return rel[0]
    return None


def _model_in_job(job_id: str) -> Path:
    folder = job_dir(job_id)
    exports = sorted((folder / EXPORT_DIR).glob("*.ifc")) if (folder / EXPORT_DIR).is_dir() else []
    if exports:
        return exports[0]
    cad = folder / CAD_DIR / "model.ifc"
    if cad.is_file():
        return cad
    raise ArchiError(f"Job {job_id} holds no IFC model: nothing in {EXPORT_DIR}/ and no {CAD_DIR}/model.ifc. "
                     "Give the model's path instead.")


def _resolve(path: str | None, job: str | None, meta: dict[str, Any] | None) -> tuple[Path, str]:
    limits = env_limits()
    if path:
        src = require_ifc(path, limits.max_ifc_mb)
    elif job:
        src = _model_in_job(job)
    elif meta and meta.get("model"):
        src = require_ifc(meta["model"], limits.max_ifc_mb)
    else:
        exports = find_exports()
        if not exports:
            raise ArchiError(tr("compliance.no_model", inbox=str(jobs_dir() / "inbox")))
        src = exports[0]
    job_id = _job_of(src)
    if job_id is None:
        job_id, src = ensure_job_for_source(src, sha256(src))
    return src, job_id


def _site(site_job: str | None, meta: dict[str, Any] | None, job_id: str) -> sitedata.SiteContext | None:
    if site_job:
        return sitedata.load(sitedata.gis_of(site_job))
    if meta and meta.get("site_job"):
        return sitedata.load(sitedata.gis_of(meta["site_job"]))
    own = job_dir(job_id) / GIS_DIR
    if (own / "site.json").is_file():
        return sitedata.load(own)
    return None


def _limits(meta: dict[str, Any] | None, site: sitedata.SiteContext | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if site is not None:
        for key, value in site.plan_limits.items():
            out[key] = {"value": value, "source": "plan", "zone": site.plan_zone, "status": site.plan_status}
    for key, value in ((meta or {}).get("limits") or {}).items():
        canon = LIMIT_ALIASES.get(str(key).lower(), str(key))
        if canon in sitedata.LIMIT_KEYS and isinstance(value, (int, float)) and not isinstance(value, bool):
            out[canon] = {"value": float(value), "source": "project"}
    return out


def _ground_and_height(model: semantic.SemanticModel, site, t) -> dict[str, Any]:
    """Height after WT § 6: from the ground at the lowest entrance to the top; without a site, from the lowest
    storey, which is a guess the gate shows."""
    if site is None or t is None:
        base = model.storeys[0].elevation_m if model.storeys else model.bottom_z
        return {"height_m": round(model.top_z - base, 2), "ground_h": None, "ground_source": "model"}
    grounds = []
    for door in model.external_doors():
        c = t.poly(door.poly).centroid
        g = site.ground_at(c.x, c.y)
        if g is not None:
            grounds.append(g)
    if grounds:
        ground, source = min(grounds), "entrance"
    else:
        ground, source = site.lowest_ground_along(t.shape(model.footprint)), "footprint"
    if ground is None:
        return {"height_m": None, "ground_h": None, "ground_source": None}
    return {"height_m": round(t.z(model.top_z) - ground, 2), "ground_h": round(ground, 2), "ground_source": source}


def _narrow(site, rules: list[ruleset.Rule]) -> dict[str, Any] | None:
    if site is None or site.plot is None:
        return None
    rule = next((r for r in rules if r.check == "site.narrow_plot"), None)
    if rule is None:
        return None
    side = float(rule.params.get("side_m", 16.0))
    if rule.params.get("method") == "width":
        width = fit.min_width(site.plot)
        return {"narrow": width <= side + 1e-6, "method": "width", "width_m": width, "side_m": side}
    ok, _ = fit.fits(site.plot, side)
    largest = side if ok else fit.largest_square(site.plot, step_deg=1.0, precision_m=0.25)
    return {"narrow": not ok, "method": "square", "largest_square_m": largest, "side_m": side}


# ----------------------------------------------------------------------------- the check


def check_compliance(path: str | None = None, job: str | None = None, site_job: str | None = None,
                     project: str | None = None, edition: str | None = None, facts: dict[str, Any] | None = None,
                     rules: list[str] | None = None, detail: str = "summary") -> ToolOutput:
    limits = env_limits()
    deadline = Deadline(limits.max_seconds, "check_compliance")
    if detail not in ("summary", "full"):
        raise ArchiError("detail is 'summary' or 'full'.")
    meta = None
    if project:
        meta = projects.find(project)
        if meta is None:
            raise ArchiError(f"No project '{project}'. open_project starts one.")
    src, job_id = _resolve(path, job, meta)
    folder = job_dir(job_id)
    model = semantic.read(src, limits, deadline)
    notes: list[str] = []

    known, changed, unknown_keys = gate.merge(folder, facts)
    if unknown_keys:
        notes.append(tr("compliance.unknown_facts", keys=", ".join(unknown_keys), known=", ".join(gate.KNOWN)))
    edition_id = edition or known.get("edition") or ruleset.DEFAULT_EDITION
    edition_assumed = not edition and "edition" not in known
    all_rules = ruleset.load(edition_id)
    chosen = ruleset.select(all_rules, rules)

    site = _site(site_job, meta, job_id)
    transform = sitedata.transform_for(site, model.outlines()) if site is not None else None
    if site is not None and site.placement:
        placed_name = Path(site.placement.get("source_file", "")).name
        if placed_name and placed_name != src.name:
            notes.append(tr("compliance.other_model_placed", placed=placed_name, model=src.name))
    if site is not None and transform is None:
        notes.append(tr("compliance.not_placed"))
    if site is None:
        notes.append(tr("compliance.no_site"))
    if model.is_massing:
        notes.append(tr("compliance.massing"))

    derived: dict[str, Any] = _ground_and_height(model, site, transform)
    derived.update(gate.derive(model, derived.get("height_m")))
    narrow = _narrow(site, all_rules) if transform is not None else None
    if narrow:
        derived["narrow"] = narrow
    effective = gate.effective(known, derived)
    lim = _limits(meta, site)
    ctx = Context(model=model, site=site, transform=transform, facts=effective, derived=derived, limits=lim,
                  edition=edition_id, lang=current_lang())

    findings: list[Finding] = []
    skipped: list[str] = []
    for rule in chosen:
        deadline.check()
        state, missing = ruleset.applicability(rule, effective, has_site=site is not None)
        if state == "skip":
            skipped.append(rule.id)
            continue
        if state == "unknown":
            message = tr("compliance.no_site") if missing == "site" else tr("compliance.unchecked_fact", fact=missing)
            findings.append(unchecked(rule, ctx, missing or "?", message))
            continue
        findings.append(run(rule, ctx))
    counts = {s: sum(f.status == s for f in findings) for s in ("unchecked", "fail", "warn", "pass")}
    to_confirm = gate.to_confirm(known, derived, edition_assumed)

    checks_dir = gate.checks_dir(folder)
    previous = report.last_facts(checks_dir)
    superseded = previous is not None and bool(changed)
    if superseded:
        notes.append(tr("compliance.facts_changed", keys=", ".join(changed)))
    stamp = report.now_stamp()
    out_dir = checks_dir / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    info = ruleset.edition_info(edition_id)
    report.write_issues(out_dir / "issues.json", {
        "checked": stamp, "model": str(src), "job_id": job_id, "edition": edition_id, "edition_assumed": edition_assumed,
        "site_job": site.job_id if site is not None else None, "placed": transform is not None,
        "facts": effective, "facts_given": known, "derived": {k: v for k, v in derived.items() if k != "room_classes"},
        "limits": lim, "counts": counts, "skipped": skipped, "notes": notes, "to_confirm": to_confirm,
        "findings": [f.as_dict(full=True) for f in findings]})
    report.write_markdown(out_dir / "report.md", model_name=src.name, when=stamp, edition=info,
                          edition_assumed=edition_assumed, facts=effective, derived=derived, limits=lim,
                          findings=findings, to_confirm=to_confirm, notes=notes, skipped=skipped, counts=counts)
    plan_path = None
    if transform is not None and site is not None and site.plot is not None:
        boundary = next((f for f in findings if f.rule_id.endswith("site.boundary_distance")), None)
        by_guid = {d["guid"]: d for d in (boundary.details if boundary else [])}
        walls = []
        for w in model.external_walls():
            d = by_guid.get(w.guid)
            walls.append((transform.poly(w.poly), None if d is None or not d.get("faces_boundary") else bool(d["ok"]),
                          bool(d and d.get("relaxed_narrow_plot"))))
        openings = [transform.poly(o.poly) for w in model.external_walls() for o in w.openings if o.counts]
        plan_path = out_dir / "site-plan.png"
        try:
            report.draw_site_plan(plan_path, site, transform.shape(model.footprint), walls, openings,
                                  tr("compliance.plan_title", model=src.stem),
                                  tr("compliance.plan_subtitle", label=site.label, edition=edition_id))
        except Exception as exc:  # noqa: BLE001 - the drawing must never fail the check
            notes.append(tr("compliance.plan_failed", error=f"{type(exc).__name__}: {exc}"))
            plan_path = None

    if meta is not None:
        meta["last_check"] = {"job": job_id, "at": stamp, "counts": counts, "report": _rel(out_dir / "report.md")}
        projects.write(meta)
        try:
            projects.glance(projects.state(meta))
        except Exception:  # noqa: BLE001 - the glance page is a convenience
            pass

    ordered = sorted(findings, key=report.sort_key)
    worst = [f for f in ordered if f.status in ("fail", "warn")][:WORST_SHOWN]
    missing = [f for f in ordered if f.status == "unchecked"]
    data: dict[str, Any] = {
        "job_id": job_id, "model": src.name, "edition": edition_id, "edition_assumed": edition_assumed,
        "site_job": site.job_id if site is not None else None, "placed": transform is not None,
        "counts": counts, "rules": len(findings), "verified_rules": sum(f.verified for f in findings),
        "worst": [{"rule": f.rule_id, "status": f.status, "message": f.message, "ref": f.ref,
                   **({"capped": True} if f.capped else {})} for f in worst],
        "unchecked": [{"rule": f.rule_id, "missing": f.missing} for f in missing[:UNCHECKED_SHOWN]],
        "to_confirm": to_confirm[:CONFIRM_SHOWN],
        "facts": {k: v for k, v in effective.items() if k != "room_classes"},
        "superseded": superseded, "report": _rel(out_dir / "report.md"), "issues_file": _rel(out_dir / "issues.json"),
        "plan": _rel(plan_path) if plan_path else None, "notes": notes,
    }
    if detail == "full":
        data["findings"] = [f.as_dict(full=False) for f in ordered]
        data["skipped"] = skipped

    summary = tr("compliance.summary", model=src.name, edition=edition_id, unchecked=counts["unchecked"],
                 fail=counts["fail"], warn=counts["warn"], ok=counts["pass"], n=len(findings))
    for f in worst:
        summary += f" {f.message}"
    if to_confirm:
        summary += " " + tr("compliance.confirm_lead", n=len(to_confirm))
    summary += " " + tr("compliance.aid")
    return ToolOutput(data, summary, job_id=job_id)


# ----------------------------------------------------------------------------- the rules


def describe_rules(edition: str | None = None, family: str | None = None, rule: str | None = None) -> ToolOutput:
    edition_id = edition or ruleset.DEFAULT_EDITION
    all_rules = ruleset.load(edition_id)
    if family and family not in ruleset.FAMILIES:
        raise ArchiError(f"No family '{family}'. Families: {', '.join(ruleset.FAMILIES)}.")
    chosen = [r for r in all_rules if (not family or r.family == family) and (not rule or r.id == rule)]
    if not chosen:
        raise ArchiError(f"No rule '{rule}' in {edition_id}. describe_rules without a rule id lists them.")
    lang = current_lang()
    items = []
    for r in chosen:
        item: dict[str, Any] = {"id": r.id, "family": r.family, "title": r.title_in(lang), "ref": r.ref,
                                "status": r.status.get("state", "unverified")}
        if r.status.get("verified_on"):
            item["verified_on"] = r.status["verified_on"]
        if rule:
            item.update({"params": r.params, "applies_to": r.applies_to, "note": r.source.get("note", ""),
                         "severity": r.severity})
        items.append(item)
    info = ruleset.edition_info(edition_id)
    verified = sum(r.verified for r in chosen)
    data = {"edition": edition_id, "editions": ruleset.editions(), "in_force": info.get("in_force"),
            "rules": items, "verified": verified, "unverified": len(chosen) - verified,
            "families": sorted({r.family for r in chosen})}
    summary = tr("compliance.describe", n=len(chosen), edition=edition_id, verified=verified,
                 unverified=len(chosen) - verified)
    return ToolOutput(data, summary)


def rules_overview() -> dict[str, Any]:
    return {"default": ruleset.DEFAULT_EDITION, "editions": [ruleset.summary(e) for e in ruleset.editions()],
            "note": "Every rule ships unverified and then only warns. An architect verifies a rule by reading its "
                    "paragraph in the consolidated text and recording the date in the rule file."}
