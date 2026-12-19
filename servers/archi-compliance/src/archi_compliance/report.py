"""What a check leaves behind: issues.json for the next tool, report.md for the architect, and a site plan with
the walls coloured by their finding. The result in the chat is the short form; everything measured is here."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, MultiPolygon, Polygon

from archi.i18n import tr
from archi.render import _font

from .checks import Finding

STATUS_ORDER = {"fail": 0, "warn": 1, "unchecked": 2, "pass": 3}
MAX_DETAILS = 12
PLAN_PX = (1400, 1000)
PAD_M = 8.0

PLOT = (30, 30, 30)
FRONTAGE = (150, 150, 150)
NEIGHBOUR = (205, 205, 205)
FOREST = (180, 215, 170)
ROAD = (228, 228, 228)
FOOTPRINT = (120, 160, 220, 110)
OK = (60, 160, 80)
BAD = (200, 50, 40)
WARN = (235, 150, 30)
NONE = (120, 120, 120)
OPENING = (20, 20, 20)


def sort_key(f: Finding) -> tuple[int, int]:
    return STATUS_ORDER.get(f.status, 9), 0 if f.capped else 1


def last_facts(checks: Path) -> dict[str, Any] | None:
    """The facts the newest earlier check ran with, or None when this is the first."""
    runs = sorted((p for p in checks.iterdir() if p.is_dir() and (p / "issues.json").is_file()), reverse=True) \
        if checks.is_dir() else []
    for run in runs:
        try:
            return json.loads((run / "issues.json").read_text(encoding="utf-8")).get("facts")
        except (OSError, ValueError):
            continue
    return None


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, dict):
        return ", ".join(f"{k}={_fmt(v)}" for k, v in value.items())
    return str(value)


def write_markdown(path: Path, *, model_name: str, when: str, edition: dict[str, Any], edition_assumed: bool,
                   facts: dict[str, Any], derived: dict[str, Any], limits: dict[str, dict[str, Any]],
                   findings: list[Finding], to_confirm: list[str], notes: list[str], skipped: list[str],
                   counts: dict[str, int]) -> None:
    lines = [tr("compliance.report_title", model=model_name), "",
             tr("compliance.report_checked", when=when[:16].replace("T", " "), edition=edition.get("id", "?"),
                act=edition.get("act", "")),
             ]
    if edition_assumed:
        lines.append(tr("compliance.edition_assumed"))
    lines += ["", tr("compliance.aid"), "", tr("compliance.heading_result"), "",
              tr("compliance.result_line", unchecked=counts["unchecked"], fail=counts["fail"], warn=counts["warn"],
                 ok=counts["pass"], n=len(findings)), ""]
    if notes:
        lines += [tr("compliance.heading_notes"), ""] + [f"- {n}" for n in notes] + [""]
    lines += [tr("compliance.heading_facts"), ""]
    for key in sorted(facts):
        if key == "room_classes":
            continue
        lines.append(f"- {key}: {_fmt(facts[key])}")
    if derived.get("building_kind_guess") and "building_kind" not in facts:
        lines.append(f"- building_kind: ? ({tr('compliance.guess')}: {derived['building_kind_guess']}, "
                     f"{derived.get('building_kind_reason', '')})")
    if limits:
        lines.append("")
        lines.append(tr("compliance.heading_limits"))
        lines.append("")
        for key, lim in sorted(limits.items()):
            src = tr("compliance.limit_from_project") if lim.get("source") == "project" else \
                tr("compliance.limit_from_plan", zone=lim.get("zone") or "?",
                   status=tr(f"compliance.plan_{lim.get('status') or 'draft'}"))
            lines.append(f"- {tr(f'compliance.limit_name.{key}')}: {_fmt(lim['value'])} ({src})")
    lines.append("")
    families = sorted({f.family for f in findings})
    for family in families:
        lines += [tr("compliance.heading_family", family=tr(f"compliance.family.{family}")), ""]
        for f in sorted((f for f in findings if f.family == family), key=sort_key):
            word = tr(f"compliance.status.{f.status}")
            ref = f.ref + ("" if f.verified else f", {tr('compliance.unverified_word')}")
            lines.append(f"- **{word}** {f.title} ({ref}): {f.message}")
            for note in f.notes:
                lines.append(f"  - {note}")
            for d in f.details[:MAX_DETAILS]:
                parts = [f"{k}: {_fmt(v)}" for k, v in d.items() if k not in ("guid", "ok")]
                mark = "" if d.get("ok", True) else " ✗"
                lines.append(f"    - {'; '.join(parts)}{mark}")
            if len(f.details) > MAX_DETAILS:
                lines.append(f"    - … {len(f.details) - MAX_DETAILS}")
        lines.append("")
    missing = [f for f in findings if f.status == "unchecked"]
    if missing:
        lines += [tr("compliance.heading_unchecked"), ""]
        lines += [f"- {f.title}: {f.message}" for f in missing] + [""]
    if to_confirm:
        lines += [tr("compliance.heading_confirm"), ""] + [f"- {t}" for t in to_confirm] + [""]
    if skipped:
        lines += [tr("compliance.heading_skipped"), ""] + [f"- {s}" for s in skipped] + [""]
    lines.append(tr("compliance.aid"))
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_issues(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def _polys(shape) -> list[Polygon]:
    if shape is None or shape.is_empty:
        return []
    return list(shape.geoms) if isinstance(shape, MultiPolygon) else [shape] if isinstance(shape, Polygon) else \
        [g for g in getattr(shape, "geoms", []) if isinstance(g, Polygon)]


def draw_site_plan(path: Path, site, shape, walls: list[tuple[Polygon, bool | None, bool]],
                   openings: list[Polygon], title: str, subtitle: str) -> None:
    """The plot, the frontage, the neighbours and the building, with each external wall in the colour of its
    distance finding (green, red; orange where the plot is narrow and the rule relaxed) and the openings marked."""
    W, H = PLAN_PX
    bounds = np.array(shape.bounds)
    if site.plot is not None:
        pb = np.array(site.plot.bounds)
        bounds = np.array([min(bounds[0], pb[0]), min(bounds[1], pb[1]), max(bounds[2], pb[2]), max(bounds[3], pb[3])])
    e0, n0, e1, n1 = bounds[0] - PAD_M, bounds[1] - PAD_M, bounds[2] + PAD_M, bounds[3] + PAD_M
    px = min(W / (e1 - e0), (H - 90) / (n1 - n0))
    ox = (W - (e1 - e0) * px) / 2
    oy = 60 + ((H - 90) - (n1 - n0) * px) / 2

    def xy(pts) -> list[tuple[float, float]]:
        arr = np.asarray(pts, dtype=float)
        return [(ox + (e - e0) * px, oy + (n1 - n) * px) for e, n in arr[:, :2]]

    img = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    d = ImageDraw.Draw(img, "RGBA")

    def fill(poly: Polygon, colour, outline=None, width=1):
        if poly.is_empty:
            return
        d.polygon(xy(poly.exterior.coords), fill=colour, outline=outline, width=width)
        for ring in poly.interiors:
            d.polygon(xy(ring.coords), fill=(255, 255, 255, 255))

    for r in site.roads:
        if r.get("level") in ("path", "rail") or not r.get("line"):
            continue
        for p in _polys(LineString(r["line"]).buffer(float(r.get("width_m") or 5.0) / 2, cap_style="flat")):
            fill(p, ROAD)
    for p in _polys(site.forest):
        fill(p, FOREST)
    for nb in site.neighbours:
        for p in _polys(nb["poly"]):
            fill(p, NEIGHBOUR, outline=(170, 170, 170))
    for p in _polys(site.plot):
        d.polygon(xy(p.exterior.coords), outline=PLOT, width=3)
    for seg in site.frontage:
        d.line(xy(seg.coords), fill=FRONTAGE, width=7)
    for p in _polys(shape):
        fill(p, FOOTPRINT, outline=(70, 110, 180), width=2)
    for poly, ok, relaxed in walls:
        colour = NONE if ok is None else (WARN if (ok and relaxed) else OK if ok else BAD)
        fill(poly, colour + (230,), outline=colour, width=1)
    for op in openings:
        c = op.centroid
        x, y = xy([(c.x, c.y)])[0]
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=OPENING)

    d.text((20, 14), title, fill=(0, 0, 0), font=_font(26))
    d.text((20, 44), subtitle, fill=(60, 60, 60), font=_font(16))
    # scale bar: 10 m
    bar = 10 * px
    x0, y0 = 20, H - 30
    d.line([(x0, y0), (x0 + bar, y0)], fill=(0, 0, 0), width=3)
    d.text((x0, y0 - 24), "10 m", fill=(0, 0, 0), font=_font(16))
    # north arrow
    d.polygon([(W - 40, 20), (W - 50, 55), (W - 40, 47), (W - 30, 55)], fill=(0, 0, 0))
    d.text((W - 46, 58), "N", fill=(0, 0, 0), font=_font(16))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, optimize=True)


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
