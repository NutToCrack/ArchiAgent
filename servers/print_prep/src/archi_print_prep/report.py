"""The job report, jobs/<job_id>/02-prep/report.md. Rebuilt from the JSON files after every stage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _common_tail(m: dict[str, Any], check: dict[str, Any] | None) -> list[str]:
    lines: list[str] = []
    if check:
        lines += ["", "## Printability", "", f"Overall: **{check['overall']}** (checked {check['checked']})", "",
                  _table(["Part", "Status", "Watertight", "Min thickness (mm)", "Thin area (mm²)",
                          "Narrow gaps (mm²)", "Overhang (mm²)", "Floating pieces"],
                         [[p["name"], p["status"], "yes" if p["watertight"] else "no", p["min_thickness_mm"],
                           p["thin_area_mm2"], p["narrow_gap_area_mm2"], p["overhang_area_mm2"],
                           p["floating_bodies"]] for p in check["parts"]])]
        for p in check["parts"]:
            lines += [f"- {p['name']}: {n}" for n in p["notes"]]
    if m.get("plates"):
        lines += ["", "## Plates", ""] + [f"- `{pl['file']}`: {', '.join(pl['parts'])}" for pl in m["plates"]]
    return lines


def _site_lines(m: dict[str, Any]) -> list[str]:
    s, o, prof = m["site"], m["options"], m["printer_profile"]
    t = s["terrain"]
    terrain = f"{o['terrain']}"
    if t.get("step_mm"):
        terrain += (f", a step every {t['interval_m']:g} m = {t['step_mm']:g} mm on the model "
                    f"({t['layers_per_step']:g} layers of 0.2 mm), {t['levels']} levels")
    lines = [
        f"# Site model {m['job_id']}",
        "",
        f"- Area: {s['label']}, {s['size_m'][0]:g} x {s['size_m'][1]:g} m, {s['crs']} "
        f"[{', '.join(f'{v:.1f}' for v in s['bbox'])}]",
        f"- Scale: 1:{m['scale']}, so 1 m is {1000 / m['scale']:g} mm on the model",
        f"- Terrain: {terrain}; heights {t['h_min']:g}–{t['h_max']:g} m ({s['height_datum']}), relief "
        f"{t['relief_mm']:g} mm on the model, vertical exaggeration {o['vertical_exaggeration']:g}x",
        f"- Buildings: {s['counts']['buildings']} placed" + (
            f", {s['counts']['buildings_skipped']} too small" if s['counts']['buildings_skipped'] else "")
        + "; LoD1, one height per building",
        f"- Roads: {s['counts']['roads']} ({o['roads']}, 0.6 mm)",
        f"- Plot boundary: {'engraved 1 mm groove' if s['counts']['parcel_marked'] else 'not marked'}",
        f"- Base: {o['base_mm']:g} mm; printer {prof['name']}, bed {' x '.join(str(v) for v in prof['bed_mm'])} mm",
        f"- Prepared: {m['created']}",
        "",
        "## Data sources",
        "",
    ]
    for layer, src in s["sources"].items():
        lines.append(f"- {layer}: {src['source']}, {src['licence']}, fetched {src['fetched']}")
    return lines


def write_report(prep: Path) -> Path:
    m = json.loads((prep / "manifest.json").read_text(encoding="utf-8"))
    check = None
    if (prep / "printability.json").is_file():
        check = json.loads((prep / "printability.json").read_text(encoding="utf-8"))
    if m.get("kind") == "site":
        lines = _site_lines(m) + ["", "## Parts", "", _table(
            ["Part", "Size (mm)", "Volume (cm³)", "Triangles", "Fits bed"],
            [[f"`{p['file']}`", " x ".join(f"{v:g}" for v in p["size_mm"]), p["volume_cm3"], p["triangles"],
              "yes" if p["fits_bed"] else "**no**"] for p in m["parts"]])]
        if m["issues"]:
            lines += ["", "## Issues", ""] + [f"- {i}" for i in m["issues"]]
        lines += _common_tail(m, check)
        path = prep / "report.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    prof = m["printer_profile"]
    o = m["options"]
    lines = [
        f"# Print job {m['job_id']}",
        "",
        f"- Source: `{m['source']['path']}` ({m['source']['schema']}), "
        f"SHA-256 `{m['source']['sha256'][:16]}…`, unchanged after the run: "
        f"{'yes' if m['source']['unchanged'] else 'NO'}",
        f"- Scale: 1:{m['scale']}, so 1 m in the building is {1000 / m['scale']:g} mm on the model",
        f"- Printer: {prof['name']} ({prof['id']}), bed {' x '.join(str(v) for v in prof['bed_mm'])} mm, "
        f"minimum wall {prof['min_wall_mm']} mm, target wall {prof['target_wall_mm']} mm, "
        f"minimum gap {prof['min_gap_mm']} mm{'' if prof.get('calibrated') else ' (defaults, not yet calibrated)'}",
        f"- Prepared: {m['created']}",
        "",
        "## Parts",
        "",
        _table(
            ["Part", "Storeys", "Size (mm)", "Volume (cm³)", "Triangles", "Fits bed"],
            [[f"`{p['file']}`", ", ".join(p["storeys"]), " x ".join(f"{v:g}" for v in p["size_mm"]),
              p["volume_cm3"], p["triangles"], "yes" if p["fits_bed"] else "**no**"] for p in m["parts"]],
        ),
        "",
        "## What changed",
        "",
        f"- Dropped by class: {', '.join(f'{k} ({v})' for k, v in m['dropped_by_class'].items()) or 'none'}",
        f"- Dropped by id: {m['dropped_by_guid']}",
        f"- Thin elements: {len(m['thickened'])} thickened, {m['thin_dropped']} left out, {m['thin_kept']} kept thin "
        f"(policy: {o['thin_policy']})",
        f"- Storey cuts (mm above the model's lowest point): "
        f"{', '.join(f'{c:g}' for c in m['cuts_mm']) or 'none, printed as one piece'}",
        f"- Base: {o['base_mm']:g} mm" if o["base_mm"] else "- Base: none",
    ]
    if m["thickened"]:
        lines += ["", _table(
            ["Element", "Class", "Storey", "From (mm)", "To (mm)", "How"],
            [[f"{t['name'] or '(no name)'} `{t['guid']}`", t["ifc_class"], t["storey"], t["from_mm"], t["to_mm"],
              t["method"]] for t in m["thickened"][:200]],
        )]
        if len(m["thickened"]) > 200:
            lines.append(f"\n…and {len(m['thickened']) - 200} more, listed in manifest.json.")
    if m["issues"]:
        lines += ["", "## Issues", ""] + [f"- {i}" for i in m["issues"]]
    lines += _common_tail(m, check)
    lines += ["", "## How to redo a step by hand", "",
              "- The part files are plain STL in millimetres, already standing on the bed (z = 0).",
              "- To reassemble the building, raise each part by its `z_offset_mm` in manifest.json.",
              "- The source export in 01-export/ is never changed; every run starts from it again.", ""]
    path = prep / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
