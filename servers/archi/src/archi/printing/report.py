"""The job report, jobs/<job_id>/02-prep/report.md. Rebuilt from the JSON files after every stage.

Written in the language of the plugin setting `language` (see i18n.py); English when it has no translation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..i18n import dims, source_name, t


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(t(f"col.{h}") for h in headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _yes_no(value: bool, strong_no: bool = False) -> str:
    if value:
        return t("word.yes")
    return f"**{t('word.no')}**" if strong_no else t("word.no")


def _num(value: Any) -> str:
    """A number in a table cell, with the language's decimal separator."""
    return dims([value]) if isinstance(value, float) else str(value)


def _common_tail(m: dict[str, Any], check: dict[str, Any] | None) -> list[str]:
    lines: list[str] = []
    if check:
        lines += ["", t("report.printability"), "",
                  t("report.overall", overall=t(f"status.{check['overall']}"), checked=check["checked"]), "",
                  _table(["part", "status", "watertight", "min_thickness", "thin_area", "gaps", "overhang", "floating"],
                         [[p["name"], t(f"status.{p['status']}"), _yes_no(p["watertight"]),
                           _num(p["min_thickness_mm"]), _num(p["thin_area_mm2"]), _num(p["narrow_gap_area_mm2"]),
                           _num(p["overhang_area_mm2"]), p["floating_bodies"]] for p in check["parts"]])]
        for p in check["parts"]:
            lines += [f"- {p['name']}: {n}" for n in p["notes"]]
    if m.get("plates"):
        lines += ["", t("report.plates"), ""] + [f"- `{pl['file']}`: {', '.join(pl['parts'])}" for pl in m["plates"]]
    return lines


def _site_lines(m: dict[str, Any]) -> list[str]:
    s, o, prof = m["site"], m["options"], m["printer_profile"]
    tr = s["terrain"]
    terrain = t(f"terrain.{o['terrain']}")
    if tr.get("step_mm"):
        terrain += t("report.terrain_steps", interval=float(tr["interval_m"]), step=float(tr["step_mm"]),
                     layers=float(tr["layers_per_step"]), levels=tr["levels"])
    skipped = s["counts"]["buildings_skipped"]
    lines = [
        t("report.title_site", job=m["job_id"]),
        "",
        t("report.area", label=s["label"], w=float(s["size_m"][0]), h=float(s["size_m"][1]), crs=s["crs"],
          bbox=", ".join(f"{v:.1f}" for v in s["bbox"])),
        t("report.scale_site", scale=m["scale"], mm=1000 / m["scale"]),
        t("report.terrain", terrain=terrain, hmin=float(tr["h_min"]), hmax=float(tr["h_max"]), datum=s["height_datum"],
          relief=float(tr["relief_mm"]), vex=float(o["vertical_exaggeration"])),
        t("report.buildings", placed=s["counts"]["buildings"],
          skipped=t("report.buildings_skipped", n=skipped) if skipped else ""),
        t("report.roads", n=s["counts"]["roads"], mode=t(f"road.{o['roads']}")),
        t("report.plot", state=t("report.plot_engraved") if s["counts"]["parcel_marked"] else t("report.plot_none")),
        t("report.base_site", mm=float(o["base_mm"]), printer=prof["name"], bed=dims(prof["bed_mm"])),
        t("report.prepared", created=m["created"]),
        "",
        t("report.sources"),
        "",
    ]
    for layer, src in s["sources"].items():
        lines.append(t("report.source_line", layer=source_name(layer), source=src["source"], licence=src["licence"],
                       fetched=src["fetched"]))
    return lines


def write_report(prep: Path) -> Path:
    m = json.loads((prep / "manifest.json").read_text(encoding="utf-8"))
    check = None
    if (prep / "printability.json").is_file():
        check = json.loads((prep / "printability.json").read_text(encoding="utf-8"))
    if m.get("kind") == "site":
        lines = _site_lines(m) + ["", t("report.parts"), "", _table(
            ["part", "size", "volume", "triangles", "fits"],
            [[f"`{p['file']}`", dims(p["size_mm"]), _num(p["volume_cm3"]), p["triangles"],
              _yes_no(p["fits_bed"], strong_no=True)] for p in m["parts"]])]
        if m["issues"]:
            lines += ["", t("report.issues"), ""] + [f"- {i}" for i in m["issues"]]
        lines += _common_tail(m, check)
        path = prep / "report.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    prof = m["printer_profile"]
    o = m["options"]
    unchanged = t("word.yes") if m["source"]["unchanged"] else t("word.no").upper()
    lines = [
        t("report.title_job", job=m["job_id"]),
        "",
        t("report.source", path=m["source"]["path"], schema=m["source"]["schema"], sha=m["source"]["sha256"][:16],
          unchanged=unchanged),
        t("report.scale_building", scale=m["scale"], mm=1000 / m["scale"]),
        t("report.printer", name=prof["name"], id=prof["id"], bed=dims(prof["bed_mm"]), min=float(prof["min_wall_mm"]),
          target=float(prof["target_wall_mm"]), gap=float(prof["min_gap_mm"]),
          uncalibrated="" if prof.get("calibrated") else t("report.uncalibrated")),
        t("report.prepared", created=m["created"]),
        "",
        t("report.parts"),
        "",
        _table(
            ["part", "storeys", "size", "volume", "triangles", "fits"],
            [[f"`{p['file']}`", ", ".join(p["storeys"]), dims(p["size_mm"]), _num(p["volume_cm3"]), p["triangles"],
              _yes_no(p["fits_bed"], strong_no=True)] for p in m["parts"]],
        ),
        "",
        t("report.changed"),
        "",
        t("report.dropped_class",
          list=", ".join(f"{k} ({v})" for k, v in m["dropped_by_class"].items()) or t("word.none")),
        t("report.dropped_id", n=m["dropped_by_guid"]),
        t("report.thin", thickened=len(m["thickened"]), dropped=m["thin_dropped"], kept=m["thin_kept"],
          policy=o["thin_policy"]),
        t("report.cuts", cuts=", ".join(dims([c]) for c in m["cuts_mm"]) or t("report.no_cuts")),
        t("report.base", mm=float(o["base_mm"])) if o["base_mm"] else t("report.no_base"),
    ]
    if m["thickened"]:
        lines += ["", _table(
            ["element", "class", "storey", "from", "to", "how"],
            [[f"{x['name'] or t('report.no_name')} `{x['guid']}`", x["ifc_class"], x["storey"], _num(x["from_mm"]),
              _num(x["to_mm"]), x["method"]] for x in m["thickened"][:200]],
        )]
        if len(m["thickened"]) > 200:
            lines.append(t("report.more", n=len(m["thickened"]) - 200))
    if m["issues"]:
        lines += ["", t("report.issues"), ""] + [f"- {i}" for i in m["issues"]]
    lines += _common_tail(m, check)
    lines += ["", t("report.redo"), "", t("report.redo_stl"), t("report.redo_offset"), t("report.redo_source"), ""]
    path = prep / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
