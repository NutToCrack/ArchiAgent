"""The print pack: everything a print bureau needs to print this model, in one folder and one zip.

Most architects do not own a printer, and the ones who do still send the big models out. What a bureau needs
is not a chat: it is the files, the scale, the quantity, what must survive at that scale, and a sheet saying
how the parts go together. What it does not need is Archi's guess at their price, their machine or their
material range, so this writes requirements and leaves the quoting to them.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from ..config import ArchiError, printer_profile
from ..i18n import dims, t
from ..jobs import job_dir, read_manifest
from .report import _table

PACK_DIR = "04-pack"
MATERIALS = {"fdm": "PLA", "sla": "standard grey resin"}


def _num(value: Any) -> str:
    return dims([value]) if isinstance(value, float) else str(value)


def _profile(m: dict[str, Any]) -> dict[str, Any]:
    """The printer the model was prepared for. The manifest keeps the whole profile, so an old job still
    reports the bed and the walls it was actually prepared for, even after the profile was edited."""
    prof = m.get("printer_profile")
    return prof if isinstance(prof, dict) else printer_profile(prof)


def _sheet(job_id: str, m: dict[str, Any], check: dict[str, Any] | None, copies: int, material: str,
           finish: str, note: str, parts: list[dict[str, Any]], plates: list[dict[str, Any]]) -> str:
    prof = _profile(m)
    scale = int(m["scale"])
    tallest = max((p["size_mm"][2] for p in parts), default=0.0)
    volume = sum(float(p.get("volume_cm3") or 0.0) for p in parts) * copies
    lines = [
        t("pack.title", job=job_id),
        "",
        t("pack.intro", scale=scale, parts=len(parts), copies=copies),
        "",
        t("pack.heading_files"),
        "",
        t("pack.files_parts"),
        t("pack.files_plates", printer=prof["name"], w=float(prof["bed_mm"][0]), d=float(prof["bed_mm"][1])) if plates
        else t("pack.files_no_plates"),
        "",
        t("pack.heading_parts"),
        "",
        _table(["part", "storeys", "size", "volume", "copies"],
               [[p["name"], ", ".join(p.get("storeys") or []) or "-",
                 dims(p["size_mm"]), _num(float(p.get("volume_cm3") or 0.0)), copies] for p in parts]),
        "",
        t("pack.heading_rules"),
        "",
        t("pack.rule_scale", scale=scale),
        t("pack.rule_orientation"),
        t("pack.rule_wall", wall=float(prof["min_wall_mm"]), target=float(prof.get("target_wall_mm")
                                                                          or prof["min_wall_mm"])),
        t("pack.rule_gap", gap=float(prof.get("min_gap_mm") or 0.0)) if prof.get("min_gap_mm") else "",
        t("pack.rule_material", material=material),
        t("pack.rule_finish", finish=finish) if finish else t("pack.rule_finish_default"),
        t("pack.rule_quantity", copies=copies, volume=volume, height=tallest),
        "",
        t("pack.heading_assembly"),
        "",
    ]
    bottom_up = sorted(parts, key=lambda p: float(p.get("z_offset_mm") or 0.0))
    for i, p in enumerate(bottom_up, start=1):
        lines.append(t("pack.assembly_part", n=i, part=p["name"],
                       storeys=", ".join(p.get("storeys") or []) or t("pack.no_storey"),
                       z=float(p.get("z_offset_mm") or 0.0)))
    if m.get("options", {}).get("split_by_storey"):
        lines += ["", t("pack.assembly_stack")]
    if check:
        failed = [p["name"] for p in check["parts"] if p["status"] == "fail"]
        warned = [p["name"] for p in check["parts"] if p["status"] == "warn"]
        lines += ["", t("pack.heading_state"), "",
                  t("pack.checked", checked=check["checked"], overall=t(f"status.{check['overall']}"))]
        if failed:
            lines.append(t("pack.failed", parts=", ".join(failed)))
        if warned:
            lines.append(t("pack.warned", parts=", ".join(warned)))
    else:
        lines += ["", t("pack.heading_state"), "", t("pack.unchecked")]
    if note:
        lines += ["", t("pack.heading_note"), "", note]
    lines += ["", t("pack.no_quote")]
    return "\n".join(line for line in lines if line is not None) + "\n"


def make_print_pack(job_id: str, copies: int = 1, material: str | None = None, finish: str | None = None,
                    note: str = "", service: str | None = None) -> tuple[Path, Path, dict[str, Any]]:
    """Write `04-pack/` and its zip. Returns (folder, zip, data)."""
    if copies < 1 or copies > 50:
        raise ArchiError("copies must be between 1 and 50.")
    m = read_manifest(job_id)
    prep = job_dir(job_id) / "02-prep"
    parts = [p for p in m.get("parts", []) if (prep / p["file"]).is_file()]
    if not parts:
        raise ArchiError(f"Job {job_id} has no prepared part files. Run prepare_model first.")
    plates = [pl for pl in m.get("plates", []) if (prep / pl["file"]).is_file()]
    try:
        check = json.loads((prep / "printability.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        check = None
    prof = _profile(m)
    chosen = material or MATERIALS.get(prof.get("technology", "fdm"), "PLA")

    out = job_dir(job_id) / PACK_DIR
    if out.exists():
        shutil.rmtree(out)
    (out / "parts").mkdir(parents=True)
    for p in parts:
        shutil.copy2(prep / p["file"], out / "parts" / p["file"])
    if plates:
        (out / "plates").mkdir()
        for pl in plates:
            shutil.copy2(prep / pl["file"], out / "plates" / pl["file"])
    sheet = out / "print-order.md"
    sheet.write_text(_sheet(job_id, m, check, copies, chosen, finish or "", note, parts, plates),
                     encoding="utf-8")
    for extra in ("report.md", "printability.json"):
        if (prep / extra).is_file():
            shutil.copy2(prep / extra, out / extra)
    preview = prep / "previews" / "axo.png"
    if preview.is_file():
        shutil.copy2(preview, out / "model.png")

    archive = job_dir(job_id) / f"{job_id}-print-pack.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f"{job_id}-print-pack/{f.relative_to(out).as_posix()}")
    data = {
        "job_id": job_id,
        "folder": out,
        "zip": archive,
        "sheet": sheet,
        "copies": copies,
        "material": chosen,
        "finish": finish or "",
        "service": service or "",
        "parts": [{"name": p["name"], "file": p["file"], "size_mm": p["size_mm"],
                   "volume_cm3": p.get("volume_cm3")} for p in parts],
        "plates": [pl["file"] for pl in plates],
        "scale": int(m["scale"]),
        "volume_cm3": round(sum(float(p.get("volume_cm3") or 0.0) for p in parts) * copies, 1),
        "checked": bool(check),
    }
    return out, archive, data
