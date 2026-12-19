"""Gate K: the facts a plan does not carry, confirmed once per job and reused.

What the model can say for itself is derived and shown as a guess to confirm: the height group from the measured
height, the building kind from the storeys and the rooms, each room's class from its name. What it cannot say is
asked for. A fact given on a call is merged into 05-checks/facts.json and never asked again; a fact the user
changes marks the previous check as superseded.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from archi.i18n import tr

CHECKS_DIR = "05-checks"
FACTS_FILE = "facts.json"

KNOWN = ("edition", "building_kind", "fire_category", "height_group", "users_per_storey", "built_up_area",
         "room_classes", "biologically_active_m2", "road_categories", "rainwater_on_plot", "dwellings")
FIRE_CATEGORIES = ("ZL I", "ZL II", "ZL III", "ZL IV", "ZL V", "PM", "IN")
HEIGHT_GROUPS = (("N", 12.0), ("SW", 25.0), ("W", 55.0), ("WW", float("inf")))  # WT § 8

# room names architects write on plans, Polish and English, to WT's classes of use
ROOM_TABLE: tuple[tuple[str, str], ...] = (
    (r"pok[oó]j|sypialni|salon|living|bedroom|dining|jadalni|gabinet|office|biur|sala|classroom|klas[ay]\b|"
     r"pracowni|studio|aneks kuchenny|kitchen.?living", "pobyt_staly"),
    (r"kuchni|kitchen|spi[żz]arni|pantry|wiatro[łl]ap|lobby|recepcj|reception|poczekalni|waiting", "pobyt_czasowy"),
    (r"[łl]azienk|bath|wc|toalet|toilet|restroom|pralni|laundry|garderob|wardrobe|closet|schowek|storage|"
     r"sk[łl]adzik|magazyn|store", "pomocnicze"),
    (r"korytarz|corridor|hall|hol\b|przedpok|klatk|stair|schod|lobby|komunikacj|entrance|wej[śs]ci", "komunikacja"),
    (r"gara[żz]|garage|kot[łl]owni|boiler|technic|techn|wentylat|plant|serwerow|server|elektr|electric|"
     r"[śs]mietnik|refuse|rowerowni|bike", "techniczne"),
)
ROOM_CLASSES = ("pobyt_staly", "pobyt_czasowy", "pomocnicze", "komunikacja", "techniczne")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checks_dir(job: Path) -> Path:
    path = job / CHECKS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def read(job: Path) -> dict[str, Any]:
    path = job / CHECKS_DIR / FACTS_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return dict(raw.get("facts") or {}) if isinstance(raw, dict) else {}


def merge(job: Path, given: dict[str, Any] | None) -> tuple[dict[str, Any], list[str], list[str]]:
    """The facts after this call: what was there, overwritten by what was given. Returns (facts, changed keys,
    keys Archi does not know)."""
    before = read(job)
    facts = dict(before)
    changed, unknown = [], []
    for key, value in (given or {}).items():
        if key not in KNOWN:
            unknown.append(key)
        if before.get(key) != value:
            changed.append(key)
        facts[key] = value
    if given:
        path = checks_dir(job) / FACTS_FILE
        path.write_text(json.dumps({"note": "Facts the user confirmed for the compliance checks of this job. Edit "
                                            "freely; a changed fact supersedes the last check.",
                                    "updated": _now(), "facts": facts}, indent=2, ensure_ascii=False), encoding="utf-8")
    return facts, changed, unknown


def height_group(height_m: float) -> str:
    for group, limit in HEIGHT_GROUPS:
        if height_m <= limit:
            return group
    return "WW"


def room_class(name: str) -> str | None:
    text = (name or "").strip().lower()
    if not text:
        return None
    for pattern, cls in ROOM_TABLE:
        if re.search(pattern, text):
            return cls
    return None


def kind_guess(model) -> tuple[str, str]:
    """What the model looks like, with the reason, for the user to confirm or correct."""
    if model.is_massing:
        return "massing", "blocks without walls"
    storeys = max(1, len([s for s in model.storeys]))
    rooms = len(model.spaces)
    if storeys <= 3 and model.footprint_m2 <= 350 and rooms <= 14:
        return "jednorodzinny", f"{storeys} storey(s), {model.footprint_m2:g} m² of plan, {rooms} room(s)"
    if storeys >= 3 and rooms >= 12:
        return "wielorodzinny", f"{storeys} storeys, {rooms} rooms"
    return "inny", f"{storeys} storey(s), {model.footprint_m2:g} m² of plan, {rooms} room(s)"


def derive(model, height_m: float | None) -> dict[str, Any]:
    kind, why = kind_guess(model)
    classes = {}
    unknown_rooms = []
    for sp in model.spaces:
        cls = room_class(sp.name)
        if cls is None:
            unknown_rooms.append(sp.name or sp.guid)
        else:
            classes[sp.guid] = cls
    out: dict[str, Any] = {"building_kind_guess": kind, "building_kind_reason": why, "room_classes": classes,
                           "rooms_unknown": sorted(set(unknown_rooms)), "is_massing": model.is_massing}
    if height_m is not None:
        out["height_m"] = round(height_m, 2)
        out["height_group"] = height_group(height_m)
    return out


def effective(facts: dict[str, Any], derived: dict[str, Any]) -> dict[str, Any]:
    """Facts the checks read: confirmed values first, derived ones where the user said nothing."""
    out = dict(facts)
    if "height_group" not in out and derived.get("height_group"):
        out["height_group"] = derived["height_group"]
    rooms = dict(derived.get("room_classes") or {})
    rooms.update(facts.get("room_classes") or {})
    out["room_classes"] = rooms
    if "built_up_area" not in out:
        out["built_up_area"] = True
    return out


def to_confirm(facts: dict[str, Any], derived: dict[str, Any], edition_assumed: bool) -> list[str]:
    """What Claude shows at the gate: only what is flagged or unknown, not every room."""
    items = []
    if edition_assumed:
        items.append(tr("compliance.confirm_edition"))
    if "building_kind" not in facts and derived.get("building_kind_guess") != "massing":
        items.append(tr("compliance.confirm_kind", kind=derived.get("building_kind_guess", "?"),
                        why=derived.get("building_kind_reason", "")))
    if "height_group" not in facts and derived.get("height_group"):
        items.append(tr("compliance.confirm_height_group", group=derived["height_group"], height=derived["height_m"]))
    if "fire_category" not in facts and not derived.get("is_massing"):
        items.append(tr("compliance.confirm_fire_category"))
    if "built_up_area" not in facts:
        items.append(tr("compliance.confirm_built_up"))
    unknown = [r for r in derived.get("rooms_unknown", []) if r not in (facts.get("room_classes") or {})]
    if unknown:
        shown = ", ".join(unknown[:8]) + (" …" if len(unknown) > 8 else "")
        items.append(tr("compliance.confirm_rooms", n=len(unknown), names=shown))
    return items
