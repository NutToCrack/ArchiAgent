"""Settings, limits, printer profiles and scale defaults."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

# Scales with their own defaults in scales.json. Any scale in the range works; it takes the defaults of the
# nearest preset on a log scale (1:150 behaves like 1:200, 1:1000 like 1:500).
SUPPORTED_SCALES = (100, 200, 500)
MIN_SCALE, MAX_SCALE = 20, 5000
# Scales architects use, offered next to an exact computed scale.
STANDARD_SCALES = (20, 25, 50, 100, 200, 250, 500, 1000, 1250, 2000, 2500, 5000)

# Classes that never print: voids, zones, annotations and the spatial structure itself.
ALWAYS_SKIP = (
    "IfcOpeningElement",
    "IfcVoidingFeature",
    "IfcSpace",
    "IfcSpatialZone",
    "IfcAnnotation",
    "IfcGrid",
    "IfcVirtualElement",
    "IfcProject",
    "IfcBuilding",
    "IfcBuildingStorey",
)


class ArchiError(Exception):
    """An error the caller can fix. The message says what to change."""


@dataclass(frozen=True)
class Limits:
    max_ifc_mb: float
    max_triangles: int
    max_seconds: float
    max_parallel: int = 2  # tool calls the server runs at once; more wait their turn
    worker: str = "process"  # "process": each call in its own process (see worker.py); "thread": in the server
    max_tiles: int = 36  # tiles one build_site call makes
    max_side_m: float = 1500.0  # longest side of a site; larger sites draw the terrain with coarser pixels
    max_terrain_points: int = 250_000  # terrain points of a CAD export; a bigger grid is written coarser


def _env(name: str, default: str) -> str:
    raw = os.environ.get(name, "").strip()
    return default if not raw or raw.startswith("${") else raw  # unset, or a plugin setting left empty


def env_limits() -> Limits:
    worker = _env("ARCHI_WORKER", "process").lower()
    return Limits(
        max_ifc_mb=float(_env("ARCHI_MAX_IFC_MB", "300")),
        max_triangles=int(_env("ARCHI_MAX_TRIANGLES", "3000000")),
        max_seconds=float(_env("ARCHI_MAX_SECONDS", "900")),
        max_parallel=max(1, int(_env("ARCHI_MAX_PARALLEL", "2"))),
        worker=worker if worker in ("process", "thread") else "process",
        max_tiles=max(1, int(_env("ARCHI_MAX_TILES", "36"))),
        max_side_m=max(20.0, float(_env("ARCHI_MAX_SIDE_M", "1500"))),
        max_terrain_points=max(1000, int(_env("ARCHI_MAX_TERRAIN_POINTS", "250000"))),
    )


_call = threading.local()


def set_cancel_event(event: threading.Event | None) -> None:
    """Called by the server in the worker thread of a tool call: Deadlines made in this thread also stop when
    the event is set, which the server does when the client cancels or stops waiting for the call."""
    _call.cancel = event


class Deadline:
    """Run-time limit. Long loops call check() so a call can't run forever, or on after it was cancelled."""

    def __init__(self, seconds: float, what: str,
                 hint: str = "Print fewer storeys, drop more element classes, or raise ARCHI_MAX_SECONDS."):
        self.end = time.monotonic() + seconds
        self.seconds = seconds
        self.what = what
        self.hint = hint
        self.cancel: threading.Event | None = getattr(_call, "cancel", None)

    def check(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise ArchiError(f"{self.what} was stopped because the call was cancelled.")
        if time.monotonic() > self.end:
            raise ArchiError(f"{self.what} took longer than {self.seconds:.0f} s and was stopped. {self.hint}")


DEFAULT_JOBS_DIR = Path.home() / "Archi" / "jobs"

# Settings made in the Archi settings app (archi-settings). They live in a file at a fixed place, since the jobs
# folder is itself a setting, and win over the plugin's settings, which stay as the fallback. The server reads the
# file on every call, so a change applies at once, with no restart.
SETTINGS_KEYS = {"jobs_dir": "ARCHI_HOME", "printer": "ARCHI_PRINTER", "language": "ARCHI_LANGUAGE",
                 "printer_url": "ARCHI_PRINTER_URL", "printer_api_key": "ARCHI_PRINTER_API_KEY"}


def settings_file() -> Path:
    raw = os.environ.get("ARCHI_SETTINGS_FILE", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "Archi" / "settings.json"


def read_settings() -> dict[str, str]:
    """The settings app's file: known keys with non-empty text. A missing or broken file means no settings."""
    try:
        raw = json.loads(settings_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v.strip() for k, v in raw.items() if k in SETTINGS_KEYS and isinstance(v, str) and v.strip()}


def write_settings(values: dict[str, str]) -> None:
    clean = {k: str(v).strip() for k, v in values.items() if k in SETTINGS_KEYS and str(v).strip()}
    path = settings_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# Polish letters first, because the people using Archi name their projects in Polish and "Mokotów" must not
# become "mokot-w"; anything else accented is stripped to its base letter by the normal form.
TRANSLITERATE = str.maketrans({"ą": "a", "ć": "c", "ę": "e", "ł": "l", "ń": "n", "ó": "o", "ś": "s",
                               "ź": "z", "ż": "z", "ß": "ss"})


def slugify(text: str, fallback: str = "x", limit: int = 60) -> str:
    """A file-name-safe id that still reads as the name it came from, accents and all."""
    import unicodedata

    folded = unicodedata.normalize("NFKD", text.strip().lower().translate(TRANSLITERATE))
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:limit] or fallback


def jobs_dir() -> Path:
    """The Archi folder: the settings app's choice, else the plugin setting, else ~/Archi/jobs.

    A plugin loaded with `claude --plugin-dir` may never be asked for its settings; Claude Code then passes the
    `${user_config.jobs_dir}` placeholder through unexpanded, or an empty string.

    `ARCHI_JOBS_DIR` was the name before 0.9.0 and is still read, so an install that has not been updated,
    or a shell that exports the old name, keeps working.
    """
    raw = _setting("ARCHI_HOME") or _setting("ARCHI_JOBS_DIR")
    path = (Path(raw).expanduser() if raw else DEFAULT_JOBS_DIR).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def _load_json(name: str) -> dict[str, Any]:
    text = resources.files("archi").joinpath("data", name).read_text(encoding="utf-8")
    return json.loads(text)


BUILTIN_DEFAULT_PRINTER = "creality-k2-0.4"
USER_PRINTERS_FILE = "printers.json"


TECHNOLOGIES = ("fdm", "sla")
# A resin printer's limits do not come from its pixel: the pixel sets the finest detail it can draw, while the
# thinnest wall that survives washing, curing and handling is a property of the resin. These are the usual
# values model makers print architectural models at, and like the FDM ones they are uncalibrated until a test
# print says otherwise.
SLA_DEFAULTS = {"min_wall_mm": 0.5, "target_wall_mm": 0.8, "min_gap_mm": 0.3}


def _own_profile(profile_id: str, raw: Any, source: Path) -> dict[str, Any]:
    """A printer the user added to printers.json in the jobs folder.

    FDM needs name, bed_mm and nozzle_mm; walls and gaps not given are scaled to the nozzle (minimum wall
    2 x nozzle, target wall 3 x nozzle, minimum gap 1.25 x nozzle). Resin ("technology": "sla") needs name,
    bed_mm (the LCD area and the Z travel) and pixel_mm, and takes the resin defaults above.
    """
    hint = (f'Fix "{profile_id}" in {source}, for example '
            '{"name": "Ender 3 V3, 0.4 mm", "bed_mm": [220, 220, 250], "nozzle_mm": 0.4} or '
            '{"name": "Mars 5", "technology": "sla", "bed_mm": [153, 77, 165], "pixel_mm": 0.018}.')
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
        raise ArchiError(f"A printer profile needs a name. {hint}")
    technology = raw.get("technology", "fdm")
    if technology not in TECHNOLOGIES:
        raise ArchiError(f"technology must be \"fdm\" or \"sla\" (resin), not '{technology}'. {hint}")
    bed = raw.get("bed_mm")
    if not (isinstance(bed, list) and len(bed) == 3 and all(isinstance(v, (int, float)) and v > 0 for v in bed)):
        raise ArchiError(f"bed_mm must be three sizes in mm, [X, Y, Z]. {hint}")
    if technology == "sla":
        pixel = raw.get("pixel_mm")
        if not (isinstance(pixel, (int, float)) and 0.005 <= pixel <= 0.2):
            raise ArchiError(f"pixel_mm must be the screen's pixel size in mm, between 0.005 and 0.2 "
                             f"(a 10 inch 12K screen is about 0.019). {hint}")
        limits = dict(SLA_DEFAULTS)
    else:
        nozzle = raw.get("nozzle_mm")
        if not (isinstance(nozzle, (int, float)) and 0.1 <= nozzle <= 2):
            raise ArchiError(f"nozzle_mm must be the nozzle diameter in mm, between 0.1 and 2. {hint}")
        limits = {"min_wall_mm": round(2 * nozzle, 2), "target_wall_mm": round(3 * nozzle, 2),
                  "min_gap_mm": round(1.25 * nozzle, 2)}
    return {
        **limits,
        "calibrated": False,
        "technology": technology,
        **raw,
        "own": True,
    }


def _setting(name: str) -> str:
    """A setting: from the settings app's file, else the plugin's environment; empty when unset or passed through
    as a ${...} placeholder."""
    for key, env in SETTINGS_KEYS.items():
        if env == name and key in (own := read_settings()):
            return own[key]
    raw = os.environ.get(name, "").strip()
    return "" if raw.startswith("${") else raw


def printers() -> dict[str, dict[str, Any]]:
    """Built-in profiles plus the user's own from printers.json in the jobs folder.

    The user's printer (plugin setting `printer`) is marked "default": true.
    """
    profiles = {k: dict(v) for k, v in _load_json("printers.json").items()}
    own_file = jobs_dir() / USER_PRINTERS_FILE
    if own_file.is_file():
        try:
            own = json.loads(own_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArchiError(f"{own_file} is not valid JSON ({exc}). Fix it or delete it.") from exc
        if not isinstance(own, dict):
            raise ArchiError(f"{own_file} must hold an object of printer profiles keyed by id.")
        for pid, raw in own.items():
            profiles[pid] = _own_profile(pid, raw, own_file)
    chosen = _setting("ARCHI_PRINTER")
    default = chosen if chosen in profiles else BUILTIN_DEFAULT_PRINTER
    for pid, prof in profiles.items():
        prof["default"] = pid == default
    return profiles


def default_printer_id() -> str:
    """The user's printer from the plugin setting, or the built-in default when it is unset or unknown."""
    return next(pid for pid, prof in printers().items() if prof["default"])


def scales() -> dict[str, Any]:
    return {k: v for k, v in _load_json("scales.json").items() if not k.startswith("_")}


def printer_profile(profile_id: str | None = None) -> dict[str, Any]:
    profiles = printers()
    profile_id = profile_id or default_printer_id()
    if profile_id not in profiles:
        known = ", ".join(sorted(profiles))
        raise ArchiError(f"Unknown printer profile '{profile_id}'. Use one of: {known}, "
                         f"or add the printer to {USER_PRINTERS_FILE} in the jobs folder.")
    return {"id": profile_id, **{k: v for k, v in profiles[profile_id].items() if k != "default"}}


def check_scale(scale: Any, lo: int = MIN_SCALE, hi: int = MAX_SCALE) -> int:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale != int(scale):
        raise ArchiError(f"Scale must be a whole number like 200 for 1:200, not {scale!r}.")
    if not lo <= scale <= hi:
        raise ArchiError(f"Scale 1:{int(scale)} is out of range. Use 1:{lo} to 1:{hi}.")
    return int(scale)


def preset_for(scale: int) -> int:
    """The preset whose defaults a scale uses: the nearest one on a log scale."""
    return min(SUPPORTED_SCALES, key=lambda s: abs(math.log(scale / s)))


def standard_scale_at_most(size: int) -> int | None:
    """The nearest standard scale that makes the model no bigger than at 1:size, or None past 1:5000."""
    return next((s for s in STANDARD_SCALES if s >= size), None)


def scale_defaults(scale: int) -> dict[str, Any]:
    scale = check_scale(scale)
    preset = preset_for(scale)
    return {**scales()[str(preset)], "preset": f"1:{preset}"}
