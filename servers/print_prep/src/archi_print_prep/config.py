"""Settings, limits, printer profiles and scale defaults."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

SUPPORTED_SCALES = (100, 200, 500)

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


def env_limits() -> Limits:
    return Limits(
        max_ifc_mb=float(os.environ.get("ARCHI_MAX_IFC_MB", "300")),
        max_triangles=int(os.environ.get("ARCHI_MAX_TRIANGLES", "3000000")),
        max_seconds=float(os.environ.get("ARCHI_MAX_SECONDS", "900")),
    )


class Deadline:
    """Run-time limit. Long loops call check() so a call can't run forever."""

    def __init__(self, seconds: float, what: str):
        self.end = time.monotonic() + seconds
        self.seconds = seconds
        self.what = what

    def check(self) -> None:
        if time.monotonic() > self.end:
            raise ArchiError(
                f"{self.what} took longer than {self.seconds:.0f} s and was stopped. "
                "Print fewer storeys, drop more element classes, or raise ARCHI_MAX_SECONDS."
            )


DEFAULT_JOBS_DIR = Path.home() / "Archi" / "jobs"


def jobs_dir() -> Path:
    """The jobs folder from the plugin setting, or ~/Archi/jobs when the setting is empty.

    A plugin loaded with `claude --plugin-dir` may never be asked for its settings; Claude Code then passes the
    `${user_config.jobs_dir}` placeholder through unexpanded, or an empty string.
    """
    raw = os.environ.get("ARCHI_JOBS_DIR", "").strip()
    path = (DEFAULT_JOBS_DIR if not raw or raw.startswith("${") else Path(raw).expanduser()).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def _load_json(name: str) -> dict[str, Any]:
    text = resources.files("archi_print_prep").joinpath("data", name).read_text(encoding="utf-8")
    return json.loads(text)


def printers() -> dict[str, dict[str, Any]]:
    return _load_json("printers.json")


def scales() -> dict[str, Any]:
    return {k: v for k, v in _load_json("scales.json").items() if not k.startswith("_")}


def printer_profile(profile_id: str) -> dict[str, Any]:
    profiles = printers()
    if profile_id not in profiles:
        known = ", ".join(sorted(profiles))
        raise ArchiError(f"Unknown printer profile '{profile_id}'. Use one of: {known}.")
    return {"id": profile_id, **profiles[profile_id]}


def scale_defaults(scale: int) -> dict[str, Any]:
    if scale not in SUPPORTED_SCALES:
        raise ArchiError(f"Scale 1:{scale} is not supported. Use 1:100, 1:200 or 1:500.")
    return scales()[str(scale)]
