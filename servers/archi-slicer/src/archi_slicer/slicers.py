"""Which slicers are on this computer, and how each one is driven from a command line.

Three families cover what architects use, and they differ in more than their flags:

- **Orca**: OrcaSlicer and its forks — Creality Print, Bambu Studio, Elegoo's Orca. One binary, a `--slice`
  switch, and settings loaded from JSON. A 3MF that already carries its settings slices with nothing else.
- **PrusaSlicer**: a console binary of its own (`prusa-slicer-console.exe` on Windows), configured from an
  `.ini` the architect exports from the program.
- **Cura**: the engine (`CuraEngine`) rather than the program, configured from a machine definition JSON.
  Creality Slicer and Ultimaker Cura both ship it.

Nothing here invents a profile. A profile is the thing an architect has already tuned for their machine and
their filament; Archi's job is to drive the slicer with it, not to replace it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

PROBE_TIMEOUT_S = 25
VERSION_RE = re.compile(r"(\d+\.\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class Slicer:
    """One slicer Archi knows how to drive."""

    id: str
    name: str
    family: str  # orca | prusa | cura
    binaries: tuple[str, ...]  # what the executable is called
    folders: tuple[str, ...] = ()  # where it installs, per platform, relative to a program folder
    config_kind: str = ""  # what the architect has to point at
    config_suffixes: tuple[str, ...] = ()
    notes: str = ""


KNOWN: tuple[Slicer, ...] = (
    Slicer("orcaslicer", "OrcaSlicer", "orca", ("orca-slicer", "OrcaSlicer"), ("OrcaSlicer",),
           "a settings JSON exported from the program (machine, process, filament), or a 3MF that carries its "
           "own settings", (".json", ".3mf")),
    Slicer("creality-print", "Creality Print", "orca", ("CrealityPrint", "creality-print"),
           ("Creality/Creality Print", "Creality Print"),
           "a settings JSON exported from the program, or a 3MF that carries its own settings",
           (".json", ".3mf"), "An OrcaSlicer fork, so it takes the same flags."),
    Slicer("bambu-studio", "Bambu Studio", "orca", ("bambu-studio", "BambuStudio"), ("Bambu Studio",),
           "a settings JSON exported from the program, or a 3MF that carries its own settings",
           (".json", ".3mf")),
    Slicer("prusaslicer", "PrusaSlicer", "prusa",
           ("prusa-slicer-console", "prusa-slicer", "PrusaSlicer"), ("Prusa3D/PrusaSlicer",),
           "a config .ini exported from the program (File > Export > Export Config)", (".ini",)),
    Slicer("cura-engine", "CuraEngine (Cura, Creality Slicer)", "cura", ("CuraEngine",),
           ("Creality Slicer 4.8.2", "Ultimaker Cura 5.8.0", "Ultimaker Cura"),
           "a machine definition .def.json, and the printer's own settings as -s key=value", (".json",),
           "The engine, not the program: it slices with no interface at all."),
)


def _program_folders() -> list[Path]:
    if sys.platform == "win32":
        return [Path(p) for p in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                                 os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                                 os.environ.get("LOCALAPPDATA", "")) if p]
    if sys.platform == "darwin":
        return [Path("/Applications"), Path.home() / "Applications"]
    return [Path("/usr/bin"), Path("/usr/local/bin"), Path("/opt"), Path.home() / ".local/bin"]


def _candidates(slicer: Slicer) -> list[Path]:
    """Where this slicer's executable could be, without searching the whole disk."""
    out: list[Path] = []
    for name in slicer.binaries:
        found = shutil.which(name)
        if found:
            out.append(Path(found))
    suffix = ".exe" if sys.platform == "win32" else ""
    for base in _program_folders():
        for folder in slicer.folders:
            root = base / folder
            for name in slicer.binaries:
                out.append(root / f"{name}{suffix}")
                if sys.platform == "darwin":
                    out.append(base / f"{folder}.app" / "Contents" / "MacOS" / name)
            if root.is_dir():  # a versioned folder beside it: "Creality Print 5.1"
                for sibling in base.glob(f"{Path(folder).name}*"):
                    for name in slicer.binaries:
                        out.append(sibling / f"{name}{suffix}")
    return out


def probe(path: Path, family: str, timeout: float = PROBE_TIMEOUT_S) -> dict[str, Any]:
    """Ask the binary what it is. A slicer that will not answer its own --help cannot be driven."""
    args = {"orca": ["--help"], "prusa": ["--help"], "cura": ["--version"]}[family]
    try:
        done = subprocess.run([str(path), *args], capture_output=True, text=True, timeout=timeout,
                              check=False)  # noqa: S603 - a binary the user installed, with no shell
    except (OSError, subprocess.SubprocessError) as exc:
        return {"answered": False, "error": f"{type(exc).__name__}: {exc}"}
    text = (done.stdout or "") + (done.stderr or "")
    version = VERSION_RE.search(text)
    return {"answered": bool(text.strip()), "version": version.group(1) if version else "",
            "exit_code": done.returncode, "help_bytes": len(text)}


def installed(check: bool = True) -> list[dict[str, Any]]:
    """Every slicer Archi can find on this computer, with what it answered when asked."""
    out: list[dict[str, Any]] = []
    for slicer in KNOWN:
        seen: set[str] = set()
        for path in _candidates(slicer):
            key = str(path).lower()
            if key in seen or not path.is_file():
                continue
            seen.add(key)
            entry = {"id": slicer.id, "name": slicer.name, "family": slicer.family, "path": str(path),
                     "config_kind": slicer.config_kind, "config_suffixes": list(slicer.config_suffixes),
                     "notes": slicer.notes}
            entry.update(probe(path, slicer.family) if check else {"answered": None})
            out.append(entry)
            break
    return out


def by_id(slicer_id: str) -> Slicer:
    for slicer in KNOWN:
        if slicer.id == slicer_id:
            return slicer
    raise KeyError(slicer_id)


def command(slicer: Slicer, path: Path, source: Path, out_dir: Path, config: Path | None,
            settings: Sequence[str] = ()) -> tuple[list[str], Path]:
    """The command line that slices one plate, and the file it will write.

    Each family is driven the way its own documentation says, with the architect's configuration passed
    through untouched. Nothing is added to the print itself.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if slicer.family == "orca":
        target = out_dir / f"{source.stem}.gcode"
        args = [str(path), "--slice", "0", "--outputdir", str(out_dir)]
        if config:
            args += ["--load-settings", str(config)]
        args += [*settings, str(source)]
        return args, target
    if slicer.family == "prusa":
        target = out_dir / f"{source.stem}.gcode"
        args = [str(path), "--export-gcode", "--output", str(target)]
        if config:
            args += ["--load", str(config)]
        args += [*settings, str(source)]
        return args, target
    target = out_dir / f"{source.stem}.gcode"
    args = [str(path), "slice", "-v", "-o", str(target)]
    if config:
        args += ["-j", str(config)]
    for setting in settings:
        args += ["-s", setting]
    args += ["-l", str(source)]
    return args, target
