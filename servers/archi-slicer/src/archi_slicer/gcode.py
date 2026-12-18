"""What a slicer said about the print, read back out of the G-code it wrote.

Every slicer writes its estimates into the file as comments, in its own words: Cura counts seconds, Prusa and
the Orca family write a sentence. Archi reads whichever is there and reports it as the slicer's figure, never
as its own — a print time is the slicer's opinion, and a good one, because it knows the acceleration profile
and Archi does not.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

TIME_SECONDS = re.compile(r"^;\s*TIME\s*:\s*([0-9.]+)", re.M)
TIME_SENTENCE = re.compile(r"estimated printing time[^=]*=\s*([0-9hmsd ]+)", re.I)
FILAMENT_M = re.compile(r"[Ff]ilament used[^=:]*[:=]\s*([0-9.]+)\s*m\b")
FILAMENT_G = re.compile(r"filament used \[g\]\s*=\s*([0-9.]+)", re.I)
FILAMENT_MM3 = re.compile(r"filament used \[mm3\]\s*=\s*([0-9.]+)", re.I)
LAYERS = re.compile(r"^;\s*(?:LAYER_COUNT\s*:|total layer number:)\s*([0-9]+)", re.M | re.I)
HEAD_BYTES = 200_000  # the comments sit in the first and last few pages of the file
TAIL_BYTES = 200_000


def _ends(path: Path) -> str:
    size = path.stat().st_size
    with path.open("r", encoding="utf-8", errors="replace") as f:
        head = f.read(HEAD_BYTES)
        if size > HEAD_BYTES + TAIL_BYTES:
            f.seek(max(0, size - TAIL_BYTES))
            return head + "\n" + f.read()
        return head + f.read()


def _seconds(text: str) -> float | None:
    m = TIME_SECONDS.search(text)
    if m:
        return float(m.group(1))
    m = TIME_SENTENCE.search(text)
    if not m:
        return None
    total = 0.0
    for value, unit in re.findall(r"([0-9.]+)\s*([dhms])", m.group(1)):
        total += float(value) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
    return total or None


def estimates(path: Path) -> dict[str, Any]:
    """Time, filament and layers as the slicer wrote them. Missing figures stay missing."""
    text = _ends(path)
    out: dict[str, Any] = {"bytes": path.stat().st_size}
    seconds = _seconds(text)
    if seconds:
        out["seconds"] = round(seconds)
        out["time"] = human(seconds)
    for key, pattern in (("filament_m", FILAMENT_M), ("filament_g", FILAMENT_G), ("filament_mm3", FILAMENT_MM3)):
        m = pattern.search(text)
        if m:
            out[key] = round(float(m.group(1)), 2)
    m = LAYERS.search(text)
    if m:
        out["layers"] = int(m.group(1))
    return out


def human(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes = rest // 60
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"
