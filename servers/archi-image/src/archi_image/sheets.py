"""What a sheet is and how big it is: the kind of drawing, and the scale, with the evidence for both.

Scale is the one thing a drawing must give up before anything else can be read, because every threshold in
`recognize.py` is in real metres. A sheet states it three ways, and they are not equally trustworthy:

1. **Its dimension strings.** A number written beside a dimension line is the architect's own statement of a
   real length; measuring that line on the sheet and dividing gives the scale directly, and every dimension on
   the sheet is a separate measurement of the same number. This is the only source that can be cross-checked,
   so it wins, and the spread between the measurements is reported.
2. **The title block.** "SKALA 1:50" is usually right, but it is also the thing that survives a photocopy at
   94 % and a crop, which is exactly the error that makes a model two metres too short.
3. **What the architect says.** Taken as given, reported as given.

Sheet kind is read the same way: from the title text where there is one, from the geometry where there is not,
and left `unknown` rather than guessed when neither says.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .dxfread import Entity

KINDS = ("plan", "section", "elevation", "detail", "site", "unknown")
TITLE_WORDS: dict[str, tuple[str, ...]] = {
    "plan": ("rzut", "plan", "parter", "pietro", "piętro", "kondygnacja", "poddasze", "piwnica", "grundriss",
             "floor plan", "ground floor"),
    "section": ("przekroj", "przekrój", "section", "schnitt", "a-a", "b-b"),
    "elevation": ("elewacja", "elewacje", "elevation", "widok", "fasada", "ansicht", "facade"),
    "detail": ("detal", "detail", "szczegol", "szczegół"),
    "site": ("sytuacja", "sytuacyjny", "zagospodarowania", "pzt", "site plan", "lageplan", "mapa"),
}
STANDARD = (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000)
PLAUSIBLE_SCALE = (10, 5000)
SPREAD_FLAG = 0.02  # the design's 2 %: dimensions that disagree by more than this are not one scale


@dataclass
class Scale:
    """How to turn this file's units into metres, and how that was settled."""

    to_m: float
    source: str  # dimensions | title | given | real_units
    scale: int | None = None  # 1:scale, where the file is a sheet rather than real-size geometry
    spread: float | None = None  # how much the dimension strings disagreed, as a share of the median
    samples: int = 0
    issues: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"scale": self.scale, "to_m": round(self.to_m, 8), "source": self.source,
                "spread": None if self.spread is None else round(self.spread, 4), "samples": self.samples,
                "issues": self.issues}


def _number(text: str) -> float | None:
    """The real length a dimension string states, in metres, or None if it is not one.

    Polish drawings write dimensions three ways, and the form says the unit: `3,60` is metres, `360` is
    centimetres (nobody writes a 3.6 metre room as 360 millimetres on a plan), `3600` is millimetres.
    """
    raw = text.strip().replace(" ", "")
    if not re.fullmatch(r"[0-9]+([.,][0-9]+)?", raw):
        return None
    value = float(raw.replace(",", "."))
    if "," in raw or "." in raw:
        return value if value < 100 else value / 100.0  # metres, unless it is a decimal of centimetres
    if value >= 1000:
        return value / 1000.0
    if value >= 10:
        return value / 100.0
    return None  # a single digit is a room number or a level, not a dimension


def from_dimensions(entities: Sequence[Entity]) -> Scale | None:
    """Scale from the dimension strings, measured against the lines they belong to."""
    labels = [e for e in entities if e.kind == "text" and _number(e.text) is not None and len(e.points)]
    lines = [e for e in entities if e.kind == "line" and len(e.points) >= 2]
    if not labels or not lines:
        return None
    found: list[float] = []
    for label in labels:
        metres = _number(label.text)
        at = np.array(label.points[0], dtype=float)
        reach = max(label.height * 2.5, 1e-9)
        best: tuple[float, float] | None = None
        for line in lines:
            pts = np.asarray(line.points, dtype=float)
            for a, b in zip(pts[:-1], pts[1:]):
                d = b - a
                length = float(np.hypot(*d))
                if length <= 0:
                    continue
                u = d / length
                t = float(np.dot(at - a, u))
                if not -0.1 * length <= t <= 1.1 * length:
                    continue  # the label sits beside the line's run, not off its end
                off = abs(float(u[0] * (at - a)[1] - u[1] * (at - a)[0]))  # numpy 2 has no 2D cross
                if off > reach:
                    continue
                if best is None or off < best[0]:
                    best = (off, length)
        if best and best[1] > 0 and metres:
            found.append(metres / best[1])
    if len(found) < 2:
        return None
    values = np.sort(np.array(found))
    median = float(np.median(values))
    lo, hi = float(values[max(0, int(0.1 * (len(values) - 1)))]), float(values[int(0.9 * (len(values) - 1))])
    spread = (hi - lo) / median if median else None
    issues = []
    if spread is not None and spread > SPREAD_FLAG:
        issues.append("dimensions-disagree")
    return Scale(to_m=median, source="dimensions", scale=_as_scale(median), spread=spread,
                 samples=len(found), issues=issues)


def _as_scale(to_m: float, unit_mm: float = 1.0) -> int | None:
    """The 1:n the conversion means, when the file is a sheet in millimetres."""
    denominator = to_m * 1000.0 / unit_mm
    if not PLAUSIBLE_SCALE[0] <= denominator <= PLAUSIBLE_SCALE[1]:
        return None
    return int(round(denominator))


def nearest_standard(scale: int) -> int:
    return min(STANDARD, key=lambda s: abs(math.log(s / scale)))


TITLE_SCALE = re.compile(r"1\s*[:;]\s*(\d{1,4})")


def from_title(entities: Sequence[Entity]) -> Scale | None:
    """Scale as the title block states it. True unless the sheet was copied at the wrong size."""
    for e in entities:
        if e.kind != "text":
            continue
        m = TITLE_SCALE.search(e.text.replace(" ", ""))
        if not m:
            continue
        value = int(m.group(1))
        if not PLAUSIBLE_SCALE[0] <= value <= PLAUSIBLE_SCALE[1]:
            continue
        return Scale(to_m=value / 1000.0, source="title", scale=value, samples=1,
                     issues=["title-not-cross-checked"])
    return None


def resolve(entities: Sequence[Entity], given: int | None = None, units: str = "auto") -> Scale:
    """How to read this file in metres, from the most trustworthy source that answers.

    `units="m"` says the file is already real-size geometry (a DXF someone exported from CAD, not a sheet);
    `given` is a scale the architect states, which is used when nothing on the sheet says.
    """
    if units == "m":
        return Scale(to_m=1.0, source="real_units", scale=None, samples=0)
    if units == "mm":
        return Scale(to_m=0.001, source="real_units", scale=None, samples=0)
    measured = from_dimensions(entities)
    if measured and not measured.issues:
        return measured
    stated = from_title(entities)
    if measured and stated and measured.scale and stated.scale:
        # both answered and the dimensions were shaky: say so, and trust the measurement
        measured.issues.append(f"title-differs:{stated.scale}")
        return measured
    if measured:
        return measured
    if stated:
        return stated
    if given:
        return Scale(to_m=given / 1000.0, source="given", scale=int(given), samples=0,
                     issues=["scale-not-on-the-sheet"])
    return Scale(to_m=1.0, source="real_units", scale=None, samples=0, issues=["no-scale"])


# --- what kind of drawing it is --------------------------------------------------------------------------


def classify(entities: Sequence[Entity], rooms: int = 0, walls: int = 0, given: str | None = None
             ) -> tuple[str, str]:
    """(kind, how it was decided). Unknown rather than guessed when nothing says."""
    if given:
        if given not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        return given, "given"
    words = " ".join(e.text.lower() for e in entities if e.kind == "text")
    hits = {kind: sum(words.count(w) for w in terms) for kind, terms in TITLE_WORDS.items()}
    best = max(hits, key=lambda k: hits[k])
    if hits[best]:
        return best, "title"
    if rooms >= 1 and walls >= 3:
        return "plan", "geometry"
    if walls == 0 and _has_ground_line(entities):
        return "elevation", "geometry"
    return "unknown", "nothing"


def _has_ground_line(entities: Sequence[Entity]) -> bool:
    """An elevation stands on a ground line: one long horizontal stroke at the bottom of the drawing."""
    lines = [e for e in entities if e.kind == "line" and len(e.points) >= 2]
    if not lines:
        return False
    pts = np.vstack([np.asarray(e.points, dtype=float) for e in lines])
    y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
    width = float(pts[:, 0].max() - pts[:, 0].min())
    if width <= 0 or y1 <= y0:
        return False
    for e in lines:
        p = np.asarray(e.points, dtype=float)
        if len(p) != 2:
            continue
        if abs(p[0][1] - p[1][1]) > (y1 - y0) * 0.01:
            continue
        if abs(float(np.hypot(*(p[1] - p[0])))) < width * 0.6:
            continue
        if (min(p[0][1], p[1][1]) - y0) <= (y1 - y0) * 0.2:
            return True
    return False
