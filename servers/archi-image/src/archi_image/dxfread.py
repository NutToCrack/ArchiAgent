"""A small DXF reader: the entities a vectorized drawing is made of, and nothing else.

Archi writes DXF with its own writer (`archi.site.dxf`) rather than a library, and reads it the same way. A
drawing that comes back from the vectorizer is LINE, LWPOLYLINE, ARC, CIRCLE and TEXT on named layers with pen
weights — the alphabet of a technical drawing — so the reader needs the tag pairs for those and can ignore the
rest of the format. What it cannot read it says it cannot read, by name, instead of dropping it quietly.

Coordinates come out exactly as the file holds them: paper millimetres for a vectorized sheet, metres for a
file Archi wrote. Deciding what they mean is `sheets.py`'s job, not the reader's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

KNOWN = {"LINE", "LWPOLYLINE", "POLYLINE", "ARC", "CIRCLE", "TEXT", "MTEXT"}
# the format's own scaffolding: not a drawn thing, so not something that was "skipped"
STRUCTURAL = {"SECTION", "ENDSEC", "TABLE", "ENDTAB", "LAYER", "LTYPE", "STYLE", "VPORT", "APPID", "DIMSTYLE",
              "BLOCK_RECORD", "BLOCK", "ENDBLK", "DICTIONARY", "CLASS", "SEQEND", "VERTEX", "POLYLINE", "EOF"}
ARC_SEGMENT_DEG = 12.0  # an arc is kept as an arc; this is only for the polyline a caller asks for


@dataclass
class Entity:
    """One drawn thing, in the file's own units."""

    kind: str  # line | arc | circle | text
    layer: str
    weight_mm: float  # pen weight, 0 when the layer decides it
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # line: the vertices
    closed: bool = False
    centre: tuple[float, float] = (0.0, 0.0)  # arc and circle
    radius: float = 0.0
    start_deg: float = 0.0
    end_deg: float = 360.0
    text: str = ""
    height: float = 0.0  # text height in the file's units

    @property
    def length(self) -> float:
        if self.kind == "line":
            return float(np.hypot(*np.diff(self.points, axis=0).T).sum()) if len(self.points) > 1 else 0.0
        span = (self.end_deg - self.start_deg) % 360.0 or (360.0 if self.kind == "circle" else 0.0)
        return abs(math.radians(span) * self.radius)

    def as_polyline(self, segment_deg: float = ARC_SEGMENT_DEG) -> np.ndarray:
        """The entity as points, so a caller can measure or draw it without knowing which kind it is."""
        if self.kind == "line":
            return self.points
        span = (self.end_deg - self.start_deg) % 360.0
        if self.kind == "circle" or span == 0:
            span = 360.0
        n = max(2, int(abs(span) / segment_deg) + 1)
        a = np.radians(self.start_deg + np.linspace(0.0, span, n))
        return np.column_stack([self.centre[0] + self.radius * np.cos(a),
                                self.centre[1] + self.radius * np.sin(a)])


def _pairs(text: str) -> Iterator[tuple[int, str]]:
    """The file as (group code, value) pairs. A DXF is nothing else."""
    lines = text.splitlines()
    for i in range(0, len(lines) - 1, 2):
        code = lines[i].strip()
        if not code.lstrip("-").isdigit():
            continue
        yield int(code), lines[i + 1].strip()


def _layer_pens(text: str) -> dict[str, float]:
    """Pen weight per layer, from the LAYER table: most drawings set it there and leave the entities BYLAYER."""
    pens: dict[str, float] = {}
    name, weight, inside = "", 0.0, False
    for code, value in _pairs(text):
        if code == 0:
            if name and weight > 0:
                pens[name] = weight
            name, weight = "", 0.0
            inside = value == "LAYER"
            continue
        if not inside:
            continue
        if code == 2:
            name = value
        elif code == 370:
            try:
                weight = max(float(value), 0.0) / 100.0
            except ValueError:
                weight = 0.0
    if name and weight > 0:
        pens[name] = weight
    return pens


def read(path: Path) -> tuple[list[Entity], dict[str, Any]]:
    """Every entity Archi understands, and what it had to skip.

    Returns (entities, info) where info holds `skipped` (kind -> count) and `layers` (the layers that carry
    something), so a caller can tell the difference between a drawing with no walls and a drawing whose walls
    are in an entity type this reader does not know.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    entities: list[Entity] = []
    skipped: dict[str, int] = {}
    current: dict[int, Any] = {}
    kind = ""
    section = ""
    verts: list[np.ndarray] = []  # POLYLINE's VERTEX run
    poly_open: dict[int, Any] | None = None
    pens = _layer_pens(text)  # a drawing usually puts the pen weight on the layer, not on each line

    def flush() -> None:
        nonlocal kind, current, poly_open, verts
        if kind and section == "ENTITIES":
            made = _entity(kind, current, verts, poly_open, pens)
            if made is not None:
                entities.append(made)
            elif kind not in STRUCTURAL:
                skipped[kind] = skipped.get(kind, 0) + 1
        kind, current = "", {}

    for code, value in _pairs(text):
        if code == 2 and kind == "SECTION":
            section = value
            kind = ""
            continue
        if code == 0 and value == "ENDSEC":
            flush()
            section = ""
            continue
        if code == 0:
            if value == "VERTEX":
                flush()
                kind = "VERTEX"
                continue
            if kind == "VERTEX":
                x, y = float(current.get(10, 0.0)), float(current.get(20, 0.0))
                verts.append(np.array([x, y]))
                kind, current = "", {}
                if value == "SEQEND":
                    if poly_open is not None:
                        made = _entity("POLYLINE", poly_open, verts, None)
                        if made is not None:
                            entities.append(made)
                    poly_open, verts = None, []
                    continue
            else:
                flush()
            if value == "POLYLINE":
                poly_open, verts = {}, []
                kind = "POLYLINE_HEAD"
                continue
            if value == "EOF":
                break
            kind = value
            continue
        if kind == "POLYLINE_HEAD" and poly_open is not None:
            poly_open[code] = value
            continue
        if kind:
            if code in (10, 20) and code in current:  # LWPOLYLINE repeats 10/20 per vertex
                current.setdefault("pts", []).append((current.pop(10, 0.0), current.pop(20, 0.0)))
            current[code] = value
    flush()
    layers = sorted({e.layer for e in entities})
    return entities, {"skipped": skipped, "layers": layers, "entities": len(entities)}


def _float(raw: dict[int, Any], code: int, default: float = 0.0) -> float:
    try:
        return float(raw.get(code, default))
    except (TypeError, ValueError):
        return default


def _entity(kind: str, raw: dict[int, Any], verts: list[np.ndarray], poly_head: dict[int, Any] | None,
            pens: dict[str, float] | None = None) -> Entity | None:
    layer = str(raw.get(8, poly_head.get(8, "0") if poly_head else "0"))
    weight = _float(raw, 370, -1.0) / 100.0  # DXF keeps lineweights in hundredths of a millimetre
    weight = weight if weight > 0 else (pens or {}).get(layer, 0.0)
    if kind == "LINE":
        pts = np.array([[_float(raw, 10), _float(raw, 20)], [_float(raw, 11), _float(raw, 21)]])
        return Entity("line", layer, weight, points=pts)
    if kind == "LWPOLYLINE":
        pts = list(raw.get("pts", []))
        if 10 in raw:
            pts.append((raw[10], raw.get(20, 0.0)))
        points = np.array([[float(x), float(y)] for x, y in pts], dtype=float) if pts else np.zeros((0, 2))
        if len(points) < 2:
            return None
        return Entity("line", layer, weight, points=points, closed=bool(int(_float(raw, 70)) & 1))
    if kind == "POLYLINE":
        if len(verts) < 2:
            return None
        head = poly_head or {}
        lw = _float(head, 370, -1.0) / 100.0
        lw = lw if lw > 0 else (pens or {}).get(str(head.get(8, layer)), 0.0)
        return Entity("line", str(head.get(8, layer)), lw, points=np.array(verts),
                      closed=bool(int(_float(head, 70)) & 1))
    if kind == "ARC":
        return Entity("arc", layer, weight, centre=(_float(raw, 10), _float(raw, 20)), radius=_float(raw, 40),
                      start_deg=_float(raw, 50), end_deg=_float(raw, 51))
    if kind == "CIRCLE":
        return Entity("circle", layer, weight, centre=(_float(raw, 10), _float(raw, 20)), radius=_float(raw, 40))
    if kind in ("TEXT", "MTEXT"):
        body = str(raw.get(1, "")).strip()
        if kind == "MTEXT":  # MTEXT carries formatting codes a plan's label never needs
            body = _plain_mtext(body)
        if not body:
            return None
        return Entity("text", layer, weight, points=np.array([[_float(raw, 10), _float(raw, 20)]]),
                      text=body, height=_float(raw, 40))
    return None


def _plain_mtext(body: str) -> str:
    """MTEXT without its formatting: \\P is a line break, \\f... a font, {} a group."""
    out = body.replace("\\P", " ").replace("\\~", " ")
    for token in ("\\L", "\\l", "\\O", "\\o", "\\K", "\\k"):
        out = out.replace(token, "")
    cleaned, i = [], 0
    while i < len(out):
        c = out[i]
        if c == "\\" and i + 1 < len(out) and out[i + 1] in "fFhHwWqQcCpPaAtT":
            i = out.find(";", i)
            if i < 0:
                break
            i += 1
            continue
        if c in "{}":
            i += 1
            continue
        cleaned.append(c)
        i += 1
    return "".join(cleaned).strip()
