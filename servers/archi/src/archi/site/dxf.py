"""A small DXF R2000 (AC1015) writer: layers with colours and lineweights, 2D and 3D polylines, circles, hatches,
text and polyface meshes with hidden edges.

R2000 is the oldest DXF that carries lineweights (group 370), which Archicad's and Revit's import keep; every
CAD program of the last twenty years reads it. The tables and objects are the minimum AutoCAD accepts, the
same skeleton trimesh's exporter writes. Coordinates are written in drawing units (metres here).

Meshes are polyface meshes, one entity per object instead of one 3DFACE per triangle, with the edges inside
flat or gently curved surfaces marked invisible: a triangulated wall or roof shows its outline in a plan or a
wireframe view, not its diagonals.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

MAX_MESH_VERTICES = 32000  # a polyface mesh counts its vertices in a 16-bit integer
MODEL_SPACE = "1F"  # handle of the *Model_Space block record
FIRST_HANDLE = 0x100


def _num(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".") if math.isfinite(v) else "0"


def feature_edges(vertices: np.ndarray, faces: np.ndarray, angle_deg: float = 20.0) -> np.ndarray:
    """Which triangle edges to show: (faces, 3) booleans for edges a-b, b-c, c-a. An edge shows where the
    surface ends (an edge of one triangle) or folds by more than angle_deg; edges inside flat or gently curved
    parts (a wall's diagonal, a smooth slope) are hidden."""
    if not len(faces):
        return np.zeros((0, 3), dtype=bool)
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(norm > 0, norm, 1.0)
    e = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2)
    key = np.sort(e, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    face_of = np.repeat(np.arange(len(faces)), 3)
    show = counts[inverse] != 2  # a border, or an edge three faces share
    pair = np.flatnonzero(counts[inverse] == 2)
    order = pair[np.argsort(inverse[pair], kind="stable")]
    a, b = order[0::2], order[1::2]
    cos = np.einsum("ij,ij->i", n[face_of[a]], n[face_of[b]])
    fold = cos < math.cos(math.radians(angle_deg))
    show[a[fold]] = True
    show[b[fold]] = True
    return show.reshape(-1, 3)


class Dxf:
    """Collects layers and entities, then writes the file."""

    def __init__(self) -> None:
        self.layers: dict[str, tuple[int, int, str]] = {}  # name -> (colour, lineweight in 1/100 mm, linetype)
        self.linetypes: dict[str, tuple[str, list[float]]] = {}
        self.body: list[str] = []  # lines, or runs of lines
        self.handle = FIRST_HANDLE
        self.lo = np.full(3, np.inf)
        self.hi = np.full(3, -np.inf)

    # ------------------------------------------------------------------ tables

    def layer(self, name: str, colour: int = 7, lineweight_mm: float | None = None, linetype: str = "Continuous"
              ) -> str:
        """A layer; lineweight None is the program's default."""
        self.layers[name] = (colour, -3 if lineweight_mm is None else int(round(lineweight_mm * 100)), linetype)
        return name

    def linetype(self, name: str, description: str, pattern: list[float]) -> str:
        """A linetype: dash lengths, positive drawn, negative a gap, in drawing units."""
        self.linetypes[name] = (description, pattern)
        return name

    # ------------------------------------------------------------------ entities

    def _next(self) -> str:
        h = f"{self.handle:X}"
        self.handle += 1
        return h

    def _extent(self, pts: np.ndarray) -> None:
        p = np.asarray(pts, dtype=np.float64)
        if p.shape[1] == 2:
            p = np.column_stack([p, np.zeros(len(p))])
        self.lo = np.minimum(self.lo, p.min(axis=0))
        self.hi = np.maximum(self.hi, p.max(axis=0))

    def _head(self, kind: str, layer: str, owner: str = MODEL_SPACE, linetype: str | None = None) -> str:
        h = self._next()
        self.body += ["0", kind, "5", h, "330", owner, "100", "AcDbEntity", "8", layer]
        if linetype:
            self.body += ["6", linetype]
        return h

    def polyline(self, layer: str, pts: np.ndarray, closed: bool = False, linetype: str | None = None) -> None:
        """A 2D polyline (LWPOLYLINE) from (n, 2) points, or a 3D polyline from (n, 3), optionally with a linetype
        of its own (declared with linetype()) in place of its layer's."""
        pts = np.asarray(pts, dtype=np.float64)
        if closed and len(pts) > 2 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        if len(pts) < 2:
            return
        self._extent(pts)
        if pts.shape[1] == 2:
            self._head("LWPOLYLINE", layer, linetype=linetype)
            self.body += ["100", "AcDbPolyline", "90", str(len(pts)), "70", "1" if closed else "0", "43", "0"]
            for x, y in pts:
                self.body += ["10", _num(x), "20", _num(y)]
            return
        h = self._head("POLYLINE", layer, linetype=linetype)
        self.body += ["100", "AcDb3dPolyline", "66", "1", "10", "0", "20", "0", "30", "0",
                      "70", "9" if closed else "8"]
        for x, y, z in pts:
            self._head("VERTEX", layer, h)
            self.body += ["100", "AcDbVertex", "100", "AcDb3dPolylineVertex", "10", _num(x), "20", _num(y),
                          "30", _num(z), "70", "32"]
        self._head("SEQEND", layer, h)

    def circle(self, layer: str, centre: Iterable[float], r: float) -> None:
        c = [float(v) for v in centre] + [0.0] * (3 - len(list(centre)))
        self._extent(np.array([[c[0] - r, c[1] - r, c[2]], [c[0] + r, c[1] + r, c[2]]]))
        self._head("CIRCLE", layer)
        self.body += ["100", "AcDbCircle", "10", _num(c[0]), "20", _num(c[1]), "30", _num(c[2]), "40", _num(r)]

    def arc(self, layer: str, centre: Iterable[float], r: float, start_deg: float, end_deg: float) -> None:
        """An arc, counter-clockwise from start_deg to end_deg — a door's swing, a curved kerb."""
        c = [float(v) for v in centre][:2]
        self._extent(np.array([[c[0] - r, c[1] - r], [c[0] + r, c[1] + r]]))
        self._head("ARC", layer)
        self.body += ["100", "AcDbCircle", "10", _num(c[0]), "20", _num(c[1]), "30", "0", "40", _num(r),
                      "100", "AcDbArc", "50", _num(start_deg), "51", _num(end_deg)]

    def text(self, layer: str, at: Iterable[float], height: float, text: str) -> None:
        """Text centred on a point (ASCII; other characters as \\U+XXXX, as AutoCAD writes them)."""
        x, y = (float(v) for v in list(at)[:2])
        safe = "".join(ch if 32 <= ord(ch) < 127 else f"\\U+{ord(ch):04X}" for ch in text)
        self._head("TEXT", layer)
        self.body += ["100", "AcDbText", "10", _num(x), "20", _num(y), "30", "0", "40", _num(height), "1", safe,
                      "72", "1", "11", _num(x), "21", _num(y), "31", "0", "100", "AcDbText", "73", "2"]

    def hatch(self, layer: str, polygons: list[list[np.ndarray]], spacing: float, angle_deg: float = 45.0) -> None:
        """Parallel lines across polygons (each a list of rings, the outline first), spacing apart."""
        polygons = [[np.asarray(r, dtype=np.float64)[:, :2] for r in poly if len(r) >= 3] for poly in polygons]
        loops = [(k == 0, r[:-1] if np.allclose(r[0], r[-1]) else r) for poly in polygons for k, r in enumerate(poly)]
        loops = [(outer, r) for outer, r in loops if len(r) >= 3]
        if not loops:
            return
        for _, r in loops:
            self._extent(r)
        self._head("HATCH", layer)
        self.body += ["100", "AcDbHatch", "10", "0", "20", "0", "30", "0", "210", "0", "220", "0", "230", "1",
                      "2", "_USER", "70", "0", "71", "0", "91", str(len(loops))]
        for outer, r in loops:
            self.body += ["92", "3" if outer else "2", "72", "0", "73", "1", "93", str(len(r))]
            for x, y in r:
                self.body += ["10", _num(x), "20", _num(y)]
            self.body += ["97", "0"]
        a = math.radians(angle_deg)
        self.body += ["75", "0", "76", "0", "52", _num(angle_deg), "41", "1", "77", "0", "78", "1",
                      "53", _num(angle_deg), "43", "0", "44", "0",
                      "45", _num(-spacing * math.sin(a)), "46", _num(spacing * math.cos(a)), "79", "0", "98", "0"]

    def mesh(self, layer: str, vertices: np.ndarray, faces: np.ndarray, show: np.ndarray | None = None) -> int:
        """Triangles as polyface meshes (split when they have too many points), edges hidden where show is
        False (see feature_edges). Returns the number of entities written."""
        vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
        if not len(faces):
            return 0
        if show is None:
            show = feature_edges(vertices, faces)
        n = 0
        start = 0
        while start < len(faces):
            # as many faces as keep the mesh under the vertex limit
            end = min(len(faces), start + MAX_MESH_VERTICES // 3)
            while end < len(faces):
                if len(np.unique(faces[start:end + 2000])) > MAX_MESH_VERTICES:
                    break
                end = min(len(faces), end + 2000)
            chunk, vis = faces[start:end], show[start:end]
            used, inverse = np.unique(chunk, return_inverse=True)
            local = inverse.reshape(chunk.shape) + 1
            pts = vertices[used]
            self._extent(pts)
            h = self._head("POLYLINE", layer)
            self.body += ["100", "AcDbPolyFaceMesh", "66", "1", "10", "0", "20", "0", "30", "0", "70", "64",
                          "71", str(len(pts)), "72", str(len(chunk))]
            # one string for all the vertices and faces: a town's meshes have tens of millions of lines
            owner = f"330\n{h}\n100\nAcDbEntity\n8\n{layer}\n100"
            at = self.handle
            self.handle += len(pts) + len(chunk)
            self.body.append("\n".join(
                [f"0\nVERTEX\n5\n{k:X}\n{owner}\nAcDbVertex\n100\nAcDbPolyFaceMeshVertex\n10\n{_num(x)}\n20\n{_num(y)}\n30\n{_num(z)}"
                 "\n70\n192" for k, (x, y, z) in enumerate(pts.tolist(), at)]
                + [f"0\nVERTEX\n5\n{k:X}\n{owner}\nAcDbFaceRecord\n10\n0\n20\n0\n30\n0\n70\n128"
                   f"\n71\n{a}\n72\n{b}\n73\n{c}"
                   for k, (a, b, c) in enumerate(np.where(vis, local, -local).tolist(), at + len(pts))]))
            self._head("SEQEND", layer, h)
            n += 1
            start = end
        return n

    # ------------------------------------------------------------------ file

    def write(self, path: Path) -> None:
        lo = np.where(np.isfinite(self.lo), self.lo, 0.0)
        hi = np.where(np.isfinite(self.hi), self.hi, 0.0)
        out: list[str] = []

        def add(*items: Any) -> None:
            out.extend(str(v) for v in items)

        add("999", "Archi")
        add("0", "SECTION", "2", "HEADER")
        add("9", "$ACADVER", "1", "AC1015", "9", "$DWGCODEPAGE", "3", "ANSI_1252",
            "9", "$INSBASE", "10", "0", "20", "0", "30", "0",
            "9", "$EXTMIN", "10", _num(lo[0]), "20", _num(lo[1]), "30", _num(lo[2]),
            "9", "$EXTMAX", "10", _num(hi[0]), "20", _num(hi[1]), "30", _num(hi[2]),
            "9", "$LTSCALE", "40", "1", "9", "$CELTSCALE", "40", "1", "9", "$PSLTSCALE", "70", "0",
            "9", "$INSUNITS", "70", "6", "9", "$MEASUREMENT", "70", "1", "9", "$LUNITS", "70", "2",
            "9", "$LWDISPLAY", "290", "1", "9", "$CELWEIGHT", "370", "-1", "9", "$TILEMODE", "70", "1",
            "9", "$HANDSEED", "5", f"{self.handle + 0x100:X}")
        add("0", "ENDSEC", "0", "SECTION", "2", "CLASSES", "0", "ENDSEC")

        add("0", "SECTION", "2", "TABLES")
        cx, cy = (lo[:2] + hi[:2]) / 2
        height = max(float(hi[1] - lo[1]), float(hi[0] - lo[0]) / 1.4, 1.0) * 1.1
        add("0", "TABLE", "2", "VPORT", "5", "8", "330", "0", "100", "AcDbSymbolTable", "70", "1",
            "0", "VPORT", "5", "30", "330", "8", "100", "AcDbSymbolTableRecord", "100", "AcDbViewportTableRecord",
            "2", "*ACTIVE", "70", "0", "10", "0", "20", "0", "11", "1", "21", "1", "12", _num(cx), "22", _num(cy),
            "13", "0", "23", "0", "14", "1", "24", "1", "15", "1", "25", "1", "16", "0", "26", "0", "36", "1",
            "17", "0", "27", "0", "37", "0", "40", _num(height), "41", "1.4", "42", "50", "43", "0", "44", "0",
            "50", "0", "51", "0", "71", "0", "72", "100", "73", "1", "74", "3", "75", "0", "76", "0", "77", "0",
            "78", "0", "0", "ENDTAB")
        types = [("ByBlock", "", []), ("ByLayer", "", []), ("Continuous", "Solid line", [])]
        types += [(name, d, p) for name, (d, p) in self.linetypes.items()]
        add("0", "TABLE", "2", "LTYPE", "5", "5", "330", "0", "100", "AcDbSymbolTable", "70", str(len(types)))
        for k, (name, description, pattern) in enumerate(types):
            add("0", "LTYPE", "5", f"{0x14 + k:X}", "330", "5", "100", "AcDbSymbolTableRecord",
                "100", "AcDbLinetypeTableRecord", "2", name, "70", "0", "3", description, "72", "65",
                "73", str(len(pattern)), "40", _num(sum(abs(v) for v in pattern)))
            for v in pattern:
                add("49", _num(v), "74", "0")
        add("0", "ENDTAB")
        layers = {"0": (7, -3, "Continuous"), **self.layers}
        add("0", "TABLE", "2", "LAYER", "5", "2", "330", "0", "100", "AcDbSymbolTable", "70", str(len(layers)))
        for k, (name, (colour, weight, ltype)) in enumerate(layers.items()):
            add("0", "LAYER", "5", f"{0x40 + k:X}", "330", "2", "100", "AcDbSymbolTableRecord",
                "100", "AcDbLayerTableRecord", "2", name, "70", "0", "62", str(colour), "6", ltype,
                "370", str(weight))
        add("0", "ENDTAB")
        add("0", "TABLE", "2", "STYLE", "5", "3", "330", "0", "100", "AcDbSymbolTable", "70", "1",
            "0", "STYLE", "5", "11", "330", "3", "100", "AcDbSymbolTableRecord", "100", "AcDbTextStyleTableRecord",
            "2", "Standard", "70", "0", "40", "0", "41", "1", "50", "0", "71", "0", "42", "1", "3", "txt", "4", "",
            "0", "ENDTAB")
        add("0", "TABLE", "2", "VIEW", "5", "6", "330", "0", "100", "AcDbSymbolTable", "70", "0", "0", "ENDTAB")
        add("0", "TABLE", "2", "UCS", "5", "7", "330", "0", "100", "AcDbSymbolTable", "70", "0", "0", "ENDTAB")
        add("0", "TABLE", "2", "APPID", "5", "9", "330", "0", "100", "AcDbSymbolTable", "70", "1",
            "0", "APPID", "5", "12", "330", "9", "100", "AcDbSymbolTableRecord", "100", "AcDbRegAppTableRecord",
            "2", "ACAD", "70", "0", "0", "ENDTAB")
        add("0", "TABLE", "2", "DIMSTYLE", "5", "A", "330", "0", "100", "AcDbSymbolTable", "70", "1",
            "100", "AcDbDimStyleTable", "71", "0",
            "0", "DIMSTYLE", "105", "27", "330", "A", "100", "AcDbSymbolTableRecord", "100", "AcDbDimStyleTableRecord",
            "2", "Standard", "70", "0", "0", "ENDTAB")
        add("0", "TABLE", "2", "BLOCK_RECORD", "5", "1", "330", "0", "100", "AcDbSymbolTable", "70", "2",
            "0", "BLOCK_RECORD", "5", MODEL_SPACE, "330", "1", "100", "AcDbSymbolTableRecord",
            "100", "AcDbBlockTableRecord", "2", "*Model_Space",
            "0", "BLOCK_RECORD", "5", "1B", "330", "1", "100", "AcDbSymbolTableRecord",
            "100", "AcDbBlockTableRecord", "2", "*Paper_Space", "0", "ENDTAB")
        add("0", "ENDSEC")

        add("0", "SECTION", "2", "BLOCKS")
        for name, record, begin, end in (("*Model_Space", MODEL_SPACE, "20", "21"),
                                         ("*Paper_Space", "1B", "1C", "1D")):
            add("0", "BLOCK", "5", begin, "330", record, "100", "AcDbEntity", "8", "0", "100", "AcDbBlockBegin",
                "2", name, "70", "0", "10", "0", "20", "0", "30", "0", "3", name, "1", "",
                "0", "ENDBLK", "5", end, "330", record, "100", "AcDbEntity", "8", "0", "100", "AcDbBlockEnd")
        add("0", "ENDSEC")

        add("0", "SECTION", "2", "ENTITIES")
        out.extend(self.body)
        add("0", "ENDSEC")
        add("0", "SECTION", "2", "OBJECTS",
            "0", "DICTIONARY", "5", "C", "330", "0", "100", "AcDbDictionary", "281", "1", "3", "ACAD_GROUP",
            "350", "D",
            "0", "DICTIONARY", "5", "D", "330", "C", "100", "AcDbDictionary", "281", "1",
            "0", "ENDSEC", "0", "EOF")
        with path.open("w", encoding="ascii", errors="replace") as fh:
            for k in range(0, len(out), 10_000):  # in pieces: joined, a town's file would be in memory twice
                fh.write("\n".join(out[k:k + 10_000]) + "\n")
