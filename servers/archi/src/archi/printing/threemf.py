"""A minimal 3MF writer: one object per part, positions baked into the vertices, units in mm."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import trimesh

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""

RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def _object_xml(oid: int, name: str, mesh: trimesh.Trimesh) -> str:
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    verts = "".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
    return (f'<object id="{oid}" type="model" name="{escape(name)}"><mesh>'
            f"<vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object>")


def write_3mf(path: Path, objects: list[tuple[str, trimesh.Trimesh]], title: str) -> None:
    body = "".join(_object_xml(i + 1, name, mesh) for i, (name, mesh) in enumerate(objects))
    items = "".join(f'<item objectid="{i + 1}"/>' for i in range(len(objects)))
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<metadata name="Title">{escape(title)}</metadata>'
        '<metadata name="Application">Archi print prep</metadata>'
        f"<resources>{body}</resources><build>{items}</build></model>"
    )
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)
    tmp.replace(path)


def read_3mf_objects(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Read back what write_3mf wrote (used by tests and the report)."""
    import xml.etree.ElementTree as ET

    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    out = []
    for obj in root.findall("m:resources/m:object", ns):
        v = np.array([[float(e.get(k)) for k in "xyz"] for e in obj.findall("m:mesh/m:vertices/m:vertex", ns)])
        f = np.array([[int(e.get(k)) for k in ("v1", "v2", "v3")]
                      for e in obj.findall("m:mesh/m:triangles/m:triangle", ns)])
        out.append((obj.get("name"), v, f))
    return out
