"""glTF binary (.glb) export of a site: one object per layer, textured with the orthophoto where there is one.

Why it exists: glTF is what Blender, Twinmotion, Enscape, Unreal and every web viewer read without a converter,
so a context model reaches a presentation or a visualisation without a round trip through OBJ.

Two things differ from the other writers:

- **Y is up.** glTF's convention is +Y up, and every viewer applies it, so the site is turned a quarter turn
  about X on the way out. The coordinates stay metres and the local origin stays where the other formats put
  it; only the axes are relabelled.
- **One mesh per layer, not per element.** A city block is thousands of separate solids in the IFC and the OBJ;
  merging each layer into one object keeps the file small and gives Blender a short, readable object list.
  The IFC stays the format that carries one object per building.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import trimesh
from trimesh.exchange.gltf import export_glb
from trimesh.path.entities import Line
from trimesh.visual.material import PBRMaterial

# +Z up (survey) -> +Y up (glTF)
Z_UP_TO_Y_UP = trimesh.transformations.rotation_matrix(-np.pi / 2, [1.0, 0.0, 0.0])

ROUGHNESS = {"water": 0.15, "roads": 0.75, "marking_continuous": 0.4, "marking_dashed": 0.4,
             "marking_stop_line": 0.4, "marking_crossing": 0.4, "marking_symbol": 0.4, "marking_parking": 0.4,
             "marking_hatching": 0.4, "marking_red": 0.4, "marking_cycleway": 0.6, "marking_disabled": 0.6}
DEFAULT_ROUGHNESS = 0.9


def _rgba(colour: str) -> list[float]:
    """An OBJ material colour ("0.72 0.74 0.62") as a glTF base colour factor."""
    return [*(float(v) for v in colour.split()), 1.0]


def _material(layer: str, colour: str) -> PBRMaterial:
    return PBRMaterial(name=layer, baseColorFactor=_rgba(colour), metallicFactor=0.0,
                       roughnessFactor=ROUGHNESS.get(layer, DEFAULT_ROUGHNESS), doubleSided=True)


def _mesh(vertices: np.ndarray, faces: np.ndarray, material: PBRMaterial,
          uv: np.ndarray | None = None, image: Any = None) -> trimesh.Trimesh:
    """One layer's triangles as a mesh, keeping only the vertices its faces use."""
    used, inverse = np.unique(np.asarray(faces), return_inverse=True)
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices, dtype=np.float64)[used],
                           faces=inverse.reshape(np.asarray(faces).shape), process=False)
    if image is not None and uv is not None:
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.asarray(uv, dtype=np.float64)[used],
            material=PBRMaterial(name=material.name, baseColorTexture=image, metallicFactor=0.0,
                                 roughnessFactor=ROUGHNESS.get(material.name, DEFAULT_ROUGHNESS),
                                 doubleSided=True))
    else:
        mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return mesh


def _merge(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Several (vertices, faces) pairs as one, so a layer is one object."""
    verts, faces, offset = [], [], 0
    for v, f in parts:
        v = np.asarray(v, dtype=np.float64)
        verts.append(v)
        faces.append(np.asarray(f) + offset)
        offset += len(v)
    return np.concatenate(verts), np.concatenate(faces)


def write(geo: Any, path: Path, label: str, colours: dict[str, str], tree_mesh: Callable[[dict], tuple],
          kind_of: Callable[[dict], str], bridge_kinds: tuple[str, ...]) -> dict[str, Any]:
    """Write the site as one .glb. Returns what went in, for the report."""
    image = None
    if geo.texture is not None:
        from PIL import Image
        image = Image.open(geo.texture["path"])
        image.load()
    scene = trimesh.Scene()
    layers: list[str] = []
    triangles = 0

    def add(layer: str, parts: list[tuple[np.ndarray, np.ndarray]], draped: bool = False) -> None:
        nonlocal triangles
        if not parts:
            return
        vertices, faces = _merge(parts)
        uv = geo.terrain_uv if draped and image is not None else None
        mesh = _mesh(vertices, faces, _material(layer, colours[layer]), uv, image if draped else None)
        scene.add_geometry(mesh, node_name=layer, geom_name=layer, transform=Z_UP_TO_Y_UP)
        layers.append(layer)
        triangles += len(mesh.faces)

    def add_lines(layer: str, lines: list[np.ndarray]) -> None:
        """A layer's polylines as one drawing. Built entity by entity: trimesh's loader takes a single
        polyline or evenly shaped segments, not a list of polylines of different lengths."""
        kept = [np.asarray(line, dtype=np.float64) for line in lines if len(line) > 1]
        if not kept:
            return
        colour = [int(255 * v) for v in _rgba(colours[layer])[:3]] + [255]
        entities, offset = [], 0
        for line in kept:
            entities.append(Line(points=np.arange(offset, offset + len(line)), color=colour))
            offset += len(line)
        drawing = trimesh.path.Path3D(entities=entities, vertices=np.concatenate(kept))
        scene.add_geometry(drawing, node_name=layer, geom_name=layer, transform=Z_UP_TO_Y_UP)
        layers.append(layer)

    add("terrain", [(geo.terrain_vertices, geo.terrain_faces)], draped=True)
    for kind, faces in geo.surfaces.items():
        if len(faces):
            add(kind, [(geo.terrain_vertices, faces)], draped=kind != "water")
    add("bridges", [(b["vertices"], b["faces"]) for b in geo.bridges])
    add("abutments", [(a["vertices"], a["faces"]) for b in geo.bridges for a in b["abutments"]])
    for kind in bridge_kinds:
        add(kind, [(a["vertices"], a["faces"]) for b in geo.bridges for a in b["parts"][kind]])
    by_kind: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for b in geo.buildings:
        by_kind.setdefault(kind_of(b), []).append((b["vertices"], b["faces"]))
    for kind, parts in by_kind.items():
        add(kind, parts)
    if geo.project is not None:
        add("project", [(geo.project["vertices"], geo.project["faces"])])
    add("assets", [(a["vertices"], a["faces"]) for a in geo.assets])
    add("trees", [tree_mesh(t) for t in geo.trees])
    add_lines("plot", geo.parcel_lines)
    add_lines("parcels", geo.land_lines)
    for kind, items in geo.markings.items():  # paint as surfaces, a layer each
        add(kind, [(m["vertices"], m["faces"]) for m in items])
    add_lines("study_area", [geo.study_area])

    path.write_bytes(export_glb(scene, include_normals=True))
    return {"layers": layers, "triangles": int(triangles), "textured": image is not None,
            "up": "y", "label": label}
