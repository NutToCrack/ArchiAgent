"""A synthetic site in the 00-gis format, so site tests run without the network.

Around a point in Warsaw (EPSG:2180): a gentle hill, a terrace of three houses sharing party walls,
a courtyard block, a lone tower, two crossing roads and a parcel.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

E0, N0 = 637000.0, 487000.0


def _box(e: float, n: float, w: float, d: float) -> list[list[float]]:
    return [[e, n], [e + w, n], [e + w, n + d], [e, n + d]]


def write_site(job_dir: Path, side: float = 120.0, resolution: float = 1.0) -> Path:
    gis = job_dir / "00-gis"
    gis.mkdir(parents=True, exist_ok=True)
    e0, n0, e1, n1 = E0 - side / 2, N0 - side / 2, E0 + side / 2, N0 + side / 2
    es = np.arange(e0, e1 + resolution / 2, resolution)
    ns = np.arange(n0, n1 + resolution / 2, resolution)
    ee, nn = np.meshgrid(es, ns)
    heights = 110.0 + 3.0 * np.exp(-(((ee - E0 + 20) / 35) ** 2 + ((nn - N0 - 15) / 30) ** 2))
    np.savez_compressed(gis / "terrain.npz", es=es, ns=ns, heights=heights.astype(np.float32))

    def building(i: int, ring, height: float, holes=()):
        base = 110.0
        return {"id": f"b{i}", "footprint": ring, "holes": [list(h) for h in holes], "base_h": base,
                "top_h": base + height, "source": "synthetic"}

    buildings = [
        # a terrace: three houses sharing party walls, different heights
        building(1, _box(E0 - 40, N0 - 40, 10, 12), 9.0),
        building(2, _box(E0 - 30, N0 - 40, 10, 12), 12.0),
        building(3, _box(E0 - 20, N0 - 40, 10, 12), 9.0),
        # a courtyard block
        building(4, _box(E0 + 10, N0 + 5, 30, 30), 18.0, holes=[_box(E0 + 18, N0 + 13, 14, 14)]),
        # a lone tower, and a building cut by the tile edge
        building(5, _box(E0 - 15, N0 + 20, 12, 12), 40.0),
        building(6, _box(E0 + 50, N0 - 30, 20, 15), 15.0),
    ]
    (gis / "buildings.json").write_text(json.dumps(buildings), encoding="utf-8")
    roads = [
        {"id": "r1", "kind": "droga lokalna", "name": "ul. Testowa", "surface": "asfalt", "width_m": 7.0,
         "width_source": "measured", "line": [[e0 - 5, N0 - 10], [e1 + 5, N0 - 10]]},
        {"id": "r2", "kind": "droga dojazdowa", "name": "", "surface": "asfalt", "width_m": 5.0,
         "width_source": "class default", "line": [[E0, n0 - 5], [E0, N0 - 10]]},
    ]
    (gis / "roads.json").write_text(json.dumps(roads), encoding="utf-8")
    parcel = {"id": "146510_8.0000.1/1", "number": "1/1", "region": "test", "commune": "test", "county": "test",
              "polygons": [[_box(E0 - 45, N0 - 45, 40, 22) + [[E0 - 45, N0 - 45]]]]}
    (gis / "parcel.json").write_text(json.dumps(parcel), encoding="utf-8")
    now = "2026-11-30T00:00:00+00:00"
    sources = {k: {"source": f"synthetic {k}", "licence": "test", "fetched": now}
               for k in ("terrain", "buildings", "roads", "parcel")}
    (gis / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    site = {"job_id": job_dir.name, "label": "synthetic site", "crs": "EPSG:2180", "height_datum": "PL-KRON86-NH",
            "bbox": [e0, n0, e1, n1], "size_m": [side, side], "fetched": now,
            "layers": ["terrain", "buildings", "roads", "parcel"], "warnings": []}
    (gis / "site.json").write_text(json.dumps(site), encoding="utf-8")
    return gis
