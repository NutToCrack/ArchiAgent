"""A synthetic site in the 00-gis format, so site tests run without the network.

Around a point in Warsaw (EPSG:2180): a gentle hill, a terrace of three houses sharing party walls,
a courtyard block, a lone tower, two crossing roads and a parcel. write_bridge_site makes a second one:
a motorway in a cutting with a road crossing it on a bridge.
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
        # OpenStreetMap entries: a footpath through the green, a railway along the north edge
        {"id": "osm-1", "source": "osm", "kind": "path", "level": "path", "width_m": 2.0,
         "width_source": "class default", "line": [[E0 + 45, N0 - 4], [E0 + 45, N0 + 50]]},
        {"id": "osm-2", "source": "osm", "kind": "rail", "level": "rail", "width_m": 2.0,
         "width_source": "class default", "line": [[e0, N0 + 55], [e1, N0 + 55]]},
    ]
    (gis / "roads.json").write_text(json.dumps(roads), encoding="utf-8")
    plot_ring = _box(E0 - 45, N0 - 45, 40, 22) + [[E0 - 45, N0 - 45]]
    parcel = {"id": "146510_8.0000.1/1", "number": "1/1", "region": "test", "commune": "test", "county": "test",
              "polygons": [[plot_ring]]}
    (gis / "parcel.json").write_text(json.dumps(parcel), encoding="utf-8")

    def lot(pid: str, number: str, ring, uses: list[str]) -> dict:
        ring = list(ring) + [ring[0]]
        return {"id": pid, "number": number, "precinct": "0000", "commune": "test", "uses": uses, "area_m2": None,
                "polygons": [[ring]]}

    land = [
        lot("146510_8.0000.1/1", "1/1", _box(E0 - 45, N0 - 45, 40, 22), ["B"]),
        lot("146510_8.0000.2", "2", _box(E0 - 5, N0 - 45, 50, 29), ["B", "R"]),
        # the street: road parcels under ul. Testowa, 12 m wide, and a mixed parcel that is not street
        lot("146510_8.0000.3", "3", _box(e0 - 5, N0 - 16, side + 10, 12), ["dr"]),
        lot("146510_8.0000.4", "4", _box(E0 + 5, N0 + 40, 30, 15), ["B", "dr"]),
    ]
    (gis / "parcels.json").write_text(json.dumps(land), encoding="utf-8")
    cover = {"areas": [
        {"layer": "landcover", "class": "grass", "subclass": "park", "brunnel": "",
         "rings": [_box(E0 + 40, N0 - 4, 18, 50), _box(E0 + 46, N0 + 10, 4, 4)]},  # a lawn with a hole
        {"layer": "water", "class": "pond", "subclass": "", "brunnel": "", "rings": [_box(E0 - 55, N0 + 40, 12, 10)]},
    ], "waterways": [{"class": "stream", "brunnel": "", "line": [[e0, N0 + 30], [E0 - 40, N0 + 45]]}]}
    (gis / "osm.json").write_text(json.dumps(cover), encoding="utf-8")
    _write_zoning(gis / "zoning", (e0, n0, e1, n1))
    now = "2026-11-30T00:00:00+00:00"
    sources = {k: {"source": f"synthetic {k}", "licence": "test", "fetched": now}
               for k in ("terrain", "buildings", "roads", "parcel", "parcels", "landcover", "zoning")}
    sources["terrain"]["points_per_request"] = 1000
    (gis / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    site = {"job_id": job_dir.name, "label": "synthetic site", "crs": "EPSG:2180", "height_datum": "PL-KRON86-NH",
            "bbox": [e0, n0, e1, n1], "size_m": [side, side], "fetched": now,
            "layers": ["terrain", "buildings", "roads", "parcel", "parcels", "landcover", "zoning"], "warnings": []}
    (gis / "site.json").write_text(json.dumps(site), encoding="utf-8")
    return gis


def _write_zoning(folder: Path, bbox: tuple[float, float, float, float], res: float = 0.5) -> None:
    """A draft general plan (west SJ, east SU) and a local plan over the south half, as the services draw them."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    e0, n0, e1, n1 = bbox
    w, h = int((e1 - e0) / res), int((n1 - n0) / res)
    pog = np.zeros((h, w, 4), dtype=np.uint8)
    pog[:, : w // 2] = (217, 180, 115, 255)  # SJ
    pog[:, w // 2:] = (255, 108, 105, 255)  # SU
    Image.fromarray(pog).save(folder / "pog_draft.png")
    mpzp = np.zeros((h, w, 4), dtype=np.uint8)
    mpzp[h // 2:] = (230, 160, 60, 255)
    Image.fromarray(mpzp).save(folder / "mpzp.png")
    meta = {"bbox": list(bbox), "resolution_m": res, "plans": [
        {"name": "Plan testowy", "resolution": "I/1/2020", "adopted": "2020-01-01", "number": "01",
         "text_url": "https://example.invalid/plan.pdf"}],
        "layers": {"mpzp": {"file": "mpzp.png", "coverage": 0.5},
                   "pog_draft": {"file": "pog_draft.png", "coverage": 1.0, "zones": {"SJ": 0.5, "SU": 0.5}}},
        "plot": {"local_plans": ["Plan testowy"],
                 "pog_draft": [{"symbol": "SJ", "designation": "3SJ", "name": "strefa wielofunkcyjna z zabudową "
                                "mieszkaniową jednorodzinną", "max_height_m": 10.0, "max_intensity": 0.6,
                                "max_site_coverage_pct": 30.0, "min_biologically_active_pct": 50.0,
                                "status": "w opracowaniu", "share_of_plot": 1.0}]}}
    (folder / "zoning.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


BRIDGE_E = E0 + 20.0  # the bridge runs north-south along this easting
GROUND_M = 110.4
# the cutting's floor reaches 30 m each side of N0; 6.3 m deep keeps the ground off the contour levels, which
# start at the lowest point (ground exactly on a level comes out half a step lower)
CUT_HALF_M, CUT_DEPTH_M, CUT_SLOPE_M = 30.0, 6.3, 6.0


def write_bridge_site(job_dir: Path, side: float = 160.0) -> Path:
    """Flat ground at 110.4 m with a motorway in a cutting 6.3 m deep along N0, and a road crossing it on a bridge.

    The bridge comes as two OpenStreetMap lines meeting mid-span, the way tiles and tag changes split it, from
    the top of one side of the cutting to the other.
    """
    gis = write_site(job_dir, side=side)
    t = np.load(gis / "terrain.npz")
    nn = np.meshgrid(t["es"], t["ns"])[1]
    depth = CUT_DEPTH_M * np.clip((CUT_HALF_M + CUT_SLOPE_M - np.abs(nn - N0)) / CUT_SLOPE_M, 0.0, 1.0)
    np.savez_compressed(gis / "terrain.npz", es=t["es"], ns=t["ns"], heights=(GROUND_M - depth).astype(np.float32))
    (gis / "buildings.json").write_text("[]", encoding="utf-8")
    e0, n0, e1, n1 = E0 - side / 2, N0 - side / 2, E0 + side / 2, N0 + side / 2
    abut = CUT_HALF_M + CUT_SLOPE_M

    def way(i: str, kind: str, line, width: float, brunnel: str = "") -> dict:
        return {"id": i, "source": "osm", "kind": kind, "level": "road", "brunnel": brunnel, "width_m": width,
                "width_source": "class default", "line": line}

    roads = [
        way("osm-m", "motorway", [[e0 - 5, N0], [e1 + 5, N0]], 22.0),
        way("osm-n", "minor", [[BRIDGE_E, n1 + 5], [BRIDGE_E, N0 + abut]], 7.0),
        way("osm-s", "minor", [[BRIDGE_E, N0 - abut], [BRIDGE_E, n0 - 5]], 7.0),
        way("osm-b1", "minor", [[BRIDGE_E, N0 + abut], [BRIDGE_E, N0]], 7.0, "bridge"),
        way("osm-b2", "minor", [[BRIDGE_E, N0], [BRIDGE_E, N0 - abut]], 7.0, "bridge"),
    ]
    (gis / "roads.json").write_text(json.dumps(roads), encoding="utf-8")
    return gis
