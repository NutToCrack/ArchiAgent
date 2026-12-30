"""fetch_site_data and build_site: plain functions; server.py wraps them for MCP.

A site job is a normal job folder with one more stage:

    <job_id>/00-gis/    site.json, terrain.npz, buildings.json, roads.json, street_land.json, parcel.json,
                        parcels.json, osm.json (land cover and water), greenery.json, trees.json and trees.npz
                        (crowns), zoning/ (plan images, zoning.json), sources.json
    <job_id>/02-prep/   part STL files and manifest.json, readable by check_printability,
                        render_preview and export_job like any other job
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..model import mfx
from ..printing import prep
from ..i18n import precinct, tr
from ..config import (ArchiError, Deadline, check_scale, env_limits, jobs_dir, printer_profile,
                      standard_scale_at_most)
from ..core import ToolOutput, _rel
from ..jobs import JOB_ID_RE, PREP_DIR, find_exports, job_dir, require_ifc
from ..model.ifc_reader import load_model
from ..model.meshutil import fit_on_bed
from ..printing.report import write_report
from . import bridge_parts, greenery, osm, services, zoning
from . import roads as road_shapes
from .build import (EMPTY_BODY_MM3, MAX_SPAN_MM, SMALL_VOID_MM3, ROAD_MODES, TERRAIN_PRESETS, SiteInput, SiteOptions,
                    build_site_solid, tiles)
from . import geo, lombardy
from .geo import in_poland

log = logging.getLogger(__name__)

SITE_SCALES = (200, 500, 1000)  # shown in every fetch result; build_site takes any scale in the range
MIN_SITE_SCALE, MAX_SITE_SCALE = 100, 5000
# the most tiles and the longest side are limits (ARCHI_MAX_TILES, 36; ARCHI_MAX_SIDE_M, 1500 m): see env_limits
MIN_SIDE_M = 20.0
BED_MARGIN_MM = 5.0
GIS_DIR = "00-gis"
SURFACE_FILE = "surface.npz"
ORTHOPHOTO_FILE = "orthophoto.jpg"
ORTHOPHOTO_INFO = "orthophoto.json"
ZONING_DIR = "zoning"
LAYERS = ("terrain", "buildings", "roads", "parcel", "parcels", "landcover", "greenery", "trees", "zoning")
# layers fetched only when asked for: the orthophoto (texture for the CAD export, lane detection), lanes from
# OpenStreetMap, and the surface model (NMPT) for landmarks
OPTIONAL_LAYERS = ("orthophoto", "lanes", "surface")
# the county packages of GUGiK (BDOT10k, 3D buildings and trees) these layers read; terrain reads BDOT10k's slopes
COUNTY_LAYERS = {"terrain", "buildings", "roads", "greenery", "trees"}


def zoning_summary(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    """What fetch_site_data reports about zoning: which plans cover the area, and the zones on the plot."""
    if not meta:
        return None
    layers = meta.get("layers", {})
    plot = meta.get("plot", {})
    out: dict[str, Any] = {
        "local_plans": [{k: p[k] for k in ("name", "resolution", "adopted", "text_url") if k in p}
                        for p in meta.get("plans", [])][:6],
        # the drawing is outlines and symbols, so its pixels say nothing about how much of the area the plans
        # cover; only whether they reach it
        "local_plans_drawn": "mpzp" in layers,
        "general_plan": "adopted" if "pog" in layers or "pgt" in layers else "draft" if "pog_draft" in layers else None,
    }
    if "pgt" in layers:  # Lombardy
        out["plans"], out["local_plans"] = [p["name"] for p in meta.get("plans", [])][:6], []
        out["plot_zones" if plot.get("pgt") else "centre_zones"] = plot.get("pgt") or meta.get("centre", {}).get("pgt", [])
        if plot.get("limits"):
            out["plot_limits"] = plot["limits"]
    if plot.get("local_plans"):
        out["plot_local_plans"] = plot["local_plans"]
    if plot.get("pog") or plot.get("pog_draft"):
        out["plot_zones"] = plot.get("pog") or plot.get("pog_draft")
    if plot.get("local_plan_zone"):
        out["plot_local_plan_zone"] = plot["local_plan_zone"]
    centre = meta.get("centre", {})
    if centre.get("pog") or centre.get("pog_draft"):  # no plot: the zone in the middle of the area
        out["centre_zones"] = centre.get("pog") or centre.get("pog_draft")
    return out


def zoning_sentence(z: dict[str, Any] | None) -> str:
    if not z:
        return ""
    parts = []
    if z["local_plans"]:
        parts.append(tr("fetch.local_plans", n=len(z["local_plans"])))
    elif z.get("local_plans_drawn"):  # e.g. Warsaw: drawn, but its service answers no queries
        parts.append(tr("fetch.local_plans_unnamed"))
    if z["general_plan"] == "adopted":
        zones = ", ".join(q.get("designation") or q.get("symbol", "") for q in z.get("plot_zones", []))
        parts.append(tr("fetch.general_plan", zones=zones) if zones else tr("fetch.general_plan_area"))
    elif z["general_plan"] == "draft":
        zones = ", ".join(q.get("designation") or q.get("symbol", "") for q in z.get("plot_zones", []))
        parts.append(tr("fetch.general_plan_draft", zones=zones) if zones else tr("fetch.general_plan_draft_area"))
    if not parts:
        return tr("fetch.no_zoning")
    return tr("fetch.zoning", text="; ".join(parts))


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower().translate(str.maketrans("ąćęłńóśźż", "acelnoszz"))).strip("-")[:30]


def _gis(job_id: str) -> Path:
    path = job_dir(job_id) / GIS_DIR
    if not (path / "site.json").is_file():
        raise ArchiError(f"Job {job_id} has no site data. Run fetch_site_data first.")
    return path


def _tiles_at(width_m: float, height_m: float, scale: int, bed: list[float]) -> int:
    """Tiles the site splits into at a scale; the same rule as build.tiles (no rotation)."""
    k = 1000.0 / scale
    nx = max(1, math.ceil(width_m * k / (bed[0] - 2 * BED_MARGIN_MM) - 1e-9))
    ny = max(1, math.ceil(height_m * k / (bed[1] - 2 * BED_MARGIN_MM) - 1e-9))
    return nx * ny


def _largest_scale_with(width_m: float, height_m: float, bed: list[float], max_tiles: int) -> int | None:
    """The smallest denominator (biggest model) that needs at most max_tiles tiles."""
    lo, hi = MIN_SITE_SCALE, MAX_SITE_SCALE
    if _tiles_at(width_m, height_m, hi, bed) > max_tiles:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if _tiles_at(width_m, height_m, mid, bed) <= max_tiles:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _at_scales(width_m: float, height_m: float, relief_m: float, bed: list[float]) -> dict[str, Any]:
    one_tile = _largest_scale_with(width_m, height_m, bed, 1)
    wanted = {*SITE_SCALES}
    if one_tile:
        wanted |= {one_tile, standard_scale_at_most(one_tile) or one_tile}
    out = {}
    for s in sorted(wanted):
        k = 1000.0 / s
        out[f"1:{s}"] = {"size_mm": [round(width_m * k), round(height_m * k)],
                         "tiles": _tiles_at(width_m, height_m, s, bed), "relief_mm": round(relief_m * k, 1)}
    return out


def _site_fit(width_m: float, height_m: float, bed: list[float]) -> dict[str, Any]:
    one_tile = _largest_scale_with(width_m, height_m, bed, 1)
    max_tiles = env_limits().max_tiles
    return {"largest_scale_one_tile": one_tile,
            "largest_standard_scale_one_tile": standard_scale_at_most(one_tile) if one_tile else None,
            "largest_scale_allowed": _largest_scale_with(width_m, height_m, bed, max_tiles),
            "scale_range": [MIN_SITE_SCALE, MAX_SITE_SCALE], "max_tiles": max_tiles}


# ----------------------------------------------------------------------------- fetch


def fetch_site_data(parcel_id: str | None = None, address: str | None = None, point: list[float] | None = None,
                    bbox: list[float] | None = None, size_m: float | None = None, margin_m: float = 40.0,
                    layers: list[str] | None = None, printer_profile_id: str | None = None,
                    roofs: str = "flat", region: str | None = None) -> ToolOutput:
    if roofs not in ("flat", "lod2"):
        raise ArchiError("roofs must be 'flat' or 'lod2'.")
    given = [x is not None for x in (parcel_id, address, point, bbox)]
    if sum(given) != 1:
        raise ArchiError("Give exactly one of parcel_id, address, point [easting, northing] or bbox "
                         "[min_e, min_n, max_e, max_n] (EPSG:2180).")
    layers = list(layers or LAYERS)
    bad = [x for x in layers if x not in LAYERS + OPTIONAL_LAYERS]
    if bad:
        raise ArchiError(f"Unknown layer(s) {', '.join(bad)}. Use any of: {', '.join(LAYERS + OPTIONAL_LAYERS)}.")
    region = region or _region_of(parcel_id, point, bbox)
    if region not in ("poland", "lombardy"):
        raise ArchiError("region must be 'poland' or 'lombardy'.")
    italy = region == "lombardy"
    geo.use_site(geo.UTM32 if italy else "EPSG:2180")
    if italy and point is not None and abs(point[0]) <= 90:  # latitude, longitude, as maps online give them
        point = [float(v) for v in geo.to_site(float(point[0]), float(point[1]))]
    inside = geo.in_lombardy if italy else in_poland
    prof = printer_profile(printer_profile_id)
    dl = Deadline(env_limits().max_seconds, "fetch_site_data")
    warnings: list[str] = []
    parcel = None
    label = ""
    names: dict[str, str] = {}  # Lombardy: cadastral code -> comune

    if parcel_id and italy:
        raise ArchiError("The Italian cadastre cannot be searched by parcel number. Give the address, or point "
                         "[latitude, longitude] inside the parcel.")
    if parcel_id:
        parcel = services.parcel_by_id(parcel_id.strip())
        label = tr("site.label.parcel", number=parcel.number, precinct=precinct(parcel.region),
                   commune=parcel.commune)
    elif address:
        e, n, label = lombardy.geocode(address) if italy else services.geocode(address)
        if italy:
            warnings.append(tr("site.it_address", label=label))
        point = [e, n]
    if point is not None:
        e, n = float(point[0]), float(point[1])
        if not inside(e, n):
            if italy:
                raise ArchiError(f"Point {e:.0f}, {n:.0f} is outside Lombardy. Give [latitude, longitude], or "
                                 "[easting, northing] in EPSG:7791.")
            raise ArchiError(f"Point {e:.0f}, {n:.0f} is outside Poland in EPSG:2180 (easting first, then northing).")
        if italy:
            comuni = lombardy.comuni_in((e - 1, n - 1, e + 1, n + 1))
            if not comuni:
                raise ArchiError(f"Point {e:.0f}, {n:.0f} is outside Lombardy.")
            names = {c.code: c.name.title() for c in comuni}
        if "parcel" in layers:
            try:
                parcel = lombardy.parcel_at(e, n, dl, names) if italy else services.parcel_at(e, n)
                if italy and road_shapes.is_road_parcel(["dr"] if parcel.number.upper().startswith(
                        lombardy.ROAD_NUMBERS) else []):
                    parcel = None  # an address is often placed on the street in front of it, which is no plot
                    warnings.append(tr("site.it_on_street"))
            except ArchiError as exc:
                warnings.append(tr("site.no_parcel", error=str(exc)))
        label = label or tr("site.label.point", e=float(e), n=float(n))
    if parcel is not None and (bbox is None and point is None):
        rings = np.vstack([ring for poly in parcel.polygons for ring in poly])
        e, n = (rings.min(axis=0) + rings.max(axis=0)) / 2

    if bbox is not None:
        e0, n0, e1, n1 = map(float, bbox)
        label = label or tr("site.label.area")
    elif size_m:
        e0, n0, e1, n1 = e - size_m / 2, n - size_m / 2, e + size_m / 2, n + size_m / 2
    elif parcel is not None:
        rings = np.vstack([ring for poly in parcel.polygons for ring in poly])
        (pe0, pn0), (pe1, pn1) = rings.min(axis=0), rings.max(axis=0)
        e0, n0, e1, n1 = pe0 - margin_m, pn0 - margin_m, pe1 + margin_m, pn1 + margin_m
    else:
        side = 120.0  # one 1:500 tile on a 260 mm bed, with room for the bed margins
        e0, n0, e1, n1 = e - side / 2, n - side / 2, e + side / 2, n + side / 2
    w, h = e1 - e0, n1 - n0
    max_side = env_limits().max_side_m
    if not (MIN_SIDE_M <= w <= max_side and MIN_SIDE_M <= h <= max_side):
        raise ArchiError(f"The area is {w:.0f} x {h:.0f} m. Keep each side between {MIN_SIDE_M:.0f} and "
                         f"{max_side:.0f} m; use size_m or margin_m to change it. For a bigger area, fetch it as "
                         "a grid of jobs and build each with the same datum_h, or raise ARCHI_MAX_SIDE_M.")
    if not (inside(e0, n0) and inside(e1, n1)):
        if italy:
            raise ArchiError("The area is outside Lombardy, the only part of Italy Archi has data for. bbox is in "
                             "EPSG:7791.")
        raise ArchiError("The area is outside Poland. Site data comes from GUGiK, which covers Poland only.")
    area = (round(e0, 2), round(n0, 2), round(e1, 2), round(n1, 2))

    digest = hashlib.sha256(json.dumps(area).encode()).hexdigest()[:8]
    job_id = f"site-{_slug(label) or 'area'}-{digest}"
    if not JOB_ID_RE.match(job_id):
        job_id = f"site-{digest}"
    gis = jobs_dir() / job_id / GIS_DIR
    gis.mkdir(parents=True, exist_ok=True)
    cache = jobs_dir() / "_cache"
    if italy:
        src_file = gis / "sources.json"
        sources = json.loads(src_file.read_text(encoding="utf-8")) if src_file.is_file() else {}
        now = services.stamp()
        if roofs == "lod2":
            warnings.append(tr("site.no_lod2"))
        names.update({c.code: c.name.title() for c in lombardy.comuni_in(area)})
        got = lombardy.gather(area, layers, gis, cache, dl, warnings, sources, now, parcel, names)
        src_file.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
        if "lanes" in layers:  # calculated only: the reader of paint knows Polish markings
            _fetch_lanes(area, got["roads"], got["buildings"], gis, dl, sources, warnings, now, paint=False)
            warnings.append(tr("site.it_lanes_calculated"))
            lombardy.painted_across(gis, got["roads"], got["buildings"], dl, warnings, sources, now)
            (gis / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
        return _fetched(job_id, label, area, layers, now, warnings, sources, gis, prof, got)
    pkgs = services.building_packages(area) if COUNTY_LAYERS & set(layers) else []
    counties = [p["teryt"] for p in pkgs]
    src_file = gis / "sources.json"
    # layers not asked for keep what an earlier fetch of the same area saved
    sources: dict[str, Any] = json.loads(src_file.read_text(encoding="utf-8")) if src_file.is_file() else {}
    now = services.stamp()

    def keep(name: str, default: Any) -> Any:
        path = gis / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    side = max(w, h)
    resolution = 1.0 if side <= 400 else 2.0 if side <= 800 else 4.0
    if "terrain" in layers or not (gis / "terrain.npz").is_file():
        es, ns, grid = services.terrain_grid(area, resolution, dl)
        np.savez_compressed(gis / "terrain.npz", es=es, ns=ns, heights=grid.astype(np.float32))
        sources["terrain"] = {**services.SOURCES["terrain"], "fetched": now, "resolution_m": resolution,
                              "points_per_request": services.POINTS_PER_REQUEST}
    else:
        t = np.load(gis / "terrain.npz")
        es, ns, grid = t["es"], t["ns"], t["heights"]
        resolution = float(es[1] - es[0])
    if "terrain" in layers and counties:
        try:
            slope_list = services.slopes_in(area, counties, cache / "bdot10k", dl)
            (gis / "slopes.json").write_text(json.dumps(slope_list), encoding="utf-8")
            sources["slopes"] = {**services.SOURCES["slopes"], "fetched": now, "counties": counties}
        except ArchiError as exc:
            warnings.append(str(exc))

    buildings: list[dict[str, Any]] = keep("buildings.json", [])
    if "buildings" in layers:
        found, _ = services.buildings_in(area, cache / "budynki3d", dl, pkgs)
        buildings = [{"id": b.id, "footprint": b.footprint.round(3).tolist(),
                      "holes": [h.round(3).tolist() for h in (b.holes or [])], "base_h": round(b.base_h, 2),
                      "top_h": round(b.top_h, 2), "source": b.source} for b in found]
        sources["buildings"] = {**services.SOURCES["buildings"], "fetched": now,
                                "packages": [p["county"] for p in pkgs]}
        if not pkgs:
            warnings.append(tr("site.no_lod1"))

    osm_data = None
    if {"roads", "landcover"} & set(layers):
        try:
            osm_data = osm.osm_in(area, cache / "osm", dl)
        except ArchiError as exc:
            warnings.append(tr("site.no_osm", error=str(exc)))

    if "buildings" in layers:
        # the 3D models lag years behind the land register: add what they lack, with an estimated height
        sources.pop("buildings_egib", None)
        sources.pop("buildings_osm", None)
        added, origin, osm_data = _fill_buildings(area, buildings, (es, ns, grid), osm_data, cache, dl, warnings)
        if added:
            sources[f"buildings_{origin}"] = {**services.SOURCES[f"buildings_{origin}"], "fetched": now,
                                              "added": len(added)}
        buildings += added
        big = services.big_guessed(buildings)
        if big:
            warnings.append(tr("site.big_guessed", n=len(big), list=", ".join(
                f"{b['id']} ({b['area_m2']} m², {b['height_m']:g} m)" for b in big[:5])))
        sources.pop("buildings_lod2", None)
        if roofs == "lod2":
            _add_roofs(area, buildings, cache, dl, sources, warnings, now)
    (gis / "buildings.json").write_text(json.dumps(buildings), encoding="utf-8")

    roads: list[dict[str, Any]] = keep("roads.json", [])
    if "roads" in layers:
        bdot: list[services.Road] = []
        try:
            bdot = services.roads_in(area, counties, cache / "bdot10k", dl)
        except ArchiError as exc:
            warnings.append(str(exc))
        if osm_data is not None and osm_data.roads:
            roads = road_shapes.from_osm(osm_data.roads, bdot)
            sources["roads"] = {**services.SOURCES["roads"], "fetched": now, "osm_tiles": osm_data.version,
                                "counties": counties}
        elif bdot:
            roads = [{"id": r.id, "source": "bdot10k", "kind": r.kind, "level": "road", "name": r.name,
                      "surface": r.surface, "width_m": r.width_m, "width_source": r.width_source,
                      "line": r.line.round(3).tolist()} for r in bdot]
            sources["roads"] = {**services.SOURCES["roads_bdot10k"], "fetched": now, "counties": counties}
    (gis / "roads.json").write_text(json.dumps(roads, ensure_ascii=False), encoding="utf-8")
    if "roads" in layers:
        try:  # the surface model has the bridge decks the ground model lacks: measure them for the CAD export
            decks = services.deck_surface(roads, dl)
            (gis / "deck_heights.json").write_text(json.dumps(decks), encoding="utf-8")
            if decks:
                sources["deck_heights"] = {**services.SOURCES["deck_heights"], "fetched": now}
            else:
                sources.pop("deck_heights", None)
        except ArchiError as exc:
            warnings.append(tr("site.no_deck_heights", error=str(exc)))
        try:
            street = services.street_land_in(area, counties, cache / "bdot10k", dl)
            (gis / "street_land.json").write_text(json.dumps(street), encoding="utf-8")
            sources["street_land"] = {**services.SOURCES["street_land"], "fetched": now, "counties": counties}
        except ArchiError as exc:
            warnings.append(str(exc))

    green: dict[str, Any] = keep("greenery.json", {})
    if "greenery" in layers:
        try:
            green = greenery.areas_in(area, counties, cache / "bdot10k", dl)
            sources["greenery"] = {**services.SOURCES["greenery"], "fetched": now, "counties": counties}
        except ArchiError as exc:
            warnings.append(tr("site.greenery_failed", error=str(exc)))
    (gis / "greenery.json").write_text(json.dumps(green), encoding="utf-8")

    tree_list: list[dict[str, Any]] = keep("trees.json", [])
    if "trees" in layers:
        try:
            tree_list, crowns, missing = greenery.trees_in(area, counties, cache / "drzewa3d", dl)
            np.savez_compressed(gis / "trees.npz", **crowns)
            sources["trees"] = {**services.SOURCES["trees"], "fetched": now, "counties": counties}
            if missing:
                warnings.append(tr("site.no_tree_models", counties=", ".join(missing)))
        except ArchiError as exc:
            warnings.append(tr("site.trees_failed", error=str(exc)))
    (gis / "trees.json").write_text(json.dumps(tree_list), encoding="utf-8")

    if "landcover" in layers and osm_data is not None:
        cover = {"areas": [{**{k: a[k] for k in ("layer", "class", "subclass", "brunnel")},
                            "rings": [r.round(2).tolist() for r in a["rings"]]} for a in osm_data.areas],
                 "waterways": [{"class": w["class"], "brunnel": w["brunnel"], "line": w["line"].round(2).tolist()}
                               for w in osm_data.waterways]}
        (gis / "osm.json").write_text(json.dumps(cover, ensure_ascii=False), encoding="utf-8")
        sources["landcover"] = {**services.SOURCES["landcover"], "fetched": now, "osm_tiles": osm_data.version}

    land: list[dict[str, Any]] = keep("parcels.json", [])
    if "parcels" in layers:
        try:
            found_parcels = services.parcels_in(area, dl)
            land = [{"id": q.id, "number": q.number, "precinct": q.precinct, "commune": q.commune, "uses": q.uses,
                     "area_m2": q.area_m2, "polygons": [[ring.round(3).tolist() for ring in poly]
                                                        for poly in q.polygons]} for q in found_parcels]
            sources["parcels"] = {**services.SOURCES["parcels"], "fetched": now}
            if not land:
                warnings.append(tr("site.no_parcels"))
            elif not any(q["uses"] for q in land):
                warnings.append(tr("site.no_land_use"))
        except ArchiError as exc:
            warnings.append(tr("site.parcels_failed", error=str(exc)))
    (gis / "parcels.json").write_text(json.dumps(land, ensure_ascii=False), encoding="utf-8")

    parcel_data = keep("parcel.json", None)
    if parcel is not None and ("parcel" in layers or parcel_data is None):
        parcel_data = {"id": parcel.id, "number": parcel.number, "region": parcel.region, "commune": parcel.commune,
                       "county": parcel.county,
                       "polygons": [[ring.round(3).tolist() for ring in poly] for poly in parcel.polygons]}
        sources["parcel"] = {**services.SOURCES["parcel"], "fetched": now}
    (gis / "parcel.json").write_text(json.dumps(parcel_data, ensure_ascii=False), encoding="utf-8")

    if "orthophoto" in layers:
        try:
            info = services.orthophoto(area, dl, gis / ORTHOPHOTO_FILE)
            (gis / ORTHOPHOTO_INFO).write_text(json.dumps(info), encoding="utf-8")
            sources["orthophoto"] = {**services.SOURCES["orthophoto"], "fetched": now, "year": info["year"],
                                     "pixel_m": info["pixel_m"]}
            if info["year"] is None:
                warnings.append(tr("site.orthophoto_undated"))
            if info.get("coarse"):
                warnings.append(tr("site.orthophoto_partly_coarse", year=info["year"] or "?"))
        except ArchiError as exc:
            warnings.append(tr("site.no_orthophoto", error=str(exc)))
    if "surface" in layers:
        try:
            ses, sns, sgrid = services.surface_grid(area, dl)
            np.savez_compressed(gis / SURFACE_FILE, es=ses, ns=sns, heights=sgrid.astype(np.float32))
            sources["surface"] = {**services.SOURCES["surface"], "fetched": now, "cell_m": float(ses[1] - ses[0])}
        except ArchiError as exc:
            warnings.append(tr("site.no_surface", error=str(exc)))
    if "lanes" in layers:  # after the orthophoto: where there is one, it corrects the calculated lines
        _fetch_lanes(area, roads, buildings, gis, dl, sources, warnings, now)
    zoning_dir = gis / ZONING_DIR
    zoning_meta = keep(f"{ZONING_DIR}/zoning.json", None)
    if "zoning" in layers:
        try:
            zoning_dir.mkdir(parents=True, exist_ok=True)
            for old in zoning_dir.glob("*.png"):
                old.unlink()
            zoning_meta = zoning.zoning_in(area, parcel_data["polygons"] if parcel_data else None, zoning_dir, dl)
            (zoning_dir / "zoning.json").write_text(json.dumps(zoning_meta, indent=1, ensure_ascii=False),
                                                    encoding="utf-8")
            sources["zoning"] = {**services.SOURCES["zoning"], "fetched": now}
        except ArchiError as exc:
            warnings.append(tr("site.zoning_failed", error=str(exc)))
    src_file.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")

    got = {"grid": grid, "resolution": resolution, "buildings": buildings, "roads": roads, "land": land,
           "trees": tree_list, "green": green, "zoning": zoning_meta, "parcel": parcel_data}
    return _fetched(job_id, label, area, layers, now, warnings, sources, gis, prof, got)


def _region_of(parcel_id: str | None, point: list[float] | None, bbox: list[float] | None) -> str:
    """Which country's data the arguments ask for, when region does not say. Northings tell the grids apart:
    EPSG:2180's stay under a million, Lombardy's are about five million. An address is taken as Polish."""
    if parcel_id and lombardy.address_of_parcel(parcel_id):
        return "lombardy"
    if point is not None and (float(point[1]) > 4_000_000 or (44.0 < float(point[0]) < 47.0
                                                              and 8.0 < float(point[1]) < 12.0)):
        return "lombardy"
    if bbox is not None and float(bbox[1]) > 4_000_000:
        return "lombardy"
    return "poland"


def _fetched(job_id: str, label: str, area: tuple[float, float, float, float], layers: list[str], now: str,
             warnings: list[str], sources: dict[str, Any], gis: Path, prof: dict[str, Any], got: dict[str, Any]
             ) -> ToolOutput:
    """site.json, and what fetch_site_data answers, from what a fetch saved."""
    grid, resolution, buildings, roads = got["grid"], got["resolution"], got["buildings"], got["roads"]
    land, tree_list, green = got["land"], got["trees"], got["green"]
    zoning_meta, parcel_data = got["zoning"], got["parcel"]
    e0, n0, e1, n1 = area
    w, h = e1 - e0, n1 - n0

    def keep(name: str, default: Any) -> Any:
        path = gis / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    old_site = keep("site.json", {})
    fetched_layers = [x for x in LAYERS + OPTIONAL_LAYERS if x in layers or x in old_site.get("layers", [])]
    site = {"job_id": job_id, "label": label, "crs": geo.site_crs(), "height_datum": geo.height_datum(),
            "bbox": list(area), "size_m": [round(w, 1), round(h, 1)], "fetched": now, "layers": fetched_layers,
            "warnings": warnings}
    (gis / "site.json").write_text(json.dumps(site, indent=2, ensure_ascii=False), encoding="utf-8")

    heights = [b["top_h"] - b["base_h"] for b in buildings]
    estimated = [b for b in buildings if b.get("estimated")]
    origin = "osm" if any(b["source"].startswith("OpenStreetMap") for b in estimated) else "egib"
    # the plot this fetch found, or the one an earlier fetch of the same area saved (layers=["zoning"] and the like)
    plot = parcel_data
    parcel_area = None
    if plot:
        from .geo import ring_area

        polys = [[np.asarray(r, dtype=float) for r in poly] for poly in plot["polygons"]]
        parcel_area = round(sum(abs(ring_area(p[0])) - sum(abs(ring_area(r)) for r in p[1:]) for p in polys), 1)
    data = {
        "job_id": job_id,
        "label": label,
        "bbox": list(area),
        "size_m": [round(w, 1), round(h, 1)],
        "parcel": {"id": plot["id"], "number": plot["number"], "area_m2": parcel_area} if plot else None,
        "terrain": {"min_h": round(float(grid.min()), 2), "max_h": round(float(grid.max()), 2),
                    "resolution_m": resolution},
        "buildings": {"count": len(buildings),
                      "height_m": [round(min(heights), 1), round(max(heights), 1)] if heights else [],
                      **({"added": {"count": len(estimated), "from": origin, "heights": "estimated"}}
                         if estimated else {})},
        "roads": {"count": sum(road_shapes.engraved(r) for r in roads),
                  "width_measured": sum(r["width_source"] == "measured" for r in roads),
                  "paths": sum(r.get("level") == "path" for r in roads)},
        "parcels": {"count": len(land), "road_parcels": sum(road_shapes.is_road_parcel(q["uses"]) for q in land)},
        "trees": {"count": len(tree_list),
                  "height_m": [min(t["height"] for t in tree_list), max(t["height"] for t in tree_list)]
                  if tree_list else []},
        "greenery_m2": _green_m2(green, area),
        "zoning": zoning_summary(zoning_meta),
        "at_scales": _at_scales(w, h, float(grid.max() - grid.min()), prof["bed_mm"]),
        "scale_fit": _site_fit(w, h, prof["bed_mm"]),
        "sources": sorted(sources),
        "warnings": warnings,
        "folder": _rel(gis),
    }
    n_roads = data["roads"]["count"]
    summary = (tr("fetch.summary", label=label, w=float(w), h=float(h), min=data["terrain"]["min_h"],
                 max=data["terrain"]["max_h"], buildings=tr("n.buildings", n=len(buildings)),
                 n_buildings=len(buildings), roads=tr("n.roads", n=n_roads), n_roads=n_roads,
                 parcel=tr("fetch.parcel", number=plot["number"], precinct=precinct(plot.get("region")))
                 if plot else "")
               + (tr(f"fetch.buildings_added_{origin}", n=len(estimated)) if estimated else "")
               + (tr("fetch.parcels", n=len(land)) if land else "")
               + (tr("fetch.trees", n=len(tree_list)) if tree_list else "")
               + zoning_sentence(data["zoning"])
               + (tr("fetch.warnings", n=len(warnings)) if warnings else ""))
    return ToolOutput(data, summary, job_id=job_id)


LANES_FILE = "lanes.json"


def _fetch_lanes(area: tuple[float, float, float, float], roads: list[dict[str, Any]],
                 buildings: list[dict[str, Any]], gis: Path, dl: Deadline, sources: dict[str, Any],
                 warnings: list[str], now: str, paint: bool = True) -> None:
    """Lane lines, zebra crossings, hatched areas, parking bays and the ground painted red for bicycles or blue for the
    disabled, from OpenStreetMap's tags and the orthophoto, into 00-gis/lanes.json, keeping the entries a person edited.
    Where Overpass does not answer, what the last fetch had from it does as well, and a photo fine enough to show the
    paint needs none."""
    from shapely.geometry import box

    from . import doubles, hatched, lane_check, lane_detect, lane_trace, lanes, parking

    path = gis / LANES_FILE
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    info = None
    if paint and (gis / ORTHOPHOTO_FILE).is_file() and (gis / ORTHOPHOTO_INFO).is_file():
        info = json.loads((gis / ORTHOPHOTO_INFO).read_text(encoding="utf-8"))
    dated: str | None = now  # when OpenStreetMap's tags were read
    try:
        elements = lanes.fetch(area, dl)
        ways = lanes.match_ways(elements, roads)
        lines, crossings = lanes.build(roads, ways, lanes.crossings_of(elements))
        points, mapped = lanes.crossing_points(elements), parking.areas_of(elements)
    except ArchiError as exc:
        ways, crossings, points = lanes.remembered(old)
        mapped = (old or {}).get("car_parks", [])
        lines, _ = lanes.build(roads, ways, [])
        dated = sources.get("lanes", {}).get("fetched", "") if ways else None
        shows_paint = info is not None and float(info.get("pixel_m") or 1.0) <= lane_detect.PIXEL_ALL_M
        if time.monotonic() > dl.end or not (ways or shows_paint):
            warnings.append(tr("site.no_lanes", error=str(exc)))
            return
        if ways:
            warnings.append(tr("site.lanes_old_tags", error=str(exc)))
        else:
            warnings.append(tr("site.lanes_photo_only", error=str(exc)))
    seen, parked, areas, coloured = None, None, [], []
    sources.pop("lanes_check", None)
    if info is not None:
        land: dict[str, Any] = {}
        for name in ("street_land.json", "greenery.json"):
            if (gis / name).is_file():
                land.update(json.loads((gis / name).read_text(encoding="utf-8")))
        try:
            report = lane_detect.detect(gis / ORTHOPHOTO_FILE, info, roads, buildings, land, mapped, points)
            parked, areas, coloured = report.get("parking"), report.get("hatching", []), report.get("coloured", [])
            if report.get("traced"):
                checked = lane_check.check(gis / ORTHOPHOTO_FILE, info, report["traced"], roads, dl)
                lane_trace.close_gaps(checked["lines"], report["gaps"])
                traced = doubles.split(lane_detect.Photo(gis / ORTHOPHOTO_FILE, info), checked.pop("lines"))
                report.update(traced=traced, checked=checked)
            lines, crossings, seen = lane_detect.combine(report, roads, lines, crossings)
        except (OSError, ValueError) as exc:  # a photo that cannot be read leaves the calculated lines
            warnings.append(tr("site.lane_detect_failed", error=str(exc)))
        if seen is not None:
            sources["lanes_orthophoto"] = {**services.SOURCES["lanes_orthophoto"], "fetched": now,
                                           "year": seen["year"], "pixel_m": seen["pixel_m"]}
            if seen["mode"] == "none":
                warnings.append(tr("site.lane_photo_coarse", px=round(seen["pixel_m"] * 100)))
            else:
                few = sum(1 for r in seen["roads"].values() if not r["photo"])
                if few and dated is not None:
                    warnings.append(tr("site.lane_photo_hidden", n=few))
                warnings.append(tr("site.lane_photo_year", year=seen["year"] or "?"))
            if "checked" in seen:
                _tell_checked(seen["checked"], sources, warnings, now)
    if not geo.in_utm():  # Lombardy has its carriageways surveyed
        _measure_edges(gis, info if seen and seen["mode"] == "all" else None, roads, buildings, lines, seen)
    lines = lanes.trim(lines, crossings, roads)  # no paint in the junction box, across a zebra, past a stop line
    if geo.in_utm():  # OpenStreetMap's lines do not run exactly along the surveyed carriageways
        land_file = gis / "street_land.json"
        lines, crossings = lanes.on_surface(
            lines, crossings, json.loads(land_file.read_text(encoding="utf-8")) if land_file.is_file() else None)
    lines, crossings = lanes.merge(old, lines, crossings)
    parked = parking.merge(old, parking.from_map(mapped, box(*area)) if parked is None else parked)
    areas, coloured = hatched.merge(old, areas), hatched.merge(old, coloured, "coloured")
    guessed = sum(p.get("bays", 0) for p in parked if p.get("source") == "osm")
    if guessed:
        warnings.append(tr("site.parking_mapped", n=guessed))
    path.write_text(json.dumps({
        "note": "Lane lines, crossings, stop lines, hatched areas, parking bays and painted ground. Generated from "
                "OpenStreetMap (source osm, guessed true) and from the orthophoto. Edit freely: an entry with "
                "\"edited\": true is kept by a new fetch and used by every rebuild. What looked like a line on the "
                "photo and was not believed is under orthophoto.checked.left_out, with the reason: \"survey\" (on a "
                "kerb or off the carriageway in the county's base map) or \"edge\" (by its looks the edge of a "
                "vehicle, a roof or a kerb, or the arm of a mast over the lanes, and no paint on the photos of other "
                "years either). To put one back, move its entry to \"lines\" and add \"edited\": true. A double line "
                "is two entries side by side, both with its sign: P-4, P-3a, P-3b or P-5. A crossing of "
                "kind \"cycle\" has its squares (P-11) under \"stripes\"; a stop or give-way line made of blocks "
                "(P-14, P-13) has them under \"shape\"; arrows, bicycles, wheelchairs, words (\"text\") and painted "
                "speed limits (\"red\" is their ring, \"text\" is empty where the number cannot be read) are under "
                "orthophoto.symbols. \"hatching\" has the hatched areas (P-21): \"outline\" is their edge, \"shape\" "
                "what is painted. \"parking\" has the rows of bays (P-18, their lines one by one, \"guessed\" where a "
                "car hides them) and the edges of parking strips (P-19); \"for\": [\"disabled\"] are the bays with a "
                "blue ground, \"reserved\" how many of them have the cross (P-20); an entry of source osm is mapped "
                "there and not seen on the photo. \"coloured\" has the ground painted as a whole: \"blue\" under those "
                "bays, \"red\" on cycle lanes (\"of\": \"cycle_lane\"), on crossings of cycle ways "
                "(\"cycle_crossing\") and under some zebras (\"crossing\"). \"car_parks\" is where OpenStreetMap "
                "has them, \"crossing_points\" where it has a crossing; orthophoto.no_zebra lists the crossings it "
                "has where the photo shows plain ground.",
        "ways": ways, "lines": lines, "crossings": crossings, "hatching": areas, "coloured": coloured,
        "parking": parked, "car_parks": mapped, "crossing_points": points,
        **({"orthophoto": seen} if seen else {})}, indent=1, ensure_ascii=False), encoding="utf-8")
    if dated is None:
        sources.pop("lanes", None)
    else:
        sources["lanes"] = {**services.SOURCES["lanes"], "fetched": dated, "lines": len(lines),
                            "crossings": len(crossings), "parking_bays": sum(p.get("bays", 0) for p in parked)}
    if not ways and dated == now:
        warnings.append(tr("site.no_lane_tags"))


def _measure_edges(gis: Path, info: dict[str, Any] | None, roads: list[dict[str, Any]],
                   buildings: list[dict[str, Any]], lines: list[dict[str, Any]], seen: dict[str, Any] | None) -> None:
    """The carriageways' edges as the orthophoto shows them, into street_land.json "measured"; without a photo fine
    enough (info None) what an earlier fetch measured is taken out."""
    from . import lane_detect, road_edges

    path = gis / "street_land.json"
    street = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    had = street.pop("measured", None)
    found: list[dict[str, Any]] = []
    if info is not None:
        land = dict(street)
        if (gis / "greenery.json").is_file():
            land.update(json.loads((gis / "greenery.json").read_text(encoding="utf-8")))
        try:
            photo = lane_detect.Photo(gis / ORTHOPHOTO_FILE, info)
            found = road_edges.measure(photo, roads, buildings, land, lines, (seen or {}).get("symbols"))
        except (OSError, ValueError):  # the roads stay as wide as they are given
            log.warning("carriageway edges not measured", exc_info=True)
    if found:
        street["measured"] = [[np.round(ring.coords, 2).tolist() for ring in (p.exterior, *p.interiors)]
                              for f in found for p in getattr(f["polygon"], "geoms", [f["polygon"]])]
    if found or had is not None:
        path.write_text(json.dumps(street), encoding="utf-8")


def _tell_checked(checked: dict[str, Any], sources: dict[str, Any], warnings: list[str], now: str) -> None:
    """What lane_check did with the traced lane lines, as a source and in words."""
    if not checked["survey"] and not checked["years"]:
        if checked["years"] is not None:  # None: every line is plainly paint, and no other photo was needed
            warnings.append(tr("site.lanes_unchecked"))
        return
    sources["lanes_check"] = {**services.SOURCES["lanes_check"], "fetched": now, "survey": checked["survey"],
                              "years": checked["years"]}
    gone = {why: round(sum(x["length_m"] for x in checked["left_out"] if x["why"] == why))
            for why in ("survey", "edge")}
    if sum(gone.values()):
        warnings.append(tr("site.lanes_left_out", m=sum(gone.values()), survey=gone["survey"], edge=gone["edge"]))


def _add_roofs(area: tuple[float, float, float, float], buildings: list[dict[str, Any]], cache: Path, dl: Deadline,
               sources: dict[str, Any], warnings: list[str], now: str) -> None:
    """Roof surfaces from GUGiK's LoD2 models onto the buildings that have them (LoD2 and LoD1 share ids); the
    others keep their flat roof."""
    pkgs = services.building_packages(area, "lod2")
    if not pkgs:
        warnings.append(tr("site.no_lod2"))
        return
    wanted = {b["id"] for b in buildings}
    found, _ = services.roofs_in(area, cache / "budynki3d", dl, wanted, pkgs)
    for b in buildings:
        if b["id"] in found:
            b["roofs"] = found[b["id"]]
    sources["buildings_lod2"] = {**services.SOURCES["buildings_lod2"], "fetched": now,
                                 "packages": [p["county"] for p in pkgs], "roofs": len(found)}
    lod1 = [b for b in buildings if b["id"] in wanted and not b["id"].startswith(("egib-", "osm-"))]
    flat = len(lod1) - sum(1 for b in lod1 if "roofs" in b)
    if flat > 0:
        warnings.append(tr("site.lod2_partial", n=flat, total=len(lod1)))


def _fill_buildings(area: tuple[float, float, float, float], known: list[dict[str, Any]],
                    terrain: tuple[np.ndarray, np.ndarray, np.ndarray], osm_data: osm.OsmData | None, cache: Path,
                    dl: Deadline, warnings: list[str]) -> tuple[list[dict[str, Any]], str | None, osm.OsmData | None]:
    """Buildings of the land register (EGiB) the 3D models lack, or of OpenStreetMap where the register gives
    none. Returns (buildings.json entries, "egib", "osm" or None, the OpenStreetMap data read on the way)."""
    from scipy.interpolate import RegularGridInterpolator

    es, ns, grid = terrain
    at = RegularGridInterpolator((np.asarray(ns, dtype=float), np.asarray(es, dtype=float)),
                                 np.asarray(grid, dtype=float), bounds_error=False, fill_value=None)

    def ground(pts: np.ndarray) -> np.ndarray:
        return at(np.column_stack([pts[:, 1], pts[:, 0]]))

    try:
        registered = services.registered_buildings_in(area, dl)
    except ArchiError as exc:
        warnings.append(tr("site.egib_buildings_failed", error=str(exc)))
        registered = []
    if registered:
        found = [{"id": f"egib-{b.id}", "polygons": b.polygons, "floors": b.floors, "height": None}
                 for b in registered]
        if osm_data is None:  # OpenStreetMap may know a height the register's floor count only guesses
            try:
                osm_data = osm.osm_in(area, cache / "osm", dl)
            except ArchiError:
                pass
        if osm_data is not None:
            services.heights_from_osm(found, osm_data.buildings)
        return services.fill_missing(known, found, ground, "EGiB"), "egib", osm_data
    if osm_data is None:
        try:
            osm_data = osm.osm_in(area, cache / "osm", dl)
        except ArchiError as exc:
            warnings.append(tr("site.no_osm", error=str(exc)))
            return [], None, None
    found = [{"id": f"osm-{i + 1}", "polygons": [b["rings"]], "floors": None, "height": b["height"]}
             for i, b in enumerate(osm_data.buildings)]
    return services.fill_missing(known, found, ground, "OpenStreetMap"), "osm", osm_data


# ----------------------------------------------------------------------------- build


def terrain_stale(gis: Path) -> str | None:
    """A warning for terrain fetched before Archi asked the height service for at most 1000 points at a time. The
    service answers only the first 1000 points of a request, and the rest were copied from neighbouring points,
    so that terrain comes out in blocky steps. Fetches since then record points_per_request."""
    path = gis / "sources.json"
    sources = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    t = sources.get("terrain")
    return tr("site.terrain_stale") if t and "points_per_request" not in t else None


def _green_m2(green: dict[str, Any], area: tuple[float, float, float, float]) -> dict[str, float]:
    """The area of each level of greenery inside the site, in square metres."""
    from shapely.geometry import box

    inside = box(*area)
    return {level: round(road_shapes.polygons_shape(polys).intersection(inside).area)
            for level, polys in green.items()}


def _load(gis: Path) -> tuple[dict[str, Any], SiteInput]:
    def read(name: str, default: Any) -> Any:
        path = gis / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    site = json.loads((gis / "site.json").read_text(encoding="utf-8"))
    geo.use_site(site.get("crs", "EPSG:2180"))
    t = np.load(gis / "terrain.npz")
    parcel = json.loads((gis / "parcel.json").read_text(encoding="utf-8"))
    crowns = None
    if (gis / "trees.npz").is_file():
        with np.load(gis / "trees.npz") as z:
            crowns = {k: z[k] for k in z.files}
    return site, SiteInput(
        bbox=tuple(site["bbox"]),
        es=t["es"].astype(np.float64), ns=t["ns"].astype(np.float64), heights=t["heights"].astype(np.float64),
        buildings=json.loads((gis / "buildings.json").read_text(encoding="utf-8")),
        roads=json.loads((gis / "roads.json").read_text(encoding="utf-8")),
        parcels=parcel["polygons"] if parcel else [],
        land_parcels=read("parcels.json", []),
        street_land=read("street_land.json", None),
        greenery=read("greenery.json", None),
        cover=read("osm.json", None),
        trees=read("trees.json", []),
        tree_crowns=crowns,
        slopes=read("slopes.json", []),
        deck_heights=read("deck_heights.json", []),
        lanes=read("lanes.json", None),
        surface=(dict(np.load(gis / SURFACE_FILE)) if (gis / SURFACE_FILE).is_file() else None),
    )


STL_WELD_MM = 1e-4  # a tenth of a micrometre: far below what any printer resolves
UNKISS_MM = 1e-3  # a micrometre: well above 32-bit rounding on a model under a metre, far below a printer


def stl_ready(man: Any) -> tuple[Any, int]:
    """A tile as its STL file will hold it, and how many bodies without volume were left out.

    STL keeps 32-bit floats. Rounded to them, vertices a few nanometres apart merge when the file is read, and a
    sliver of a roof or of the ground can become a pair of coincident, opposite triangles: a body with two faces
    and no volume. Slicers skip it, but check_printability counted each as a floating body (20 of 81 tiles of one
    grid had 1-11). So the mesh is rounded and merged here the way reading the file does, and bodies with less
    volume than EMPTY_BODY_MM3 are left out.

    Before that, edges shorter than STL_WELD_MM collapse: where a pier meets a deck's underside, or a cut runs
    by a vertex, the solid can hold distinct vertices at one spot, which the file would join into an open edge.
    A triangle that rounding still leaves with two vertices on one spot goes: that is the same collapse.

    Where two surfaces of the solid touch along an edge (a tree's cone grazing the ground, say), the solid keeps
    a vertex for each; the file would join them into an edge of four faces, and the tile would not be
    watertight. Such vertices are drawn apart along their own faces, by UNKISS_MM.
    """
    import trimesh

    tm = prep.manifold_to_trimesh(mfx.simplify(man, STL_WELD_MM))
    vertices = _unkissed(tm.vertices, tm.faces)
    tm = trimesh.Trimesh(vertices=vertices.astype(np.float32).astype(np.float64), faces=tm.faces, process=True)
    f = tm.faces
    collapsed = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    if collapsed.any():
        tm.update_faces(~collapsed)
        tm.remove_unreferenced_vertices()
    return without_membranes(tm)


def _unkissed(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The vertices, with those that share a spot (in 32-bit floats) with another moved UNKISS_MM towards the
    middle of their own faces."""
    v32 = vertices.astype(np.float32)
    _, inverse, counts = np.unique(v32, axis=0, return_inverse=True, return_counts=True)
    shared = np.flatnonzero(counts[inverse.ravel()] > 1)
    if not len(shared):
        return vertices
    centre = vertices[faces].mean(axis=1)
    pull = np.zeros_like(vertices)
    np.add.at(pull, faces.ravel(), np.repeat(centre, 3, axis=0))
    uses = np.bincount(faces.ravel(), minlength=len(vertices))[:, None]
    out = vertices.copy()
    step = pull[shared] / np.maximum(uses[shared], 1) - vertices[shared]
    length = np.linalg.norm(step, axis=1, keepdims=True)
    out[shared] += np.where(length > 0, step / np.maximum(length, 1e-12) * UNKISS_MM, 0.0)
    return out


def without_membranes(mesh: Any) -> tuple[Any, int]:
    """The mesh without bodies (pieces joined by shared edges) that hold less volume than EMPTY_BODY_MM3, and
    without closed pockets smaller than SMALL_VOID_MM3."""
    import trimesh

    if not len(mesh.faces):
        return mesh, 0
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    tri = mesh.triangles
    signed = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    volume = np.bincount(labels, weights=signed)
    empty = (np.abs(volume) < EMPTY_BODY_MM3) | ((volume < 0) & (volume > -SMALL_VOID_MM3))
    if not empty.any() or empty.all():
        return mesh, 0
    mesh.update_faces(~empty[labels])
    mesh.remove_unreferenced_vertices()
    return mesh, int(empty.sum())


def _print_note_for_placed(gis: Path) -> str | None:
    """A placed model goes into the CAD and the presentation files, not into the printed site: the raw export is
    not printable until prepare_model has been over it, and joining prepared parts to a site plinth is its own
    step. Say so rather than letting the user assume the print holds their building."""
    from . import project as placing

    return tr("place.not_printed") if (gis / placing.PLACEMENT_FILE).is_file() else None


def build_site(job_id: str, scale: int, printer_profile_id: str | None = None, terrain: str = "flat",
               contour_interval_m: float | None = None, vertical_exaggeration: float = 1.0,
               buildings: bool = True, roads: str = "streets", mark_parcel: bool = True,
               base_mm: float = 3.0, bridges: bool = True, trees: bool = True, greenery: bool = True,
               datum_h: float | None = None, assets: bool = True) -> ToolOutput:
    scale = check_scale(scale, MIN_SITE_SCALE, MAX_SITE_SCALE)
    if terrain not in TERRAIN_PRESETS:
        raise ArchiError(f"terrain must be one of {', '.join(TERRAIN_PRESETS)}, not '{terrain}'.")
    if roads not in ROAD_MODES:
        raise ArchiError(f"roads must be one of {', '.join(ROAD_MODES)}, not '{roads}'.")
    if not 1.0 <= vertical_exaggeration <= 3.0:
        raise ArchiError("vertical_exaggeration must be between 1.0 and 3.0.")
    if not 1.0 <= base_mm <= 20.0:
        raise ArchiError("base_mm must be between 1 and 20 mm; a site model always needs a base.")
    if datum_h is not None and terrain in ("contour", "minimal") and not contour_interval_m:
        raise ArchiError("With datum_h, give contour_interval_m too, the same in every job of the grid, so their "
                         "contour levels line up.")
    prof = printer_profile(printer_profile_id)
    gis = _gis(job_id)
    site_meta, site = _load(gis)
    # fetch_site_data reports min_h to the centimetre: a datum rounded up from it is still the lowest ground
    if datum_h is not None and datum_h > float(site.heights.min()) + 0.01:
        raise ArchiError(f"datum_h {datum_h:.2f} m is above this site's lowest ground, "
                         f"{float(site.heights.min()):.2f} m. Use the lowest terrain min_h of all jobs in the grid.")
    width_m, height_m = site_meta["size_m"]
    limits = env_limits()
    n_tiles = _tiles_at(width_m, height_m, scale, prof["bed_mm"])
    if n_tiles > limits.max_tiles:
        largest = _largest_scale_with(width_m, height_m, prof["bed_mm"], limits.max_tiles)
        raise ArchiError(f"At 1:{scale} this {width_m:.0f} x {height_m:.0f} m site needs {n_tiles} tiles on "
                         f"{prof['name']}; Archi builds up to {limits.max_tiles} (ARCHI_MAX_TILES). "
                         + (f"Use 1:{largest} or a larger denominator, or a smaller area." if largest
                            else "Fetch a smaller area."))
    dl = Deadline(limits.max_seconds, "build_site",
                  "Use a smaller area or a smaller scale (a larger denominator), or raise ARCHI_MAX_SECONDS.")
    opts = SiteOptions(scale=scale, terrain=terrain, contour_interval_m=contour_interval_m,
                       vertical_exaggeration=vertical_exaggeration, buildings=buildings, roads=roads,
                       bridges=bridges, mark_parcel=mark_parcel, base_mm=base_mm, trees=trees, greenery=greenery,
                       min_wall_mm=float(prof["min_wall_mm"]), target_wall_mm=float(prof["target_wall_mm"]),
                       min_gap_mm=float(prof["min_gap_mm"]),
                       tile_mm=(prof["bed_mm"][0] - 2 * BED_MARGIN_MM, prof["bed_mm"][1] - 2 * BED_MARGIN_MM),
                       datum_h=datum_h, assets=read_assets(gis) if assets else [])
    solid, frame, info, counts, edges = build_site_solid(site, opts, dl, limits.max_triangles)

    out = job_dir(job_id) / PREP_DIR
    out.mkdir(parents=True, exist_ok=True)
    prep._clear_outputs(out)
    bed = tuple(prof["bed_mm"])
    stale = terrain_stale(gis)
    issues = ([stale] if stale else []) + list(info.notes)
    pieces = tiles(solid, edges, dl)
    if len(pieces) > 1:
        issues.append(tr("site.tiles", n=len(pieces)))
    parts = []
    counts["membranes_removed"] = 0
    for i, (name, man) in enumerate(pieces, start=1):
        dl.check()
        tm, membranes = stl_ready(man)
        counts["membranes_removed"] += membranes
        part_name = f"part-{i:02d}-{name}"
        path = out / f"{part_name}.stl"
        tm.export(path)
        size = (tm.bounds[1] - tm.bounds[0]).tolist()
        fit = fit_on_bed(tm.vertices[:, :2], size[2], bed, BED_MARGIN_MM)
        parts.append({"name": part_name, "file": path.name, "storeys": ["site"],
                      "size_mm": [round(v, 1) for v in size], "triangles": int(len(tm.faces)),
                      "volume_cm3": round(float(man.volume()) / 1000.0, 2), "bodies": len(man.decompose()),
                      "z_offset_mm": 0.0, "fits_bed": bool(fit["fits"]), "bed_rotation_deg": fit["rotation_deg"]})
        if not fit["fits"]:
            issues.append(tr("site.too_tall", name=part_name, z=float(size[2]), bz=bed[2]))
    if counts.get("thin_removed_mm2", 0) > 0.5:
        issues.append(tr("site.thin_trimmed", min=float(prof["min_wall_mm"]), area=float(counts["thin_removed_mm2"])))
    if counts.get("gaps_filled_mm2", 0) > 0.5:
        issues.append(tr("site.gaps_filled", gap=float(prof["min_gap_mm"]), area=float(counts["gaps_filled_mm2"])))
    if counts["buildings_skipped"]:
        issues.append(tr("site.buildings_skipped", n=counts["buildings_skipped"], scale=scale))
    if counts["bridges"]:
        issues.append(tr("site.bridges", n=counts["bridges"]))
    if counts["bridge_piers"]:
        issues.append(tr("site.bridge_piers", n=counts["bridge_piers"], span=MAX_SPAN_MM))
    if counts.get("bridges_estimated"):
        issues.append(tr("site.bridges_estimated", n=counts["bridges_estimated"]))
    detailed = sum(1 for b in _read_bridges(_bridge_file(job_id, False)).values()
                   if b.get("type", "beam") != "beam" and b.get("details", True))
    if detailed and bridges:
        issues.append(tr("site.bridges_plain", n=detailed))
    if trees and counts.get("trees_skipped"):
        issues.append(tr("site.trees_skipped", n=counts["trees_skipped"], scale=scale))
    if trees and not site.trees and "trees" not in site_meta.get("layers", []):
        issues.append(tr("site.trees_not_fetched"))
    issues += site_meta.get("warnings", [])
    if (placed_note := _print_note_for_placed(gis)):
        issues.append(placed_note)
    sources = json.loads((gis / "sources.json").read_text(encoding="utf-8"))

    options = {"scale": scale, "printer_profile": prof["id"], "terrain": terrain,
               "contour_interval_m": contour_interval_m, "vertical_exaggeration": vertical_exaggeration,
               "buildings": buildings, "roads": roads, "bridges": bridges, "trees": trees, "greenery": greenery,
               "mark_parcel": mark_parcel, "base_mm": base_mm, "datum_h": datum_h, "assets": assets}
    manifest = {
        "kind": "site",
        "job_id": job_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scale": scale,
        "printer_profile": prof,
        "options": options,
        "mm_per_m": frame.k,
        "origin_m": [frame.E0, frame.N0, frame.h_min],
        "site": {"label": site_meta["label"], "bbox": site_meta["bbox"], "size_m": site_meta["size_m"],
                 "crs": site_meta["crs"], "height_datum": site_meta["height_datum"],
                 "terrain": info.__dict__, "counts": counts, "sources": sources},
        "parts": parts,
        "issues": issues,
    }
    prep.write_json(out / "manifest.json", manifest)
    report = write_report(out)
    data = {
        "job_id": job_id,
        "parts": [{"name": p["name"], "path": _rel(out / p["file"]), "size_mm": p["size_mm"],
                   "fits_bed": p["fits_bed"]} for p in parts],
        "terrain": {k: v for k, v in info.__dict__.items() if k != "notes"},
        "buildings": counts["buildings"],
        "roads": counts["roads"],
        "bridges": counts["bridges"],
        "trees": counts["trees"],
        "assets": counts["assets"],
        "sidewalks_m2": counts["sidewalks_m2"],
        "green_m2": counts["green_m2"],
        "parcel_marked": counts["parcel_marked"],
        "issues": issues,
        "report_path": _rel(report),
    }
    step = tr("site.step", step=float(info.step_mm), interval=float(info.interval_m)) if info.step_mm else ""
    summary = tr("site.summary", job=job_id, scale=scale, parts=tr("n.parts", n=len(parts)), n_parts=len(parts),
                terrain=tr(f"terrain.{terrain}"), step=step, buildings=tr("n.buildings", n=counts["buildings"]),
                n_buildings=counts["buildings"], roads=tr("n.roads", n=counts["roads"]), n_roads=counts["roads"])
    if counts["trees"]:
        summary += tr("site.trees_placed", n=counts["trees"])
    if counts["assets"]:
        summary += tr("site.assets_placed", n=counts["assets"])
    return ToolOutput(data, summary, job_id=job_id)


# ----------------------------------------------------------------------------- export for design software

# ----------------------------------------------------------------------------- the architect's own model


OVERLAP_SHARE = 0.2  # an existing building covered this much by the footprint is probably the one being replaced


def place_model_on_site(job_id: str, path: str | None = None, at: list[float] | None = None,
                        rotation: float | None = None, zero_height: float | None = None,
                        name: str | None = None) -> ToolOutput:
    """Put the architect's own IFC on a fetched site, and report how it meets the ground.

    Writes the placement into the job; the exports read it. The source model is never changed.
    """
    import shapely
    from shapely.geometry import Polygon

    from . import project as placing

    limits = env_limits()
    gis = _gis(job_id)
    site_meta, site = _load(gis)
    exports = find_exports()
    if path is None and not exports:
        raise ArchiError(tr("place.no_export", inbox=str(jobs_dir() / "inbox")))
    src = require_ifc(str(exports[0]) if path is None else path, limits.max_ifc_mb)
    model = load_model(src, limits, Deadline(limits.max_seconds, "place_model_on_site"))
    if not model.elements:
        raise ArchiError(tr("place.no_geometry", file=src.name))

    own, note = placing.survey_point(src)
    issues = [note] if note else []
    turn = float(rotation) if rotation is not None else (own.rotation_deg if own else 0.0)
    matrix = placing.rotation(turn)
    outlines = placing.element_outlines(model.elements)

    if at is not None:
        if len(at) != 2:
            raise ArchiError(f"at takes [easting, northing] in {geo.site_crs()}.")
        target, source, anchor = (float(at[0]), float(at[1])), "given", "footprint_centre"
    elif own is not None:
        target, source, anchor = (own.easting, own.northing), "survey_point", "model_origin"
    else:
        if not site.parcels:
            raise ArchiError(tr("place.no_plot"))
        plot = shapely.union_all([Polygon(ring) for poly in site.parcels for ring in poly[:1]])
        target, source, anchor = (plot.centroid.x, plot.centroid.y), "parcel_centre", "footprint_centre"

    if anchor == "model_origin":
        shift = np.array(target, dtype=float)
    else:  # put the plan outline's middle on the point
        middle = placing.footprint(outlines, matrix, np.zeros(2)).centroid
        shift = np.array(target, dtype=float) - np.array([middle.x, middle.y])
    shape = placing.footprint(outlines, matrix, shift)

    cell = float(abs(site.es[1] - site.es[0])) if len(site.es) > 1 else 1.0
    ground = placing.ground_under(shape, site.es, site.ns, site.heights)
    lo, hi = model.bounds()
    base_z = float(lo[2])
    if zero_height is not None:
        dz, height_source = float(zero_height), "given"
    elif own is not None:
        dz, height_source = own.zero_height, "survey_point"
    elif len(ground):
        dz, height_source = float(np.median(ground)) - base_z, "ground_median"
    else:
        raise ArchiError(tr("place.outside_area", label=site_meta["label"]))

    vertices, faces = placing.place_mesh(model.elements, matrix, shift, dz)
    base_h, top_h = float(vertices[:, 2].min()), float(vertices[:, 2].max())
    works = placing.earthworks(ground, base_h, cell * cell)

    e0, n0, e1, n1 = site.bbox
    f0, g0, f1, g1 = shape.bounds
    if f0 < e0 or g0 < n0 or f1 > e1 or g1 > n1:
        issues.append(tr("place.past_area"))
    on_plot = 0.0
    if site.parcels:
        plot = shapely.union_all([Polygon(ring) for poly in site.parcels for ring in poly[:1]])
        on_plot = round(shape.intersection(plot).area / shape.area, 3) if shape.area else 0.0
        if on_plot < 0.999:
            issues.append(tr("place.off_plot", share=round(100 * on_plot)))
    covered = []
    for b in site.buildings:
        rings = b.get("footprint") or []
        if len(rings) < 3:
            continue
        other = shapely.make_valid(Polygon(rings))
        if not other.is_valid or other.area <= 0 or not other.intersects(shape):
            continue
        share = other.intersection(shape).area / other.area
        if share >= OVERLAP_SHARE:
            covered.append({"id": str(b.get("id", "")), "covered": round(share, 2)})
    if covered:
        issues.append(tr("place.covers_buildings", n=len(covered),
                         list=", ".join(c["id"] for c in covered[:5] if c["id"])))

    placement = placing.Placement(easting=float(shift[0]) if anchor == "model_origin" else float(target[0]),
                                 northing=float(shift[1]) if anchor == "model_origin" else float(target[1]),
                                 rotation_deg=round(turn, 4), zero_height=round(dz, 3), source=source,
                                 height_source=height_source, anchor=anchor,
                                 name=name or src.stem)
    placing.write(gis, placement, vertices, faces, shape, src,
                  {"base_h": round(base_h, 3), "top_h": round(top_h, 3),
                   "footprint_m2": round(shape.area, 1), "earthworks": works,
                   "on_plot_share": on_plot, "covers_buildings": covered,
                   "elements": len(model.elements), "triangles": int(len(faces))})

    data = {"job_id": job_id, "model": src.name, "name": placement.name,
            "placed_at": [round(placement.easting, 2), round(placement.northing, 2)],
            "placed_from": source, "rotation_deg": placement.rotation_deg,
            "zero_height_m": placement.zero_height, "height_from": height_source,
            "footprint_m2": round(shape.area, 1), "height_above_ground_m": round(top_h - works["ground_median_m"], 2),
            "base_height_m": round(base_h, 2), **works, "on_plot_share": on_plot,
            "covers_buildings": covered, "placement_file": _rel(gis / placing.PLACEMENT_FILE), "issues": issues}
    summary = tr("place.summary", name=placement.name, label=site_meta["label"],
                 e=round(placement.easting), n=round(placement.northing), turn=round(turn, 1),
                 area=round(shape.area), height=round(top_h - works["ground_median_m"], 1),
                 ground=works["ground_median_m"], cut=works["cut_m3"], fill=works["fill_m3"],
                 placed=tr(f"place.from.{source}"), heights=tr(f"place.height.{height_source}"))
    for issue in issues:
        summary += " " + issue
    return ToolOutput(data, summary)


ASSETS_FILE = "assets.json"


def read_assets(gis: Path) -> list[dict[str, Any]]:
    """The library assets placed on this site, or none. Edit or delete the file freely."""
    path = gis / ASSETS_FILE
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("instances", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ArchiError(f"{path} must hold a list of instances under \"instances\".")
    return items


def place_assets(job_id: str, asset: str, at: list[list[float]], category: str | None = None,
                 rotation: float | list[float] | None = None, replace: bool = False) -> ToolOutput:
    """Put copies of a library asset on a site: entourage, at its real size, standing on the ground.

    The geometry is not copied into the job; each instance is a line in 00-gis/assets.json that the exports
    instance when they write.
    """
    from .. import assets as library

    gis = _gis(job_id)
    site_meta, site = _load(gis)
    entry = library.get(asset, category)
    points = [[float(p[0]), float(p[1])] for p in at if len(p) == 2]
    if not points:
        raise ArchiError(f"at takes a list of [easting, northing] points in {geo.site_crs()}.")
    turns = rotation if isinstance(rotation, list) else [float(rotation or 0.0)] * len(points)
    if len(turns) != len(points):
        raise ArchiError(f"rotation as a list needs one angle per point: {len(points)} points, {len(turns)} angles.")
    e0, n0, e1, n1 = site.bbox
    outside = [p for p in points if not (e0 <= p[0] <= e1 and n0 <= p[1] <= n1)]
    kept = [p for p in points if p not in outside]
    if not kept:
        raise ArchiError(tr("asset.all_outside", label=site_meta["label"]))
    instances = [] if replace else read_assets(gis)
    instances += [{"asset": entry["id"], "category": entry["category"], "at": p, "rotation": round(float(t), 3)}
                  for p, t in zip(kept, turns)]
    (gis / ASSETS_FILE).write_text(json.dumps({
        "note": "Library assets on this site, instanced by the exports. Edit or delete freely; the library "
                "itself is never changed. 'z' on an instance overrides the ground height.",
        "instances": instances}, indent=2, ensure_ascii=False), encoding="utf-8")
    issues = [tr("asset.outside_area", n=len(outside))] if outside else []
    data = {"job_id": job_id, "asset": entry["id"], "category": entry["category"], "placed": len(kept),
            "total": len(instances), "file": _rel(gis / ASSETS_FILE), "issues": issues}
    summary = tr("asset.placed", n=len(kept), name=entry["name"], label=site_meta["label"], total=len(instances))
    for issue in issues:
        summary += " " + issue
    return ToolOutput(data, summary)


CAD_DIR = "cad"


PARTS_FILE = "parts.json"  # in a job joined from others: which
BRIDGES_FILE = "bridges.json"  # in 00-gis, or in a joined job's folder: one entry per bridge (site/bridge_parts.py)


def _bridge_file(job_id: str, joined: bool) -> Path:
    return job_dir(job_id) / (BRIDGES_FILE if joined else f"{GIS_DIR}/{BRIDGES_FILE}")


def _read_bridges(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("bridges", {})
    except (ValueError, AttributeError) as exc:
        raise ArchiError(f"{path.name} is not valid JSON ({exc}). Fix it, or delete it to start from defaults.") from exc


def _joined(job_ids: list[str]) -> tuple[str, str, SiteInput, dict[str, Any], list[str]]:
    """The jobs joined into one site, in a job of its own that records its parts (site/join.py): its id, label,
    site, sources and the issues joining raised."""
    from . import join

    metas, sites, sources, issues = [], [], [], []
    for jid in job_ids:
        gis = _gis(jid)
        meta, site = _load(gis)
        if metas and meta.get("crs") != metas[0].get("crs"):
            raise ArchiError("Sites in Poland and in Lombardy are in different grids and cannot be joined.")
        metas.append(meta)
        sites.append(site)
        sources.append(json.loads((gis / "sources.json").read_text(encoding="utf-8")))
        stale = terrain_stale(gis)
        if stale:
            issues.append(f"{jid}: {stale}")
    site, resampled = join.join_sites(sites)
    if resampled:
        issues.append(tr("export_site.resampled", jobs=", ".join(job_ids[i] for i in resampled),
                         res=float(site.es[1] - site.es[0])))
    label = tr("export_site.joined_label", label=metas[0]["label"], n=len(job_ids) - 1)
    digest = hashlib.sha256(json.dumps(sorted(job_ids)).encode()).hexdigest()[:8]
    joined_id = f"site-{_slug(metas[0]['label']) or 'area'}-joined-{digest}"
    folder = jobs_dir() / joined_id
    folder.mkdir(exist_ok=True)
    (folder / PARTS_FILE).write_text(json.dumps({"parts": job_ids, "label": label, "bbox": list(site.bbox),
                                                 "written": services.stamp()}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    return joined_id, label, site, join.join_sources(sources), issues


def _mark_landmarks(job_id: str, found: list[dict[str, Any]]) -> None:
    """landmark: true, the reason and how the shape was made, on the buildings of 00-gis/buildings.json."""
    path = _gis(job_id) / "buildings.json"
    if not path.is_file():
        return
    by_id = {x["id"]: x for x in found}
    data = json.loads(path.read_text(encoding="utf-8"))
    for b in data:
        b.pop("landmark", None)
        if b["id"] in by_id:
            x = by_id[b["id"]]
            b.update(landmark=True, landmark_reason=x["reason"], landmark_shape=x["shape_source"],
                     landmark_height_check_m=x["height_check_m"])
    path.write_text(json.dumps(data), encoding="utf-8")


def _orthophoto(job_id: str, joined: bool) -> dict[str, Any]:
    """The orthophoto fetched with the job (layers=["orthophoto"]): its file, bbox, pixel size and year."""
    if joined:
        raise ArchiError(tr("export_site.texture_joined"))
    gis = _gis(job_id)
    if not (gis / ORTHOPHOTO_INFO).is_file() or not (gis / ORTHOPHOTO_FILE).is_file():
        raise ArchiError(tr("export_site.texture_missing"))
    info = json.loads((gis / ORTHOPHOTO_INFO).read_text(encoding="utf-8"))
    return {**info, "path": gis / ORTHOPHOTO_FILE}


def export_site_model(job_id: str | None = None, formats: list[str] | None = None, crs: str | None = None,
                      origin: list[float] | None = None, zero_height: float = 0.0,
                      clip: list[list[float]] | None = None, job_ids: list[str] | None = None,
                      texture: bool = False, landmarks: dict[str, list[str]] | None = None) -> ToolOutput:
    from . import cad

    options = {k: [str(i) for i in (landmarks or {}).get(k, [])] for k in ("add", "leave_out", "shell")}
    unknown = set(landmarks or {}) - set(options)
    if unknown:
        raise ArchiError(f"landmarks takes add, leave_out and shell (lists of GUGiK building ids), not {', '.join(sorted(unknown))}.")

    parts = list(dict.fromkeys(job_ids or []))
    if job_id and not parts and (jobs_dir() / job_id / PARTS_FILE).is_file():  # a joined job: join it again
        job_dir(job_id)
        parts = json.loads((jobs_dir() / job_id / PARTS_FILE).read_text(encoding="utf-8"))["parts"]
    if job_id and parts and job_id not in parts and not (jobs_dir() / job_id / PARTS_FILE).is_file():
        parts.insert(0, job_id)
    # the frame is checked against the site's grid before anything is loaded
    first = (parts[0] if parts else job_id)
    if first:
        site_file = _gis(first) / "site.json"
        if site_file.is_file():
            geo.use_site(json.loads(site_file.read_text(encoding="utf-8")).get("crs", "EPSG:2180"))
    frame = cad.OutputFrame(crs, origin, zero_height, clip)
    if len(parts) == 1:
        job_id, parts = parts[0], []
    if not job_id and not parts:
        raise ArchiError("Give job_id, or job_ids for jobs of a grid to join.")
    if parts:
        job_id, label, site, sources, issues = _joined(parts)
    else:
        gis = _gis(job_id)
        site_meta, site = _load(gis)
        label = site_meta["label"]
        sources = json.loads((gis / "sources.json").read_text(encoding="utf-8"))
        stale = terrain_stale(gis)
        issues = [stale] if stale else []
    out = job_dir(job_id) / CAD_DIR
    joined = bool(parts) or (jobs_dir() / job_id / PARTS_FILE).is_file()
    stored = {}
    for part in (parts if parts else []):  # a grid's jobs may each hold edited bridges; the joined job's own win
        stored.update(_read_bridges(_bridge_file(part, False)))
    stored.update(_read_bridges(_bridge_file(job_id, joined)))
    if any(bridge_parts.deck_shapes.is_bridge(r) for r in site.roads):
        sources = {**sources, "bridge_details": services.SOURCES["bridge_details"]}
    ortho = None
    if texture:
        ortho = _orthophoto(job_id, joined)
        sources = {**sources, "orthophoto": services.SOURCES["orthophoto"]}
    if site.surface is None and (options["add"] or options["shell"]):
        raise ArchiError(tr("export_site.landmarks_need_surface"))
    if site.surface is not None:
        sources = {**sources, "surface": sources.get("surface", services.SOURCES["surface"])}
    from . import project as placing

    placed = None if joined else placing.read(_gis(job_id))  # a joined grid has no single model on it
    instances = [] if joined else read_assets(_gis(job_id))
    result = cad.export(site, out, label, list(formats or cad.DEFAULT_FORMATS), sources, frame, stored, ortho,
                        options if site.surface is not None else None, placed, instances)
    if result["landmarks"] and not joined:
        _mark_landmarks(job_id, result["landmarks"])
    if result["buildings_not_in_scan"]:
        issues.append(tr("export_site.not_in_scan", n=len(result["buildings_not_in_scan"]),
                         list=", ".join(result["buildings_not_in_scan"][:5])))
    found = result.pop("bridge_params")
    if found:  # new bridges with defaults added, edited entries kept as they are
        path = _bridge_file(job_id, joined)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"note": "One entry per bridge; edit freely. Parameters listed under 'guessed' "
                                            "are defaults: correct them from the orthophoto or photos, then delete "
                                            "the name from 'guessed'. Types: " + ", ".join(bridge_parts.TYPES),
                                    "bridges": found}, indent=2, ensure_ascii=False), encoding="utf-8")
        result["bridges_file"] = _rel(path)
        guessed = sum(1 for b in found.values() if b.get("guessed"))
        if guessed:
            issues.append(tr("export_site.bridges_guessed", n=guessed))
    fetched = result.pop("fetched_resolution_m")
    if result["clip_past_area"]:
        issues.insert(0, tr("export_site.clip_past"))
    if result["terrain_resolution_m"] > fetched + 1e-9:
        issues.append(tr("export_site.coarser", res=float(result["terrain_resolution_m"]), fetched=float(fetched),
                         n=env_limits().max_terrain_points))
    data = {"job_id": job_id, "folder": _rel(out), "paths": [_rel(out / name) for name in result.pop("files")],
            **result, "parts": parts, "issues": issues}
    e0, n0 = result["origin"]
    summary = tr("export_site.summary", label=label, out=str(out),
                buildings=tr("n.buildings", n=result["buildings"]), n_buildings=result["buildings"],
                res=float(result["terrain_resolution_m"]), e=cad._number(e0), n=cad._number(n0), crs=result["crs"])
    if result["zero_height"]:
        summary += tr("export_site.zero", h=float(result["zero_height"]))
    if result["clipped"]:
        summary += tr("export_site.clipped")
    if result["trees"]:
        summary += tr("export_site.trees", n=result["trees"])
    # what the numbers rest on, in one line: the architect has to know what is measured and what is guessed
    summary += tr("export_site.honest", terrain=sources.get("terrain", {}).get("source", "?"),
                  guessed=result["buildings_guessed_height"], buildings=result["buildings"],
                  year=(result.get("texture") or {}).get("year", 0))
    for issue in issues:
        summary += " " + issue
    return ToolOutput(data, summary, job_id=job_id)
