"""archi: a local stdio MCP server.

Builds the surroundings of a project from open data, reads exported IFC models, and writes CAD exports, maps
and printable parts into ARCHI_HOME/<job_id>/. Never edits the source and never talks to the printer.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from typing import Annotated, Any, Callable, Literal

import anyio
from anyio.lowlevel import RunVar
from mcp.server import MCPServer
from mcp.server.apps import client_supports_apps
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import BaseModel, Field

from . import __version__, config, core, i18n, worker
from .ui import viewer
from .config import ArchiError
from .jobs import append_log

INSTRUCTIONS = """\
An architect's helper: the surroundings of a project, models from what the architect has, and output as CAD,
maps or a print.
Sites in Poland (GUGiK data) or Lombardy, Italy (give region="lombardy" with an address), the main use:
fetch_site_data -> (place_model_on_site, when the architect has a model of their own; the user confirms the
placement) -> export_site_model for their software (IFC, DXF, OBJ, 3dm and site.glb for Blender, Twinmotion and
Enscape), or make_site_map for a map to scale (site plan with parcels, zoning pages) as PDF and PNG, or
build_site for a printable model.
Buildings from Archicad or Revit (IFC): inspect_model -> plan_print -> (user approves scale and fixes) ->
prepare_model -> check_printability and render_preview -> (user approves) -> export_job.
A site print: fetch_site_data -> (user picks scale and terrain) -> build_site -> render_preview and
check_printability -> (user approves) -> export_job.
A project ties them together: open_project finds the one the architect names (its site job, model, limits and
notes) or starts one, and update_project records each milestone, so a new session needs no path; archi://projects
lists them. Reusable objects an architect puts on a site live in archi://assets (add_asset, place_assets).
Files live in ARCHI_HOME/<job_id>/. Source exports are never changed. fetch_site_data is the only tool
that goes online. Printer profiles: resource archi://printers; the user's own printer is marked "default": true.
Any scale from 1:20 to 1:5000 works (sites 1:100 to 1:5000); plan_print without a scale picks the largest that fits
the bed, and target_mm picks the scale for a size. Preset defaults: archi://scales.
Where the host shows MCP Apps, the results of build_site, prepare_model, check_printability, render_preview,
make_site_map and export_job also open the Archi viewer for the user (3D model, thickness colours, images, map
pages, plates on their beds); still report the result in words.
Summaries, issues, reports and previews are in the user's language setting (archi://settings); talk to the user in
their own language whatever it is, and translate tool text when the setting has no checked translation."""

mcp = MCPServer(name="archi", title="Archi", version=__version__, instructions=INSTRUCTIONS,
                extensions=[viewer.apps])
mcp.middleware.append(viewer.hide_app_tools)
SHOWN = viewer.LINK  # results the Archi viewer shows in the chat, where the host supports MCP Apps
VIEWED = {"build_site", "prepare_model", "check_printability", "render_preview", "make_site_map", "export_job"}

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
WRITES_NEW = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

# ----------------------------------------------------------------------------- output models


class StoreyInfo(BaseModel):
    name: str
    guid: str
    elevation_m: float
    elements: int


class InspectOut(BaseModel):
    found: bool
    jobs_dir: str | None = None
    inbox: str | None = None
    path: str | None = None
    job_id: str | None = None
    file_mb: float | None = None
    ifc_schema: str | None = None
    length_unit_m: float | None = None
    storeys: list[StoreyInfo] = []
    elements_without_storey: int = 0
    counts_by_class: dict[str, int] = {}
    size_m: list[float] = []
    triangles: int = 0
    no_geometry: list[str] = []
    other_exports: list[str] = []


class PlannedPart(BaseModel):
    name: str
    storeys: list[str]
    size_mm: list[float]
    fits_bed: bool
    rotation_deg: float


class ThinElement(BaseModel):
    guid: str
    name: str
    ifc_class: str
    storey: str
    thickness_m: float
    model_mm: float
    source: str = Field(description="Where the thickness came from: material layers, quantities or geometry")
    reason: Literal["thin", "tiny"]
    fix: str


class ThinClass(BaseModel):
    count: int
    min_model_mm: float


class NarrowOpening(BaseModel):
    guid: str
    host: str
    width_m: float
    model_mm: float


class ScaleSummary(BaseModel):
    thin_elements: int
    size_mm: list[float]
    fits_bed: bool


class ScaleChoice(BaseModel):
    scale: int
    how: str = Field(description="given, longest side <n> mm, or largest that fits the bed")
    defaults_from: str = Field(description="The preset (1:100, 1:200 or 1:500) whose defaults fill left-out options")
    standard_scale: int | None = Field(description="Nearest standard scale no bigger than this one")
    largest_scale_on_bed: int | None = Field(description="Biggest model where every part fits the bed")
    largest_standard_scale_on_bed: int | None


class PlanOut(BaseModel):
    path: str
    scale: int
    printer_profile: str
    bed_mm: list[float]
    model_size_mm: list[float]
    options: dict[str, Any]
    parts: list[PlannedPart]
    plates_needed: int
    parts_too_big: list[str]
    thin_total: int
    thin_by_class: dict[str, ThinClass]
    thin_elements: list[ThinElement] = Field(description="The thinnest 100 elements")
    narrow_openings: list[NarrowOpening]
    dropped_by_class: dict[str, int]
    dropped_by_guid: int
    scale_choice: ScaleChoice
    other_scales: dict[str, ScaleSummary]
    issues: list[str]
    ready: bool = Field(description="True when every part fits the bed")


class PreparedPart(BaseModel):
    name: str
    path: str
    size_mm: list[float]
    fits_bed: bool


class PrepareOut(BaseModel):
    job_id: str
    parts: list[PreparedPart]
    issues: list[str]
    report_path: str
    thickened: int
    dropped_by_class: dict[str, int]
    source_unchanged: bool


class PartCheck(BaseModel):
    name: str
    status: Literal["pass", "warn", "fail"]
    watertight: bool
    is_volume: bool
    bodies: int
    floating_bodies: int
    min_thickness_mm: float | None
    thin_area_mm2: float
    below_target_area_mm2: float
    narrow_gap_area_mm2: float
    overhang_area_mm2: float
    faces_measured: int
    faces_total: int
    notes: list[str]


class CheckOut(BaseModel):
    job_id: str
    overall: Literal["pass", "warn", "fail"]
    parts: list[PartCheck]
    heatmap_path: str
    checked: str


class PreviewImage(BaseModel):
    view: str
    path: str
    width: int
    height: int


class PreviewOut(BaseModel):
    job_id: str
    images: list[PreviewImage]


class Plate(BaseModel):
    index: int
    file: str
    path: str
    parts: list[str]


class ExportOut(BaseModel):
    job_id: str
    plates: list[Plate]
    bed_mm: list[float]


# ----------------------------------------------------------------------------- shared wrapper


HEARTBEAT_S = 15.0  # Claude Code stops waiting after 30 minutes with neither a reply nor a progress update


def _shows_apps(ctx: Context | None) -> bool:
    try:
        return ctx is not None and client_supports_apps(ctx)
    except Exception:  # noqa: BLE001 - no context outside a request
        return False


KILL_GRACE_S = 10.0  # after a cancel, or past ARCHI_MAX_SECONDS, before a worker process is stopped outright
_PARALLEL: RunVar[anyio.CapacityLimiter] = RunVar("archi_parallel")


def _parallel() -> anyio.CapacityLimiter:
    """Calls running at once, ARCHI_MAX_PARALLEL (2): each big site or model build can take gigabytes."""
    try:
        return _PARALLEL.get()
    except LookupError:
        limiter = anyio.CapacityLimiter(config.env_limits().max_parallel)
        _PARALLEL.set(limiter)
        return limiter


async def _run(tool: str, args: dict[str, Any], fn: Callable[..., core.ToolOutput],
               model: type[BaseModel], ctx: Context | None = None) -> CallToolResult:
    """Run a tool in its own process (see worker.py), at most ARCHI_MAX_PARALLEL at once.

    While it waits or works, send a progress update every HEARTBEAT_S so the client keeps waiting. If the client
    cancels or gives up, the work stops at its next deadline check, and the process is stopped KILL_GRACE_S later if
    it is still running, as it is when it overruns ARCHI_MAX_SECONDS inside one long native step. A function that a
    process can't import by name (or ARCHI_WORKER=thread) runs in a thread of the server instead.
    """
    start = time.monotonic()
    log_job = args.get("job_id")
    limits = config.env_limits()
    isolated = limits.worker == "process" and worker.importable(fn)
    hard_limit = limits.max_seconds + KILL_GRACE_S
    overrun = (f"{tool} took longer than {limits.max_seconds:.0f} s and was stopped inside a step that can't be "
               "interrupted. Use a smaller area or scale, leave out buildings, or raise ARCHI_MAX_SECONDS.")
    cancel = threading.Event()
    done = anyio.Event()
    result: dict[str, Any] = {}
    state: dict[str, Any] = {"since": None, "child": None}

    def in_thread() -> core.ToolOutput:
        config.set_cancel_event(cancel)
        try:
            return fn(**args)
        finally:
            config.set_cancel_event(None)

    async def work() -> None:
        try:
            async with _parallel():
                state["since"] = time.monotonic()
                if isolated:
                    state["child"] = child = worker.Child(fn, args)
                    result["out"] = await anyio.to_thread.run_sync(child.result, abandon_on_cancel=True)
                else:
                    result["out"] = await anyio.to_thread.run_sync(in_thread, abandon_on_cancel=True)
        except Exception as exc:  # noqa: BLE001 - reported below
            result["exc"] = exc
        finally:
            done.set()

    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(work)
            while not done.is_set():
                with anyio.move_on_after(HEARTBEAT_S):
                    await done.wait()
                if done.is_set():
                    break
                now = time.monotonic()
                child = state["child"]
                if child is not None and now - state["since"] > hard_limit:
                    child.kill(overrun)  # the call then ends with this error
                if ctx is not None:
                    seconds = now - start
                    message = (f"{tool}: working, {now - state['since']:.0f} s" if state["since"] is not None
                               else f"{tool}: waiting for another call to finish, {seconds:.0f} s")
                    try:
                        await ctx.report_progress(seconds, message=message)
                    except Exception:  # noqa: BLE001 - a lost update must not stop the work
                        pass
    finally:
        cancel.set()  # stops a cancelled call at its next deadline check; harmless after a normal finish
        if state["child"] is not None:
            state["child"].stop(KILL_GRACE_S, f"{tool} was stopped because the call was cancelled.")
    exc = result.get("exc")
    if isinstance(exc, ArchiError):
        append_log(log_job, {"tool": tool, "args": args, "ok": False, "error": str(exc),
                             "seconds": round(time.monotonic() - start, 2)})
        raise ToolError(str(exc)) from exc
    if exc is not None:  # report, don't crash the server
        append_log(log_job, {"tool": tool, "args": args, "ok": False, "error": repr(exc),
                             "seconds": round(time.monotonic() - start, 2)})
        kind = exc.type_name if isinstance(exc, worker.WorkerError) else type(exc).__name__
        raise ToolError(f"{tool} failed unexpectedly ({kind}: {exc}). "
                        "This is a bug in Archi; the call is logged in the jobs folder.") from exc
    out = result["out"]
    structured = model.model_validate(out.data).model_dump(mode="json")
    append_log(out.job_id or log_job, {"tool": tool, "args": args, "ok": True, "summary": out.summary,
                                       "seconds": round(time.monotonic() - start, 2)})
    content: list[Any] = [TextContent(type="text", text=out.summary),
                          TextContent(type="text", text=json.dumps(structured, ensure_ascii=False))]
    for path in out.images:
        content.append(ImageContent(type="image", data=base64.b64encode(core.png_bytes(path)).decode("ascii"),
                                    mime_type="image/png"))
    meta = None
    if tool in VIEWED and _shows_apps(ctx):
        # the viewer can't call back in every host (the Claude desktop app routes no view calls to Claude Code's
        # servers), so what it shows comes with the result; _meta never reaches the model
        try:
            payload = await anyio.to_thread.run_sync(viewer.payload_for, tool, structured)
        except Exception as exc:  # noqa: BLE001 - the viewer must never break the tool
            payload = {"v": 1, "note": f"The viewer couldn't prepare this result ({type(exc).__name__}: {exc})."}
        if payload:
            meta = {viewer.META_KEY: payload}
    return CallToolResult(content=content, structured_content=structured, _meta=meta)


Profile = Annotated[str | None, Field(
    description="Printer profile id from archi://printers. Leave out for the user's printer (marked default)")]
SplitByStorey = Annotated[bool | None, Field(
    description="Cut into one part per storey so floors lift off. Default from archi://scales")]
DropClasses = Annotated[list[str] | None, Field(
    description="IFC classes to leave out, subclasses included. Default from archi://scales")]
DropGuids = Annotated[list[str] | None, Field(description="GlobalIds of single elements to leave out")]
Storeys = Annotated[list[str] | None, Field(description="Storey names or GlobalIds to print. Default: all")]
ThinPolicy = Annotated[Literal["thicken", "drop", "keep"] | None, Field(
    description="What to do with elements under the minimum wall: thicken (default), drop or keep")]
BaseMm = Annotated[float, Field(ge=0, le=20, description="Base plinth thickness in mm under the bottom part; 0 for none")]
JobId = Annotated[str, Field(description="Job id returned by prepare_model")]


# ----------------------------------------------------------------------------- tools


@mcp.tool(name="inspect_model", title="Inspect an exported model", annotations=READ_ONLY)
async def inspect_model(
    path: Annotated[str | None, Field(
        description="IFC file inside ARCHI_HOME. Leave out to use the newest export")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, InspectOut]:
    """Lists storeys, element counts by IFC class and the overall size in metres of an IFC export.
    With no path, finds the newest .ifc in the jobs folder; found=false means there is no export yet."""
    return await _run("inspect_model", {"path": path}, core.inspect_model, InspectOut, ctx)


@mcp.tool(name="plan_print", title="Plan a print", annotations=READ_ONLY)
async def plan_print(
    path: Annotated[str, Field(description="IFC file inside ARCHI_HOME")],
    scale: Annotated[int | None, Field(ge=config.MIN_SCALE, le=config.MAX_SCALE, description=(
        "Scale denominator, 20 to 5000: 200 means 1:200. Leave out, with target_mm also left out, to use the "
        "largest scale at which every part fits the bed"))] = None,
    printer_profile: Profile = None,
    split_by_storey: SplitByStorey = None,
    drop_classes: DropClasses = None,
    drop_guids: DropGuids = None,
    storeys: Storeys = None,
    thin_policy: ThinPolicy = None,
    base_mm: BaseMm = 3.0,
    target_mm: Annotated[float | None, Field(ge=20, le=3000, description=(
        "Instead of a scale: the model's longest side in mm, e.g. 300 for a 30 cm model. The plan picks the "
        "scale"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PlanOut]:
    """Scales the model, lists every element under the printer's minimum wall, checks that each part
    fits the bed and counts plates. The scale can be given, follow from target_mm, or be left to the plan:
    then it is the largest at which every part fits the bed. scale_choice shows how it was chosen and the
    nearest standard scale. Writes nothing. Show the result to the user before prepare_model."""
    args = {"path": path, "scale": scale, "printer_profile": printer_profile, "split_by_storey": split_by_storey,
            "drop_classes": drop_classes, "drop_guids": drop_guids, "storeys": storeys,
            "thin_policy": thin_policy, "base_mm": base_mm, "target_mm": target_mm}
    return await _run("plan_print", args, core.plan_print, PlanOut, ctx)


@mcp.tool(name="prepare_model", title="Prepare a model for printing", annotations=WRITES_NEW, meta=SHOWN)
async def prepare_model(
    source_path: Annotated[str, Field(description="Exported model inside ARCHI_HOME")],
    scale: Annotated[int, Field(ge=config.MIN_SCALE, le=config.MAX_SCALE, description=(
        "The scale approved at gate 1, exactly as plan_print chose it: 200 means 1:200"))],
    printer_profile: Profile = None,
    split_by_storey: SplitByStorey = None,
    drop_classes: DropClasses = None,
    drop_guids: DropGuids = None,
    storeys: Storeys = None,
    thin_policy: ThinPolicy = None,
    base_mm: BaseMm = 3.0,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PrepareOut]:
    """Turns an exported IFC model into printable parts at a scale: drops interiors and MEP, thickens thin
    walls, merges everything into one solid, cuts it into storeys and adds a base. Writes new files in the
    job folder and never edits the source. Running it again replaces the job's earlier prepared parts."""
    args = {"source_path": source_path, "scale": scale, "printer_profile": printer_profile,
            "split_by_storey": split_by_storey, "drop_classes": drop_classes, "drop_guids": drop_guids,
            "storeys": storeys, "thin_policy": thin_policy, "base_mm": base_mm}
    return await _run("prepare_model", args, core.prepare_model, PrepareOut, ctx)


@mcp.tool(name="check_printability", title="Check printability", annotations=READ_ONLY, meta=SHOWN)
async def check_printability(job_id: JobId, ctx: Context | None = None) -> Annotated[CallToolResult, CheckOut]:
    """Checks each prepared part: closed solid, through-thickness against the minimum wall, gaps that will
    fuse, faces that need support, pieces that don't touch the bed. Returns pass, warn or fail per part and
    a thickness map image. Writes only printability.json and the image in the job folder."""
    return await _run("check_printability", {"job_id": job_id}, core.check_printability, CheckOut, ctx)


@mcp.tool(name="render_preview", title="Render previews", annotations=READ_ONLY, meta=SHOWN)
async def render_preview(
    job_id: JobId,
    views: Annotated[list[Literal["axo", "top", "front", "section", "exploded", "plans"]] | None, Field(
        description="Views to render. Default: axo, top, section")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PreviewOut]:
    """Renders small PNG previews of the prepared parts: axonometric, top, front, a vertical section,
    exploded storeys or plan cuts per part. Writes only the images in the job's previews folder."""
    return await _run("render_preview", {"job_id": job_id, "views": views}, core.render_preview, PreviewOut, ctx)


@mcp.tool(name="export_job", title="Export plates", annotations=WRITES_NEW, meta=SHOWN)
async def export_job(job_id: JobId, ctx: Context | None = None) -> Annotated[CallToolResult, ExportOut]:
    """Lays the prepared parts out on the printer bed and writes one 3MF per plate
    (02-prep/plate-1.3mf, ...), ready for the slicer."""
    return await _run("export_job", {"job_id": job_id}, core.export_job, ExportOut, ctx)


class PackOut(BaseModel):
    job_id: str
    folder: str = Field(description="The pack folder in the job")
    zip: str = Field(description="The same pack as one file to send")
    sheet: str = Field(description="The print order sheet")
    scale: int
    copies: int
    material: str
    finish: str = ""
    service: str = ""
    parts: list[dict[str, Any]] = Field(description="Per part: name, file, size in mm, volume")
    plates: list[str] = Field(default_factory=list)
    volume_cm3: float = Field(description="Material for the whole order")
    checked: bool = Field(description="Whether printability was checked before packing")
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="make_print_pack", title="Pack the job for a print service", annotations=WRITES_NEW)
async def make_print_pack(
    job_id: JobId,
    copies: Annotated[int, Field(ge=1, le=50, description="How many of the model to order")] = 1,
    material: Annotated[str | None, Field(description=(
        "Material to ask for. Default: PLA on a filament profile, standard resin on a resin one"))] = None,
    finish: Annotated[str | None, Field(description=(
        "Finish to ask for. Default: no sanding on the facades, supports off the roofs only"))] = None,
    note: Annotated[str, Field(description="A line of your own for the bureau")] = "",
    service: Annotated[str | None, Field(description="Who it is for, recorded on the pack")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PackOut]:
    """Packs a prepared job for someone else to print: the part files, a plate layout, the previews, and an
    order sheet stating the scale, the quantity, the thinnest wall and narrowest gap the print must hold, and
    how the parts go together. It names no price, no print time and no machine: a bureau knows its own."""
    return await _run("make_print_pack", {"job_id": job_id, "copies": copies, "material": material,
                                          "finish": finish, "note": note, "service": service},
                      core.make_print_pack, PackOut, ctx)


# ----------------------------------------------------------------------------- site models

ONLINE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)


class SiteParcel(BaseModel):
    id: str
    number: str
    area_m2: float | None


class FetchSiteOut(BaseModel):
    job_id: str
    label: str
    bbox: list[float] = Field(description="min_e, min_n, max_e, max_n in the site's grid: EPSG:2180 in Poland, EPSG:7791 in Lombardy")
    size_m: list[float]
    parcel: SiteParcel | None
    terrain: dict[str, float]
    buildings: dict[str, Any]
    roads: dict[str, int]
    parcels: dict[str, int] = Field(description="Parcels in the area, and how many are road parcels (street space)")
    trees: dict[str, Any] = Field(default_factory=dict, description=(
        "Trees GUGiK scanned in the area (count, height range in m), for the model and the CAD export"))
    greenery_m2: dict[str, float] = Field(default_factory=dict, description=(
        "Green areas inside the site from BDOT10k, m²: high (woods), medium (shrubs, hedges), low (grass)"))
    zoning: dict[str, Any] | None = Field(None, description=(
        "Local plans over the area (name, resolution, date, link to the text), general plan adopted or draft, and "
        "the plot's zones with their limits (max height, intensity, site coverage, min biologically active area)"))
    at_scales: dict[str, dict[str, Any]] = Field(
        description="Model size, tiles and terrain relief at 1:200, 1:500, 1:1000 and the largest one-tile scale")
    scale_fit: dict[str, Any] = Field(description=(
        "largest_scale_one_tile (biggest model on one tile), its standard scale, largest_scale_allowed "
        "(biggest within max_tiles) and the scale range build_site accepts"))
    sources: list[str]
    warnings: list[str]
    folder: str


class BuildSiteOut(BaseModel):
    job_id: str
    parts: list[PreparedPart]
    terrain: dict[str, Any]
    buildings: int
    roads: int
    bridges: int = Field(0, description="Bridge decks spanning the gaps the elevation model leaves under them")
    trees: int = Field(0, description="Model trees placed (clusters of balls on printable trunks)")
    sidewalks_m2: float = Field(0, description="Sidewalks and paved walks engraved 0.2 mm deep, in m² of the site")
    green_m2: float = Field(0, description="Green areas raised 0.4 mm, in m² of the site")
    parcel_marked: bool
    issues: list[str]
    report_path: str


@mcp.tool(name="fetch_site_data", title="Fetch site data", annotations=ONLINE)
async def fetch_site_data(
    parcel_id: Annotated[str | None, Field(description="Polish parcel id, e.g. 146510_8.0503.139/1")] = None,
    address: Annotated[str | None, Field(description=(
        "Address in Poland, e.g. 'Warszawa, Mokotowska 50', or with region=lombardy in Lombardy, e.g. "
        "'Via Dante 7, Milano'"))] = None,
    point: Annotated[list[float] | None, Field(min_length=2, max_length=2, description=(
        "[easting, northing] in EPSG:2180; in Lombardy [latitude, longitude] or [easting, northing] in "
        "EPSG:7791"))] = None,
    bbox: Annotated[list[float] | None, Field(min_length=4, max_length=4, description=(
        "[min_e, min_n, max_e, max_n] in EPSG:2180, in Lombardy in EPSG:7791"))] = None,
    size_m: Annotated[float | None, Field(ge=20, le=config.env_limits().max_side_m, description=(
        "Side of a square area centred on the point, address or parcel (a side, not a radius: '200 m around' "
        "each way is 400). Default: the parcel plus margin_m when the point or address lies in a parcel, "
        "otherwise a 120 m square (one 1:500 tile)"))] = None,
    margin_m: Annotated[float, Field(ge=0, le=500, description=(
        "Ground kept around the parcel on every side, in metres: use it for 'X m from the plot boundary'"))] = 40.0,
    layers: Annotated[list[Literal["terrain", "buildings", "roads", "parcel", "parcels", "landcover", "greenery",
                                   "trees", "zoning", "orthophoto", "lanes", "surface"]] | None,
                      Field(description="What to download. Default: all except orthophoto, lanes and surface, "
                                        "which are fetched only when listed (orthophoto: GUGiK's photo, a texture "
                                        "for the CAD export; lanes: lane tags from OpenStreetMap; surface: GUGiK's "
                                        "surface model, for landmarks). Layers not listed keep what an earlier "
                                        "fetch saved. trees reads GUGiK's 3D tree models, large files: the first "
                                        "fetch in a county can take a few minutes")] = None,
    printer_profile: Profile = None,
    roofs: Annotated[Literal["flat", "lod2"], Field(description=(
        "flat (default): every building a flat-topped block (LoD1). lod2: also download GUGiK's LoD2 models "
        "(about 63% of Poland; a county package can be over 100 MB) and give the CAD export the roof shapes of "
        "the buildings that have them; the others, and the print model, keep flat roofs"))] = "flat",
    region: Annotated[Literal["poland", "lombardy"] | None, Field(description=(
        "Whose data to use. Told from the coordinates when left out; an address is taken as Polish, so give "
        "lombardy with an Italian one"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, FetchSiteOut]:
    """Downloads a site in Poland or in Lombardy (Italy) into a job's 00-gis folder. In Lombardy: terrain (5 m),
    buildings, streets, greenery and trees from the region's topographic database (a download per comune, a city's
    several hundred MB and a few minutes the first time), parcels from the cadastre (no search by parcel number),
    the municipal plans' zones and the AGEA photo; no road markings, roof shapes or surface model. In Poland: terrain heights (GUGiK 1 m elevation model),
    buildings with laser-scanned heights (GUGiK LoD1), roads and paths (OpenStreetMap, widths measured in
    BDOT10k) and the street land sidewalks come from (BDOT10k), the plot (ULDK), every parcel around it with its
    land use (GUGiK land register), green areas and water (OpenStreetMap), high, medium and low greenery
    (BDOT10k), trees with their height and crown (GUGiK 3D tree models, laser-scanned), and zoning: local plans
    and the general plan (GUGiK services). Optional layers, only when listed: orthophoto (GUGiK's photo, a
    texture for the CAD export), lanes (road markings: lane lines, crossings and parking bays from OpenStreetMap, and
    where the orthophoto is fine enough what is painted there, with arrows, hatched areas, words such as BUS, red cycle
    lanes and blue bays for the disabled) and surface (GUGiK's surface model, for landmarks); roofs=lod2
    adds LoD2 roof shapes. The only Archi tool that goes online. Give exactly one of parcel_id, address, point or bbox. Returns the model size and tile
    count at 1:200, 1:500 and 1:1000, scale_fit (the largest scale on one tile), and the plans and zone limits
    on the plot."""
    args = {"parcel_id": parcel_id, "address": address, "point": point, "bbox": bbox, "size_m": size_m,
            "margin_m": margin_m, "layers": layers, "printer_profile_id": printer_profile, "roofs": roofs,
            "region": region}
    from .site.tools import fetch_site_data as fn

    return await _run("fetch_site_data", args, fn, FetchSiteOut, ctx)


@mcp.tool(name="build_site", title="Build a site model", annotations=WRITES_NEW, meta=SHOWN)
async def build_site(
    job_id: Annotated[str, Field(description="Job id returned by fetch_site_data")],
    scale: Annotated[int, Field(ge=100, le=5000, description=(
        "Scale denominator, 100 to 5000: 500 means 1:500. fetch_site_data's scale_fit gives the largest scale "
        "on one tile"))],
    printer_profile: Profile = None,
    terrain: Annotated[Literal["flat", "minimal", "contour", "exact"], Field(description=(
        "flat: level plinth (default); contour: layered, one step per contour interval; minimal: 2-3 broad "
        "steps; exact: the real, smooth surface. Use a relief only when the user asks for one"))] = "flat",
    contour_interval_m: Annotated[float | None, Field(gt=0, le=50, description=(
        "Height between contour steps. Default: chosen so steps are whole 0.2 mm layers"))] = None,
    vertical_exaggeration: Annotated[float, Field(ge=1.0, le=3.0, description="Stretch terrain heights")] = 1.0,
    buildings: Annotated[bool, Field(description="Include neighbouring buildings")] = True,
    roads: Annotated[Literal["streets", "engraved", "raised", "none"], Field(description=(
        "streets (default): sidewalks 0.2 mm deep and carriageways 0.6 mm deep, footpaths at 1:1000 and larger; "
        "engraved: carriageways only, 0.6 mm; raised: carriageways as raised strips; none"))] = "streets",
    mark_parcel: Annotated[bool, Field(description="Engrave the plot boundary as a 1 mm groove")] = True,
    base_mm: Annotated[float, Field(ge=1, le=20, description=(
        "Base thickness under the lowest terrain, or under datum_h when given"))] = 3.0,
    bridges: Annotated[bool, Field(description=(
        "Bridges and viaducts as decks over the road, rail or river below, with piers where a span is too long "
        "to print without supports or a tile seam cuts a deck (default). False leaves the gap the bare-ground "
        "elevation model has under them"))] = True,
    trees: Annotated[bool, Field(description=(
        "Trees as a model maker's clusters of balls, at their scanned height and crown, on trunks at least the "
        "printer's target wall thick so slicers keep them, printable without supports (default). Needs the trees "
        "layer fetched"))] = True,
    greenery: Annotated[bool, Field(description=(
        "Raise green areas (woods, shrubs, lawns) 0.4 mm above the plots, so they read against the paving "
        "(default)"))] = True,
    datum_h: Annotated[float | None, Field(ge=-100, le=3000, description=(
        "For a grid of jobs that must meet flush: a height in metres (PL-KRON86-NH) at or below every job's "
        "lowest ground, the same in every job, usually the lowest terrain min_h of them all. The base's top and "
        "the contour levels count from it. Give the same scale, terrain, contour_interval_m, "
        "vertical_exaggeration and base_mm to every job. Default: each job counts from its own lowest point"))
    ] = None,
    assets: Annotated[bool, Field(description=(
        "Print the library assets placed on this site (place_assets) when they are watertight and big enough at "
        "this scale (default). The result says which were left out and why"))] = True,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, BuildSiteOut]:
    """Builds a printable site model from the job's 00-gis data: terrain in the chosen preset, buildings joined
    into blocks, green areas raised and sidewalks and carriageways stepped down like a model maker's city model,
    trees, bridges, plot boundary, on a base; split into tiles when larger than the bed. The model is stylised
    to print and read well; export_site_model gives the site at its real dimensions for Archicad and Revit.
    Writes part STL files to 02-prep, readable by check_printability, render_preview and export_job.
    An area too big for one job (see ARCHI_MAX_SIDE_M and ARCHI_MAX_TILES) can be built as a grid of jobs with
    the same datum_h."""
    args = {"job_id": job_id, "scale": scale, "printer_profile_id": printer_profile, "terrain": terrain,
            "contour_interval_m": contour_interval_m, "vertical_exaggeration": vertical_exaggeration,
            "buildings": buildings, "roads": roads, "mark_parcel": mark_parcel, "base_mm": base_mm,
            "bridges": bridges, "trees": trees, "greenery": greenery, "datum_h": datum_h, "assets": assets}
    from .site.tools import build_site as fn

    return await _run("build_site", args, fn, BuildSiteOut, ctx)


class MapPage(BaseModel):
    name: str
    title: str
    preview: str = Field(description="PNG of the whole sheet, about 2000 px; look at it before describing the map")


class SiteMapOut(BaseModel):
    job_id: str
    pdf: str = Field(description="All pages; printed at 100 % the map is true to scale")
    pages: list[MapPage]
    scale: int
    paper: str
    style: str = "plan"
    orientation: str
    dpi: int
    cropped: bool = Field(description="True when the area did not fit and the map shows the part around the plot")
    shown_bbox: list[float]
    contour_interval_m: float | None
    parcels: int
    zoning: dict[str, Any] | None
    issues: list[str]


@mcp.tool(name="make_site_map", title="Draw a site map", annotations=WRITES_NEW, meta=SHOWN)
async def make_site_map(
    job_id: Annotated[str, Field(description="Job id returned by fetch_site_data")],
    scale: Annotated[int | None, Field(ge=50, le=20000, description=(
        "Map scale denominator. Default: the largest standard scale at which the whole area fits the paper"))] = None,
    paper: Annotated[Literal["A4", "A3", "A2", "A1", "A0"], Field(description="Sheet size")] = "A3",
    pages: Annotated[list[Literal["plan", "zoning"]] | None, Field(description=(
        "plan: site plan with terrain, parcels and numbers, roads, buildings; zoning: one page per plan kind found "
        "(local plans, general plan adopted or draft). Default: both"))] = None,
    style: Annotated[Literal["plan", "diagram"], Field(description=(
        "Look of the site plan. plan: a site plan drawing (hill shading, contours, hatched shrubs, dark kerbs "
        "and parcels). diagram: a light olive concept map for boards and presentations (muted greens and greys, "
        "solid tree crowns, thin light lines, no shading or contours). Zoning pages look the same in both"))
    ] = "plan",
    ctx: Context | None = None,
) -> Annotated[CallToolResult, SiteMapOut]:
    """Draws the site as a map to scale from the job's 00-gis data: a site plan (terrain shading and contours,
    every parcel with its number, street space and carriageways, buildings, green areas and water, the plot)
    and zoning pages in the plans' colours with a legend and the plot's limits. Writes
    site-map-<paper>-1-<scale>.pdf (site-map-<paper>-1-<scale>-diagram.pdf with style "diagram") and PNG
    previews into the job's map/ folder; other sheets and styles drawn before stay. Use style "diagram" when the
    user wants a light concept or diagram look for a board or a presentation. Runs offline."""
    from .site.sitemap import make_site_map as fn

    return await _run("make_site_map", {"job_id": job_id, "scale": scale, "paper": paper, "pages": pages,
                                        "style": style}, fn, SiteMapOut, ctx)


class ExportSiteOut(BaseModel):
    job_id: str
    folder: str
    paths: list[str]
    origin_2180: list[float] = Field(description="Easting, northing in the site's grid (EPSG:2180, in Lombardy "
                                                 "EPSG:7791) of the point at 0,0 in the files")
    crs: str = Field("EPSG:2180", description="Grid of the files' coordinates")
    origin: list[float] = Field(default_factory=list, description="Easting, northing in crs of the point at 0,0")
    zero_height: float = Field(0.0, description="True height (PL-KRON86-NH) at z = 0 in the files")
    clipped: bool = Field(False, description="True when everything is cut to the clip outline")
    clip_past_area: bool = Field(False, description="True when the clip reaches past the job's area: the files stop "
                                                    "at the area's edge")
    parts: list[str] = Field(default_factory=list, description="The jobs joined into this one, if any")
    bridges_file: str | None = Field(None, description="bridges.json: each bridge's parameters, editable; guessed "
                                                       "ones are listed per bridge")
    terrain_resolution_m: float
    terrain_triangles: int
    road_triangles: int
    sidewalk_triangles: int = Field(0, description="Terrain triangles of sidewalks, squares and paved paths")
    green_triangles: int = Field(0, description="Terrain triangles of lawns, shrubs and woods")
    bridge_decks: int = Field(0, description="Bridge and viaduct decks over the gaps the bare-ground terrain leaves")
    buildings: int
    trees: int = Field(0, description="Trees at their scanned size: crown as GUGiK scanned it, trunk estimated")
    plot_outlines: int
    ifc_elements: dict[str, int] | None = None
    landmarks: list[dict] = Field(default_factory=list, description=(
        "Landmarks rebuilt from the surface model: id, reason, shape_source (lod2, surface levels, surface mesh, "
        "surface shell), height_check_m (95th percentile gap to the surface model; null for a mesh or a shell, "
        "which is the surface model itself), approximate, spires"))
    buildings_not_in_scan: list[str] = Field(default_factory=list, description=(
        "Guessed buildings the surface model does not show: built after the scan"))
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="export_site_model", title="Export a site for Revit, Archicad and others", annotations=WRITES_NEW)
async def export_site_model(
    job_id: Annotated[str | None, Field(description=(
        "Job id returned by fetch_site_data, or of a joined job to export again"))] = None,
    formats: Annotated[list[Literal["ifc", "dxf", "obj", "csv", "3dm", "gltf"]] | None, Field(
        description=("Files to write. Default: ifc, dxf, obj, csv and gltf. gltf is site.glb, one object per layer "
                     "with the orthophoto baked in, for Blender, Twinmotion, Enscape and web viewers. 3dm is a "
                     "Rhino file (layers, closed extrusions for buildings, user strings), written only when "
                     "asked for"))] = None,
    crs: Annotated[Literal["EPSG:2180", "EPSG:2176", "EPSG:2177", "EPSG:2178", "EPSG:2179", "EPSG:7791",
                           "EPSG:32632"] | None, Field(description=(
        "Grid of the coordinates written. Default: the site's own (EPSG:2180, in Lombardy EPSG:7791). Poland also "
        "takes PUWG 2000 zone 5 to 8 (EPSG:2176 to 2179; Warsaw is zone 7, EPSG:2178), Lombardy EPSG:32632. Use "
        "the grid of the user's own model"))] = None,
    origin: Annotated[list[float] | None, Field(min_length=2, max_length=2, description=(
        "[easting, northing] in crs that becomes 0,0 in the files, such as the origin of the user's model. "
        "Default: the area centre, rounded to whole metres"))] = None,
    zero_height: Annotated[float, Field(description=(
        "True height in metres above sea level (PL-KRON86-NH) that becomes z = 0, such as the zero of the user's "
        "model. Default 0: true heights"))] = 0.0,
    clip: Annotated[list[list[float]] | None, Field(description=(
        "Outline everything is cut to: [[easting, northing], ...] in crs, such as the user's frame, which may be "
        "turned against the area. Default: the job's whole area"))] = None,
    job_ids: Annotated[list[str] | None, Field(description=(
        "Jobs of a grid to join into one export, instead of job_id: the jobs fetched side by side for an area too "
        "big for one. Writes into a new job that records its parts"))] = None,
    texture: Annotated[bool, Field(description=(
        "Lay GUGiK's orthophoto on the terrain and the road surfaces in the OBJ (texture coordinates, an MTL map_Kd) "
        "and the 3dm, written next to them as orthophoto.jpg. Needs the job fetched with layers=['orthophoto']. "
        "Default false"))] = False,
    landmarks: Annotated[dict[str, list[str]] | None, Field(description=(
        "Landmarks rebuilt from the surface model (needs the job fetched with layers=['surface']). Buildings whose "
        "surface-model top stands 10 m over their LoD1 top, or whose roof heights spread 8 m, are found "
        "automatically and get their stepped or curved shape, spires and open space. Keys: add (GUGiK building ids "
        "to treat as landmarks), leave_out (ids to leave as blocks), shell (ids built as a roof of constant "
        "thickness carried by the outline: canopies, stadium roofs). Not used by build_site"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, ExportSiteOut]:
    """Writes the site at real size, in metres, for design software: terrain with carriageways, sidewalks and
    greenery as separate surfaces, bridge and viaduct decks, context buildings, trees (scanned crowns, estimated
    trunks) and the plot outline. Unlike build_site's print model nothing is stylised or exaggerated. IFC4
    (georeferenced, for Revit, Archicad, FreeCAD, Bonsai); DXF in two files, the 3D model and a 2D site plan with
    a layer per element and drawing line weights (plot 0.50, buildings 0.35, kerbs 0.25, sidewalks and trees 0.18,
    parcels 0.13 mm, shrubs hatched, contours, lane lines and crossings); OBJ; a CSV of terrain points; and,
    only when asked for, a Rhino 3dm (layers, closed building extrusions, user strings). Buildings with guessed
    heights are on a layer of their own; with LoD2 roofs, a surface model or an orthophoto fetched, roofs take
    their shapes, landmarks are rebuilt and texture=true lays the photo on the ground. Local origin at the area centre
    in EPSG:2180 with true heights, unless crs, origin and zero_height say otherwise: to fit the user's own model,
    pass its grid (PUWG 2000 zones are EPSG:2176-2179), its origin and the height of its z = 0, and its frame as
    clip. The grid, the origin and the zero height are in the IFC and in README.txt. Writes into the job's cad/
    folder. Bridges get their parts (sidewalks, railings, piers, abutments, pylons, cables, arches) on layers of their
    own, from parameters in 00-gis/bridges.json (created with marked defaults, edited by hand, kept across fetches).
    Runs offline from 00-gis. For an area fetched as a grid of jobs, pass them all as job_ids: they are
    joined into one model (each building, tree and parcel once, roads and land cover dissolved, bridges across
    the jobs' edges as one deck) in a new job, whose id exports it again. Terrain bigger than
    ARCHI_MAX_TERRAIN_POINTS is written on a coarser grid; terrain_resolution_m says which."""
    from .site.tools import export_site_model as fn

    return await _run("export_site_model", {"job_id": job_id, "formats": formats, "crs": crs, "origin": origin,
                                            "zero_height": zero_height, "clip": clip, "job_ids": job_ids,
                                            "texture": texture, "landmarks": landmarks},
                      fn, ExportSiteOut, ctx)


class PlaceModelOut(BaseModel):
    job_id: str
    model: str = Field(description="The IFC that was placed; it is never changed")
    name: str
    placed_at: list[float] = Field(description="Easting and northing in EPSG:2180")
    placed_from: Literal["survey_point", "given", "parcel_centre"] = Field(description=(
        "survey_point: the model's own georeference (IfcMapConversion). parcel_centre: a guess, the middle of the plot"))
    rotation_deg: float
    zero_height_m: float = Field(description="The real height (PL-KRON86-NH) of the model's z = 0")
    height_from: Literal["survey_point", "given", "ground_median"]
    footprint_m2: float
    height_above_ground_m: float
    base_height_m: float
    cut_m3: float = Field(description="Ground standing above the building's base inside its footprint")
    fill_m3: float = Field(description="Ground below it, which would have to be filled")
    ground_min_m: float
    ground_max_m: float
    ground_median_m: float
    on_plot_share: float = Field(description="Share of the footprint lying on the plot, 0 to 1")
    covers_buildings: list[dict[str, Any]] = Field(default_factory=list, description=(
        "Buildings already on the site that the footprint covers: probably the ones being replaced"))
    placement_file: str
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="place_model_on_site", title="Place the architect's model on a site", annotations=WRITES_NEW)
async def place_model_on_site(
    job_id: Annotated[str, Field(description="Job id returned by fetch_site_data")],
    path: Annotated[str | None, Field(description=(
        "IFC file inside ARCHI_HOME. Leave out to use the newest export"))] = None,
    at: Annotated[list[float] | None, Field(description=(
        "[easting, northing] in EPSG:2180 for the middle of the model's plan. Leave out to use the model's own "
        "survey point, or the middle of the plot when it has none"))] = None,
    rotation: Annotated[float | None, Field(description=(
        "Degrees anticlockwise seen from above. Leave out to keep the model's own north"))] = None,
    zero_height: Annotated[float | None, Field(description=(
        "The real height (PL-KRON86-NH) of the model's z = 0. Leave out to sit the building in the slope, at the "
        "median ground under its footprint"))] = None,
    name: Annotated[str | None, Field(description="Name for the model's layer. Default: the file's name")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PlaceModelOut]:
    """Put the architect's own model on a fetched site and report how it meets the ground.

    This is the gate between a patch of city and the context of a particular project: it reports where the
    building landed, whether the placement was read from the model or guessed, how far it stands above the
    ground around it, the cut and the fill its base would need, how much of the footprint lies on the plot, and
    which existing buildings it covers (usually the one being replaced, which is still in the site data until
    you delete it from 00-gis/buildings.json). Let the user confirm the placement before exporting.

    Writes 00-gis/project.json and project.npz into the job; export_site_model then carries the building on its
    own layer in the OBJ, the glb, the 3dm and the DXF, with the ground under it flat at the building's base.
    The IFC export leaves it out: the architect already has the building, and the site is what goes into their
    model. Delete project.json to take it out again. The source export is never changed."""
    from .site.tools import place_model_on_site as fn

    return await _run("place_model_on_site", {"job_id": job_id, "path": path, "at": at, "rotation": rotation,
                                              "zero_height": zero_height, "name": name},
                      fn, PlaceModelOut, ctx)


class AddAssetOut(BaseModel):
    id: str
    category: str
    name: str
    size_m: list[float] = Field(description="The asset's real size in metres, X Y Z")
    triangles: int
    print_ready: bool = Field(description="Watertight and in one piece, so the print chain can take it")
    licence: str
    folder: str
    issues: list[str] = Field(default_factory=list)


class PlaceAssetsOut(BaseModel):
    job_id: str
    asset: str
    category: str
    placed: int
    total: int = Field(description="Instances on this site now, this call included")
    file: str
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="add_asset", title="Add an asset to the library", annotations=WRITES_NEW)
async def add_asset(
    path: Annotated[str, Field(description="Mesh file inside ARCHI_HOME: obj, stl, ply, glb, gltf, off or 3mf")],
    category: Annotated[Literal["trees", "cars", "people", "street_furniture", "furniture", "entourage"],
                        Field(description="What kind of thing it is")],
    name: Annotated[str | None, Field(description="What to call it. Default: the file's name")] = None,
    units: Annotated[Literal["m", "cm", "mm", "ft", "in"] | None, Field(description=(
        "The file's units, when they are not metres. Archi stores every asset in metres"))] = None,
    up: Annotated[Literal["z", "y"], Field(description=(
        "Which axis points up in the file. glTF and many asset packs are y up; CAD exports are usually z"))] = "z",
    source: Annotated[str, Field(description="Where it came from, for the record")] = "",
    licence: Annotated[str, Field(description=(
        "Under what licence, for the record. The architect may publish a render of it"))] = "",
    ctx: Context | None = None,
) -> Annotated[CallToolResult, AddAssetOut]:
    """Put a reusable object into the Archi folder's asset library, at its real size.

    Archi ships no assets: licences differ and this is not a model shop. What the library promises is that an
    asset's size is real (it is converted to metres and z up on the way in, and the conversion is recorded),
    that where it came from is written down, and that whether it could be printed has been measured rather
    than assumed. The source file is copied, never moved or changed."""
    from .assets import add_asset as fn

    return await _run("add_asset", {"path": path, "category": category, "name": name, "units": units,
                                    "up": up, "source": source, "licence": licence},
                      fn, AddAssetOut, ctx)


@mcp.tool(name="place_assets", title="Place assets on a site", annotations=WRITES_NEW)
async def place_assets(
    job_id: Annotated[str, Field(description="Job id returned by fetch_site_data")],
    asset: Annotated[str, Field(description="The asset's id in the library (resource archi://assets)")],
    at: Annotated[list[list[float]], Field(description=(
        "Where to put copies: [[easting, northing], ...] in EPSG:2180. Points outside the area are left out"))],
    category: Annotated[str | None, Field(description="Needed only if the id is in more than one category")] = None,
    rotation: Annotated[float | list[float] | None, Field(description=(
        "Degrees anticlockwise seen from above: one angle for all, or one per point"))] = None,
    replace: Annotated[bool, Field(description=(
        "Clear the assets already placed on this site first. Default: add to them"))] = False,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PlaceAssetsOut]:
    """Put copies of a library asset on a site: entourage at its real size, standing on the ground.

    Each copy is a line in the job's 00-gis/assets.json, which you can edit or delete by hand; the geometry
    itself stays in the library and the exports instance it when they write, so forty cars cost forty lines
    rather than forty copies of a car. They go into the OBJ, the glb, the 3dm and the DXF on one `ASSETS`
    layer, which is what an architect switches off. Not in `site.ifc`: the IFC is the surroundings as they are
    measured. `build_site` does print them, when the library measured the asset watertight and in one piece and
    it is big enough at that scale to come out as the thing it is; it says which were left out and why."""
    from .site.tools import place_assets as fn

    return await _run("place_assets", {"job_id": job_id, "asset": asset, "at": at, "category": category,
                                       "rotation": rotation, "replace": replace},
                      fn, PlaceAssetsOut, ctx)


class ProjectOut(BaseModel):
    id: str
    name: str
    created: str | None = None
    updated: str | None = None
    site: dict[str, Any] | None = Field(default=None, description="The site job as it is on disk now")
    model: dict[str, Any] | None = Field(default=None, description="The architect's own model, as it is now")
    limits: dict[str, Any] = Field(default_factory=dict, description="What the plan allows, as recorded")
    notes: list[dict[str, Any]] = Field(default_factory=list)
    next: str = Field(description="One thing to do next, from what is missing")
    glance: str = Field(description="A page to open without a model running")
    folder: str
    created_now: bool = False


@mcp.tool(name="open_project", title="Open or start a project", annotations=WRITES_NEW)
async def open_project(
    name: Annotated[str, Field(description=(
        "What the architect calls it: 'Mokotów house'. An existing project is found by this name, a word of "
        "it, or its id"))],
    site_job: Annotated[str | None, Field(description="Record this site job on the project as you open it")] = None,
    model: Annotated[str | None, Field(description="Record this IFC on the project as you open it")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, ProjectOut]:
    """Open the project an architect names, or start one, and say where the work stands.

    A job is one piece of work on one thing; nothing joins the site, the model and the print of the same
    building, so every new session has to be told all of it again. A project is that thread: a name and a few
    links into the Archi folder. It holds no geometry and copies nothing, and every number it reports is read
    from the job folders as the call runs, so a job that was deleted is reported gone rather than remembered."""
    from .projects import open_project as fn

    return await _run("open_project", {"name": name, "site_job": site_job, "model": model},
                      fn, ProjectOut, ctx)


@mcp.tool(name="update_project", title="Record something on a project", annotations=WRITES_NEW)
async def update_project(
    project: Annotated[str, Field(description="The project's name or id")],
    name: Annotated[str | None, Field(description="Rename it")] = None,
    site_job: Annotated[str | None, Field(description="The job id fetch_site_data returned")] = None,
    model: Annotated[str | None, Field(description="The architect's IFC, inside the Archi folder")] = None,
    note: Annotated[str | None, Field(description=(
        "One line worth keeping: a decision, a constraint, what the client asked for"))] = None,
    limits: Annotated[dict[str, Any] | None, Field(description=(
        "What the plan allows, as the architect states it: height, intensity, coverage, biologically active "
        "share. Merged into what is there"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, ProjectOut]:
    """Record on a project what it now has: its site, its model, its limits, a note.

    Call it after a milestone — the site fetched, the model placed, the scale agreed — so the next session
    starts where this one stopped instead of asking again."""
    from .projects import update_project as fn

    return await _run("update_project", {"project": project, "name": name, "site_job": site_job,
                                         "model": model, "note": note, "limits": limits},
                      fn, ProjectOut, ctx)


# ----------------------------------------------------------------------------- resources


@mcp.resource("archi://printers", name="printers", title="Printer profiles", mime_type="application/json",
              description="Technology (fdm or sla), bed size, nozzle or screen pixel, minimum wall, target wall "
                          "and minimum gap per printer profile. "
                          "The user's printer is marked \"default\": true; \"own\": true marks printers the user "
                          "added in printers.json in the jobs folder")
def printers_resource() -> str:
    return json.dumps(config.printers(), indent=2)


@mcp.resource("archi://settings", name="settings", title="Archi settings", mime_type="application/json",
              description="The user's settings as Archi sees them: language of the files it writes (and whether a "
                          "checked translation exists), printer, jobs folder")
def settings_resource() -> str:
    return json.dumps({"language": i18n.status(), "printer": config.default_printer_id(),
                       "jobs_dir": str(config.jobs_dir()), "version": __version__}, indent=2, ensure_ascii=False)


@mcp.resource("archi://projects", name="projects", title="Projects", mime_type="application/json",
              description="The architect's projects in the Archi folder: name, id, the site job and model "
                          "recorded on each, limits, notes and when it last changed. Empty until open_project "
                          "starts one")
def projects_resource() -> str:
    from .projects import listing

    return json.dumps({"projects": listing()}, ensure_ascii=False)


@mcp.resource("archi://assets", name="assets", title="Asset library", mime_type="application/json",
              description="The reusable objects in the Archi folder: id, category, name, real size in metres, "
                          "triangles, whether it is printable, and where it came from. Empty until the user "
                          "adds one with add_asset; Archi ships no assets")
def assets_resource() -> str:
    from . import assets

    return json.dumps({"categories": list(assets.CATEGORIES), "assets": assets.catalogue()}, ensure_ascii=False)


@mcp.resource("archi://scales", name="scales", title="Scale defaults", mime_type="application/json",
              description="What the 1:100, 1:200 and 1:500 presets drop, merge or thicken by default. Any other "
                          "scale uses the nearest preset")
def scales_resource() -> str:
    return json.dumps(config.scales(), indent=2)


@mcp.resource("archi://jobs/{job_id}/report", name="job_report", title="Job report", mime_type="text/markdown",
              description="The job report in Markdown")
def report_resource(job_id: str) -> str:
    try:
        return core.job_report(job_id)
    except ArchiError as exc:
        raise ToolError(str(exc)) from exc


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
