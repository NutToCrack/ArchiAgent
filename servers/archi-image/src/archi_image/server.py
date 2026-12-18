"""archi-image: a local stdio MCP server that reads architectural drawings and builds the model they describe.

A second server beside `archi`, not a part of it, because tracing a scan needs torch and a trained checkpoint —
gigabytes an architect who only prints models should never have to download. It uses `archi` as a library: the
job folder, the language catalogs, the DXF writer, and the same call machinery, so a long trace reports its
progress and can be cancelled exactly like a long site build.

What it promises is a **draft of the existing state**, with every guess marked, in the files and in a report.
It is not a survey, and the tools say so in their own words rather than leaving it to be inferred.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp_types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from archi import __version__ as archi_version
from archi.server import _run  # one implementation of "run a tool safely" for both servers

from . import __version__

INSTRUCTIONS = """\
Architectural drawings to a building model: read_drawings -> (the user confirms the scale, which sheet is
which storey, and the storey heights) -> build_model -> model.ifc, model.dxf, model.obj in the job's cad/
folder, and 02-model/report.md listing every guess.
A DXF, or a PDF drawn in CAD, is read as it is. A scan or a photograph has to be traced first, which needs the
"scans" extra (torch, about 2 GB); without it the tool says so instead of failing.
What comes out is a draft of the existing state, never a survey: a plan gives no heights at all, so every
height is the architect's or a marked default, and each element carries where it came from and what about it
was guessed. The print chain in the `archi` server runs on the result unchanged (inspect_model -> plan_print ->
prepare_model), which is drawings to a printed scale model in one conversation.
read_sketch is the other route: a freehand sketch, scaled by one length the architect gives, becomes
massing blocks (a number written inside a block is its storeys). Massing is a concept and the tool says so; it
goes into the print chain and onto a site like any other model.
Files live in ARCHI_HOME/<job_id>/: 00-images (the drawings, copied, never changed), 01-vectors (a DXF per
sheet, which an architect can use as an underlay on its own), 02-model, cad.
Summaries and reports follow the language setting (archi://settings in the `archi` server); talk to the user in
their own language."""

mcp = MCPServer(name="archi-image", title="Archi drawings", version=__version__, instructions=INSTRUCTIONS)
READS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


class SheetOut(BaseModel):
    name: str
    file: str
    vectors: str = Field(description="The sheet as vectors: a DXF an architect can use as an underlay")
    route: Literal["copied", "vector_pdf", "traced"] = Field(description="How it became vectors")
    seconds: float
    kind: str = Field(description="plan, section, elevation, detail, site or unknown")
    kind_source: str = Field(description="title, geometry, given or nothing")
    scale: dict[str, Any] = Field(description="The scale and the evidence for it")
    entities: int
    counts: dict[str, int] = Field(default_factory=dict, description="What was recognized, for a plan")


class ReadDrawingsOut(BaseModel):
    job_id: str
    sheets: list[SheetOut]
    totals: dict[str, int]
    traced: bool = Field(description="Whether any sheet had to be traced from pixels")
    scale_sources: list[str]
    drawing_file: str = Field(description="What Archi understood, as JSON you may edit and read again")
    issues: list[str] = Field(default_factory=list)


class BuildModelOut(BaseModel):
    job_id: str
    name: str
    counts: dict[str, int]
    height_m: float
    volume_m3: float
    files: dict[str, str]
    report_path: str
    guesses: list[str] = Field(description="Every value the drawings did not give")
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="read_drawings", title="Read a set of drawings", annotations=READS)
async def read_drawings(
    files: Annotated[list[str] | None, Field(description=(
        "The drawings, inside the Archi folder: dxf, pdf, png, jpg, tif"))] = None,
    folder: Annotated[str | None, Field(description="A folder of drawings, instead of naming each")] = None,
    scale: Annotated[int | None, Field(ge=10, le=5000, description=(
        "The scale's denominator (50 for 1:50), used only where the sheet itself states none"))] = None,
    kinds: Annotated[dict[str, str] | None, Field(description=(
        "What a sheet is, where the sheet does not say: {\"sheet name\": \"plan|section|elevation|detail|site\"}"))
    ] = None,
    units: Annotated[Literal["auto", "m", "mm"], Field(description=(
        "What the file's own units are. auto reads the scale from the sheet; m or mm say it is already "
        "real-size geometry, which is what a CAD export is"))] = "auto",
    ctx: Context | None = None,
) -> Annotated[CallToolResult, ReadDrawingsOut]:
    """Read drawings: vectors, the scale and its evidence, what kind of sheet each one is, and what the plans
    hold — walls with their thickness, doors, windows, rooms with their names and areas, stairs, grid axes.

    Nothing is built here, and nothing about the drawings is changed. The point of the call is to show what was
    understood while it can still be corrected: the scale comes from the dimension strings where there are any,
    because that is the only source that can be cross-checked, and the spread between them is reported. Read
    the result, show the user the flagged sheets, and agree the scale and the storeys before build_model."""
    from .tools import read_drawings as fn

    return await _run("read_drawings", {"files": files, "folder": folder, "scale": scale, "kinds": kinds,
                                        "units": units}, fn, ReadDrawingsOut, ctx)


@mcp.tool(name="build_model", title="Build the model the drawings describe", annotations=READS)
async def build_model(
    job_id: Annotated[str, Field(description="Job id returned by read_drawings")],
    storeys: Annotated[list[dict[str, Any]], Field(description=(
        "One entry per level, after the user has confirmed them: {\"sheet\": the plan's name, \"name\": what to "
        "call the storey, \"elevation_m\": its floor level, \"height_m\": its height, \"height_source\": "
        "\"section\" when a section gave the height}"))],
    name: Annotated[str | None, Field(description="What to call the building")] = None,
    formats: Annotated[list[Literal["ifc", "dxf", "obj"]] | None, Field(description=(
        "What to write. Default: all three"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, BuildModelOut]:
    """Build the building from the sheets that were read, with the storeys and heights the architect confirmed.

    Walls rise between the storey levels with their openings cut, each storey gets its floor, rooms become
    spaces with the area the drawing stated beside the area it measures. The IFC carries walls as walls
    (`IfcWallStandardCase` with an axis and a body), so Archicad and Revit let the architect edit them, and
    every element says where it came from and what about it was guessed. The report lists the guesses in one
    place. Give the heights from a section if one was read, and say so with `height_source`; otherwise they are
    the architect's own numbers or a marked default, never Archi's invention."""
    from .tools import build_model as fn

    return await _run("build_model", {"job_id": job_id, "storeys": storeys, "name": name, "formats": formats},
                      fn, BuildModelOut, ctx)


class ReadSketchOut(BaseModel):
    job_id: str
    name: str
    blocks: list[dict[str, Any]] = Field(description="Each block's outline, storeys and height")
    size_m: list[float]
    footprint_m2: float
    volume_m3: float
    files: dict[str, str]
    report_path: str
    scale_from: str = Field(description="The one length the massing was scaled by")
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="read_sketch", title="Massing from a freehand sketch", annotations=READS)
async def read_sketch(
    file: Annotated[str, Field(description="The sketch, inside the Archi folder: dxf, pdf, png, jpg")],
    reference: Annotated[Literal["width", "depth", "storey_height", "longest_side"], Field(description=(
        "What the length you give is a length of: the sketch's width, its depth, one storey's height on an "
        "elevation sketch, or its longest side"))] = "width",
    metres: Annotated[float, Field(gt=0.2, le=500, description=(
        "That length in metres. There is nothing else to scale a sketch by"))] = 20.0,
    storeys: Annotated[int, Field(ge=1, le=40, description=(
        "How many storeys a block has when no number is written inside it"))] = 1,
    storey_height_m: Annotated[float, Field(ge=2.0, le=8.0, description="Metres per storey")] = 3.0,
    name: Annotated[str | None, Field(description="What to call it")] = None,
    formats: Annotated[list[Literal["ifc", "dxf", "obj"]] | None, Field(description=(
        "What to write. Default: all three"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, ReadSketchOut]:
    """Turn a freehand sketch into massing blocks, scaled by one length you give.

    A sketch is not a drawing: no dimensions, no title block, no wall pairs, nothing to measure. So this route
    promises much less and says so — it traces the closed outlines, reads a number written inside a block as
    its number of storeys, and extrudes. The result is a concept to look at, to print and to put on a site,
    never a model of anything that exists. For a measured drawing use read_drawings instead, which reads walls
    with their thickness and derives the scale from the sheet itself."""
    from .tools import read_sketch as fn

    return await _run("read_sketch", {"file": file, "reference": reference, "metres": metres,
                                      "storeys": storeys, "storey_height_m": storey_height_m, "name": name,
                                      "formats": formats}, fn, ReadSketchOut, ctx)


@mcp.resource("archi://drawings/{job_id}/report", name="drawing_report", title="What was read and what was guessed",
              mime_type="text/markdown",
              description="The report build_model wrote for a job: the sheets, the scales and their evidence, "
                          "the storeys and every value the drawings did not give")
def report(job_id: str) -> str:
    from archi.config import ArchiError, jobs_dir

    path = jobs_dir() / job_id / "02-model" / "report.md"
    if not path.is_file():
        raise ArchiError(f"Job {job_id} has no report yet. Run build_model first.")
    return path.read_text(encoding="utf-8")


@mcp.resource("archi://drawings/tracer", name="tracer", title="Whether the tracer is installed",
              mime_type="application/json",
              description="Whether the scans extra (ArchiVectorizer, torch) is installed, and what to install "
                          "when it is not. A DXF or a CAD PDF needs none of it")
def tracer() -> str:
    from . import vectorize

    return json.dumps({"available": vectorize.available(), "version": vectorize.version(),
                       "reads": sorted(vectorize.READABLE), "needs_tracer": sorted(vectorize.RASTER),
                       "install": vectorize.INSTALL, "archi": archi_version}, ensure_ascii=False)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
