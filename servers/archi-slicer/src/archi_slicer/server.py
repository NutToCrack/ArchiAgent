"""archi-slicer: a local stdio MCP server that drives the slicer the architect already has.

It ships no slicer and writes no print profile. A profile is what an architect has tuned for their machine,
their filament and their room, and the fastest way to lose their trust is to reslice their plate with somebody
else's idea of one. So this server finds the slicers that are installed, runs the one they pick with the
configuration they point at, and reports the slicer's own figures.

Resin is the honest exception: Chitubox and Lychee have no command line to drive, so for an SLA profile the
server does the geometry — tilt, hollow, drain — and hands over the settings to enter.
"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp_types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from archi.server import _run  # one implementation of "run a tool safely" for every Archi server

from . import __version__

INSTRUCTIONS = """\
Slices Archi's plate files in the slicer the user already has: find_slicers -> slice_plates(job_id, slicer,
config) -> one G-code per plate in the job's 03-slice/, with the print time and filament the slicer itself
estimated.
Archi invents no print profile. PrusaSlicer and the Cura engine slice nothing without one, so `config` points
at the user's own exported profile; the Orca family (OrcaSlicer, Creality Print, Bambu Studio) can slice a 3MF
that already carries its settings.
Resin printers: their slicers have no command line, so prepare_resin(job_id) tilts, hollows and drains the
parts into 03-resin/ and lists what to set in Chitubox or Lychee. Say plainly that slicing happens there.
Nothing here talks to a printer. The files are the result.
Summaries follow the language setting (archi://settings in the `archi` server); talk to the user in their own
language."""

mcp = MCPServer(name="archi-slicer", title="Archi slicer", version=__version__, instructions=INSTRUCTIONS)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)
WRITES_NEW = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                             open_world_hint=False)


class FindSlicersOut(BaseModel):
    slicers: list[dict[str, Any]] = Field(description="What is installed, where, and what it answered")
    ready: list[str] = Field(description="The ids Archi can drive right now")
    known: list[dict[str, Any]] = Field(description="Every slicer Archi knows how to drive")
    issues: list[str] = Field(default_factory=list)


class SlicePlatesOut(BaseModel):
    job_id: str
    slicer: str
    slicer_version: str = ""
    config: str | None = None
    plates: list[dict[str, Any]] = Field(description="One per plate: the G-code and the slicer's estimates")
    total_time: str = ""
    filament_g: float | None = None
    folder: str
    issues: list[str] = Field(default_factory=list)


class PrepareResinOut(BaseModel):
    job_id: str
    printer: str
    parts: list[dict[str, Any]] = Field(description="Per part: tilt, wall, holes, resin before and after")
    resin_cm3: float
    saved_cm3: float
    settings: list[str] = Field(description="What to set in Chitubox or Lychee, and why Archi does not")
    folder: str
    notes_path: str
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="find_slicers", title="What slicers are installed", annotations=READ_ONLY)
async def find_slicers(
    check: Annotated[bool, Field(description=(
        "Ask each one for its version, which takes a second or two each. Off lists the paths only"))] = True,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, FindSlicersOut]:
    """Find the slicers on this computer that Archi can drive, and say what each one needs.

    A slicer that is installed but will not answer its own command line cannot be driven, and is reported as
    such rather than tried and failed later. The list says what configuration each family needs: the Orca
    family can slice a 3MF that carries its settings, while PrusaSlicer and the Cura engine need the
    architect's own exported profile."""
    from .tools import find_slicers as fn

    return await _run("find_slicers", {"check": check}, fn, FindSlicersOut, ctx)


@mcp.tool(name="slice_plates", title="Slice the plates", annotations=WRITES_NEW)
async def slice_plates(
    job_id: Annotated[str, Field(description="Job id with plate files from export_job")],
    slicer: Annotated[str | None, Field(description=(
        "Which slicer, by id from find_slicers. Default: the first one that answered"))] = None,
    config: Annotated[str | None, Field(description=(
        "The user's own exported profile, inside the Archi folder: a settings JSON (Orca family), a config "
        ".ini (PrusaSlicer) or a machine definition (Cura engine)"))] = None,
    plates: Annotated[list[int] | None, Field(description="Plate numbers. Default: all of them")] = None,
    settings: Annotated[list[str] | None, Field(description=(
        "Extra flags passed to the slicer untouched, for someone who knows its command line"))] = None,
    timeout_s: Annotated[int | None, Field(ge=30, le=7200, description=(
        "How long one plate may take. Default: ARCHI_MAX_SECONDS"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, SlicePlatesOut]:
    """Slice a job's plates in the architect's slicer with the architect's profile, and report its figures.

    The print time and filament come back as the slicer's own estimates, read out of the G-code it wrote,
    because the slicer knows the machine's acceleration and Archi does not. Nothing is added to the print and
    no profile is invented: a slicer that needs one and has not been given one says so instead of guessing.
    A resin printer is turned away here, with a pointer to prepare_resin."""
    from .tools import slice_plates as fn

    return await _run("slice_plates", {"job_id": job_id, "slicer": slicer, "config": config, "plates": plates,
                                       "settings": settings, "timeout_s": timeout_s},
                      fn, SlicePlatesOut, ctx)


@mcp.tool(name="prepare_resin", title="Prepare the parts for a resin slicer", annotations=WRITES_NEW)
async def prepare_resin(
    job_id: Annotated[str, Field(description="Job id with prepared parts")],
    tilt_deg: Annotated[float, Field(ge=0, le=45, description=(
        "How far to turn the parts off the plate, so the peel is a moving line rather than the whole "
        "area at once"))] = 20.0,
    wall_mm: Annotated[float, Field(ge=1.0, le=4.0, description="The shell's thickness")] = 2.0,
    hole_mm: Annotated[float, Field(ge=2.0, le=6.0, description="Drain hole diameter")] = 3.0,
    holes: Annotated[int, Field(ge=0, le=4, description=(
        "How many drain holes per part. Two by default: one drains as slowly as a bottle"))] = 2,
    parts: Annotated[list[str] | None, Field(description="Part names. Default: all of them")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, PrepareResinOut]:
    """Tilt, hollow and drain a job's parts for a resin printer, and list what to set in the resin slicer.

    Chitubox and Lychee cannot be driven from a command line, so this does the part of the work that is
    geometry and is therefore checkable: the part is tilted off the plate, hollowed to a wall of a stated
    thickness, and drained through holes cut at the low points *after* the tilt, where the resin actually
    collects. What is left — exposure, lift speed, bottom layers — depends on the resin and the room and is
    listed as settings to enter, not guessed. Tell the user the resin saved and that slicing happens in their
    own resin slicer with the model's hollowing switched off, because it is already hollow."""
    from .tools import prepare_resin as fn

    return await _run("prepare_resin", {"job_id": job_id, "tilt_deg": tilt_deg, "wall_mm": wall_mm,
                                        "hole_mm": hole_mm, "holes": holes, "parts": parts},
                      fn, PrepareResinOut, ctx)


@mcp.resource("archi://slicers", name="slicers", title="Slicers Archi can drive", mime_type="application/json",
              description="Every slicer Archi knows how to drive, and what configuration each family needs. "
                          "Call find_slicers to see which of them are installed here")
def slicers_resource() -> str:
    import json

    from . import slicers

    return json.dumps({"known": [{"id": s.id, "name": s.name, "family": s.family, "binaries": list(s.binaries),
                                  "config_kind": s.config_kind, "notes": s.notes} for s in slicers.KNOWN],
                       "resin": "Resin slicers (Chitubox, Lychee) have no command line; use prepare_resin"},
                      ensure_ascii=False)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
