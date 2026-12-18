"""archi-printer: a local stdio MCP server that sends a finished job to the architect's own machine.

Everything here touches a physical printer, so every tool but the status one is marked as changing the world,
and starting a print is gated in the skill on an explicit yes in the conversation. The server talks to one
address: the one the architect configured. It sends the G-code and its file name, and nothing else.
"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp_types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from archi.server import _run

from . import __version__

INSTRUCTIONS = """\
Sends a sliced job to the printer at the address in the settings: printer_status -> upload_job(job_id) ->
(ask the user) -> start_print(job_id). Drives Moonraker (Klipper, so most Creality and Voron machines),
PrusaLink (Prusa MK4S, XL, Core One) and OctoPrint (anything with a USB port behind it).
Upload and start are two calls and must stay two: uploading starts nothing. NEVER call start_print without an
explicit yes from the user in this conversation, even when the first request said "just print it"; a print
starts a machine that nobody may be standing next to.
cancel_print throws the part away, so it asks for confirm as well.
Needs G-code, which archi-slicer writes into the job's 03-slice/. A Bambu printer on LAN is not supported:
send those from Bambu Studio.
Summaries follow the language setting (archi://settings in the `archi` server); talk to the user in their own
language."""

mcp = MCPServer(name="archi-printer", title="Archi printer", version=__version__, instructions=INSTRUCTIONS)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=True)
SENDS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)
MOVES_THE_MACHINE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False,
                                    open_world_hint=True)


class StatusOut(BaseModel):
    printer: dict[str, Any] = Field(description="What answered: firmware, name, version, address")
    state: str = Field(description="ready, printing, paused, busy, error or offline")
    state_text: str = Field(description="The printer's own word for it")
    file: str | None = Field(default=None, description="What it is printing, if anything")
    progress: float | None = Field(default=None, description="0 to 1, as the printer reports it")
    elapsed_s: float | None = None
    remaining_s: float | None = None
    nozzle_c: float | None = None
    nozzle_target_c: float | None = None
    bed_c: float | None = None
    bed_target_c: float | None = None
    profile: str | None = Field(default=None, description="The printer profile Archi prepares models for")
    technology: str = Field(default="fdm", description="fdm or sla")
    message: str = ""
    issues: list[str] = Field(default_factory=list)


class UploadOut(BaseModel):
    job_id: str
    printer: str
    uploaded: list[dict[str, Any]] = Field(description="Per file: the local path, the name on the printer, MB")
    next: str = Field(description="The file start_print would take by default")
    issues: list[str] = Field(default_factory=list)


class StartOut(BaseModel):
    job_id: str
    printer: str
    file: str
    state: str
    state_text: str
    issues: list[str] = Field(default_factory=list)


class CancelOut(BaseModel):
    printer: str
    was_printing: str | None = None
    state: str
    state_text: str
    issues: list[str] = Field(default_factory=list)


@mcp.tool(name="printer_status", title="What the printer is doing", annotations=READ_ONLY)
async def printer_status(
    url: Annotated[str | None, Field(description=(
        "The printer's address. Default: the one in the settings"))] = None,
    api_key: Annotated[str | None, Field(description=(
        "The printer's API key, if it wants one. Default: the one in the settings"))] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, StatusOut]:
    """Ask the printer what it is doing, and report its own answer.

    Finds out for itself which of the three interfaces is at that address. State, temperatures, progress and
    the running file come back as the machine stated them; a figure it does not state is left out rather than
    filled in with a zero. Call this before an upload, so the user knows whether the machine is free."""
    from .tools import printer_status as fn

    return await _run("printer_status", {"url": url, "api_key": api_key}, fn, StatusOut, ctx)


@mcp.tool(name="upload_job", title="Send the job to the printer", annotations=SENDS)
async def upload_job(
    job_id: Annotated[str, Field(description="Job id whose G-code to send")],
    plates: Annotated[list[int] | None, Field(description="Plate numbers. Default: every sliced plate")] = None,
    url: Annotated[str | None, Field(description="The printer's address. Default: the settings")] = None,
    api_key: Annotated[str | None, Field(description="The printer's API key. Default: the settings")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, UploadOut]:
    """Put a sliced job's G-code on the printer, and start nothing.

    The file goes over with the job id in front of its name, so a plate found on the printer's screen days
    later can still be traced back to a model. Uploading is safe and reversible, which is exactly why it is a
    separate call from starting: tell the user the files are there and wait for them to decide."""
    from .tools import upload_job as fn

    return await _run("upload_job", {"job_id": job_id, "plates": plates, "url": url, "api_key": api_key},
                      fn, UploadOut, ctx)


@mcp.tool(name="start_print", title="Start the print", annotations=MOVES_THE_MACHINE)
async def start_print(
    job_id: Annotated[str, Field(description="Job id that was uploaded")],
    name: Annotated[str | None, Field(description=(
        "Which uploaded file to print. Needed when the job has more than one plate on the printer"))] = None,
    url: Annotated[str | None, Field(description="The printer's address. Default: the settings")] = None,
    api_key: Annotated[str | None, Field(description="The printer's API key. Default: the settings")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, StartOut]:
    """Start printing a file that was uploaded. Only after the user has said yes in this conversation.

    This heats a machine and moves it, in a room Claude cannot see. Ask first, every time, naming the file and
    the printer; a yes earlier in the task does not carry, and neither does "just print it" in the first
    message. A printer that is already printing, in error or offline is refused with its own state, because
    starting over a running print ruins both."""
    from .tools import start_print as fn

    return await _run("start_print", {"job_id": job_id, "name": name, "url": url, "api_key": api_key},
                      fn, StartOut, ctx)


@mcp.tool(name="cancel_print", title="Stop the print", annotations=MOVES_THE_MACHINE)
async def cancel_print(
    confirm: Annotated[bool, Field(description=(
        "The user has said to stop it, knowing the part is lost"))] = False,
    url: Annotated[str | None, Field(description="The printer's address. Default: the settings")] = None,
    api_key: Annotated[str | None, Field(description="The printer's API key. Default: the settings")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, CancelOut]:
    """Stop the print that is running. The part on the bed is lost.

    Without `confirm` it refuses and says what would be thrown away, with how far in it is. Pass confirm only
    after the user has asked for it in those terms."""
    from .tools import cancel_print as fn

    return await _run("cancel_print", {"url": url, "api_key": api_key, "confirm": confirm}, fn, CancelOut, ctx)


@mcp.resource("archi://printer", name="printer", title="The configured printer", mime_type="application/json",
              description="The printer address Archi will talk to, which interfaces it can drive, and what "
                          "each one needs. Does not touch the network")
def printer_resource() -> str:
    import json

    from archi.config import _setting

    from .firmware import NAMES

    url = _setting("ARCHI_PRINTER_URL")
    return json.dumps({
        "url": url or None,
        "api_key_set": bool(_setting("ARCHI_PRINTER_API_KEY")),
        "drives": [{"kind": k, "name": v} for k, v in NAMES.items()],
        "not_supported": ["Bambu over LAN (MQTT, undocumented): send those prints from Bambu Studio"],
        "note": "Set the address and key in the Archi settings app. Upload and start are separate calls, and "
                "start needs the user's yes in the conversation",
    }, ensure_ascii=False)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
