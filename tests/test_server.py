"""Talk to the server over stdio, the way Claude Code does."""

import json
import os
import sys
import threading
import time

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel

TOOLS = {"inspect_model", "plan_print", "prepare_model", "check_printability", "render_preview", "export_job",
         "fetch_site_data", "build_site", "export_site_model", "make_site_map"}
READ_ONLY = {"inspect_model", "plan_print", "check_printability", "render_preview"}
ONLINE = {"fetch_site_data"}  # the only tool that may reach the internet


async def _session(jobs, fn):
    env = {**os.environ, "ARCHI_JOBS_DIR": str(jobs)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "archi_print_prep.server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await fn(session)


def test_tools_resources_and_calls(jobs):
    async def run(s: ClientSession):
        tools = {t.name: t for t in (await s.list_tools()).tools}
        assert set(tools) == TOOLS
        for name, tool in tools.items():
            assert tool.output_schema, name
            assert tool.annotations.read_only_hint == (name in READ_ONLY), name
            assert tool.annotations.destructive_hint is False, name
            assert tool.annotations.open_world_hint == (name in ONLINE), name
            assert tool.description
            assert "ctx" not in tool.input_schema.get("properties", {}), name
        plan_schema = tools["plan_print"].input_schema
        assert {"scale", "target_mm"} <= set(plan_schema["properties"])
        assert plan_schema["required"] == ["path"]  # no scale: the plan picks the largest that fits the bed

        bad = await s.call_tool("plan_print", {"path": "inbox/house.ifc", "scale": 10,
                                               "printer_profile": "creality-k2-0.4"})
        assert bad.is_error

        res = await s.call_tool("plan_print", {"path": "inbox/house.ifc", "scale": 200,
                                               "printer_profile": "creality-k2-0.4"})
        assert not res.is_error
        assert res.structured_content["thin_total"] == 1
        assert res.content[0].text.startswith("At 1:200")

        res = await s.call_tool("prepare_model", {"source_path": "inbox/house.ifc", "scale": 200,
                                                  "printer_profile": "creality-k2-0.4"})
        job = res.structured_content["job_id"]
        res = await s.call_tool("render_preview", {"job_id": job, "views": ["axo"]})
        assert [c.type for c in res.content] == ["text", "text", "image"]

        printers = await s.read_resource("archi://printers")
        assert "creality-k2-0.4" in json.loads(printers.contents[0].text)
        report = await s.read_resource(f"archi://jobs/{job}/report")
        assert report.contents[0].text.startswith(f"# Print job {job}")
        return job

    job = anyio.run(_session, jobs, run)
    log = (jobs / job / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["tool"] for line in log} >= {"prepare_model", "render_preview"}


class _Out(BaseModel):
    job_id: str


class _Ctx:
    """Stands in for the request context: records progress updates."""

    def __init__(self):
        self.updates = []

    async def report_progress(self, progress, total=None, message=None):
        self.updates.append((progress, message))


def test_long_calls_send_progress(jobs, monkeypatch):
    """Claude Code stops waiting after 30 minutes of silence; a working tool keeps telling it so."""
    from archi_print_prep import server
    from archi_print_prep.core import ToolOutput

    monkeypatch.setattr(server, "HEARTBEAT_S", 0.05)
    ctx = _Ctx()

    def slow():
        time.sleep(0.4)
        return ToolOutput({"job_id": "x"}, "done")

    res = anyio.run(server._run, "build_site", {}, slow, _Out, ctx)
    assert res.content[0].text == "done"
    assert len(ctx.updates) >= 3
    assert all(m.startswith("build_site: working") for _, m in ctx.updates)
    progress = [p for p, _ in ctx.updates]
    assert all(a < b for a, b in zip(progress, progress[1:]))  # MCP wants each update higher than the last


def test_a_cancelled_call_stops_working(jobs, monkeypatch):
    """When the client cancels or gives up, the worker thread stops at its next deadline check."""
    from archi_print_prep import server
    from archi_print_prep.config import ArchiError, Deadline

    stopped = threading.Event()

    def endless():
        deadline = Deadline(30, "endless")
        try:
            while True:
                deadline.check()
                time.sleep(0.01)
        except ArchiError:
            stopped.set()
            raise

    async def call_then_give_up():
        with anyio.move_on_after(0.2):
            await server._run("endless", {}, endless, _Out, _Ctx())

    anyio.run(call_then_give_up)
    assert stopped.wait(5)
