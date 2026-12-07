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
        site_schema = tools["build_site"].input_schema["properties"]
        assert "datum_h" in site_schema  # one height frame for the jobs of a grid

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


def test_the_gil_is_why_tools_run_in_their_own_process():
    """manifold3d keeps the GIL through its native calls, so a heavy call in one thread stalls every other thread
    of the server: other calls, and the event loop that sends progress. That's why each call gets a process."""
    import manifold3d as mf
    import numpy as np

    rng = np.random.default_rng(1)
    squares = [mf.CrossSection([np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]])])
               for x, y, s in zip(*rng.uniform(0, 400, (2, 3000)), rng.uniform(2, 8, 3000))]
    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        union = mf.CrossSection.batch_boolean(squares, mf.OpType.Add)
        union.offset(0.3, mf.JoinType.Round, circular_segments=64).offset(-0.3, mf.JoinType.Round,
                                                                          circular_segments=64)
    finally:
        stop.set()
        ticker.join()
    assert max(b - a for a, b in zip(ticks, ticks[1:])) > 0.1  # a 1 ms ticker stalled for over 100 ms


def test_tools_run_in_their_own_process(jobs):
    from archi_print_prep import server
    from fixtures import stand_in_tools as t

    res = anyio.run(server._run, "where", {}, t.where, _Out, _Ctx())
    assert res.structured_content["job_id"] != str(os.getpid())
    # whatever a tool prints goes to stderr, never into the reply
    assert anyio.run(server._run, "noisy", {}, t.noisy, _Out, _Ctx()).content[0].text == "a clean result"


def test_errors_come_back_from_the_process(jobs):
    from mcp.server.mcpserver.exceptions import ToolError

    from archi_print_prep import server
    from fixtures import stand_in_tools as t

    try:
        anyio.run(server._run, "refused", {}, t.refused, _Out, _Ctx())
        raise AssertionError("no error")
    except ToolError as exc:
        assert str(exc) == "Use a smaller area."
    try:
        anyio.run(server._run, "broken", {}, t.broken, _Out, _Ctx())
        raise AssertionError("no error")
    except ToolError as exc:
        assert "failed unexpectedly (ValueError: boom)" in str(exc)


def test_a_call_stuck_past_the_time_limit_is_stopped(jobs, monkeypatch):
    """A long native step never reaches a deadline check; the server stops the process instead (it once ran
    14.7 hours against a 4-hour limit)."""
    from mcp.server.mcpserver.exceptions import ToolError

    from archi_print_prep import server
    from fixtures import stand_in_tools as t

    monkeypatch.setattr(server, "HEARTBEAT_S", 0.05)
    monkeypatch.setattr(server, "KILL_GRACE_S", 0.2)
    monkeypatch.setenv("ARCHI_MAX_SECONDS", "1")
    start = time.monotonic()
    try:
        anyio.run(server._run, "build_site", {"seconds": 60.0}, t.stuck, _Out, _Ctx())
        raise AssertionError("no error")
    except ToolError as exc:
        assert "took longer than 1 s and was stopped" in str(exc)
    assert time.monotonic() - start < 20


def test_a_cancelled_call_stops_its_process(jobs, tmp_path, monkeypatch):
    from archi_print_prep import server
    from fixtures import stand_in_tools as t

    monkeypatch.setattr(server, "KILL_GRACE_S", 30.0)  # it stops by itself, at its next deadline check
    marker = tmp_path / "stopped"

    async def call_then_give_up():
        with anyio.move_on_after(4.0):
            await server._run("endless", {"marker": str(marker)}, t.endless, _Out, _Ctx())

    anyio.run(call_then_give_up)
    for _ in range(200):
        if marker.is_file():
            break
        time.sleep(0.05)
    assert marker.read_text(encoding="utf-8") == "stopped"


def test_calls_past_the_parallel_limit_wait_their_turn(jobs, monkeypatch):
    from archi_print_prep import server
    from fixtures import stand_in_tools as t

    monkeypatch.setattr(server, "HEARTBEAT_S", 0.1)
    monkeypatch.setenv("ARCHI_MAX_PARALLEL", "1")
    contexts = [_Ctx(), _Ctx()]
    finished = []

    async def both():
        async def call(ctx):
            await server._run("build_site", {"seconds": 1.5}, t.stuck, _Out, ctx)
            finished.append(time.monotonic())

        async with anyio.create_task_group() as tg:
            for ctx in contexts:
                tg.start_soon(call, ctx)

    anyio.run(both)
    assert finished[1] - finished[0] > 1.2  # one after the other
    messages = [m for ctx in contexts for _, m in ctx.updates]
    assert any("waiting for another call" in m for m in messages)
