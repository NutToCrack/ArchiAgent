"""Talk to the server over stdio, the way Claude Code does."""

import json
import os
import sys

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

TOOLS = {"inspect_model", "plan_print", "prepare_model", "check_printability", "render_preview", "export_job",
         "fetch_site_data", "build_site", "export_site_model"}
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
