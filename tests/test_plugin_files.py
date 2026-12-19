"""The plugin manifest, marketplace, MCP server config and skills follow the rules in the spec."""

import json
import os
import re
import shutil
import subprocess

import pytest

from conftest import REPO

SKILLS = sorted(d for d in (REPO / "skills").iterdir() if d.is_dir())
COMMANDS = sorted((REPO / "commands").glob("*.md"))
UPDATE_SCRIPT = REPO / "scripts" / "update-archi.ps1"
needs_powershell = pytest.mark.skipif(shutil.which("powershell") is None, reason="needs Windows PowerShell")


def _frontmatter(text: str) -> dict[str, str]:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert m, "SKILL.md must start with YAML frontmatter"
    return dict(line.split(": ", 1) for line in m.group(1).splitlines())


def test_manifests_parse():
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert plugin["name"] == "archi"
    assert market["plugins"][0]["name"] == plugin["name"] and market["plugins"][0]["source"] == "./"
    assert plugin["userConfig"]["printer_api_key"]["sensitive"] is True
    # only the manifests live in .claude-plugin/
    assert {p.name for p in (REPO / ".claude-plugin").iterdir()} == {"plugin.json", "marketplace.json"}


def test_mcp_servers_point_at_real_servers():
    # The servers are declared in plugin.json, not in a root .mcp.json: Claude Code would also load a root
    # .mcp.json as this repo's own project config, where ${CLAUDE_PLUGIN_ROOT} is not set and the server fails.
    assert not (REPO / ".mcp.json").exists()
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    for name, cfg in plugin["mcpServers"].items():
        args = cfg["args"]
        assert cfg["command"] == "uvx" and args[args.index("--python") + 1] == "3.12", name
        src = args[args.index("--from") + 1].replace("${CLAUDE_PLUGIN_ROOT}/", "")
        pyproject = (REPO / src / "pyproject.toml").read_text(encoding="utf-8")
        script = re.escape(args[-1])
        assert re.search(rf"^\[project\.scripts\][^\[]*^{script}\s*=", pyproject, re.M), name
        # uvx caches a local build; without cache keys on the sources it keeps running stale code
        assert re.search(r'^cache-keys = \[.*"src/\*\*/\*\.py"', pyproject, re.M), name


def test_the_skills_are_present():
    assert {d.name for d in SKILLS} == {"printing-architectural-models", "building-site-context",
                                        "modelling-from-drawings"}


@pytest.mark.parametrize("skill", SKILLS, ids=lambda d: d.name)
def test_skill_rules(skill):
    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    fm = _frontmatter(text)
    assert fm["name"] == skill.name
    assert re.fullmatch(r"[a-z0-9-]{1,64}", fm["name"])
    assert "anthropic" not in fm["name"] and "claude" not in fm["name"]
    assert len(fm["description"]) <= 200
    assert "<" not in fm["description"]
    assert len(text.splitlines()) < 500
    for link in re.findall(r"\]\((references/[^)]+)\)", text):
        assert (skill / link).is_file(), link
    # tools are named in full; `/archi:...` is a slash command, not a tool
    for tool in re.findall(r"`(?<!/)(archi[a-z-]*:[a-z_]+)`", text):
        server, name = tool.split(":")
        assert server in {"archi", "archi-image", "archi-slicer", "archi-printer", "archi-compliance"}


@pytest.mark.parametrize("skill", SKILLS, ids=lambda d: d.name)
def test_skill_names_only_existing_tools(skill):
    import anyio

    from archi.server import mcp  # noqa: F401  (import registers the tools)
    from archi_compliance.server import mcp as compliance_mcp
    from archi_image.server import mcp as image_mcp
    from archi_printer.server import mcp as printer_mcp
    from archi_slicer.server import mcp as slicer_mcp

    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    used = set(re.findall(r"(?<!/)\barchi:([a-z_]+)", text))
    assert used and used <= {t.name for t in anyio.run(mcp.list_tools)}
    for server, server_mcp in (("archi-image", image_mcp), ("archi-slicer", slicer_mcp),
                               ("archi-printer", printer_mcp), ("archi-compliance", compliance_mcp)):
        names = {t.name for t in anyio.run(server_mcp.list_tools)}
        named = set(re.findall(rf"(?<!/)\b{server}:([a-z_]+)", text))
        assert named <= names, named - names


def test_update_command_present():
    assert [c.stem for c in COMMANDS] == ["context", "drawings", "model", "print", "project", "update"]


@pytest.mark.parametrize("command", COMMANDS, ids=lambda p: p.stem)
def test_command_rules(command):
    text = command.read_text(encoding="utf-8")
    fm = _frontmatter(text)
    assert 0 < len(fm["description"]) <= 200 and "<" not in fm["description"]
    # the files it runs ship with the plugin
    shipped = re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([\w./-]+)", text)
    for rel in shipped:
        assert (REPO / rel).is_file(), rel


def test_update_script_is_ascii():
    # Windows PowerShell reads a script without a BOM in the ANSI code page
    UPDATE_SCRIPT.read_bytes().decode("ascii")


def _run_update(tmp_path, *args, installed=True):
    plugins = tmp_path / "plugins"
    plugins.mkdir(exist_ok=True)
    entries = {"archi@archi-tools": [{"scope": "user", "version": "0.6.0", "gitCommitSha": "abc"}]} if installed else {}
    (plugins / "installed_plugins.json").write_text(json.dumps({"version": 2, "plugins": entries}), encoding="utf-8")
    env = {**os.environ, "CLAUDE_CONFIG_DIR": str(tmp_path), "CLAUDE_CODE_ENTRYPOINT": "claude-vscode"}
    return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(UPDATE_SCRIPT), *args],
                          capture_output=True, text=True, env=env, timeout=120)


@needs_powershell
def test_update_script_reports_and_restarts_only_the_desktop_app(tmp_path):
    out = _run_update(tmp_path, "-SkipUpdate", "-PluginRoot", str(REPO), "-Restart", "-Force")
    assert out.returncode == 0, out.stderr
    assert "Installed now:     0.6.0" in out.stdout and "UPDATED:           no (update skipped)" in out.stdout
    assert "Host:              claude-vscode" in out.stdout
    assert "a development folder" in out.stdout
    assert "RESTART:           skipped (this session runs in claude-vscode" in out.stdout


@needs_powershell
def test_update_script_stops_when_not_installed(tmp_path):
    out = _run_update(tmp_path, "-SkipUpdate", installed=False)
    assert out.returncode != 0 and "is not installed from its marketplace" in out.stderr


def test_no_secrets_in_repo():
    for path in [*REPO.glob("*.json"), *REPO.glob(".claude-plugin/*.json"), *(REPO / "skills").rglob("*.md")]:
        assert not re.search(r"(?i)api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9]{16,}", path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("value", ["", "${user_config.jobs_dir}"])
def test_jobs_folder_defaults_when_the_setting_is_empty(monkeypatch, tmp_path, value):
    from archi import config

    monkeypatch.setattr(config, "DEFAULT_JOBS_DIR", tmp_path / "Archi" / "jobs")
    monkeypatch.setenv("ARCHI_HOME", value)
    assert config.jobs_dir() == (tmp_path / "Archi" / "jobs").resolve() and config.jobs_dir().is_dir()
