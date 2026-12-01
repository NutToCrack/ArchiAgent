"""The plugin manifest, marketplace, MCP server config and skills follow the rules in the spec."""

import json
import re

import pytest

from conftest import REPO

SKILLS = sorted(d for d in (REPO / "skills").iterdir() if d.is_dir())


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


def test_both_skills_present():
    assert {d.name for d in SKILLS} == {"printing-architectural-models", "preparing-site-models"}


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
    # tools are named in full
    for tool in re.findall(r"`(archi-[a-z-]+:[a-z_]+)`", text):
        server, name = tool.split(":")
        assert server in {"archi-print-prep", "archi-slicer", "archi-printer"}


@pytest.mark.parametrize("skill", SKILLS, ids=lambda d: d.name)
def test_skill_names_only_existing_print_prep_tools(skill):
    from archi_print_prep.server import mcp  # noqa: F401  (import registers the tools)
    import anyio

    names = {t.name for t in anyio.run(mcp.list_tools)}
    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    used = set(re.findall(r"archi-print-prep:([a-z_]+)", text))
    assert used and used <= names, used - names


def test_no_secrets_in_repo():
    for path in [*REPO.glob("*.json"), *REPO.glob(".claude-plugin/*.json"), *(REPO / "skills").rglob("*.md")]:
        assert not re.search(r"(?i)api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9]{16,}", path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("value", ["", "${user_config.jobs_dir}"])
def test_jobs_folder_defaults_when_the_setting_is_empty(monkeypatch, tmp_path, value):
    from archi_print_prep import config

    monkeypatch.setattr(config, "DEFAULT_JOBS_DIR", tmp_path / "Archi" / "jobs")
    monkeypatch.setenv("ARCHI_JOBS_DIR", value)
    assert config.jobs_dir() == (tmp_path / "Archi" / "jobs").resolve() and config.jobs_dir().is_dir()
