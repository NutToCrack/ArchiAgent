"""Build what the Claude desktop app needs: one zip per skill, and the MCP server entry for its config.

    servers/print_prep/.venv/Scripts/python scripts/build_claude_app.py

Writes dist/skills/<skill>.zip (upload in Settings > Capabilities > Skills) and dist/claude_desktop_config.json
(paste into Settings > Developer > Edit Config). The server runs from this repo's dev venv, so it always runs the
current code and needs no uv. Rerun after changing a skill.
"""

import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIST = REPO / "dist"


def main() -> int:
    venv_python = REPO / "servers" / "print_prep" / ".venv" / ("Scripts/python.exe" if sys.platform == "win32"
                                                              else "bin/python")
    if not venv_python.is_file():
        print(f"No dev venv at {venv_python}; create it first (README, Development).")
        return 1
    (DIST / "skills").mkdir(parents=True, exist_ok=True)
    for skill in sorted(d for d in (REPO / "skills").iterdir() if (d / "SKILL.md").is_file()):
        out = DIST / "skills" / f"{skill.name}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(skill.rglob("*")):
                if f.is_file():
                    z.write(f, f"{skill.name}/{f.relative_to(skill).as_posix()}")  # the skill folder at the root
        print("skill:", out)
    config = {"mcpServers": {"archi-print-prep": {
        "command": str(venv_python),
        "args": ["-m", "archi_print_prep.server"],
        "env": {"ARCHI_JOBS_DIR": str(REPO / "jobs")},
    }}}
    path = DIST / "claude_desktop_config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("config:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
