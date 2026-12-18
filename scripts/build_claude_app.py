"""Build what the Claude desktop app needs: one zip per skill, and the MCP server entry for its config.

    servers/archi/.venv/Scripts/python scripts/build_claude_app.py [--language pl] [--printer creality-k2-0.4]

Writes dist/skills/<skill>.zip (upload in Settings > Capabilities > Skills) and dist/claude_desktop_config.json
(paste into Settings > Developer > Edit Config). The server runs from this repo's dev venv, so it always runs the
current code and needs no uv. Rerun after changing a skill. --language and --printer set what the plugin settings
set in Claude Code: the language of reports and previews, and the user's printer.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DIST = REPO / "dist"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--language", default="", help="language of reports and previews, e.g. en or pl")
    ap.add_argument("--printer", default="", help="printer profile id, e.g. creality-k2-0.4")
    args = ap.parse_args()
    venv_python = REPO / "servers" / "archi" / ".venv" / ("Scripts/python.exe" if sys.platform == "win32"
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
    env = {"ARCHI_HOME": str(REPO / "jobs")}
    if args.language:
        env["ARCHI_LANGUAGE"] = args.language
    if args.printer:
        env["ARCHI_PRINTER"] = args.printer
    # the other servers run from the same venv, with their own source folder on the path, so the desktop app
    # gets all four without a second environment
    def with_src(name: str) -> dict[str, str]:
        return {**env, "PYTHONPATH": str(REPO / "servers" / name / "src")}

    config = {"mcpServers": {
        "archi": {"command": str(venv_python), "args": ["-m", "archi.server"], "env": env},
        "archi-image": {"command": str(venv_python), "args": ["-m", "archi_image.server"],
                        "env": with_src("archi-image")},
        "archi-slicer": {"command": str(venv_python), "args": ["-m", "archi_slicer.server"],
                         "env": with_src("archi-slicer")},
        "archi-printer": {"command": str(venv_python), "args": ["-m", "archi_printer.server"],
                          "env": with_src("archi-printer")},
    }}
    path = DIST / "claude_desktop_config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("config:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
