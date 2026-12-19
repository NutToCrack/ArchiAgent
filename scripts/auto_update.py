"""Archi's automatic update, run by the plugin's SessionStart hook (hooks/hooks.json).

At the start of a Claude session (not on resume, clear or compact) it does two things, quickly:

1. If Archi was updated since this session's servers started, it says so once: the new version is installed and
   loads when Claude starts again.
2. If the last check was more than a day ago, it starts the update in a detached process and returns at once, so
   starting Claude never waits for the network. That process runs `claude plugin marketplace update` and
   `claude plugin update`; the next session then finds the new version in step 1.

It never restarts Claude: that closes every running session. Standard library only.

Switch it off with ARCHI_AUTO_UPDATE=0 in the environment, or by creating a file named auto-update.off in the
state folder (CLAUDE_PLUGIN_DATA, else ~/.claude/plugins/data/archi-archi-tools).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PLUGIN = "archi@archi-tools"
INTERVAL_S = 24 * 3600
CLI_TIMEOUT_S = 300


def claude_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def state_dir() -> Path:
    return Path(os.environ.get("CLAUDE_PLUGIN_DATA") or claude_dir() / "plugins" / "data" / "archi-archi-tools")


def enabled() -> bool:
    if os.environ.get("ARCHI_AUTO_UPDATE", "").strip().lower() in ("0", "off", "false", "no"):
        return False
    return not (state_dir() / "auto-update.off").exists()


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def installed_version() -> str | None:
    """The version Claude Code has installed, or None when Archi is not installed from its marketplace."""
    entries = read_json(claude_dir() / "plugins" / "installed_plugins.json").get("plugins", {}).get(PLUGIN)
    if not entries or not isinstance(entries, list) or not isinstance(entries[0], dict):
        return None
    return entries[0].get("version")


def running_version() -> str | None:
    """The version this session loaded: the folder name in plugins/cache/<marketplace>/<plugin>/<version>."""
    root = os.environ.get("CLAUDE_PLUGIN_ROOT", "")
    p = Path(root)
    if root and p.parent.name == "archi" and p.parent.parent.name == "archi-tools":
        return p.name
    return None  # a development folder (--plugin-dir): nothing to compare


def find_claude() -> str | None:
    exe = os.environ.get("CLAUDE_CODE_EXECPATH", "")
    if exe and Path(exe).name.lower() in ("claude", "claude.exe") and Path(exe).is_file():
        return exe
    found = shutil.which("claude")
    if found:
        return found
    if sys.platform == "win32":  # bundled with the desktop app or the VS Code extension
        local = os.environ.get("LOCALAPPDATA", "")
        candidates = list(Path(local, "Claude-Data").glob("*/claude-code/*/*/claude.exe")) if local else []
        candidates += list((Path.home() / ".vscode" / "extensions").glob(
            "anthropic.claude-code-*/resources/native-binary/claude.exe"))
        if candidates:
            return str(max(candidates, key=lambda c: c.stat().st_mtime))
    return None


def due(state: dict, now: float) -> bool:
    last = state.get("last_check")
    return not isinstance(last, (int, float)) or now - last >= INTERVAL_S or last > now


def run_update(cli: str) -> tuple[bool, str]:
    """Update marketplace and plugin with the Claude CLI. Returns (ok, last output line)."""
    market = PLUGIN.split("@")[1]
    out = ""
    for args in (["plugin", "marketplace", "update", market], ["plugin", "update", PLUGIN]):
        try:
            r = subprocess.run([cli, *args], capture_output=True, text=True, timeout=CLI_TIMEOUT_S,
                               stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
        except (OSError, subprocess.SubprocessError) as e:
            return False, f"{type(e).__name__}: {e}"
        lines = (r.stdout or r.stderr or "").strip().splitlines()
        out = lines[-1] if lines else ""
        if r.returncode != 0:
            return False, f"claude {' '.join(args)} exited {r.returncode}: {out}"
    return True, out


def worker() -> int:
    """The detached process: update, then record the result."""
    state_path = state_dir() / "state.json"
    state = read_json(state_path)
    before = installed_version()
    cli = find_claude()
    if cli is None:
        ok, note = False, "Claude Code CLI not found"
    else:
        ok, note = run_update(cli)
    after = installed_version()
    state.update(last_result="ok" if ok else "failed", last_note=note, last_finished=time.time(),
                 updated_from=before if after != before else state.get("updated_from"),
                 updated_to=after if after != before else state.get("updated_to"))
    write_state(state)
    return 0 if ok else 1


def write_state(state: dict) -> None:
    try:
        state_dir().mkdir(parents=True, exist_ok=True)
        (state_dir() / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass  # a read-only home must not break starting Claude


def spawn_worker() -> None:
    kwargs: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                    "cwd": str(state_dir() if state_dir().is_dir() else Path.home())}
    if sys.platform == "win32":
        kwargs["creationflags"] = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                                   | subprocess.CREATE_NO_WINDOW)
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "--worker"], **kwargs)


def hook(now: float | None = None) -> dict | None:
    """What the SessionStart hook prints, as a dict, or None for nothing. Starts the worker when a check is due."""
    now = time.time() if now is None else now
    if not enabled():
        return None
    message = None
    installed, running = installed_version(), running_version()
    if installed is None:
        return None  # not installed from the marketplace: there is nothing to update
    if running and installed != running:
        message = (f"Archi {installed} is installed; this session still runs {running}. "
                   "Restart Claude (or start a new conversation) to load it. /archi:update says what is new.")
    state = read_json(state_dir() / "state.json")
    if due(state, now):
        state["last_check"] = now  # first, so a failing worker is not retried on every session
        write_state(state)
        try:
            spawn_worker()
        except OSError:
            pass
    if message is None:
        return None
    return {"systemMessage": message,
            "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": message}}


def main(argv: list[str]) -> int:
    if "--worker" in argv:
        return worker()
    try:
        out = hook()
    except Exception:  # an update helper must never stop a session from starting
        return 0
    if out:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
