---
description: Update Archi to its newest version and restart Claude so the new version loads
---

# Update Archi

Update the Archi plugin (`archi@archi-tools`, from github.com/NutToCrack/ArchiAgent) and get the new version
running. Talk to the user in their own language. Archi's folder in this session: `${CLAUDE_PLUGIN_ROOT}`

## 1. Update

**Windows:** run

```
powershell -NoProfile -ExecutionPolicy Bypass -File "${CLAUDE_PLUGIN_ROOT}/scripts/update-archi.ps1" -PluginRoot "${CLAUDE_PLUGIN_ROOT}"
```

It prints summary lines:
- `Installed before` and `Installed now`, then `UPDATED`;
- one `Change` line per commit since the installed version;
- `Running server`: the versions the live Archi servers were started from;
- `Host`: where this session runs;
- `RESTART_NEEDED`.

**macOS and Linux:** note the version of `archi@archi-tools` in `~/.claude/plugins/installed_plugins.json`.
Then run `claude plugin marketplace update archi-tools` and `claude plugin update archi@archi-tools`, and read
the version again. If `claude` isn't on the PATH, use the binary in `$CLAUDE_CODE_EXECPATH`.

If it updated, tell the user in a few plain sentences what the new version brings, from the `Change` lines.
Don't list commit hashes. If nothing is new and `RESTART_NEEDED` is False, say Archi is up to date and stop,
unless the user asked for a restart (for example, to apply a plugin setting).

## 2. Load the new version

Claude loads plugins at start, so this session runs the old version until Claude starts again. Pick by
`Host` (`$CLAUDE_CODE_ENTRYPOINT` on macOS and Linux):

- **`claude-desktop` on Windows (the Claude desktop app).** A restart closes the app. That ends this turn and
  every running session. So first tell the user three things:
  - what was updated;
  - that Claude will close and open again in a few seconds;
  - that they should send a message afterwards to carry on.

  Then, as the last thing in the turn, run the same command with `-SkipUpdate -Restart -Force` added. If the
  restart fails, `%TEMP%\claude-restart.log` shows how far it got. The user can always open Claude from the
  Start menu.
- **`claude-desktop` on macOS:** ask the user to quit Claude fully (Cmd+Q) and open it again.
- **`claude-vscode`:** ask the user to start a new Claude Code conversation, or run *Developer: Reload Window*.
- **`cli` or anything else:** ask the user to exit Claude Code and start it again. `claude --continue` resumes
  this conversation.

## 3. After the restart

When the user writes again, check that the new server is live. On Windows, the Archi server's command line
contains `cache/archi-tools/archi/<new version>/`:

```
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'uvx.*archi' } | Select-Object -ExpandProperty CommandLine"
```

On macOS and Linux: `ps -ax -o command | grep 'uvx.*archi'`.

The tool list shown to you can lag behind the server for a moment; trust the server's command line.
