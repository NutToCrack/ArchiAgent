<#
.SYNOPSIS
  Updates the Archi plugin to its newest version and, in the Claude desktop app, restarts the app so the new
  version loads. The plugin's /archi:update command runs it.

.DESCRIPTION
  1. Finds the Claude Code CLI: the one running this session (CLAUDE_CODE_EXECPATH), else claude on the PATH,
     else the newest copy bundled with the Claude desktop app or the VS Code extension.
  2. Runs `claude plugin marketplace update <marketplace>` and `claude plugin update <plugin>`.
  3. Reports the installed version before and after, the commits in between, the versions the running MCP
     servers were started from, and where the calling session runs (Host).
  4. With -Restart, and only for a session in the Claude desktop app (or with no Claude host at all), hands the
     restart to a separate process outside Claude's process tree, which waits, closes the app and opens it
     again. Everything running inside the app, including the session that called this script, stops then.

.PARAMETER Plugin       plugin@marketplace id. Default archi@archi-tools.
.PARAMETER PluginRoot   The calling session's plugin folder (${CLAUDE_PLUGIN_ROOT}); only used to warn when it
                        is a development folder that the update does not touch.
.PARAMETER Restart      Restart the Claude desktop app afterwards when a running server is older than the
                        installed version.
.PARAMETER Force        With -Restart: restart even when versions already match.
.PARAMETER SkipUpdate   Don't update; only report versions (and restart, with -Restart).
.PARAMETER DryRun       Show what the restart would do, without doing it.
.PARAMETER DelaySeconds Seconds the restarter waits before closing Claude. Default 5.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File update-archi.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File update-archi.ps1 -SkipUpdate -Restart -Force
#>
[CmdletBinding()]
param(
    [string]$Plugin = 'archi@archi-tools',
    [string]$PluginRoot = '',
    [switch]$Restart,
    [switch]$Force,
    [switch]$SkipUpdate,
    [switch]$DryRun,
    [int]$DelaySeconds = 5
)
$ErrorActionPreference = 'Stop'

if ($Plugin -notmatch '^[^@]+@[^@]+$') { throw "Plugin must look like name@marketplace, not '$Plugin'." }
$pluginName, $marketplace = $Plugin.Split('@')
$claudeDir = if ($env:CLAUDE_CONFIG_DIR) { $env:CLAUDE_CONFIG_DIR } else { Join-Path $env:USERPROFILE '.claude' }
$pluginsDir = Join-Path $claudeDir 'plugins'
$hostName = $env:CLAUDE_CODE_ENTRYPOINT   # claude-desktop, claude-vscode, cli, ...; empty outside Claude

function Find-ClaudeCli {
    $exec = $env:CLAUDE_CODE_EXECPATH
    if ($exec -and (Split-Path $exec -Leaf) -match '^claude(\.exe)?$' -and (Test-Path $exec)) { return $exec }
    $cmd = Get-Command claude -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    $found = @()
    # The desktop app bundles Claude Code as %LOCALAPPDATA%\Claude-Data\<profile>\claude-code\<version>\<hash>\claude.exe
    foreach ($profileDir in (Get-ChildItem "$env:LOCALAPPDATA\Claude-Data" -Directory -ErrorAction SilentlyContinue)) {
        $cc = Join-Path $profileDir.FullName 'claude-code'
        if (-not (Test-Path $cc)) { continue }
        foreach ($exe in (Get-ChildItem $cc -Recurse -Depth 2 -Filter claude.exe -ErrorAction SilentlyContinue)) {
            $found += [pscustomobject]@{ Path = $exe.FullName; Version = $exe.Directory.Parent.Name; Time = $exe.LastWriteTime }
        }
    }
    # The VS Code extension: ~\.vscode\extensions\anthropic.claude-code-<version>-<platform>\resources\native-binary\claude.exe
    foreach ($ext in (Get-ChildItem "$env:USERPROFILE\.vscode\extensions" -Directory -Filter 'anthropic.claude-code-*' -ErrorAction SilentlyContinue)) {
        $exe = Join-Path $ext.FullName 'resources\native-binary\claude.exe'
        if (Test-Path $exe) {
            $found += [pscustomobject]@{ Path = $exe; Version = ($ext.Name -replace '^anthropic\.claude-code-([\d.]+).*$', '$1'); Time = (Get-Item $exe).LastWriteTime }
        }
    }
    if (-not $found) { throw 'Claude Code CLI not found: no claude on the PATH, none bundled with the Claude desktop app and none in the VS Code extension.' }
    $best = $found | Sort-Object @{ Expression = { $v = $null; if ([version]::TryParse($_.Version, [ref]$v)) { $v } else { [version]'0.0' } } }, Time |
        Select-Object -Last 1
    return $best.Path
}

function Invoke-ClaudeCli([string[]]$CliArgs) {
    # The CLI writes warnings to stderr; with 'Stop' Windows PowerShell would turn them into errors.
    $ErrorActionPreference = 'Continue'
    & $script:cli @CliArgs
    if ($LASTEXITCODE -ne 0) { throw "claude $($CliArgs -join ' ') failed (exit $LASTEXITCODE)." }
}

function Read-JsonFile([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    return Get-Content $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Get-InstalledEntry {
    $json = Read-JsonFile (Join-Path $pluginsDir 'installed_plugins.json')
    if (-not $json) { return $null }
    $prop = $json.plugins.PSObject.Properties[$Plugin]
    if (-not $prop) { return $null }
    return @($prop.Value)[0]
}

function Get-Changes([string]$From, [string]$To) {
    # Commits between the two installed marketplace commits, newest first.
    if (-not $From -or -not $To -or $From -eq $To) { return @() }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { return @() }
    $dir = Join-Path $pluginsDir "marketplaces\$marketplace"
    $known = Read-JsonFile (Join-Path $pluginsDir 'known_marketplaces.json')
    if ($known -and $known.PSObject.Properties[$marketplace] -and $known.$marketplace.installLocation) { $dir = $known.$marketplace.installLocation }
    if (-not (Test-Path (Join-Path $dir '.git'))) { return @() }
    $ErrorActionPreference = 'Continue'
    # Claude Code keeps the marketplace as a depth-1 clone, so the old commit is usually missing: deepen it.
    & git -C $dir cat-file -e "$From^{commit}" 2>$null
    if ($LASTEXITCODE -ne 0) { & git -C $dir fetch --quiet --deepen=30 2>$null }
    $lines = @(& git -C $dir log --no-merges -n 20 --format='%h %s' "$From..$To" 2>$null)
    if ($LASTEXITCODE -ne 0) { return @() }
    return $lines
}

function Get-RunningServerVersion {
    # MCP servers of installed plugins run from <claude dir>\plugins\cache\<marketplace>\<plugin>\<version>\...
    $pattern = 'cache[\\/]+' + [regex]::Escape($marketplace) + '[\\/]+' + [regex]::Escape($pluginName) + '[\\/]+([^\\/\s"]+)'
    $versions = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine -match $pattern } |
        ForEach-Object { [regex]::Match($_.CommandLine, $pattern).Groups[1].Value } |
        Sort-Object -Unique
    return @($versions)
}

function Get-ClaudeApp {
    # Only the desktop app itself: the Store build (...\WindowsApps\Claude_<id>\app\Claude.exe) or the classic
    # installer build (...\AnthropicClaude\[app-x.y.z\]claude.exe). Claude Code binaries (bundled under
    # Claude-Data\...\claude-code, or in the VS Code / JetBrains extensions) are also claude.exe and must not be
    # touched.
    $appExe = '\\WindowsApps\\Claude_[^\\]+\\app\\Claude\.exe$|\\AnthropicClaude\\(app-[^\\]+\\)?claude\.exe$'
    $procs = Get-CimInstance Win32_Process -Filter "Name='claude.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.ExecutablePath -and $_.ExecutablePath -match $appExe }
    if (-not $procs) { return $null }
    $main = $procs | Where-Object { $_.CommandLine -notmatch '--type=' } | Select-Object -First 1
    if (-not $main) { $main = $procs | Select-Object -First 1 }
    $launch = $main.ExecutablePath
    if ($launch -match '\\WindowsApps\\') {
        # A Store (MSIX) app can't be started from its exe; start it through its AppUserModelID.
        $app = Get-StartApps -ErrorAction SilentlyContinue | Where-Object { $_.Name -eq 'Claude' -and $_.AppID -match '!' } | Select-Object -First 1
        if (-not $app) {
            $pkg = Get-AppxPackage -ErrorAction SilentlyContinue | Where-Object { $launch.StartsWith($_.InstallLocation, [StringComparison]::OrdinalIgnoreCase) } | Select-Object -First 1
            if ($pkg) {
                $appId = ($pkg | Get-AppxPackageManifest).Package.Applications.Application | Select-Object -First 1 -ExpandProperty Id
                $app = [pscustomobject]@{ AppID = "$($pkg.PackageFamilyName)!$appId" }
            }
        }
        if (-not $app) { throw "Found Claude at $launch but not its Start-menu AppID, so it can't be reopened." }
        $launch = "shell:AppsFolder\$($app.AppID)"
    }
    return [pscustomobject]@{ ExePath = $main.ExecutablePath; Launch = $launch; Pids = @($procs.ProcessId) }
}

function ConvertTo-PsLiteral([string]$Text) { return "'" + $Text.Replace("'", "''") + "'" }

# --- update -------------------------------------------------------------------------------
$before = Get-InstalledEntry
if (-not $before) {
    throw "$Plugin is not installed from its marketplace, so there is nothing to update. Install it with: claude plugin install $pluginName --marketplace NutToCrack/ArchiAgent"
}
$cli = $null
if (-not $SkipUpdate) {
    $cli = Find-ClaudeCli
    Invoke-ClaudeCli @('plugin', 'marketplace', 'update', $marketplace)
    Invoke-ClaudeCli @('plugin', 'update', $Plugin)
}
$after = Get-InstalledEntry
$changes = @(Get-Changes $before.gitCommitSha $after.gitCommitSha)
$running = Get-RunningServerVersion
$stale = @($running | Where-Object { $_ -ne $after.version })
$restartNeeded = ($stale.Count -gt 0)

Write-Output ''
Write-Output "Plugin:            $Plugin"
if ($cli) { Write-Output "CLI:               $cli" }
Write-Output "Installed before:  $($before.version)"
Write-Output "Installed now:     $($after.version)"
if ($before.version -ne $after.version) { Write-Output "UPDATED:           $($before.version) -> $($after.version)" }
elseif ($SkipUpdate) { Write-Output 'UPDATED:           no (update skipped)' }
else { Write-Output 'UPDATED:           no (already the newest version)' }
foreach ($line in $changes) { Write-Output "Change:            $line" }
if ($running.Count) { Write-Output "Running server:    $($running -join ', ')" } else { Write-Output 'Running server:    (none found)' }
if ($hostName) { Write-Output "Host:              $hostName" } else { Write-Output 'Host:              (not run from Claude)' }
if ($PluginRoot -and $PluginRoot -notmatch '[\\/]plugins[\\/]+cache[\\/]') {
    Write-Output "NOTE:              this session loads $pluginName from $PluginRoot (a development folder); the update changed the installed copy, not that folder"
}
Write-Output "RESTART_NEEDED:    $restartNeeded"

# --- restart ------------------------------------------------------------------------------
if (-not $Restart) { return }
if (-not ($restartNeeded -or $Force)) {
    Write-Output 'RESTART:           skipped (running server already matches; use -Force to restart anyway)'
    return
}
if ($hostName -and $hostName -ne 'claude-desktop') {
    Write-Output "RESTART:           skipped (this session runs in $hostName, not the Claude desktop app; restart Claude Code there)"
    return
}
$app = Get-ClaudeApp
if (-not $app) { throw 'The Claude desktop app is not running, so there is nothing to restart.' }

$log = Join-Path $env:TEMP 'claude-restart.log'
$restarter = Join-Path $env:TEMP 'claude-restart.ps1'
$logLit = ConvertTo-PsLiteral $log
$exeLit = ConvertTo-PsLiteral $app.ExePath
$launchLit = ConvertTo-PsLiteral $app.Launch
$body = @"
`$ErrorActionPreference = 'Continue'
Start-Sleep -Seconds $DelaySeconds
"`$(Get-Date -Format o) closing Claude (" + $exeLit + ")" | Out-File $logLit -Append -Encoding utf8
`$appProcs = { Get-CimInstance Win32_Process -Filter "Name='claude.exe'" | Where-Object { `$_.ExecutablePath -eq $exeLit } }
foreach (`$p in (& `$appProcs)) { try { (Get-Process -Id `$p.ProcessId).CloseMainWindow() | Out-Null } catch {} }
for (`$i = 0; `$i -lt 20 -and (& `$appProcs); `$i++) { Start-Sleep -Milliseconds 500 }
foreach (`$p in (& `$appProcs)) { Stop-Process -Id `$p.ProcessId -Force -ErrorAction SilentlyContinue }
for (`$i = 0; `$i -lt 30 -and (& `$appProcs); `$i++) { Start-Sleep -Milliseconds 500 }
Start-Sleep -Seconds 2
"`$(Get-Date -Format o) opening Claude (" + $launchLit + ")" | Out-File $logLit -Append -Encoding utf8
Start-Process explorer.exe -ArgumentList $launchLit
"@

if ($DryRun) {
    Write-Output "RESTART (dry run): would close Claude ($($app.ExePath), $($app.Pids.Count) processes) after $DelaySeconds s and reopen $($app.Launch)"
    return
}
Set-Content -Path $restarter -Value $body -Encoding UTF8
# Start through WMI so the restarter is not a child of Claude and survives Claude closing.
$cmdLine = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$restarter`""
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmdLine }
if ($res.ReturnValue -ne 0) { throw "Couldn't start the restarter (Win32_Process.Create returned $($res.ReturnValue))." }
Write-Output "RESTART:           Claude closes in $DelaySeconds s and reopens (restarter pid $($res.ProcessId), log $log)"
