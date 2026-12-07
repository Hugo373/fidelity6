<#
.SYNOPSIS
  Developer benchmark launcher for VIctory (isolates shader cache and records tee'd logs for gate6.py / phase0_gate.py).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\launch.ps1 -Manual -LogPath logs\cand.log
#>
param(
    [string]$Exe = $env:VICTORY_EXE,
    [string]$GameDir = $env:VICTORY_GAME_DIR,
    [ValidateSet('series-x', 'series-s')][string]$Console = 'series-x',
    [string]$Cache = 'cache-fidelity',
    [string]$LogPath = '',
    [string]$KeysFile = '',
    [switch]$Manual,
    [switch]$NoPreset
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

$candidates = @()
if ($env:CARGO_TARGET_DIR) {
    $candidates += Join-Path $env:CARGO_TARGET_DIR 'diag\victory.exe'
    $candidates += Join-Path $env:CARGO_TARGET_DIR 'release\victory.exe'
}
$candidates += @(
    (Join-Path $repoRoot 'target\diag\victory.exe'),
    (Join-Path $repoRoot 'target\release\victory.exe'),
    (Join-Path $repoRoot 'victory.exe')
)
$runner = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $runner) {
    throw "victory.exe not found. Build first with:`n  cargo build --profile diag --locked -p victory --features diagnostics"
}

if (-not $Exe) {
    if (-not $GameDir) {
        $toml = Join-Path $repoRoot 'victory.toml'
        if (Test-Path -LiteralPath $toml -PathType Leaf) {
            $m = Select-String -LiteralPath $toml -Pattern '^\s*game_dir\s*=\s*[''"]([^''"]+)[''"]' | Select-Object -First 1
            if ($m) { $GameDir = $m.Matches[0].Groups[1].Value }
        }
    }
    if ($GameDir -and (Test-Path -LiteralPath $GameDir -PathType Container)) {
        $first = Get-ChildItem -LiteralPath $GameDir -Filter '*.exe' -File | Select-Object -First 1
        if ($first) { $Exe = $first.FullName }
    }
}
if (-not $Exe -or -not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
    throw 'Title executable not found. Pass -Exe <path>, -GameDir <dir>, or configure game_dir in victory.toml.'
}
$Exe = (Resolve-Path -LiteralPath $Exe).Path

if (-not $env:VICTORY_CACHE_DIR) {
    $env:VICTORY_CACHE_DIR = Join-Path $env:LOCALAPPDATA ("victory\" + $Cache)
}
if (-not $NoPreset -and -not $env:VICTORY_BVH_BUILDER) {
    $env:VICTORY_BVH_BUILDER = '1'
}
if ($Manual -or -not $KeysFile) {
    Remove-Item Env:VICTORY_KEYS -ErrorAction SilentlyContinue
} else {
    $env:VICTORY_KEYS = (Resolve-Path -LiteralPath $KeysFile).Path
}

if (-not $LogPath) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $logDir = Join-Path $repoRoot 'logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $LogPath = Join-Path $logDir ("session-$stamp.log")
} else {
    $parent = Split-Path -Parent $LogPath
    if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
}

$envDump = [IO.Path]::ChangeExtension($LogPath, '.launcher.txt')
Get-ChildItem env: | Where-Object { $_.Name -like 'VICTORY_*' } | Sort-Object Name |
    ForEach-Object { "$($_.Name)=$($_.Value)" } | Out-File -LiteralPath $envDump -Encoding utf8

$cliArgs = @('run', $Exe, '--console', $Console, '--execute')
if ($NoPreset) { $cliArgs += '--no-preset' }

Write-Host "--- runner:  $runner"
Write-Host "--- console: $Console (no-preset: $NoPreset)"
Write-Host "--- cache:   $env:VICTORY_CACHE_DIR"
Write-Host "--- log:     $LogPath"

& $runner @cliArgs 2>&1 | Tee-Object -FilePath $LogPath
exit $LASTEXITCODE
