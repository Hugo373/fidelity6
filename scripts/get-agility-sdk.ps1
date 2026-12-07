# Downloads Microsoft's D3D12 Agility SDK runtime (D3D12Core.dll and
# d3d12SDKLayers.dll) from NuGet into D3D12\ beside victory.exe (and beside
# test binaries in target\<profile>\deps).
#
# Required on Windows 10 when building with `--features agility-sdk`, because
# inbox Windows 10 D3D12 lacks Shader Model 6.6 bindless descriptor heaps.
# The Microsoft DLLs are governed by the NuGet package license and are
# git-ignored (never committed; see CONTRIBUTING.md).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\get-agility-sdk.ps1 [-Build release|diag|debug]
param(
    [ValidateSet('release', 'diag', 'debug')]
    [string[]]$Build = @('release', 'diag', 'debug')
)

$ErrorActionPreference = 'Stop'
# Keep the middle version component synchronized with D3D12SDKVersion in apps/victory/src/agility.rs.
$version = '1.619.6'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$targetRoot = if ($env:CARGO_TARGET_DIR) {
    if ([IO.Path]::IsPathRooted($env:CARGO_TARGET_DIR)) { $env:CARGO_TARGET_DIR }
    else { Join-Path $repoRoot $env:CARGO_TARGET_DIR }
} else {
    Join-Path $repoRoot 'target'
}

$targets = $Build | ForEach-Object {
    $dir = Join-Path $targetRoot $_
    $dir
    Join-Path $dir 'deps'
} | Where-Object { Test-Path $_ }

if (-not $targets) {
    throw "No build directories found under '$targetRoot'. Build victory first: cargo build --release --locked -p victory --features agility-sdk"
}

$work = Join-Path ([IO.Path]::GetTempPath()) "victory-agility-$version"
New-Item -ItemType Directory -Force $work | Out-Null
$package = Join-Path $work 'package.zip'
if (-not (Test-Path $package)) {
    $url = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/$version/microsoft.direct3d.d3d12.$version.nupkg"
    Write-Host "Downloading D3D12 Agility SDK $version from nuget.org..."
    Invoke-WebRequest -Uri $url -OutFile $package -UseBasicParsing
}

$unpacked = Join-Path $work 'unpacked'
if (-not (Test-Path (Join-Path $unpacked 'build\native\bin\x64\D3D12Core.dll'))) {
    Expand-Archive -Path $package -DestinationPath $unpacked -Force
}

foreach ($target in $targets) {
    $into = Join-Path $target 'D3D12'
    New-Item -ItemType Directory -Force $into | Out-Null
    foreach ($dll in 'D3D12Core.dll', 'd3d12SDKLayers.dll') {
        Copy-Item -Force (Join-Path $unpacked "build\native\bin\x64\$dll") $into
    }
    Write-Host "Installed Agility SDK $version -> $((Resolve-Path $into).Path)"
}
