<#
.SYNOPSIS
  Builds the Gatoino desktop simulator for Windows.

.DESCRIPTION
  Produces dist\gatoino-sim-windows\gatoino-sim.exe (and a .zip of that
  folder): a single .exe with OpenCV linked in, no DLLs, nothing to install.

  Needs only Visual Studio 2022 or newer (Community is fine) or the Visual
  Studio Build Tools, with the "Desktop development with C++" workload. CMake
  comes with it; OpenCV is downloaded and built once (about 10 minutes) into
  %LOCALAPPDATA%\gatoino-sim-deps.

  Run it by double-clicking build-sim.cmd, or from PowerShell:
      powershell -ExecutionPolicy Bypass -File examples\gatoino\windows\build-sim.ps1

  GitHub Actions builds with this same script (.github/workflows/gatoino-sim-windows.yml).
#>
param(
    [string]$DepsDir = (Join-Path $env:LOCALAPPDATA 'gatoino-sim-deps'),
    [string]$BuildDir = (Join-Path $PSScriptRoot '..\build-windows'),
    [string]$OutDir = (Join-Path $PSScriptRoot '..\dist'),
    # Only build (or check) the static OpenCV, then stop. Used by CI to cache it.
    [switch]$OpenCVOnly
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$AppDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

# --- Find Visual Studio (with the C++ tools) and its CMake -------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = $null
if (Test-Path $vswhere) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -format json | ConvertFrom-Json | Select-Object -First 1
}
if ($null -eq $vs) {
    throw @'
Visual Studio with C++ tools was not found.
Install Visual Studio 2022 Community or the Build Tools with the "Desktop development with C++" workload:
    https://visualstudio.microsoft.com/downloads/
or from a terminal:
    winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
'@
}

$cmake = Join-Path $vs.installationPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (-not (Test-Path $cmake)) {
    $onPath = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($null -eq $onPath) {
        throw 'CMake not found. Add "C++ CMake tools for Windows" in the Visual Studio Installer, or install CMake from https://cmake.org/download/'
    }
    $cmake = $onPath.Source
}

# Pick the generator for this Visual Studio ("Visual Studio 17 2022",
# "Visual Studio 18 2026", ...) from the ones this CMake knows.
$vsMajor = $vs.installationVersion.Split('.')[0]
$vsGenerator = & $cmake --help | ForEach-Object {
    if ($_ -match "^\*?\s*(Visual Studio $vsMajor \d{4})\b") { $Matches[1] }
} | Select-Object -First 1
if (-not $vsGenerator) {
    throw "$cmake does not support Visual Studio $vsMajor ($($vs.displayName)). Update Visual Studio or install a newer CMake."
}
$generator = @('-G', $vsGenerator, '-A', 'x64', "-DCMAKE_GENERATOR_INSTANCE=$($vs.installationPath)")
Write-Host "Using $($vs.displayName) ($($vs.installationVersion)), generator '$vsGenerator'"
Write-Host "Using $cmake"

# --- OpenCV (static, built once) --------------------------------------------
$opencvDir = & (Join-Path $PSScriptRoot 'build-opencv.ps1') -CMake $cmake -GeneratorArgs $generator -DepsDir $DepsDir
if (-not $opencvDir) { throw 'OpenCV build did not produce a CMake package' }
if ($OpenCVOnly) { Write-Host "OpenCV ready: $opencvDir"; return }

# --- gatoino-sim -------------------------------------------------------------
Write-Host 'gatoino-sim: configuring'
& $cmake -S $AppDir -B $BuildDir @generator "-DOpenCV_DIR=$opencvDir" | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'gatoino-sim configure failed' }

Write-Host 'gatoino-sim: building'
& $cmake --build $BuildDir --config Release --parallel | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'gatoino-sim build failed' }

# --- Package -----------------------------------------------------------------
$pkg = Join-Path $OutDir 'gatoino-sim-windows'
if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
New-Item -ItemType Directory -Force -Path $pkg | Out-Null
Copy-Item (Join-Path $BuildDir 'Release\gatoino-sim.exe') $pkg
Copy-Item (Join-Path $PSScriptRoot 'README.txt') $pkg

$zip = Join-Path $OutDir 'gatoino-sim-windows.zip'
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $pkg '*') -DestinationPath $zip

$exe = Join-Path $pkg 'gatoino-sim.exe'
Write-Host ''
Write-Host "Built $exe"
Write-Host "  and $zip"
Write-Host 'Double-click gatoino-sim.exe to run the simulator.'
