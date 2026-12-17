<#
.SYNOPSIS
  Builds the small static OpenCV the Windows simulator links against.

.DESCRIPTION
  Downloads the OpenCV source and builds only what gatoino-sim uses (core,
  imgproc, imgcodecs with PNG and JPEG, highgui with the Win32 backend) as static
  libraries with the static C runtime, so gatoino-sim.exe ends up as one file
  with no DLLs and no Visual C++ redistributable to install.

  Takes about 10 minutes the first time; later runs reuse the install.
  Called by build-sim.ps1; you do not need to run it yourself. Returns the
  directory to pass to CMake as OpenCV_DIR; all other output goes to the host.

  CI caches the install directory keyed on this file's hash, so any change
  here (version or flags) rebuilds OpenCV there too.
#>
param(
    [Parameter(Mandatory = $true)][string]$CMake,
    [Parameter(Mandatory = $true)][string[]]$GeneratorArgs,
    [Parameter(Mandatory = $true)][string]$DepsDir
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$OpenCVVersion = '4.13.0'

$src = Join-Path $DepsDir "opencv-$OpenCVVersion"
$build = Join-Path $DepsDir 'opencv-build'
$install = Join-Path $DepsDir 'opencv-install'
$stamp = Join-Path $install "gatoino-opencv-$OpenCVVersion.stamp"

function Find-OpenCVDir {
    # OpenCV installs its CMake package under x64\vcNN\staticlib, or at the
    # top for compilers it does not know yet; find it either way.
    $modules = Get-ChildItem -Path $install -Recurse -Filter 'OpenCVModules.cmake' -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -eq $modules) { return $null }
    return $modules.DirectoryName
}

if ((Test-Path $stamp) -and (Find-OpenCVDir)) {
    Write-Host "OpenCV ${OpenCVVersion}: using $install"
    return (Find-OpenCVDir)
}

New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null

if (-not (Test-Path (Join-Path $src 'CMakeLists.txt'))) {
    $zip = Join-Path $DepsDir "opencv-$OpenCVVersion.zip"
    $url = "https://github.com/opencv/opencv/archive/refs/tags/$OpenCVVersion.zip"
    Write-Host "OpenCV ${OpenCVVersion}: downloading $url"
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -L --fail --retry 3 --silent --show-error -o $zip $url | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
    } else {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    }
    Write-Host "OpenCV ${OpenCVVersion}: unpacking"
    if (Get-Command tar.exe -ErrorAction SilentlyContinue) {
        & tar.exe -xf $zip -C $DepsDir | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Unpacking $zip failed" }
    } else {
        Expand-Archive -Path $zip -DestinationPath $DepsDir -Force
    }
    Remove-Item $zip
}

Write-Host "OpenCV ${OpenCVVersion}: configuring (static, core/imgproc/imgcodecs/highgui, PNG+JPEG)"
$flags = @(
    '-DBUILD_SHARED_LIBS=OFF',
    '-DBUILD_WITH_STATIC_CRT=ON',
    '-DBUILD_LIST=core,imgproc,imgcodecs,highgui',
    '-DBUILD_TESTS=OFF', '-DBUILD_PERF_TESTS=OFF', '-DBUILD_EXAMPLES=OFF', '-DBUILD_DOCS=OFF',
    '-DBUILD_opencv_apps=OFF', '-DBUILD_JAVA=OFF', '-DBUILD_opencv_python3=OFF',
    '-DOPENCV_GENERATE_PKGCONFIG=OFF',
    # Image formats: PNG (snapshots) and JPEG (recorded clips), bundled. The
    # JPEG SIMD code needs NASM, which Visual Studio does not ship; clips are
    # small enough that plain C is fine.
    '-DWITH_PNG=ON', '-DBUILD_PNG=ON', '-DBUILD_ZLIB=ON', '-DWITH_SPNG=OFF',
    '-DWITH_JPEG=ON', '-DBUILD_JPEG=ON', '-DENABLE_LIBJPEG_TURBO_SIMD=OFF',
    '-DWITH_TIFF=OFF', '-DWITH_WEBP=OFF', '-DWITH_OPENJPEG=OFF',
    '-DWITH_JASPER=OFF', '-DWITH_OPENEXR=OFF', '-DWITH_AVIF=OFF', '-DWITH_JPEGXL=OFF',
    '-DWITH_IMGCODEC_GIF=OFF',
    # GUI: plain Win32 window.
    '-DWITH_WIN32UI=ON', '-DWITH_QT=OFF', '-DWITH_GTK=OFF', '-DWITH_OPENGL=OFF', '-DWITH_VTK=OFF',
    # Nothing else: no video I/O, GPU, BLAS or extra runtimes to drag in.
    '-DWITH_FFMPEG=OFF', '-DWITH_MSMF=OFF', '-DWITH_DSHOW=OFF', '-DWITH_OBSENSOR=OFF',
    '-DWITH_OPENCL=OFF', '-DWITH_DIRECTX=OFF', '-DWITH_CUDA=OFF',
    '-DWITH_IPP=OFF', '-DWITH_ITT=OFF', '-DWITH_EIGEN=OFF', '-DWITH_LAPACK=OFF',
    '-DWITH_TBB=OFF', '-DWITH_OPENMP=OFF', '-DWITH_PROTOBUF=OFF', '-DWITH_ADE=OFF',
    '-DWITH_QUIRC=OFF', '-DWITH_FLATBUFFERS=OFF',
    "-DCMAKE_INSTALL_PREFIX=$install"
)
& $CMake -S $src -B $build @GeneratorArgs @flags | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'OpenCV configure failed' }

Write-Host "OpenCV ${OpenCVVersion}: building (about 10 minutes, once)"
& $CMake --build $build --config Release --target INSTALL --parallel | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'OpenCV build failed' }

$dir = Find-OpenCVDir
if (-not $dir) { throw "OpenCV installed, but no OpenCVModules.cmake under $install" }
Set-Content -Path $stamp -Value $OpenCVVersion
Remove-Item -Recurse -Force $build -ErrorAction SilentlyContinue
return $dir
