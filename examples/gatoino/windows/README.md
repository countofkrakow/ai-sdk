# Gatoino simulator on Windows

The desktop simulator (see [Desktop simulator](../README.md#desktop-simulator))
runs natively on Windows 10 and 11 (64-bit) as a single `gatoino-sim.exe`.

## Just run it

1. Download `gatoino-sim-windows.zip`:
   - from the [Releases page](https://github.com/countofkrakow/ai-sdk/releases)
     (releases tagged `gatoino-sim-v*`), or
   - from the newest green run of the
     [gatoino sim (Windows)](https://github.com/countofkrakow/ai-sdk/actions/workflows/gatoino-sim-windows.yml)
     workflow: open the run, scroll to **Artifacts**, click
     `gatoino-sim-windows` (needs a GitHub login).
2. Unzip it anywhere and double-click `gatoino-sim.exe`.
3. The .exe is not code-signed, so the first time Windows may say
   "Windows protected your PC". Click **More info**, then **Run anyway**.

A console window opens next to the simulator, lists the keys and shows the
app's log. Closing the simulator window quits. On a small or highly scaled
screen the window shrinks to fit (mouse clicks still land where you point). Settings and game history are
kept in `%APPDATA%\Gatoino`. The .exe has OpenCV and the C++ runtime linked
in, so there are no DLLs or redistributables to install.

## Build it yourself

You need Visual Studio 2022 or newer (Community is fine) or the Visual Studio
Build Tools, with the **Desktop development with C++** workload. Nothing else:
CMake comes with it. Without Visual Studio, this installs the Build Tools:

```
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Then double-click `windows\build-sim.cmd`, or from PowerShell:

```
powershell -ExecutionPolicy Bypass -File examples\gatoino\windows\build-sim.ps1
```

The first build downloads and compiles a small static OpenCV (core, imgproc,
imgcodecs with PNG and JPEG, highgui; about 10 minutes) into `%LOCALAPPDATA%\gatoino-sim-deps`.
Later builds reuse it and take seconds. The result is
`examples\gatoino\dist\gatoino-sim-windows\gatoino-sim.exe`, plus a .zip of that
folder.

To use an OpenCV you already have instead, point CMake at it:

```
cmake -S examples\gatoino -B build -DOpenCV_DIR=C:\path\to\opencv\build
cmake --build build --config Release
```

With a prebuilt (DLL) OpenCV the dynamic C runtime is picked automatically;
copy its `opencv_world*.dll` next to the .exe.

## How it fits together

- `CMakeLists.txt` builds only the simulator, on Windows or Linux. It compiles
  everything under `src/` except the device-only parts (`main.cpp`, `hw/`, the
  NPU detector) and the browser frontend in `src/web/`, so new shared sources
  need no build edits. The device build
  stays in the `Makefile`.
- `src/util/platform.h` covers the few POSIX calls the shared code uses
  (`usleep`, `mkdir`, `localtime_r`, `strtok_r`, `strcasecmp`, and `rename`
  over an existing file); threads use `std::thread`.
- `.github/workflows/gatoino-sim-windows.yml` runs `build-sim.ps1` on
  `windows-latest` for every pull request and push to `main` that touches the
  app, runs a 20 s headless smoke test, and uploads the zip as an artifact.
  Pushing a tag named `gatoino-sim-v<version>` also attaches the zip to a
  GitHub release.
