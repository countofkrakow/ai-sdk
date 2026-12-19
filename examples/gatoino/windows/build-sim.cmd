@echo off
rem Double-click to build the Gatoino simulator for Windows (see README.md here).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-sim.ps1" %*
set rc=%errorlevel%
echo.
if %rc% neq 0 (echo Build failed, see the messages above.) else (echo Done: ..\dist\gatoino-sim-windows\gatoino-sim.exe)
pause
exit /b %rc%