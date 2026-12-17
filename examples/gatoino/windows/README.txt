Gatoino desktop simulator for Windows
=====================================

Run it: double-click gatoino-sim.exe. Nothing to install.

  * Windows may say "Windows protected your PC" the first time, because the
    .exe is not code-signed. Click "More info", then "Run anyway".
  * A console window opens next to the simulator. It lists the keys and shows
    what the app is doing. Close the simulator window (or press q) to quit.

The left half of the window is the camera view: drag the cat to move it, or
click or drag anywhere else to aim the laser. The right half is the hat's
touchscreen (click it to touch). The keyboard
stands in for the knob: a/d or the arrow keys turn it, Enter clicks, Esc or b
goes back.

Settings and game history are kept in %APPDATA%\Gatoino.

Command-line options (run from a terminal):
  gatoino-sim.exe --help
  gatoino-sim.exe --headless --seconds 40 --snapshots shots

Source and docs: https://github.com/countofkrakow/ai-sdk/tree/main/examples/gatoino
