# Gatoino developer guide

The technical reference for building, running and changing Gatoino: build
options, command-line flags, files, the simulators, clips, the source layout
and the wiring. To set up a toy step by step, see
[Getting started](GETTING_STARTED.md). For what the toy does, see the
[README](../README.md).

## Device build

The app builds natively on the board, like the other examples in this SDK,
and reuses the YOLOv5 model from `../yolov5/model`:

```shell
make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/
sudo make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/ install
```

For a cross build, point `INSTALL_PREFIX` and `STAGING_DIR` at the target
root file system and staging area instead. `make install` puts `gatoino` in
`/usr/bin` and the model in `/etc/npu/gatoino/model`. `AI_SDK_PLATFORM`
selects `../../machinfo/<platform>/config.mk`, which picks the NPU model
version and the NPU runtime (`v2.0` for the A733). Without it the Makefile
falls back to the v1.13 runtime, which is wrong for the A733.

The NPU runtime libraries live in the SDK tree
(`viplite-tina/lib/aarch64-none-linux-gnu/<version>`), not on the system
library path. The Makefile embeds their absolute location as an `RPATH`
(not `RUNPATH`, because `libNBGlinker.so` loads `libVIPhal.so` itself), so
the binary runs without `LD_LIBRARY_PATH` as long as the SDK folder stays
where it was built.

Dependencies: OpenCV 4 (core, imgproc, imgcodecs, videoio, highgui),
libjpeg, and [c-periphery](https://github.com/vsergeev/c-periphery) with GPIO
bias support (for the knob's pull-ups).

## Command line

```shell
gatoino <model.nb> [camera_device] [laser_brightness_percent] [--analog] [--test]
        [--config FILE] [--history FILE] [--clips DIR]
```

| Argument | Default | Meaning |
|---|---|---|
| `model.nb` | | YOLOv5 model for the NPU, e.g. `/etc/npu/gatoino/model/yolov5.nb` |
| `camera_device` | `/dev/video0` | V4L2 camera |
| `laser_brightness_percent` | 100 | 0 to 100, overrides the saved setting |
| `--analog` | digital | 50 Hz servo PWM for analog servos (333 Hz for digital) |
| `--test` | | Trace 3 smooth circles with the servos and exit |
| `--config FILE` | `/etc/gatoino/settings.conf` | Settings file; `none` keeps settings in memory only |
| `--history FILE` | `/var/lib/gatoino/history.csv` | Game history; `none` keeps it in memory only |
| `--clips DIR` | `/var/lib/gatoino/clips` | Where Record a clip saves; `none` turns recording off |

The app opens two windows, "Gatoino" (the debug view: camera, boxes, dot,
target, state) and "Gatoino screen" (the 480x320 UI, where the mouse stands
in for touch), so it needs a desktop session. The UI window moves to the
hat's SPI display, and the mouse to its touchscreen, once the display driver
lands. `q` or Esc in a window, or Ctrl-C, quits with the laser off.

## Settings file

Settings are saved on every change, one `key = value` per line. Startup
order is defaults, then the settings file, then CLI flags. Settings marked
`*` in the menus (analog servos, knob direction and long press) take effect
after a restart. To add a setting, add a row to the table in
`src/settings.cpp` (key, group, label, description, range); the menu, the
help text and the file pick it up automatically. Defaults live in
`config_set_defaults` in `src/config.cpp`.

## Servo test mode

`--test` traces 3 smooth circles with the servos (with a 1 s pause between
them) and exits, without running the tracking loop. It checks the PWM and
the MOSFET power path on their own:

```shell
gatoino <model.nb> --test
gatoino <model.nb> /dev/video0 100 --test   # the optional arguments still work
gatoino <model.nb> --analog --test          # 50 Hz PWM for analog servos
```

Success ends with `Servo test mode complete.` in the log.

## Hardware: Gatoino v4 hat on a Radxa Cubie A7Z

| Function | Header pin | SoC pad | Linux |
|---|---|---|---|
| PCA9685 SDA / SCL (servos) | 3 / 5 | PJ23 / PJ22 (TWI7) | `/dev/i2c-7`, address `0x40` |
| Pan servo signal | - | PCA9685 LED1 | channel 1 |
| Tilt servo signal | - | PCA9685 LED0 | channel 0 |
| Pan servo rail MOSFET | 7 | PB0 | gpiochip0 line 32 |
| Tilt servo rail MOSFET | 11 | PB1 | gpiochip0 line 33 |
| Laser MOSFET | 31 | PB3 | gpiochip0 line 35 |
| Encoder A / B | 36 / 38 | PB4 / PB8 | gpiochip0 lines 36 / 40 |
| Encoder switch | 40 | PB7 | gpiochip0 line 39 |

gpiochip0 line = 32 x bank + index (PA = 0, PB = 1, ...). All of these are
defaults in `src/config.cpp`.

Setup on the board:

1. Enable the **TWI7** overlay in `rsetup` (header pins 3/5) and reboot.
   `i2cdetect -y 7` should then show `40`.
2. The encoder uses the SoC's internal pull-ups (the hat has none), which
   needs the GPIO character device v2 API (kernel 5.10+) and a libperiphery
   with bias support. If the pull-ups cannot be set the app logs a warning.
3. Run as root (or give the user access to `/dev/gpiochip0` and `/dev/i2c-7`).

The PCA9685's internal oscillator is only accurate to a few percent. If the
servos do not centre, trim `pca9685_osc_hz` in `config.cpp`.

First power-up: run Main menu > Hardware check > Knob, then Servos, then
Laser & camera, then Calibrate aim (and Touch once the display is on the
hat). Calibrate aim fixes reversed or swapped servos, so there is no need to
rewire them or change channels in `config.cpp`.

If servo init fails at startup, the PCA9685 did not answer on `/dev/i2c-7`.
Check that the TWI7 overlay is enabled and that `i2cdetect -y 7` shows a
device at `0x40`.

If the servos click but do not move when the rails are switched through the
MOSFETs, check the power path first:

- a clean shared ground between the board, the hat and the servo supply;
- the rail voltage at the servo connector while moving, not only at the PSU;
- wiring and connector resistance low enough for servo current spikes.

### Servo directions and Hardware check

The control code works in camera terms: +pan moves the dot right and +tilt
moves it down. The Hardware check fixes (`servo.reverse_pan`,
`servo.reverse_tilt`, `servo.swap_axes`) map that onto the servo channels
as they are mounted, and Calibrate aim sets them, plus `calibration.*` (dot
pixels per degree and the dot's position with the servos centred). The
calibration also seeds the dot position estimate at startup, so the toy
knows roughly where the dot is before the camera first sees it. Restore
defaults keeps all of these.

## Runtime pipeline

1. **Control loop (main thread, single writer to servos and laser)**: grab a
   frame, hand it to the inference worker (every frame while playing, every
   3rd/6th while idle), read back the latest detections, update presence,
   step the supervisor, pick a target from the active behaviour, step the
   servos toward it using the observed laser dot, set the laser.
2. **Inference worker**: letterbox the newest frame, run the NPU, decode cats
   and people, publish them under a mutex.

Safety: the laser is only on in `PLAY` (chase, bait or the final catch)
with a cat or person in the room, play on and inside play time, or while
someone aims by touch, and never while the dot is inside a keep-out zone
(`src/behavior/keep_out.cpp`). If the camera stalls for more than 2 s the
deadman centres the servos and cuts the rails and laser until frames return.

The supervisor (`src/behavior/supervisor.cpp`) moves between `IDLE`,
`DETECT`, `WAKE`, `PLAY` (chase or bait), `DISENGAGE_TIMEOUT` and `SLEEP`.
The [README](../README.md#moods-from-waiting-to-playing-and-back) describes
each in behavioural terms, and their timings are in `SupervisorConfig`.

## Source layout

| Path | What it does |
|---|---|
| `src/main.cpp` | Device startup/shutdown: camera, NPU, rig, knob wired into the control loop |
| `src/app/control_loop.{h,cpp}` | The ~30 ms control loop (frame, perception, supervisor, behaviour, actuation, deadman) |
| `src/app/ports.h` | `FrameSource`, `Actuators`, `Frontend` (and the optional `ClipSink`): the loop's only links to the outside world |
| `src/app/hw_check.{h,cpp}` | Hardware check tests: aim calibration, servo jog, laser and camera, touch, knob |
| `src/app/play_clock.{h,cpp}` | Play time: game length, rest between games, daily limit, play hours |
| `src/app/clip.{h,cpp}` | Clip format, scoring the dot finder on a clip and searching its settings |
| `src/app/clip_recorder.{h,cpp}` | Record a clip: writes frames and what the toy did on a thread of its own |
| `src/sim/replay.{h,cpp}` | `--replay`: a clip as the simulator's camera and detector, with the score overlay |
| `src/ui/input.h` | Device-independent input events (knob and touch) |
| `src/sim/` | Desktop simulator: simulated room, fake detector, keyboard/mouse frontend |
| `src/web/` | Browser build of the simulator: page, wasm entry point, threadless inference worker, PlayDrop listing |
| `src/ui/ui.{h,cpp}` | 480x320 UI: status, live view, Prusa-style menus, value editor, game summary and history, touch |
| `src/settings.{h,cpp}` | Table of user-facing settings; menu binding and the settings file |
| `src/stats/game_stats.{h,cpp}` | Game tracker: when a game starts and ends, catches, pounces, mode mix |
| `src/stats/game_history.{h,cpp}` | Last 100 games, kept as a CSV file |
| `src/config.{h,cpp}` | `GatoinoConfig`: every tunable with its default, CLI parsing |
| `src/hw/rig.{h,cpp}` | Laser rig: servos via PCA9685, power rails, laser line; probe, `--test` circles, alignment routine |
| `src/hw/pca9685.{h,cpp}` | PCA9685 I2C PWM driver |
| `src/hw/encoder.{h,cpp}` | EC11 encoder reader thread: rotate / click / long press events |
| `src/hw/servo_control.{h,cpp}` | Angle to pulse mapping, MOSFET GPIO wrappers, closed-loop servo step |
| `src/vision/inference_worker.{h,cpp}` | Detector thread; frames passed in memory, newest wins |
| `src/vision/npu_detector.{h,cpp}` | YOLOv5 on the NPU (device detector) |
| `src/vision/yolov5_{pre,post}_process.*` | Letterbox to 640x640; decode + NMS into cat/person detections |
| `src/vision/tracking_utils.{h,cpp}` | Red laser dot detection/stabilisation, multi-cat target selection |
| `src/behavior/supervisor.{h,cpp}` | `IDLE/DETECT/WAKE/PLAY/DISENGAGE_TIMEOUT/SLEEP` state machine and presence debouncing |
| `src/behavior/play_algorithms.{h,cpp}` | Chase algorithms: oval, stare-dart, zig-zag retreat, dodge reflex; game mode selection |
| `src/behavior/keep_out.{h,cpp}` | Keep-out zones around cats and people, target and path planning around them, dot position estimate |
| `src/behavior/speed_profile.{h,cpp}` | Variable play speed around the average setting |
| `src/behavior/bait.{h,cpp}` | Lure orbit near the last-seen cat |
| `src/behavior/finale.{h,cpp}` | The catch that ends a game: settle by the cat, wait for the pounce |
| `src/behavior/random_scan.{h,cpp}` | Random sweeps while waking |
| `src/behavior/servo_tracking.{h,cpp}` | Closed-loop servo step toward the target using the observed dot |
| `src/ui/debug_view.{h,cpp}` | Debug window overlay: cat/person boxes, active cat, laser dot, target, state |

## Desktop simulator

Everything except the hardware drivers can run on a PC against a simulated
room: a cartoon cat that wanders, chases the dot when it is close, pounces,
pins the dot under its paws and gets bored, an optional person, and a
laser dot drawn where the virtual servos point. The real control
loop, supervisor, play algorithms and laser-dot detector run unchanged; only
the camera, NPU and rig are swapped out.

```shell
sudo apt install g++ make pkg-config libopencv-dev   # Debian/Ubuntu
make sim
./gatoino-sim                 # interactive window
make sim-check                # 40 s scripted run, no window, prints a summary
make sim-hwcheck              # every Hardware check test on a miswired rig
./gatoino-sim --replay CLIP   # play a clip recorded on the toy (see Clips)
```

On Windows, download the ready-to-run `gatoino-sim.exe` (nothing to install)
or build it with Visual Studio; see [windows/README.md](../windows/README.md).

| Key / mouse | Does |
|---|---|
| `a` / `d` or arrow keys | turn the knob (left/up scrolls up, right/down scrolls down) |
| Enter / space | click |
| Esc / `b` / Backspace | long press (back) |
| `c` | cat leaves / returns |
| `p` | person leaves / returns |
| `x` | stall the camera (deadman) |
| drag the cat | move it by hand |
| click or drag elsewhere on the camera view | aim the laser (the toy's screen stays on the page it shows) |
| click or drag on the screen panel | touch |
| `q` or close the window | quit |

The camera view is the live feed, so it shows once: next to the toy's
screen while that shows its status page (without its small live picture)
or menus, and on its own, as the whole window, while the toy's live view is
open (turn the knob on the status page or pick Live view; Esc, `b` or a
turn goes back).

`--headless --seconds N --snapshots DIR` runs the scripted scenario (cat
plays, person arrives, cat leaves so bait mode starts, room
empties, plus a knob walk through the menus and game history and a finger
dragged across the live view) and saves the
camera view and screen side by side every 2 s (`--snapshot-every S`).
Interactive runs keep settings in `gatoino-sim.conf` and games in
`gatoino-sim-history.csv`; headless runs only use files named with
`--config` and `--history`. `--miswire pan,tilt,swap` (any of them) makes the
simulated servos turn the wrong way or swaps their channels, and
`--headless --hw-check` runs every Hardware check test instead of the play
script (the room starts empty, then the cat and a person walk through
mid-calibration and the laser waits for each; `--touch-turned N` turns the
pretend touch panel) and ends with a `HW CHECK RESULT` line of the fixes it
saved. `--record` starts recording a clip at once (into `gatoino-sim-clips`,
or `--clips DIR`), which makes clips for trying `--replay` and `--tune-dot`
without a toy. The play run prints a `Game over:` line for every game
and ends with a `SIM SUMMARY` line: laser-on time, time the dot was near the
cat, time the cat spent chasing, the simulated cat's real pounces and
catches, to compare with the game stats, and `dot_on_cat_frames` /
`dot_on_person_frames`: frames where the lit dot was on the cat's or the
person's true box.

## Browser build

The simulator also runs in a web browser: `make web` compiles the same
control loop, UI and simulated room to WebAssembly with Emscripten. The page
(`src/web/index.html`) shows the camera view and the toy's screen side by
side, or stacked on a phone, with on-screen knob and room buttons. It takes
the same keys as the desktop simulator except `x` and `q`, the same mouse
controls (click the camera view to aim, drag the cat), and the mouse
wheel over the screen turns the knob. As in the desktop simulator the
camera is the one live feed: beside the toy's screen, or filling the page
with a Back button while the toy's live view is open. Settings and game history are kept in
the browser's IndexedDB. A web page has no threads without special server
headers, so `src/web/inference_worker_web.cpp` replaces the detector thread
with one that runs the fake detector on the main thread and holds each result
back by the NPU's inference time.

One-time setup (OpenCV core and imgproc built for wasm, about 5 minutes):

```shell
git clone https://github.com/emscripten-core/emsdk.git
emsdk/emsdk install latest && emsdk/emsdk activate latest
source emsdk/emsdk_env.sh
git clone --depth 1 --branch 4.14.0 https://github.com/opencv/opencv.git
emcmake cmake -S opencv -B opencv-wasm-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$HOME/opencv-wasm -DBUILD_LIST=core,imgproc -DBUILD_SHARED_LIBS=OFF \
  -DCV_ENABLE_INTRINSICS=OFF -DCPU_BASELINE= -DCPU_DISPATCH= -DWITH_PTHREADS_PF=OFF \
  -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENCL=OFF -DBUILD_ZLIB=ON \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF
cmake --build opencv-wasm-build && cmake --install opencv-wasm-build
```

Then, from `examples/gatoino`:

```shell
make web                      # OPENCV_WASM=<prefix> if not $HOME/opencv-wasm
python3 -m http.server -d web-build 8000   # open http://localhost:8000
```

`web-build/` holds `index.html`, `gatoino.js`, `gatoino.wasm`, and
`catalogue.json` with the `listing/` art: the package that is published on
PlayDrop.

## Clips

A clip is a folder, `clip-YYYYmmdd-HHMMSS/`, holding `clip.txt` and one JPEG
per saved frame (`000000.jpg`, ...). `clip.txt` is plain text: a header with
the frame size, the calibration and the Dot finder settings in force, then
one line per frame with the time, the servo aim in camera terms, whether the
laser was meant to be on, the supervisor state, the dot the toy found and
the cat and person boxes it detected. The laser column is what the laser
actually did on that tick, so below 100 % brightness it blinks; record at
100 % for tuning. A new `calibration` line appears
mid-clip when the aim is calibrated while recording, and applies to the
frames after it. The format is documented at the top of `src/app/clip.h`.

Frames are saved at up to 15 a second, very roughly 20 to 40 MB a minute
from a real camera, by a writer thread that skips frames rather than queue
them if the disk falls behind. The newest `clip.keep` (5) clips are kept;
only `clip-*` folders holding a `clip.txt` are ever deleted.

```shell
scp -r toy:/var/lib/gatoino/clips/clip-20261217-113042 .
./gatoino-sim --replay clip-20261217-113042              # window with the score bar
./gatoino-sim --replay clip-20261217-113042 --headless   # print the score
./gatoino-sim --replay clip-20261217-113042 --tune-dot --config toy.conf
```

Replay feeds the clip's frames through the real control loop at the clip's
pace, looping, with the recorded detections standing in for the NPU (each
detection is matched to its frame) and the servo and laser commands going
nowhere. `--tune-dot` searches the Dot finder settings (about a minute),
prints `DOT FINDER BEFORE/AFTER` and `DOT FINDER SCORE` lines, and saves the
best into the `--config` file. Without `--config` nothing is saved. Start
from a copy of the toy's own `/etc/gatoino/settings.conf` and copy it back
afterwards (then restart the app), or type the printed values into
Settings > Dot finder on the toy.

A frame counts only when the laser had held its state for 0.3 s, so the
camera's lag doesn't count against the finder. The search first clears
look-alikes while still finding the dot in most frames, so it does not
"fix" false dots by losing the real one. In the simulator, with a dim red
toy mouse and a pink sticker painted into a recorded clip, the defaults
found a dot in all 51 laser-off frames; after `--tune-dot` (min colour depth
140, min brightness 180, min roundness 0.5) they found none, and still found
the dot in 92% of the 348 laser-on frames, the same as the defaults on the
clip without the look-alikes (the dot was out of the picture in the rest).

## Checked in the simulator

These runs back up the behaviour the README describes.

- **Miswired rig.** With the pan servo reversed and the channels swapped,
  the dot was on the cat for 21 frames and on the person for 4 in a 40 s
  run; after Calibrate aim, 0 and 0, the same as a correctly wired rig.
- **Play time.** With `play.game_minutes = 0.5` and `play.rest_minutes = 1`,
  the game ended at 0:30 of play, the dot settled beside the cat, the cat
  turned and got it a second later, and the game ended "Caught the dot". The
  toy then rested for the minute with the cat in view and started a new
  game after it. With a 5 min daily limit and 4:50 already played today, the
  next game ended with the catch once the limit was reached. With play
  hours that excluded the current hour, no game started.

## Game history file

`/var/lib/gatoino/history.csv` (`--history FILE` to move it, `--history none`
to keep it in memory only) has one row per game and a header row, so it
opens in a spreadsheet. It keeps the last 100 games, plus every game of
the newest game's day beyond that, so the daily play limit still adds up
after a restart. The thresholds for
pounces and cat activity are first guesses in `src/stats/game_stats.cpp` and
should be tuned on real footage.
