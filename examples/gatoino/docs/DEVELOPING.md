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
bias support (for the knob's pull-ups). On Debian 11 (bullseye), CMake is
too old for c-periphery's CMake build; its plain Makefile works
(`make periphery.a`, then copy `src/*.h` to `/usr/local/include/periphery/`
and `periphery.a` to `/usr/local/lib/libperiphery.a`).

## Package and start at boot

The toy runs as a systemd service, `gatoino`, so it plays from power-on
with no keyboard or desktop. There are two ways to get it there.

**The package.** `make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/ deb`
rebuilds the app with `NPU_RPATH=/usr/lib/gatoino` and `DEVICE_OPT=-O2`
(a plain build uses `-O0`, like the SDK's other examples) and packs
`gatoino_<version>_arm64.deb` (`packaging/build-deb.sh`; `GATOINO_VERSION`
sets the version and `DEB_OUT` the folder). It holds:

| Installed at | What |
|---|---|
| `/usr/bin/gatoino` | The app |
| `/usr/lib/gatoino/` | The NPU runtime (`libNBGlinker.so`, `libVIPhal.so`); the app's `RPATH` points here |
| `/etc/npu/gatoino/model/yolov5.nb` | The model |
| `/lib/systemd/system/gatoino.service` | The service, enabled on install |
| `/usr/lib/gatoino/gatoino-reset-button.py`, `/lib/systemd/system/gatoino-reset-button.service` | The v5 hat's reset button (press to reboot, hold 4 s to power off), enabled on install |
| `/etc/default/gatoino` | Service options, `--analog` for the kit's MG90S servos (kept across upgrades) |
| `/etc/gatoino/`, `/var/lib/gatoino/clips/` | Settings, history and clips |

Its dependencies (the OpenCV and libjpeg packages) come from
`dpkg-shlibdeps`, so a package only installs on the Debian release it was
built on; it also depends on `python3-libgpiod` for the reset button and
recommends the GStreamer plugins the Camera 4K's pipeline uses (Radxa's
images ship their own, with the ISP in `v4l2src`). The workflow `.github/workflows/gatoino-toy-arm64.yml` builds one
for each Radxa OS release the Cubie A7Z has (Debian 11 bullseye and Debian 13
trixie) on GitHub's arm64 runners, installs it in a clean container, checks
that every library resolves, the app starts, `--camera-test` reports a
missing camera and reads a GStreamer test pattern through the camera code,
the reset button script runs, and both services are valid and enabled,
then uploads it as the artifact `gatoino-arm64-<release>`. It runs
on every pull request and push to `main` that touches the app or the NPU
runtime.

**Releases.** Publishing a GitHub release whose tag is `gatoino-v<version>`
(for example `gatoino-v1.0.1`, made on the release page with the commit to
build as its target) runs the same workflow on that commit, with the tag's
version as the package version, and attaches both packages to the release
as `gatoino_arm64_trixie.deb` and `gatoino_arm64_bullseye.deb` (about 10
minutes after publishing). The names stay the same, so
`https://github.com/countofkrakow/ai-sdk/releases/latest/download/gatoino_arm64_trixie.deb`
always fetches the newest release marked latest. Other builds are versioned
`1.0.0+git<date>.<commit>`, which apt counts as newer than 1.0.0; after a
later release, raise that base in the workflow. Other releases in the repository (the hat's
files) don't trigger it. A first install enables the service but doesn't start it (the laser
waits for the next boot or `systemctl start`); an upgrade restarts a running
toy.

**From a build on the board.** `sudo make install` then
`sudo make install-service` copies `system/gatoino.service` and
`system/gatoino-reset-button.service` to `/etc/systemd/system`,
`system/gatoino-reset-button.py` to `/usr/local/bin`,
`system/gatoino.default` to `/etc/default/gatoino` (if there isn't one), and
enables both services. The reset button needs `python3-libgpiod`.

The service:

- runs `gatoino /etc/npu/gatoino/model/yolov5.nb $GATOINO_ARGS` as root
  (it needs I2C, SPI and GPIO), with `GATOINO_ARGS` from
  `/etc/default/gatoino` (camera device, `--analog` and so on; the file can
  also set `GATOINO_CAMERA_PIPELINE`);
- starts at once, camera or not (the app opens the camera when it appears);
- restarts the app 10 s after it exits with an error (a hat that didn't
  answer, a camera that hung), and leaves it stopped after a clean exit;
- stops it with SIGTERM, which the app handles like Ctrl-C: laser off,
  servo pulses off, servo power off, then exit (10 s before systemd kills it).

`journalctl -u gatoino` shows its output. Stop the service before running
the app by hand, or `--test`, `--screen-test` and the toy will fight over
the hat.

## Command line

```shell
gatoino <model.nb> [camera_device] [laser_brightness_percent] [--analog] [--test] [--screen-test]
        [--camera-test] [--camera auto|usb|csi] [--config FILE] [--history FILE] [--clips DIR]
```

| Argument | Default | Meaning |
|---|---|---|
| `model.nb` | | YOLOv5 model for the NPU, e.g. `/etc/npu/gatoino/model/yolov5.nb` |
| `camera_device` | `/dev/video0` | The camera's node, or a GStreamer pipeline ending in `appsink` (see [Camera](#camera)) |
| `--camera` | `auto` | `usb` (V4L2), `csi` (the Radxa Camera 4K through GStreamer and the ISP), or `auto` to tell from the node's driver |
| `laser_brightness_percent` | 100 | 0 to 100, overrides the saved setting |
| `--analog` | digital | 50 Hz servo PWM for analog servos (333 Hz for digital) |
| `--test` | | Trace 3 smooth circles with the servos and exit |
| `--screen-test` | | Colour bars on the hat's screen, touches printed, until Ctrl-C (no camera or NPU needed) |
| `--camera-test` | | Read the camera alone for 5 s, print the frame rate, save `/tmp/gatoino-camera.jpg` (with Camera picture applied); no NPU or hat needed |
| `--config FILE` | `/etc/gatoino/settings.conf` | Settings file; `none` keeps settings in memory only |
| `--history FILE` | `/var/lib/gatoino/history.csv` | Game history; `none` keeps it in memory only |
| `--clips DIR` | `/var/lib/gatoino/clips` | Where Record a clip saves; `none` turns recording off |
| `GATOINO_CAMERA_PIPELINE` (environment) | | A GStreamer pipeline ending in `appsink`, used instead of `camera_device` |

The UI shows on the hat's screen (see [Screen driver](#screen-driver)).
When the board has a desktop (`DISPLAY` or `WAYLAND_DISPLAY` set, so start
it with `sudo -E` from a desktop terminal or over `ssh -X`), two windows
open as well: "Gatoino" (the debug view: camera, boxes, dot, target, state)
and "Gatoino screen" (a copy of the 480x320 UI, where the mouse stands in for
touch). Neither is needed: without the screen and without a desktop the toy
still plays, it just can't show its menus. Ctrl-C (or `q` or Esc in a
window) quits with the laser off.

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
| Screen and touch SPI: MOSI / MISO / SCLK | 19 / 21 / 23 | PD12 / PD13 / PD11 (SPI1) | `/dev/spidev1.0` |
| Screen chip select (LCD_CS) | 24 | PD10 (SPI1 CS0) | `/dev/spidev1.0` |
| Screen data / command (LCD_DC) | 22 | PL5 | `PL5` |
| Screen reset (LCD_RST) | 29 | PB2 | `PB2` |
| Screen backlight (LCD_LED) | 32 | PM5 | `PM5` |
| Touch chip select (TOUCH_CS) | 26 | PD14 | `PD14` |
| Touch interrupt (TOUCH_IRQ) | 28 | PD16 | `PD16` |
| Reset button (v5 hat SW1, to ground) | 35 | PB6 | gpiochip0 line 38, read by `gatoino-reset-button.py` |
| Camera (Radxa Camera 4K) | CSI socket | | `/dev/video0` (1080p), `/dev/video1` (4K) |

gpiochip0 line = 32 x bank + index (PA = 0, PB = 1, ...). The screen's pins
are looked up by name on every gpiochip; if the kernel doesn't name its lines,
ports A to K are taken as gpiochip0 and L and up (the R_PIO block) as
gpiochip1, again 32 lines a port, so PL5 is gpiochip1 line 5. A pin can also
be given as `gpiochipN:line`. All of these are defaults in `src/config.cpp`
(`HardwareConfig`), and `--screen-test` logs which line each pin opened.

Setup on the board:

1. Enable the **TWI7** overlay (header pins 3/5) and **Enable spidev on
   SPI1** (header pins 19/21/23/24) in `rsetup` > Overlays, and reboot.
   `i2cdetect -y 7` should then show `40`, and `/dev/spidev1.0` should exist.
2. The encoder uses the SoC's internal pull-ups (the hat has none), which
   needs the GPIO character device v2 API (kernel 5.10+) and a libperiphery
   with bias support. If the pull-ups cannot be set the app logs a warning.
3. Run as root (or give the user access to `/dev/gpiochip0`, `/dev/gpiochip1`,
   `/dev/i2c-7` and `/dev/spidev1.0`).

The PCA9685's internal oscillator is only accurate to a few percent. If the
servos do not centre, trim `pca9685_osc_hz` in `config.cpp`.

First power-up: run `gatoino <model.nb> --screen-test`, then Main menu >
Hardware check > Screen, Knob, Servos, Laser & camera, Calibrate aim and
Touch. Calibrate aim fixes reversed or swapped servos, so there is no need to
rewire them or change channels in `config.cpp`.

### Camera

`src/hw/camera.{h,cpp}` reads the camera on a thread of its own, so the
control loop never waits on it: `read()` hands over the newest frame,
waiting up to 200 ms for one while the camera is open and not at all while
there's none. Two kinds of camera are told apart by the node's driver in
sysfs (`/sys/class/video4linux/videoN/device/driver` and `name`), without
opening it:

- **USB (`uvcvideo`)**: OpenCV's V4L2 backend, one buffer, so the newest
  frame wins.
- **The Radxa Camera 4K (IMX415 on the CSI socket, Allwinner's `vin`
  driver)**: OpenCV's GStreamer backend with Radxa's ISP, as Radxa's own
  camera page runs it:
  `v4l2src device=/dev/video0 en-awisp=1 en-largemode=0 ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1`,
  then cut to the middle 1440 x 1080 (4:3, like the USB cameras the toy was
  tuned with), scaled to 640 x 480 and turned into BGR for an `appsink`
  that keeps only the newest frame. The 4K node (`/dev/video1`,
  `en-largemode=1`) runs an HDR stitch that tears continuous capture, so
  it isn't used.

`--camera usb|csi` overrides the guess, and a pipeline of your own can
replace both (`GATOINO_CAMERA_PIPELINE`, or a camera argument containing
`!`). With OpenCV 4.7 or newer a GStreamer read gives up after 5 s instead
of blocking.

Cameras come and go: a missing camera is tried again every 3 s (logged
once), and 15 failed reads in a row close it and start over. The app
doesn't need a camera to start: until one works the screen says **No
camera**, the laser stays off, the deadman keeps the servos unpowered and
centred, and the Hardware check's Screen, Knob, Servos and Touch tests work
(the Servos test powers the rails while it runs). Radxa's forum has reports
of the CSI driver hanging; if a camera that was working stops answering for
20 s the app shuts down cleanly and exits with an error, and systemd starts
it again. One that never gave a picture is left alone.

Hardware check > **Camera picture** (Normal, Turned 180, Mirror L-R, Mirror
U-D) flips each frame before anything looks at it, for a camera mounted
upside down or one that looks through a mirror. Calibrate aim again after
changing it.

### Screen driver

`src/hw/hat_screen.{h,cpp}` drives the hat's 4.0" 480 x 320 TFT (ST7796S)
and its resistive touch controller (XPT2046) from user space, through spidev
and GPIO lines, so the board needs no display driver or framebuffer. The
protocol itself (the display's set-up commands, RGB565 conversion, changed
rows, the touch reads and their filtering) is in
`src/hw/hat_screen_proto.{h,cpp}`, and `make hat-screen-test` checks it on a
PC against a pretend display that keeps its own picture.

- A thread of its own owns the bus. `present()` hands it the newest UI
  picture and returns; the thread sends only the rows that changed (a menu
  that doesn't change costs nothing; a full picture is about 300 KB, about
  60 ms at the default 40 MHz) and polls the touch controller every 10 ms,
  between bands of 24 rows during a long picture.
- The display and the touch controller share SPI1, and the display's chip
  select is SPI1's own CS0, so spidev selects the display on touch reads too
  (SPI1 has no second chip select on the header; the touch chip select is a
  GPIO). Before each touch read the display is parked: its window is one
  pixel (bottom-right) with a memory write open, so the touch bytes can only
  repaint that pixel, which is put back right after. Touch reads are a whole
  number of pixels long. `make hat-screen-test` checks a picture comes out
  exact with touch reads between every band.
- Touch: while the interrupt pin is low, one reading is the pressure plus 5
  samples per axis (the first dropped, the median kept); a noisy reading is
  skipped, a press needs two readings in a row and a release two idle polls.
  Raw readings are scaled with `touch_x_min` ... `touch_y_max`; the UI then
  applies the Touch test's orientation and fine correction. Without the
  interrupt pin it polls the pressure instead.
- The display is set up for landscape (MADCTL 0x28, BGR) as other ST7796S
  drivers do. A panel that comes out upside down, inverted or with red and
  blue swapped is fixed in software by Hardware check > Screen
  (`ui.screen_fix`), which the UI applies to its picture (and to touches) in
  every build, so the simulators show the same fix.
- `HardwareConfig` holds the SPI device, the clocks (`lcd_spi_hz`, default
  40 MHz; lower it if the picture shows noise; `touch_spi_hz`, 1 MHz) and
  the pins.

`gatoino <model.nb> --screen-test` brings the screen up on its own: colour
bars named Red, Green, Blue and White, an orange corner at the top left, a
cross under your finger, and each touch printed with its raw values. The
log lists each pin's gpiochip line, to check against `gpioinfo`.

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

1. **Camera thread**: reads frames and keeps the newest (see [Camera](#camera)).
2. **Control loop (main thread, single writer to servos and laser)**: take
   the newest frame, flip it as Camera picture says, hand it to the
   inference worker (every frame while playing, every 3rd/6th while idle),
   read back the latest detections, update presence, step the supervisor,
   pick a target from the active behaviour, step the servos toward it using
   the observed laser dot, set the laser.
3. **Inference worker**: letterbox the newest frame, run the NPU, decode cats
   and people, publish them under a mutex.

Safety: the laser is only on in `PLAY` (chase, bait or the final catch)
with a cat or person in the room, play on and inside play time, or while
someone aims by touch, and never while the dot is inside a keep-out zone
(`src/behavior/keep_out.cpp`). If the camera stalls for more than 2 s the
deadman centres the servos and cuts the rails and laser until frames return,
and with no camera at all the toy waits the same way (see [Camera](#camera)).

The supervisor (`src/behavior/supervisor.cpp`) moves between `IDLE`,
`DETECT`, `WAKE`, `PLAY` (chase or bait), `DISENGAGE_TIMEOUT` and `SLEEP`.
The [README](../README.md#moods-from-waiting-to-playing-and-back) describes
each in behavioural terms, and their timings are in `SupervisorConfig`.

## Source layout

| Path | What it does |
|---|---|
| `src/main.cpp` | Device startup/shutdown: NPU, rig, camera, knob wired into the control loop; `--test`, `--screen-test`, `--camera-test` |
| `src/hw/camera.{h,cpp}` | Camera thread: USB (V4L2) or the Camera 4K (GStreamer with the ISP), retries, hang watchdog; `--camera-test` |
| `src/app/control_loop.{h,cpp}` | The ~30 ms control loop (frame, perception, supervisor, behaviour, actuation, deadman) |
| `src/app/ports.h` | `FrameSource`, `Actuators`, `Frontend` (and the optional `ClipSink`): the loop's only links to the outside world |
| `src/app/hw_check.{h,cpp}` | Hardware check tests: screen, aim calibration, servo jog, laser and camera, touch, knob; the touch and screen fixes |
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
| `src/hw/hat_screen.{h,cpp}` | The hat's screen and touch over spidev and GPIO, on a thread of its own; `--screen-test` |
| `src/hw/hat_screen_proto.{h,cpp}` | ST7796S and XPT2046 protocol, changed rows, touch filtering (tested by `make hat-screen-test`) |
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
make sim-camflip              # the same with the camera upside down and Camera picture set
make sim-nocamera             # the Hardware check with no camera at all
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
| mouse wheel over the screen panel | turn the knob |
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
pretend touch panel and `--touch-skew` stretches and shifts it a little, as
a real resistive panel reads; `--camera-turned N` mounts the pretend camera
as Camera picture's choice N would undo, `--camera-flip N` sets Camera
picture, and `--no-camera` leaves the camera out) and ends with a
`HW CHECK RESULT` line of the fixes it saved, the touch and screen fixes
and Camera picture included (and, with `--no-camera`, a `NO CAMERA` line
counting servo moves and laser-on frames). `--record` starts recording a clip at once (into `gatoino-sim-clips`,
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
(`src/web/index.html`) shows the camera view and the toy side by side, or
stacked on a phone, with on-screen knob and room buttons. The toy is
`src/web/toy-frame.png`, a low-poly front view of the case model
(`case/gatoino_case.scad`, from the case pull request), with a hole where the
screen canvas shows through. The page shows all of it, only its console, or only
the screen's bezel, whichever is the most that still leaves the screen at
least 330 px wide (a little over the real 4.0" panel). Over the drawn knob,
dragging around it turns it (18° a detent, like the EC11), a click presses
it and holding it 800 ms goes back; the drawn reset button restarts the
page, as the hat's button reboots the board. It takes
the same keys as the desktop simulator except `q`, and the same mouse
controls (click the camera view to aim, drag the cat, the wheel over the
screen turns the knob). It has every menu and setting the toy has except
Record a clip: the browser's OpenCV has no image encoder, and a clip of the
simulated room wouldn't tune anything. As in the desktop simulator the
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

`web-build/` holds `index.html`, `gatoino.js`, `gatoino.wasm`,
`toy-frame.png`, and `catalogue.json` with the `listing/` art: the package
that is published on PlayDrop.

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
- **Camera upside down.** With the camera turned 180° and Camera picture
  left at Normal, Calibrate aim got both motor directions wrong; with Camera picture at Turned 180 it found the same
  calibration as a camera mounted the right way up, and play was normal
  (dot on the person 0 frames).
- **No camera.** The Hardware check ran with no camera: Screen and Touch
  were fixed, the Servos test moved the servos (68 moves) and the laser
  stayed off throughout; Calibrate aim couldn't run, as it needs the camera.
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
