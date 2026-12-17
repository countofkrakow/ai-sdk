# Gatoino: camera-guided laser cat toy

Gatoino watches the room with a USB camera, runs YOLOv5 on the Allwinner NPU to
find cats and people, and steers a laser dot on a pan/tilt servo rig to play
with the cat. It started life inside `examples/yolov5`; that example is back to
the stock SDK demo and the toy lives here.

## Build and run

Build like the other examples (after building the SDK), e.g. for the A733:

```shell
make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=<rootfs> STAGING_DIR=<staging>
```

`make install` puts `gatoino` in `/usr/bin` and the YOLOv5 model (taken from
`../yolov5/model`) in `/etc/npu/gatoino/model`.

```shell
gatoino <model.nb> [camera_device] [laser_brightness_percent] [--analog] [--test]
```

The CLI is unchanged from the old demo. All other tunables live in
`src/config.cpp` (`config_set_defaults`) and will become menu settings.

## Screen, knob and settings

The UI is drawn at the hat display's 480x320. Until the SPI display driver
lands it shows in a "Gatoino screen" window on the device, and as the right
half of the simulator window.

- **Status screen**: what the toy is doing ("Chase: zig-zag", "Bait: luring
  the cat", "Waiting for a cat", ...), the supervisor state, cats/people in
  view, laser on/off and a live thumbnail. During a game it shows the play
  time, catches and pounces so far; between games, the last game.
- **Live view**: the camera with cat/person boxes, the laser dot and the target.
  Touch the picture to aim the laser (see below); the `<` corner goes back.
- **Knob, Prusa style**: on the status screen click opens the menu and
  turning shows the live view. In menus turn moves, click opens / edits /
  toggles, long press goes back, and every submenu starts with `< Back`.
  In the value editor turn changes the value (applied live), click saves,
  long press cancels. Menus return to the status screen after 30 s idle.
- **Game over**: when a game ends its summary comes up for 2 minutes
  (Settings > Screen > Game summary; 0 turns it off). Any input closes it.
  If a menu is open or someone is aiming by touch at the time, it waits
  until they are done and then gets its full display time.
- **Touch**: tap a row to open it, tap the title bar to go back; the editor
  has `-` / `OK` / `+` buttons.
- **Help text**: a strip at the bottom of every menu says what the selected
  row does, and the value editor shows the setting's description above the
  value. Descriptions live in the settings table next to each setting.

Main menu: Status screen, Live view, Game history, Play mode (Auto / Off),
Laser brightness, Settings (Laser, Motion, Timing, Detection, Bait, Wave
gesture, Knob, Screen, Restore defaults), Info.

Settings are saved on every change to `/etc/gatoino/settings.conf`
(`--config FILE` to move it, `--config none` to disable), one
`key = value` per line. Startup order is defaults, then that file, then CLI
flags. Settings marked `*` (analog servos, knob direction and long press)
take effect after a restart. To add a setting, add a row to the table in
`src/settings.cpp`; the menu and the file pick it up automatically.

## Aiming the laser by touch

On the live view, put a finger on the picture and the laser goes there and
follows as you drag. After you lift your finger the dot stays put for 3 s
(Settings > Laser > Touch hold; a ring around the crosshair counts down),
then the toy goes back to playing on its own. Leaving the live view (knob,
or the `<` corner) hands control back straight away.

- It works whatever the toy is doing, including with Play mode Off; only a
  camera stall stops it.
- The laser switches off while the aim point is on the head or upper body of
  a detected person, and for half a second after (the crosshair turns red and
  the chip reads "Laser paused: person").
- Aiming uses the same closed loop as play: the servos step until the dot
  the camera sees sits on the touch point.
- Time spent aiming by hand during a game shows as "By hand" in the game's
  mode mix.

## How it plays

While a cat is in view the toy runs one chase mode at a time and switches
every 10-25 s, or sooner when the cat loses interest:

- **Circling**: an oval around the cat, about two laps every three seconds.
- **Stare & dart**: the dot sits still near the cat for 1.5-6 s, then darts
  to a new spot 1-3 body lengths away.
- **Zig-zag**: quick side-to-side shakes, then a run away from the cat.
- **Pause**: the dot goes still for a moment.

On top of every mode runs a **dodge reflex**: the cat's movement is tracked
frame to frame, and when it closes on the dot fast (more than one body length
a second, within 1.5 body lengths) or reaches it, the dot jumps 1.2-2 body
lengths away, off to one side, so the cat has to chase again. The status
screen shows "Chase: dodge!" while it happens. All timing uses the measured
loop time, so the play speed does not depend on how fast the loop runs.

## Game stats

A game starts when the toy enters play and ends when it goes back to sleep
(cat gone, room empty), when play is switched off, when the camera is lost
or when the app stops. Short cool-downs inside a game do not end it, and
games with under 5 s of play are not kept. For each game it records:

| Stat | Meaning |
|---|---|
| Play time | time spent playing (cool-downs excluded) |
| Catches | times the dot reached the cat's centre (re-arms once the dot gets away) |
| Pounces | bursts of fast cat movement (over 2.5 body lengths a second) |
| Cat active | share of the time the cat was moving rather than sitting or watching |
| Engagement | the chase behaviours' engagement score, averaged over chase time |
| Laser on | time the laser was enabled |
| Mode mix | time in each mode: circling, stare & dart, zig-zag, pause, dodge, bait, waiting, by hand |
| Started by / ended | a cat or a wave; cat left, play turned off, camera lost, stopped |

Main menu > Game history lists today's total and the last 100 games (newest
first). Click one for its summary; turn the knob there to step through older
and newer games. "Clear history" asks before deleting. The history is kept in
`/var/lib/gatoino/history.csv` (`--history FILE` to move it, `--history none`
to keep it in memory only), one row per game with a header row, so it opens
in a spreadsheet. The thresholds for pounces and cat activity are first
guesses (`src/stats/game_stats.cpp`) and should be tuned on real footage.

## Desktop simulator

Everything except the hardware drivers can run on a PC against a simulated
room: a cartoon cat that wanders, chases the dot when it is close, pounces,
pins the dot under its paws and gets bored, an optional person who can
wave, and a laser dot drawn where the virtual servos point. The real control
loop, supervisor, play algorithms and laser-dot detector run unchanged; only
the camera, NPU and rig are swapped out.

```shell
sudo apt install g++ make pkg-config libopencv-dev   # Debian/Ubuntu
make sim
./gatoino-sim                 # interactive window
make sim-check                # 40 s scripted run, no window, prints a summary
```

On Windows, download the ready-to-run `gatoino-sim.exe` (nothing to install)
or build it with Visual Studio; see [windows/README.md](windows/README.md).

| Key / mouse | Does |
|---|---|
| `a` / `d` or arrow keys | turn the knob (left/up scrolls up, right/down scrolls down) |
| Enter / space | click |
| Esc / `b` / Backspace | long press (back) |
| `c` | cat leaves / returns |
| `p` | person leaves / returns |
| `w` | person waves (wake gesture) |
| `x` | stall the camera (deadman) |
| drag the cat | move it by hand |
| click or drag on the screen panel | touch (drag on the live view to aim the laser) |
| `q` or close the window | quit |

`--headless --seconds N --snapshots DIR` runs the scripted scenario (cat
plays, person arrives, cat leaves so bait mode starts, person waves, room
empties, plus a knob walk through the menus and game history and a finger
dragged across the live view) and saves the
camera view and screen side by side every 2 s (`--snapshot-every S`).
Interactive runs keep settings in `gatoino-sim.conf` and games in
`gatoino-sim-history.csv`; headless runs only use files named with
`--config` and `--history`. The run prints a `Game over:` line for every game
and ends with a `SIM SUMMARY` line: laser-on time, time the dot was near the
cat, time the cat spent chasing, and the simulated cat's real pounces and
catches, to compare with the game stats.

## Source layout

| Path | What it does |
|---|---|
| `src/main.cpp` | Device startup/shutdown: camera, NPU, rig, knob wired into the control loop |
| `src/app/control_loop.{h,cpp}` | The ~30 ms control loop (frame, perception, supervisor, behaviour, actuation, deadman) |
| `src/app/ports.h` | `FrameSource`, `Actuators`, `Frontend`: the loop's only links to the outside world |
| `src/ui/input.h` | Device-independent input events (knob and touch) |
| `src/sim/` | Desktop simulator: simulated room, fake detector, keyboard/mouse frontend |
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
| `src/behavior/play_algorithms.{h,cpp}` | Chase algorithms: oval, stare-dart, zig-zag retreat, dodge reflex |
| `src/behavior/bait.{h,cpp}` | Lure orbit near the last-seen cat |
| `src/behavior/wave_detector.{h,cpp}` | Coarse person "wave" wake heuristic |
| `src/behavior/random_scan.{h,cpp}` | Random sweeps while waking |
| `src/behavior/servo_tracking.{h,cpp}` | Closed-loop servo step toward the target using the observed dot |
| `src/ui/debug_view.{h,cpp}` | Debug window overlay: cat/person boxes, active cat, laser dot, target, state |

## Runtime pipeline

1. **Control loop (main thread, single writer to servos and laser)**: grab a
   frame, hand it to the inference worker (every frame while playing, every
   3rd/6th while idle), read back the latest detections, update presence and
   wave state, step the supervisor, pick a target from the active behaviour,
   step the servos toward it using the observed laser dot, set the laser.
2. **Inference worker**: letterbox the newest frame, run the NPU, decode cats
   and people, publish them under a mutex.

Safety: the laser is only on in `PLAY` with someone in the room, or while
someone aims it by touch (and then not on a person's head or upper body); if
the camera stalls for more than 2 s the deadman centres the servos and cuts
the rails and laser until frames return.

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

Encoder events (rotate, click, long press) are logged as `input=...` lines
for now. The menus that use them come in a later phase.

## Known limitations

- Laser-dot CV thresholds are hard-coded in `tracking_utils.cpp`.
- "Brightness" below 100% is a software on/off cycle at the control tick rate,
  so it blinks rather than dims.
- The wave detector is a bbox-motion heuristic, not a pose model.

### Servo driver troubleshooting

If servo init fails at startup, the PCA9685 did not answer on `/dev/i2c-7`. Check that the TWI7 overlay is enabled and that `i2cdetect -y 7` shows a device at `0x40`.

### Power path troubleshooting

If servos click but do not move when rails are switched through MOSFET boards, verify power integrity first:

- Ensure a clean shared ground between controller, MOSFET board, and servo supply.
- Verify rail voltage at the servo connector while moving (not only at PSU output).
- Confirm wiring and connector resistance are low enough for servo current spikes.

### Servo hardware quick test mode

Use `--test` to run a dedicated smooth circular servo test (3 circles with a 1 second pause between circles) and then exit:

- `./gatoino <model.nbg> --test`
- Optional args still work with test mode: `./gatoino <model.nbg> /dev/video0 100 --test`
- Add `--analog` to run the PCA9685 at 50 Hz for analog servos; digital servos default to 333 Hz, e.g. `./gatoino <model.nbg> --analog --test`
- Laser speed is set in degrees per second (Settings > Motion; 200 deg/s digital, 150 deg/s analog by default) and scaled by the measured loop time, so it moves the same on a fast or slow loop.

This is useful for validating PWM + MOSFET power path behavior without running the full tracking loop.

### Minimal control flow

Servo/laser behavior is supervisor-gated: the program idles at reduced cadence, wakes on cat/person activity, chases an actively selected cat when present, switches to bait behavior if a cat was seen recently, and turns the laser off again when the room is empty or cooling down.
