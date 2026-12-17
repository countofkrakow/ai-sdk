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
  view, laser on/off and a live thumbnail. Under the activity it says which
  game mode is set ("Game mode: Auto (rotate)" or "Game mode: Zig-zag
  (fixed)"). During a game it shows the play time (out of the Game length),
  catches and pounces so far; between games, the last game. While the toy
  rests it says until when (see Play time).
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

Main menu: Status screen, Live view, Game modes, Play (Auto / Off), Laser
brightness, Game history, Settings (Laser, Motion, Play time, Timing,
Detection, Dot finder, Bait, Knob, Screen, Clips, Restore defaults),
Hardware check, Info, Record a clip.

Settings are saved on every change to `/etc/gatoino/settings.conf`
(`--config FILE` to move it, `--config none` to disable), one
`key = value` per line. Startup order is defaults, then that file, then CLI
flags. Settings marked `*` (analog servos, knob direction and long press)
take effect after a restart. To add a setting, add a row to the table in
`src/settings.cpp`; the menu and the file pick it up automatically.

## Hardware check

Main menu > Hardware check is for the first power-up of a new toy (and
after rebuilding one). While it is open the toy stops playing and holds
still; each test drives the servos and laser itself. The laser only comes on
while nobody is in view of the camera (a red bar says when it is waiting).

| Test | What it does |
|---|---|
| Calibrate aim | Lights the laser at 9 spots (pan +-20, tilt +-12 deg) and finds the dot with the camera, after checking that nothing red shows up with the laser off. From where the spots land it works out whether each servo turns the right way, whether the two servos are plugged into each other's sockets, how many pixels the dot moves per degree and where it sits with the servos centred. Click saves. |
| Servos | Turn the knob to move pan, click for tilt, click again to sweep both. Touching the square points both at once. Laser off. |
| Laser & camera | Click switches the laser on and off, turning the knob pans. Shows how often the camera sees the dot with the laser on, and how often it "sees" one with the laser off. |
| Touch | Tap 5 crosses. If the taps line up better with the panel turned or mirrored, click applies that orientation; if they are off anyway, it says by how much. |
| Knob | Counts turns each way and clicks; the marker should follow the knob. Holding the knob leaves, which tests the long press. |

Below the tests are the fixes they set, which can also be changed by hand:
Reverse pan, Reverse tilt, Swap pan & tilt, Touch orientation and Reverse
knob. The control code works in camera terms (+pan moves the dot right,
+tilt moves it down) and these map that onto the servo channels as they are
mounted. The calibration also seeds the dot position estimate at startup,
so the toy knows roughly where the dot is before the camera first sees it.
Restore defaults keeps all of these.

Without the fixes a miswired rig steers the wrong way: in the simulator
with the pan servo reversed and the channels swapped, the dot was on the
cat for 21 frames and on the person for 4 in a 40 s run; after Calibrate aim,
0 and 0, the same as a correctly wired rig.

## Clips: tuning the dot finder on real footage

The laser-dot finder (`detect_laser_dot`) looks for a small, round, bright
red blob. Its thresholds are in Settings > Dot finder, and their defaults
were chosen on the simulator's drawn dot, so a real laser on a real floor,
or a red toy in the room, may need them changed. Clips let you tune them on
footage from your own room.

1. **Record on the toy.** Main menu > Record a clip goes back to the status
   screen and records while the toy plays as usual (60 s, Settings > Clips >
   Clip length). A red `REC 0:12` chip shows meanwhile; the same row stops it
   early. Running Hardware check > Calibrate aim while recording makes the
   best footage, because it switches the laser on and off at known spots.
   Each clip is a folder in `/var/lib/gatoino/clips` (`--clips DIR`,
   `--clips none` turns recording off): `clip.txt` plus up to 15 JPEG frames
   a second, very roughly 20 to 40 MB a minute from a real camera. The newest
   5 are kept (Clips kept); recording another deletes the oldest. Clips stay on the toy and only record when
   started from the menu; they include whoever is in view.
2. **Copy it to a PC**, for example
   `scp -r toy:/var/lib/gatoino/clips/clip-20261217-113042 .`
3. **Replay it in the simulator**: `./gatoino-sim --replay clip-20261217-113042`.
   The clip loops through the real control loop, with the cats and people the
   toy detected (the PC has no NPU) and the servo and laser commands going
   nowhere. The bar under the camera view says whether the laser was on, and
   how the current Dot finder settings score on the clip so far: how often
   they find the dot while the laser was on (near where the servos pointed,
   if the toy was calibrated, shown as a white cross and ring) and how often
   they "find" one while it was off. Change Settings > Dot finder on the
   right and the count starts again. `--headless` just prints the score.
4. **Or let it search**: `./gatoino-sim --replay CLIP --tune-dot --config toy.conf`
   tries the Dot finder settings one at a time (about a minute), prints the
   score before and after, and saves the best into `toy.conf`. Start from a
   copy of the toy's own `/etc/gatoino/settings.conf` and copy it back
   afterwards (then restart the app), or type the printed values into
   Settings > Dot finder on the toy. Without `--config` nothing is saved.

A frame counts only when the laser had held its state for 0.3 s, so the
camera's lag doesn't count against the finder. The search first clears
look-alikes while still finding the dot in most frames, so it does not
"fix" false dots by losing the real one. In the simulator, with a dim red
toy mouse and a pink sticker painted into a recorded clip, the defaults
found a dot in all 51 laser-off frames; after `--tune-dot` (min colour depth
140, min brightness 180, min roundness 0.5) they found none, and still found
the dot in 92% of the 348 laser-on frames, the same as the defaults on the
clip without the look-alikes (the dot was out of the picture in the rest).

## Aiming the laser by touch

On the live view, put a finger on the picture and the laser goes there and
follows as you drag. After you lift your finger the dot stays put for 3 s
(Settings > Laser > Touch hold; a ring around the crosshair counts down),
then the toy goes back to playing on its own. Leaving the live view (knob,
or the `<` corner) hands control back straight away.

- It works whatever the toy is doing, including with Play Off; only a
  camera stall stops it.
- The dot never goes onto a cat or person, even by hand: aim at one and the
  dot stops at the nearest spot outside its keep-out zone (the crosshair turns
  yellow and the chip reads "Keeping off cat/person").
- Aiming uses the same closed loop as play: the servos step until the dot
  the camera sees sits on the touch point.
- If the cat is in the way, or on the dot when you aim elsewhere, the dot
  leaves on the side facing your aim point and takes the shortest way
  around (see below), so it keeps up with your finger.
- In the simulators you can also aim from the camera view: click or drag
  anywhere that is not the cat. The toy's screen stays on whatever it was
  showing.
- Time spent aiming by hand during a game shows as "By hand" in the game's
  mode mix.

## Game modes

Main menu > Game modes picks and tunes the chase games. The menu row shows
the mode in force, and the status screen repeats it.

| Row | Does |
|---|---|
| Mode | **Auto (rotate)** runs one mode at a time and switches between the modes that are on. **Circling**, **Stare & dart** or **Zig-zag** runs only that mode. |
| Switch after (min / max) | Auto: how long a mode runs before the next one (10-25 s) |
| Favour engaging | Auto: how much the next pick leans toward the modes the cat engages with most (50 %; 0 = purely random) |
| Rest breaks | a 5-12 s still break about every 2 minutes |
| Circling > | In rotation, Speed (laps a second, 0.65), Size (1.00 = tightest orbit that clears the cat) |
| Stare & dart > | In rotation, Hold min / max (1.5-6 s), Dart distance (up to 3 body lengths) |
| Zig-zag > | In rotation, Shake time (2.5 s), Shake width (0.45 body widths) |
| Dodge > | On/off, Trigger speed (1 body length a second), Jump distance (1.6 body lengths) |

Each submenu row shows whether that mode is on ("Circling   On >"). With
every mode switched off, Auto falls back to circling.

**Engagement per mode.** Engagement measures the cat, not the dot: how fast
the cat moves, with movement toward the dot counted double (1.0 = closing on
the dot at 1.5 body lengths a second), smoothed over half a second. It is
tracked separately for circling, stare & dart and zig-zag, with each mode's
dodges counted toward it, and each game's summary and history row show it.
Auto keeps a running average per mode over roughly the last five minutes of
that mode's play, starting from the saved history, and leans its next pick
toward the more engaging modes. The lean is mild: at 50 %, with stare & dart
at twice zig-zag's engagement, stare & dart is picked about 58 % of the time
instead of 50 %. A mode with under 5 s of play behind it counts as average,
so every mode keeps getting tried.

## How it plays

- **Circling**: the dot orbits the cat, outside its keep-out zone.
- **Stare & dart**: the dot sits still near the cat, then darts to a new
  spot.
- **Zig-zag**: quick side-to-side shakes in front of the cat, then a run to
  the far corner, around the cat.
- **Pause**: with Rest breaks on, the dot goes still for a few seconds about
  every 2 minutes.

On top of every mode runs a **dodge reflex**: the cat's movement is tracked
frame to frame, and when it closes on the dot fast or reaches it, the dot
jumps away, off to one side, so the cat has to chase again. The status
screen shows "Chase: dodge!" while it happens.

**Speed varies.** Settings > Motion > Avg speed is the average, not a
fixed speed: every 0.4-1.5 s a new speed is drawn from a log-normal
distribution around it, from slow creeps to fast bursts, and the dot eases
into it. Speed variation (40 %) is the spread (standard deviation as a share
of the average); 0 gives a steady speed. The circling and shaking patterns
speed up and slow down with it, dodges never go below 1.4x the average, and
the speed shows in the log line (`speed=`). All timing uses the measured
loop time, so the play speed does not depend on how fast the loop runs.

## Play time: ending with a catch, rests and a daily limit

Settings > Play time decides how long the toy plays and when, so the cat
gets a few short games a day that each end with a win, rather than one long
chase whenever it walks past.

| Setting | Default | What it does |
|---|---|---|
| Game length | 10 min | After this much play the game ends with a catch (below). No limit = never |
| Catch wait | 8 s | How long the dot holds still by the cat for the pounce |
| Rest between games | 20 min | After a game ends that way, no new game starts for this long, even with the cat in view |
| Daily limit | No limit | Most play per calendar day; when it is used up the game ends with a catch and the toy rests until midnight |
| Play hours | Any time | Or Set hours: play only from Start at (8:00) to Stop at (22:00), local time; earlier Stop at runs past midnight. A game running at Stop at ends with a catch |

**The catch.** Instead of the dot vanishing mid-chase, it slows to a creep
and settles on the floor beside the cat's paws or in front of it (the side
nearest the dot, never above it), just outside the keep-out margin, then
holds still with a small twitch every 1.6 s. When the cat moves onto it
(its box comes within half the margin of the dot) the laser goes off at
once: the cat caught it, the game ends "Caught the dot" and the catch
counts in the stats. If the cat doesn't go for it within Catch wait, the
laser goes off anyway and the game ends "Time's up". The dot still never
goes onto the cat: the spot is outside the keep-out zone, and the catch is
the cat moving onto a dot that stays put. A game that runs out while there
is no cat to chase (luring, cooling down) just ends, "Time's up".

While the toy rests the status screen says so ("Resting until 14:20",
"Done for today", "Plays from 8:00"), the laser stays off and the servos
centre. Aiming by touch still works. Today's play and the rest after the last
game are worked out from the game history at startup, so a restart doesn't
reset them; they use the board's clock, so it needs the right time (NTP).

In the simulator (`play.game_minutes = 0.5`, `play.rest_minutes = 1`) the
game ended at 0:30 of play, the dot settled beside the cat, the cat turned
and got it a second later, and the game ended "Caught the dot"; the toy then
rested for the minute with the cat in view and started a new game after it.
With a 5 min daily limit and 4:50 already played today, the next game ended
with the catch once the limit was reached; with play hours that excluded
the current hour, no game started.

## Keeping the laser off cats and people

Every detected cat and person box, grown by a margin (Settings > Laser >
Keep-out margin, 24 px), is a keep-out zone (thin yellow boxes in the debug
view). Before the servos move, each target goes through a planner:

- a target inside a zone moves to the nearest point outside it, straight
  left, right, up or down and past any boxes overlapping that way, so a
  cluster of boxes (a person moving their arms) is left by its near side;
- if the straight path to the target crosses zones, the dot takes the
  shortest way around them, corner to corner, so it travels around the cat
  or person, not over;
- if a cat or person moves onto the dot, the laser switches off while the
  dot is on or right next to their box, and the dot heads straight out of
  the zone on the side that leads to the target (the nearest side unless
  another is clearly quicker), never across the box, aiming a little past
  the edge so a following cat does not keep it inside;
- detour corners and moved targets stay where the servos can reach, worked
  out from the dot's position, the servo limits and the learned
  pixels-per-degree mapping, so the dot is not sent past the end of its
  travel;
- person boxes from the last second all count, so a moving arm or a
  swaying person does not open a gap.

Where the dot is comes from the camera when it is visible and is
dead-reckoned from the servo angles otherwise (laser off, dot hidden), with
the pixels-per-degree mapping learned from earlier sightings.

Limits: the camera and detector see a cat or person a frame or two late, so
a cat pouncing faster than the dot can move, or someone stepping straight
into the beam, can be lit for those frames before the laser switches off.
The simulator counts these frames (see below).

## Game stats

A game starts when the toy enters play and ends when it goes back to sleep
(cat gone, room empty), when Play time ends it, when play is switched off,
when the camera is lost or when the app stops. Short cool-downs inside a game do not end it, and
games with under 5 s of play are not kept. For each game it records:

| Stat | Meaning |
|---|---|
| Play time | time spent playing (cool-downs excluded) |
| Catches | times the cat got onto the dot (the laser switches off and the dot escapes; re-arms after 0.5 s clear) |
| Pounces | bursts of fast cat movement (over 2.5 body lengths a second) |
| Cat active | share of the time the cat was moving rather than sitting or watching |
| Engagement | how much the cat moved (toward the dot counting double), averaged over chase time; also per chase mode |
| Laser on | time the laser was enabled |
| Mode mix | time in each mode: circling, stare & dart, zig-zag, pause, dodge, bait, waiting, by hand |
| Ended | cat left, caught the dot, time's up, play turned off, camera lost, stopped |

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
or build it with Visual Studio; see [windows/README.md](windows/README.md).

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
script (a person walks through mid-calibration; `--touch-turned N` turns the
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

Then, from this folder:

```shell
make web                      # OPENCV_WASM=<prefix> if not $HOME/opencv-wasm
python3 -m http.server -d web-build 8000   # open http://localhost:8000
```

`web-build/` holds `index.html`, `gatoino.js`, `gatoino.wasm`, and
`catalogue.json` with the `listing/` art: the package that is published on
PlayDrop.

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

## Runtime pipeline

1. **Control loop (main thread, single writer to servos and laser)**: grab a
   frame, hand it to the inference worker (every frame while playing, every
   3rd/6th while idle), read back the latest detections, update presence,
   step the supervisor, pick a target from the active behaviour, step the
   servos toward it using the observed laser dot, set the laser.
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

First power-up: run Main menu > Hardware check > Knob, then Servos, then
Laser & camera, then Calibrate aim (and Touch once the display is on the
hat). Calibrate aim fixes reversed or swapped servos, so there is no need to
rewire them or change channels in `config.cpp`.

## Known limitations

- The laser-dot finder's defaults were tuned on the simulator's drawn dot;
  tune them on a clip from your room (see Clips).
- Replaying a clip can't re-run cat and person detection on the PC: it uses
  what the toy's NPU found while recording.
- "Brightness" below 100% is a software on/off cycle at the control tick rate,
  so it blinks rather than dims.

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
- Laser speed is set in degrees per second (Settings > Motion; an average of 200 deg/s digital, 150 deg/s analog by default, varied around it while playing) and scaled by the measured loop time, so it moves the same on a fast or slow loop.

This is useful for validating PWM + MOSFET power path behavior without running the full tracking loop.

### Minimal control flow

Servo/laser behavior is supervisor-gated: the program idles at reduced cadence, wakes when it sees a cat, chases an actively selected cat when present, switches to bait behavior if a cat was seen recently, and turns the laser off again when the room is empty or cooling down.
