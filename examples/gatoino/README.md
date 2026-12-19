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

## Source layout

| Path | What it does |
|---|---|
| `src/main.cpp` | Startup/shutdown and the ~30 ms control loop (frame, perception, supervisor, behaviour, actuation, debug window) |
| `src/config.{h,cpp}` | `GatoinoConfig`: every tunable with its default, CLI parsing |
| `src/hw/rig.{h,cpp}` | Laser rig: servo PWM, power rails, laser line; probe, `--test` circles, alignment routine |
| `src/hw/servo_control.{h,cpp}` | libperiphery PWM/GPIO wrappers and the closed-loop servo step |
| `src/vision/inference_worker.{h,cpp}` | NPU inference thread; frames passed in memory, newest wins |
| `src/vision/yolov5_{pre,post}_process.*` | Letterbox to 640x640; decode + NMS into cat/person detections |
| `src/vision/tracking_utils.{h,cpp}` | Red laser dot detection/stabilisation, multi-cat target selection |
| `src/behavior/supervisor.{h,cpp}` | `IDLE/DETECT/WAKE/PLAY/DISENGAGE_TIMEOUT/SLEEP` state machine and presence debouncing |
| `src/behavior/play_algorithms.{h,cpp}` | Chase algorithms: oval, stare-dart, zig-zag retreat |
| `src/behavior/bait.{h,cpp}` | Lure orbit near the last-seen cat |
| `src/behavior/wave_detector.{h,cpp}` | Coarse person "wave" wake heuristic |
| `src/behavior/random_scan.{h,cpp}` | Random sweeps while waking |
| `src/ui/debug_view.{h,cpp}` | Debug window overlay: cat/person boxes, active cat, laser dot, target, state |

## Runtime pipeline

1. **Control loop (main thread, single writer to servos and laser)**: grab a
   frame, hand it to the inference worker (every frame while playing, every
   3rd/6th while idle), read back the latest detections, update presence and
   wave state, step the supervisor, pick a target from the active behaviour,
   step the servos toward it using the observed laser dot, set the laser.
2. **Inference worker**: letterbox the newest frame, run the NPU, decode cats
   and people, publish them under a mutex.

Safety: the laser is only on in `PLAY` with someone in the room; if the camera
stalls for more than 2 s the deadman centres the servos and cuts the rails and
laser until frames return.

## Hardware status

The pin map in `config.cpp` is still the earlier hardware iteration (servos on
SoC `pwmchip10`, rails on gpiochip0 lines 32/33, laser on line 35). Support for
the v4 hat (PCA9685 servos, rails on header pins 7/11, SPI display, EC11
encoder) is the next phase.

Hat v5 adds a reset switch (SW1) on header pin 35 / PB6. `system/` holds a
small service that reads it: press to reboot, hold 4 s to power off. See
`case/README.md` for how to install it.

## Known limitations

- Laser-dot CV thresholds are hard-coded in `tracking_utils.cpp`.
- "Brightness" below 100% is a software on/off cycle at the control tick rate,
  so it blinks rather than dims.
- The wave detector is a bbox-motion heuristic, not a pose model.

### PWM troubleshooting

If servo init fails at startup (`pwm_open` or `pwm_enable`), the program now logs detected `pwmchip*` devices and each `npwm` value from `/sys/class/pwm`. Use that output to set the correct channel mapping for your board overlay.

### Power path troubleshooting

If servos click but do not move when rails are switched through MOSFET boards, verify power integrity first:

- Ensure a clean shared ground between controller, MOSFET board, and servo supply.
- Verify rail voltage at the servo connector while moving (not only at PSU output).
- Confirm wiring and connector resistance are low enough for servo current spikes.

### Servo hardware quick test mode

Use `--test` to run a dedicated smooth circular servo test (3 circles with a 1 second pause between circles) and then exit:

- `./gatoino <model.nbg> --test`
- Optional args still work with test mode: `./gatoino <model.nbg> /dev/video0 100 --test`
- Add `--analog` to keep the legacy 50 Hz PWM period for analog servos; digital servos now default to 333 Hz, e.g. `./gatoino <model.nbg> --analog --test`
- Digital mode also uses a tighter tracking step limit (1.0°/tick vs 1.8°/tick for analog) to avoid over-travel at the higher refresh rate.

This is useful for validating PWM + MOSFET power path behavior without running the full tracking loop.

### Minimal control flow

Servo/laser behavior is supervisor-gated: the program idles at reduced cadence, wakes on cat/person activity, chases an actively selected cat when present, switches to bait behavior if a cat was seen recently, and turns the laser off again when the room is empty or cooling down.
