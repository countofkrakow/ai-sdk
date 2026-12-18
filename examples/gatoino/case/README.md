# Gatoino case: flat, tilting, with an angled console

A 3D-printable case for the Gatoino v4 kit: Radxa Cubie A7Z under the v4 hat,
the 4.0" MSP4021 touchscreen, the EC11 knob, a Radxa Camera 4K, and a laser
scanner drawn from scratch that uses the original kit's mirrors, servos, laser
diode, screws and acrylic window.

![The case seen from where you sit](renders/view_user.png)

## Layout

The toy lies flat. You sit behind it. The screen and the knob are together on
a console that leans 20° toward you, like the display on a Prusa MK4. The laser
and the camera look the other way, out of the front of the case toward the
cat, so you see the cat play and the menu from the same side.

![The case seen from the cat's side](renders/view_cat.png)

- **Base.** A flat frame under the body. Four corner holes take M4
  suction cups, screw-in rubber feet, or nothing at all.
- **Body.** The shell, the console and the floor plate hinge on the base along
  the front edge. A thumbwheel on the left side tilts the body's back up, from
  flat to 35°, so the laser and the camera aim down at the floor in front of a
  shelf or table. It works like a fine-adjustment screw: the wheel turns a nut
  on an M6 bolt whose head slides in a slot in the base. Each turn is about
  1.8° near flat, and the setting holds by itself.
- **Console.** The hat, with the A7Z under it and the screen on top, is
  tilted 20° toward you. A separate cover frames the screen and the knob. When
  the body is tilted about 20° to aim the laser at the floor, the screen ends up
  level; flat, it faces you. The console stands about 30 mm above the front of
  the case.
- **Laser bay.** The scanner stands on the floor plate in the middle of the
  front, behind the kit's 84 x 42 x 2 mm acrylic window.
- **Camera.** The Radxa Camera 4K stands in a cradle on the floor at the
  front right and looks out through a flared hole. Camera and laser both sit
  on the tilting body, so they always aim at the same patch of floor.

![Tilted to 35 degrees](renders/tilt_35.png)

![Inside, with the top and the console taken off](renders/cutaway.png)

![Side section: the console and the hat stack, the camera on the left](renders/section.png)

## The laser scanner

![The scanner on its own](renders/scanner.png)

`gatoino_scanner.scad` is a new two-mirror beam steerer, drawn from scratch.
It is functionally the same as the original gimbal and takes the same bought
parts:

- the bare 6 mm, 5 V laser diode,
- the 10 x 10 mm and 50 x 10 mm mirrors (1 mm thick assumed),
- the two 9 g servos (SG90 or MG90S size),
- the M3 x 25 and two M3 x 10 screws.

How it steers: the diode shines sideways onto the small mirror, which folds
the beam straight up. The small mirror turns on the M3 x 25, so the rising beam
leans left or right (pan). The long mirror above folds the beam forward out of
the case and turns on the two M3 x 10 pivots to aim it up or down (tilt). Each
mirror is driven by its servo through a 14:35 printed gear pair, so one servo
degree moves the beam about 0.8°.

- **Pan:** the small mirror's gear covers the servo's whole travel. With the
  app's ±45° servo limit the beam sweeps about ±36°; the window allows a bit
  more.
- **Tilt:** the long mirror's gear has 5 teeth, enough for ±24° of mirror,
  ±48° of beam (more would hit the top of the case). The app's ±45° servo
  limit gives ±36°. The window cuts the beam off above about 30° up, so it
  can't reach the ceiling when the body is flat.

The app steers by watching the laser dot in the camera image, so the gear
ratio only changes how quickly it homes in, not where it aims.

## Printed parts

| File | Qty | Notes |
|---|---|---|
| `stl/gatoino_shell.stl` | 1 | Top face on the bed. |
| `stl/gatoino_console.stl` | 1 | Face on the bed. |
| `stl/gatoino_floor.stl` | 1 | Flat. The camera cradle stands up from it. |
| `stl/gatoino_base.stl` | 1 | Flat, as it sits. |
| `stl/gatoino_tilt_wheel.stl` | 1 | Flat. Press an M6 nut into the hex. |
| `stl/gatoino_knob_d.stl` | 1 | For an EC11 with a D shaft (the usual one). |
| `stl/gatoino_knob_knurled.stl` | (1) | Only if your EC11 has a knurled shaft. |
| `stl/gatoino_scanner_frame.stl` | 1 | Flat, as it sits. |
| `stl/gatoino_rotor_a.stl` | 1 | Small mirror. Gear face down. |
| `stl/gatoino_rotor_b.stl` | 1 | Long mirror. Stands on its gear end; use a brim. |
| `stl/gatoino_servo_gear.stl` | 2 | Flat. |

All STLs are already in print orientation and need no supports. PLA or PETG,
0.2 mm layers, 3 walls, 15 % infill. Print the gears and both rotors at
0.12 mm layers with 100 % infill: the teeth are small (module 0.7). The shell
and the base need a bed of at least 160 x 175 mm (an Ender 3, a Prusa MK3/MK4
or a Bambu A1/P1 is fine; a 180 x 180 mm A1 mini is just enough).

The shell has a few bridges: 52 mm over the laser window, 28 mm over the
thumbwheel slot and short ones over the vents. Good cooling keeps them flat,
and any sag over the laser window is hidden behind the acrylic.

## Parts to buy

The kit electronics (A7Z, v4 hat, screen, EC11) and the original gimbal parts
(mirrors, servos, laser diode, M3 x 25, 2 x M3 x 10, acrylic window) are not
listed. Prices are approximate, from the linked pages when this was written.

| Part | Qty | What to get | Example source | About |
|---|---|---|---|---|
| Camera | 1 | Radxa Camera 4K (IMX415, 32 x 32 mm, M12 lens, 75° wide). Comes with the 150 mm, 31-pin 0.3 mm ribbon cable the A7Z needs. | [AmeriDroid](https://ameridroid.com/products/radxa-camera-4k) ($31.95, sold out when checked), [TinyTronics](https://www.tinytronics.nl/en/sensors/optical/cameras-and-scanners/radxa-camera-4k-imx415) (€52, 2 to 4 weeks). | $32 to $55 |
| Suction cups (optional) | 4 | 30 to 40 mm, M4 stud at least 6 mm long, with a thumb nut or M4 nut. | [40 mm M4 thumb-screw cups](https://www.walmart.com/ip/40Mm-Thumb-Screw-Clear-Suction-Cups-Nut-Rubber-Suckers-M4-Plastic-Suction-Cup/3695911459); 6 mm and 10 mm stud versions exist, [for example these](https://www.sprintis.com/en/point-of-sale/hanging-systems/suction-cups/thumb-screw-suction-cups-30-mm-m4-6-mm-long-knurled-nut-made-of-white-plastic.html?cur=1). | $10 |
| Tilt bolt | 1 | M6 x 45 mm hex bolt, **fully threaded** (DIN 933 / ISO 4017). Or cut 45 mm off an M6 threaded rod and lock an M6 nut on one end with thread-locker; that nut becomes the head. A partly threaded bolt won't work. | [M6 threaded rod, 1 m](https://www.zoro.com/zoro-select-fully-threaded-rod-m6-1mm-1-m-steel-class-48-zinc-plated-finish-m203800601000/i/G2276970/), or any hardware store. | $1 to $6 |
| M6 hex nut | 1 (2 with rod) | DIN 934, 10 mm across flats. | Hardware store. | $0.20 |
| M3 screws | 4 | M3 x 8, hat to shell and console. | Any M3 assortment kit or hardware store. | |
| M3 screws | 5 | M3 x 10: 2 hinge pins, 2 for the console, 1 diode clamp. | | |
| M3 countersunk screws | 4 | M3 x 8 flat head, scanner to floor. | | |
| M3 countersunk screws | 4 | M3 x 12 flat head, floor plate. | | |
| Screen standoffs | 4 | M3 nylon, 11 mm (or 10 mm plus an M3 nylon washer), with 8 M3 x 5 nylon screws. They go through the hat's four screen slots and stop the screen flexing on its header when you press the touch panel. | Any M3 nylon standoff kit. | $8 per kit |
| Thin double-sided tape | a few cm | To stick the mirrors to their seats (or a drop of clear glue on the back). | | |
| Hook-up wire | 20 cm | Two-core, 26 to 28 AWG, and heat-shrink, if the diode's leads don't reach J5. | | |
| Small cable ties | 6 | 2.5 mm wide, for the tie points on the floor. | | |

The suction cups hold the toy on a smooth floor, shelf or glass table. Without
them, the base sits on its own flat bottom; stick-on rubber bumpers under the
corners also work.

## Assembly

1. **Scanner.** Stick the small mirror on rotor A and the long mirror on
   rotor B, shiny side out. Fit rotor A between its two supports and push the
   M3 x 25 through from the back; it threads into the front support. Fit
   rotor B between the two posts and drive an M3 x 10 into each post from
   outside as its pivots. Centre both servos (power them once with the app, or
   any servo tester), set both mirrors at 45°, screw the servos to their walls
   with their own screws, and push a servo gear onto each spline so it meshes
   with the middle tooth of the mirror's gear. Fix each gear with the servo's
   horn screw. Push the diode into its clamp, pointing at the small mirror, and
   tighten the M3 x 10.
2. **Floor.** Screw the scanner to the floor plate with 4 countersunk
   M3 x 8 from below. Plug the ribbon cable into the camera, then slide the
   camera board down into the cradle's grooves, lens forward, ribbon at the
   bottom.
3. **Base.** Push each suction cup's stud up through a corner hole and tighten
   its nut in the round pocket from above. Drop the bolt's head into the round
   hole at the back of the slot on the left, and slide it forward in the slot.
4. **Shell and console.** Set the console on the shell. Turn both over
   together and drive two M3 x 10 through the bay top into the console's far
   wall. Slide the acrylic window down into its rails behind the front wall.
5. **Hat.** Fit the screen standoffs, plug the screen into J8 and the A7Z into
   J1. Plug the camera ribbon into the A7Z's camera connector (contacts as in
   [Radxa's guide](https://docs.radxa.com/en/cubie/a7z/accessories/camera-4k)),
   the pan servo (small mirror) into J3, the tilt servo (long mirror) into J4
   and the laser leads into J5. Lower the stack into the shell, screen first,
   and screw the hat on with 4 M3 x 8: the two holes nearest you go into the
   shell's corner columns, the two far ones into the console.
6. **Thumbwheel.** Press the M6 nut into the wheel and set the wheel onto its
   column, nut side against the column, so the rim pokes out through the left
   wall.
7. **Floor.** Tuck the camera ribbon and the servo leads along the right wall
   and tie them down. Lower the floor plate into the shell, the camera lens
   into the front hole and the wheel onto its ring, and screw it on with 4
   countersunk M3 x 12.
8. **Hinge and tilt.** Fit the two M3 x 10 hinge screws through the base lugs
   into the body lugs, snug, not tight. Tilt the body up, stand the bolt up in
   its slot, lower the body until the bolt enters the hole under the wheel, and
   turn the wheel to catch the thread.
9. **Knob.** Push the knob onto the EC11 shaft.

Power goes into the hat's USB-C on the right side. Then run the Hardware check
in the app: it fixes the screen and touch orientation, the knob direction, and
which way each servo turns. The original kit's 9 g servos are usually analog
(SG90 style); if so, start the app with `--analog` (see the getting-started
guide).

## Camera software

The Radxa Camera 4K plugs into the A7Z's MIPI CSI port, not USB. Turn it on
with `rsetup` → Overlays → Manage overlays → "Enable Radxa Camera 4K", then
reboot. Radxa's guide lists `/dev/video0` as the 1080p stream, which is what
the app opens by default.

Two things to check on a real A7Z before the kit ships with this camera:

- Radxa's guide shows the camera through GStreamer with Allwinner ISP options
  (`v4l2src device=/dev/video0 en-awisp=1 en-largemode=0`). The app opens the
  device straight through OpenCV's V4L2 backend, which hasn't been tried with
  this camera; the app may need a GStreamer pipeline instead.
- On the Radxa forum, [one A7Z owner](https://forum.radxa.com/t/radxa-cubie-a7z-and-radxa-4k-camera/28768)
  needed `sudo modprobe vin_v4l2` and got black-and-white only (September
  2025), and [another](https://forum.radxa.com/t/radxa-camera-4k-imx415-on-cubie-a7z-sensor-i-c-fails-chip-id-0x0-twi-bus-error-no-frames/31131)
  got no frames at all (July 2026). Neither thread shows a fix.

## Check before printing everything

A few sizes come from drawings and photos rather than the real parts. Print the
small parts first, test-fit, and change the numbers near the top of the two
`.scad` files if needed:

- **Camera board.** The cradle grips 1.5 mm of each side edge, so it doesn't
  depend on the board's hole pattern. It assumes the lens holder is in the
  middle of the 32 x 32 mm board and the sides are free of parts. The board
  sits so that a typical M12 lens (17 to 25 mm from the board) ends near the
  front wall; the flared hole clears the 88° diagonal view. `cam_*` sets it.
- **A7Z camera connector.** Its position wasn't confirmed. The 150 mm ribbon
  reaches the camera from either short end of the A7Z.
- **Mirrors.** The seats assume 1 mm thick mirrors (`sc_tmir`). Thicker
  ones only move the beam slightly; the app's closed loop takes care of that.
- **Servos.** Sized for SG90 / MG90S bodies (`sv_*`).
- **EC11.** The knob assumes a 20 mm shaft (shaft tip 20 mm above the hat).
  Change `enc_tip` for another length.
- **Screen.** The bezel stops 0.8 mm above the touch panel, so it never
  presses on it. If your screen sits higher or lower, change `glass_top`.

The console's tilt is `con_tilt`. At 15° it stands about 23 mm above the
front instead of 30 mm.

## Editing the model

`gatoino_case.scad` holds the case and exports every part; it includes
`gatoino_scanner.scad`. To export a part:

```sh
openscad -D 'part="shell"' -o gatoino_shell.stl gatoino_case.scad
```

Parts: `shell`, `console`, `floor`, `base`, `tilt_wheel`, `knob_d`,
`knob_knurled`, `scanner_frame`, `rotor_a`, `rotor_b`, `servo_gear`. The
previews `assembly` (set `tilt`), `cutaway`, `section`, `parts` and `scanner` are only for
looking at.

## Licence

Everything in this folder, the laser scanner included, was drawn new. Nothing
is copied or derived from the original Gatoino models, which are
SmallBatchFactory's and licensed for private use only. The scanner only reuses
the kit's bought parts: mirrors, servos, diode, screws and acrylic sheet.
