# Gatoino case: flat, tilting, with the original mirror gimbal

A 3D-printable case for the Gatoino v4 kit: Radxa Cubie A7Z under the v4 hat,
the 4.0" MSP4021 touchscreen, the EC11 knob, a USB camera, and the original
Gatoino mirror gimbal (laser cage, mirrors, servos, laser diode).

![The case seen from where you sit](renders/view_user.png)

## Layout

The toy lies flat. You sit behind it: the touchscreen is in front of you and
the knob is to its right. The laser and the camera look the other way, out of
the front of the case toward the cat, so you see the cat play and the menu
from the same side while you change settings.

![The case seen from the cat's side](renders/view_cat.png)

- **Base.** A flat frame under the body. Four corner holes take M4
  suction cups, screw-in rubber feet, or nothing at all.
- **Body.** The shell and the floor plate hinge on the base along the front
  edge. A thumbwheel on the left side tilts the body's back up, from flat to
  35°, so the laser and the camera aim down at the floor in front of a shelf or
  table. It works like a fine-adjustment screw: the wheel turns a nut on an M6
  bolt whose head slides in a slot in the base. Each turn is about 1.8° near
  flat, and the setting holds by itself.
- **Laser bay.** The original laser cage drops into the front right of the
  body unchanged, with its own mirrors, servos, gears, diode and the original
  84 x 42 x 2 mm acrylic window.
- **Camera.** A 32 x 32 mm (or 38 x 38 mm) USB camera board sits on a
  slide-in bracket at the front left, beside the laser window. Both are on the
  tilting body, so they always aim at the same patch of floor and the aim
  calibration survives a tilt change.

![Tilted to 35 degrees](renders/tilt_35.png)

![Inside, with the top cut away](renders/cutaway.png)

The cage in these pictures is a simple stand-in, not the original model.

## What changed around the gimbal, and what didn't

The laser cage, mirrors, mirror axes, gears, servos and laser diode are used
exactly as they come in the original kit. Nothing on the cage has to be cut,
drilled or reprinted. The improvements are all in the new parts around it:

- The cage is clamped between pads on the floor plate and pads under the lid,
  over its two end blocks, and located by three walls. No screws go into the
  cage, and it can't rock or creep.
- The two lower gears reach below the cage's frame. The cage stands on 2.5 mm
  pads over a pocket in the floor, so they turn freely.
- The acrylic window sits in rails just behind the front wall and keeps dust
  and paws off the mirrors.
- The camera sits next to the beam's exit and tilts with it.
- The tilt adjustment replaces the fixed aim of the original case.

Either set of original gears (regular or scaled 0.99) fits; use the set that
meshed best for you.

## Printed parts

| File | Qty | Notes |
|---|---|---|
| `stl/gatoino_shell.stl` | 1 | Top face on the bed. |
| `stl/gatoino_floor.stl` | 1 | Flat. |
| `stl/gatoino_base.stl` | 1 | Flat, as it sits. |
| `stl/gatoino_tilt_wheel.stl` | 1 | Flat. Press an M6 nut into the hex. |
| `stl/gatoino_knob_d.stl` | 1 | For an EC11 with a D shaft (the usual one). |
| `stl/gatoino_knob_knurled.stl` | (1) | Only if your EC11 has a knurled shaft. |
| `stl/gatoino_camera_bracket.stl` | 1 | Flat, standoffs up. |
| Original laser cage, mirror axes and gears | 1 set | From your copy of the original Gatoino files (see Licence below). |

All STLs are already in print orientation and need no supports. PLA or PETG,
0.2 mm layers, 3 walls, 15 % infill. The shell, floor and base each need a bed
of at least 160 x 175 mm (an Ender 3, a Prusa MK3/MK4 or a Bambu A1/P1 is
fine; a 180 x 180 mm A1 mini is just enough).

The shell has a few bridges: 68 mm over the laser window, 28 mm over the
thumbwheel slot and short ones over the vents. Good cooling keeps them flat,
and any sag over the laser window is hidden behind the acrylic.

## Parts to buy

The kit electronics (A7Z, v4 hat, screen, EC11) and the original gimbal parts
are not listed. Prices are approximate, from the linked pages when this was written.

| Part | Qty | What to get | Example source | About |
|---|---|---|---|---|
| USB camera | 1 | UVC board camera, 32 x 32 or 38 x 38 mm, M2 holes on a 28 mm square, 60° to 90° wide. | [Arducam B0196 (IMX219, 60° wide, 28 mm and 34 mm holes)](https://www.robotshop.com/products/arducam-8mp-1080p-usb-camera-module), the closest match to the 60° the app assumes. Generic 32 x 32 OV2710 boards also fit, such as the [Arducam UB0234](https://www.arducam.com/?p=74258) (105° wide). | $32 |
| USB-C OTG cable, angled | 1 | USB-C male (90°) to USB-A female, about 15 cm. The angled plug fits the 22 mm cable bay behind the A7Z. | [CableCreation 0.15 m, 90°](https://www.newegg.com/p/0Y3-010T-00365), or a [generic one](https://ebay.com/itm/254570403532). | $6 to $16 |
| Suction cups (optional) | 4 | 30 to 40 mm, M4 stud at least 6 mm long, with a thumb nut or M4 nut. | [40 mm M4 thumb-screw cups](https://www.walmart.com/ip/40Mm-Thumb-Screw-Clear-Suction-Cups-Nut-Rubber-Suckers-M4-Plastic-Suction-Cup/3695911459); 6 mm and 10 mm stud versions exist, [for example these](https://www.sprintis.com/en/point-of-sale/hanging-systems/suction-cups/thumb-screw-suction-cups-30-mm-m4-6-mm-long-knurled-nut-made-of-white-plastic.html?cur=1). | $10 |
| Tilt bolt | 1 | M6 x 45 mm hex bolt, **fully threaded** (DIN 933 / ISO 4017). Or cut 45 mm off an M6 threaded rod and lock an M6 nut on one end with thread-locker; that nut becomes the head. A partly threaded bolt won't work. | [M6 threaded rod, 1 m](https://www.zoro.com/zoro-select-fully-threaded-rod-m6-1mm-1-m-steel-class-48-zinc-plated-finish-m203800601000/i/G2276970/), or any hardware store. | $1 to $6 |
| M6 hex nut | 1 (2 with rod) | DIN 934, 10 mm across flats. | Hardware store. | $0.20 |
| M3 screws | 4 | M3 x 8, hat to shell. | Any M3 assortment kit or hardware store. | |
| M3 countersunk screws | 4 | M3 x 12 flat head, floor plate. | | |
| M3 screws | 2 | M3 x 10, the hinge pins. | | |
| M2 screws | 4 | M2 x 6, camera board to bracket. | | |
| Screen standoffs | 4 | M3 nylon, 11 mm (or 10 mm plus an M3 nylon washer), with 8 M3 x 5 nylon screws. They go through the hat's four screen slots and stop the screen flexing on its header when you press the touch panel. | Any M3 nylon standoff kit. | $8 per kit |
| Hook-up wire | 20 cm | Two-core, 26 to 28 AWG, and heat-shrink, to extend the laser diode's leads to J5. | | |
| Small cable ties | 6 | 2.5 mm wide, for the tie points on the floor. | | |

The suction cups hold the toy on a smooth floor, shelf or glass table. Without
them, the base sits on its own flat bottom; stick-on rubber bumpers under the
corners also work.

## Assembly

1. **Gimbal.** Assemble the original laser cage with its mirrors, axes,
   gears, servos and diode as in the original assembly manual. Extend the laser
   diode's leads by about 20 cm.
2. **Base.** Push each suction cup's stud up through a corner hole and tighten
   its nut in the round pocket from above. Drop the bolt's head into the round
   hole at the back of the slot on the left, and slide it forward in the slot.
3. **Shell.** Lay the shell top down. Slide the acrylic window down into its
   rails behind the front wall. Screw the camera to the bracket (lens through
   the square hole) and slide the bracket into its rails, lens in the front
   hole.
4. **Hat.** Fit the screen standoffs, plug the screen into J8 and the A7Z
   into J1. Lower the stack into the shell, screen first, and screw the hat to
   the four bosses with M3 x 8.
5. **Cage.** Set the cage upside down into the front right bay, its end blocks
   on the pads under the lid. Plug the servos into J3 (pan) and J4 (tilt) and
   solder or plug the laser leads to J5.
6. **Thumbwheel.** Press the M6 nut into the wheel and set the wheel onto its
   column, nut side against the column, so the rim pokes out through the left
   wall.
7. **Camera cable.** Connect the camera to the A7Z's USB-C port with the
   angled OTG cable. Coil any spare cable in the bay behind the hat and tie it
   down.
8. **Floor.** Fit the floor plate (its locators slip around the cage and its
   ring traps the wheel) and screw it on with 4 countersunk M3 x 12.
9. **Hinge and tilt.** Fit the two M3 x 10 hinge screws through the base lugs
   into the body lugs, snug, not tight. Tilt the body up, stand the bolt up in
   its slot, lower the body until the bolt enters the hole under the wheel, and
   turn the wheel to catch the thread.
10. **Knob.** Push the knob onto the EC11 shaft.

Power goes into the hat's USB-C on the right side. Then run the Hardware check
in the app: it fixes the screen and touch orientation, the knob direction, and
which way each servo turns. The original kit's 9 g servos are usually analog
(SG90 style); if so, start the app with `--analog` (see the getting-started
guide).

## Check before printing everything

A few sizes come from drawings and photos rather than the real parts. Print the
small parts first, test-fit, and change the numbers near the top of
`gatoino_case.scad` if needed:

- **Cage.** Its outline and mounting faces were measured from the original
  model, and a fit check against it found no collisions. Where the two lower
  gears reach below the frame was worked out from the servo mounting holes, so
  check they turn freely in the floor pocket (`gear_pocket`, `cage_pad`).
- **A7Z ports.** The case assumes the A7Z's ports face the back edge of the
  hat, like a Raspberry Pi Zero. Nothing is cut in the back wall for them; you
  reach the A7Z by taking off the floor plate.
- **EC11.** The knob assumes a 20 mm shaft (shaft tip 20 mm above the hat).
  Change `enc_tip` for another length.
- **Camera.** The board sits 8.5 mm behind the front wall, so the lens
  reaches into the 15 mm front hole. Most M12 lenses stand 15 to 22 mm tall and
  poke out of the front, which is fine. A short, very wide lens sits behind the
  hole and sees its edge beyond about 70°.
- **Screen.** The bezel stops 0.8 mm above the touch panel, so it never
  presses on it. If your screen sits higher or lower, change `glass_top`.

## Editing the model

Everything is in one OpenSCAD file. To export a part:

```sh
openscad -D 'part="shell"' -o gatoino_shell.stl gatoino_case.scad
```

Parts: `shell`, `floor`, `base`, `tilt_wheel`, `knob_d`, `knob_knurled`,
`camera_bracket`. The previews `assembly` (set `tilt`), `cutaway` and `parts`
are only for looking at.

## Licence

Everything in this folder was drawn new for this case. The original Gatoino
laser cage, gears, mirror axes and case are SmallBatchFactory's and are
licensed for private use only, which doesn't allow sharing or modifying them.
They are not included here and were not changed; print them from your own copy.
