# Gatoino case: flat, tilting, with an angled console

A 3D-printable case for the Gatoino kit: Radxa Cubie A7Z under the hat, the
4.0" MSP4021 touchscreen, the EC11 knob, a Radxa Camera 4K, and a laser
scanner drawn from scratch that uses the original kit's mirrors, servos, laser
diode and acrylic window. Every joint that moves or takes a knock turns on
steel: ball bearings in the scanner, a steel rod on ball bearings for the
hinge, screws for the tilt rails, a steel barrel nut for the tilt foot.

![The case seen from where you sit](renders/view_user.png)

## Layout

The toy lies flat. You sit behind it. The screen, the knob and the reset button
are together on a console that leans 20° toward you, like the display on a
Prusa MK4. The laser and the camera look the other way, out of the front of the
case toward the cat, so you see the cat play and the menu from the same side.

![The case seen from the cat's side](renders/view_cat.png)

- **Base.** A flat frame under the body. Four corner holes take M4
  suction cups, screw-in rubber feet, or nothing at all.
- **Body.** The shell, the console and the floor plate hinge on the base along
  the front edge, on one 8 mm steel rod that runs through both hinges on four
  ball bearings (see [Hinge](#hinge)). A thumbwheel on the left side tilts the
  body's back up, from flat to 35°, so the laser and the camera aim down at the
  floor in front of a shelf or table (see [Tilt](#tilt)).
- **Console.** The hat, with the A7Z under it and the screen on top, is
  tilted 20° toward you. A separate cover frames the screen and the knob, with
  a reset button below the knob (see [Reset button](#reset-button)). When the
  body is tilted about 20° to aim the laser at the floor, the screen ends up
  level; flat, it faces you.
- **Laser bay.** The scanner stands on the floor plate in the middle of the
  front, behind the kit's 84 x 42 x 2 mm acrylic window.
- **Camera.** The Radxa Camera 4K stands in a cradle on the floor at the
  front right and looks out through a flared hole. Camera and laser both sit
  on the tilting body, so they always aim at the same patch of floor.
- **Power.** A 90° USB-C plug sinks into the right wall, which sits 6 mm
  further out than the left so the plug and its cable fit inside it. Nothing
  stands proud of the side. The cable leaves to the right, the left or under
  the screen, never out the front (see [USB-C power](#usb-c-power)).

![Tilted to 35 degrees](renders/tilt_35.png)

![Inside, with the top and the console taken off](renders/cutaway.png)

![Side section: the console and the hat stack, the camera on the left](renders/section.png)

## The laser scanner

![The scanner on its own](renders/scanner.png)

![The scanner from behind: both servos lie flat on the base plate](renders/scanner_back.png)

`gatoino_scanner.scad` is a new two-mirror beam steerer, drawn from scratch.
It is functionally the same as the original gimbal and takes the same optics
and servos:

- the bare 6 mm, 5 V laser diode,
- the 10 x 10 mm and 50 x 10 mm mirrors (1 mm thick assumed),
- the two 9 g servos (SG90 or MG90S size).

How it steers: the diode shines sideways onto the small mirror, which folds
the beam straight up. The small mirror turns about the front-to-back axis, so
the rising beam leans left or right (pan). The long mirror above folds the beam
forward out of the case and turns about the side-to-side axis to aim it up or
down (tilt).

Built to survive a fall:

- **Steel joints.** Each mirror rotor runs on two 623ZZ ball bearings
  (3 x 10 x 4 mm). The small mirror's axle is an M3 x 30 screw threaded into
  both of its supports. The long mirror's axle is a 74 mm piece of M3 threaded
  rod through both posts, with a nut in a hex pocket on the outside of each
  post, so the rod also ties the two posts together.
- **Capstan drives, no gears.** Each servo carries a small printed capstan
  with a helical groove, one turn of groove per wrap of line. A braided PE
  (Dyneema) line pulls on a drum sector on the mirror rotor: knotted through
  the drum at one end, it winds about three turns down the capstan's groove,
  passing straight through the capstan's centre on the way (the lock hole, so
  the line can't creep round the capstan), and is clamped under an M3 x 6 screw
  on the drum that sets the tension. The two runs cross between drum and
  capstan, each in its own groove on the drum. A tight line has no backlash
  and no teeth to strip. The ratio, 4.65 : 10.65, is close to the old 14:35
  gears: one servo degree moves the beam about 0.9°.
- **Servos flat on the base.** Both servos lie on their sides on the base
  plate, screwed by their tabs to low walls that are part of the plate. The
  long mirror's posts are A-frames joined to those walls, and six M3 screws
  hold the plate to the case floor.

The drums cover ±22° of the small mirror and ±18° of the long mirror (±44° and
±36° of beam). The app's ±45° servo limit uses about ±20° of either. The front
window lets the beam sweep the full width; above about 30° up the beam hits the
inside of the case top, so it can't reach the ceiling when the body is flat.
The app steers by watching the laser dot in the camera image, so the drive ratio
only changes how quickly it homes in, not where it aims.

## Tilt

Turning the thumbwheel drives an M6 threaded rod that stays square to the body.
Its foot is a steel barrel nut (an M6 cross dowel, 10 mm across, 16 mm long),
locked on the rod's end. The barrel lies across a closed channel in the base:
as the body tilts it rolls and slides along the channel, and because it is
longer than the channel is wide, it can't turn, so the wheel drives the rod.
Two M3 x 50 screws, put in from the base's front face, line the channel roof
on either side of the rod's slot, so if the toy is knocked off a shelf the
barrel pulls against steel, not a plastic lip. The wheel turns between two
steel washers under a 24 mm column that is part of the left wall.

Each turn of the wheel tilts the body about 1.7° near flat and 1° near 35°, and
the setting holds by itself.

## Hinge

![The hinge from the cat's side, tilted 18°: the rod, a body lug with its bearings, and the base cheeks either side](renders/hinge.png)

The body hinges on one 8 mm steel rod, 100 mm long (the smooth rod sold for 3D
printer axes), that runs through both hinges along the front edge. Each hinge
is a 10 mm body lug holding two 688ZZ ball bearings (8 x 16 x 5 mm) back to
back, between two 7 mm cheeks on the base, so the rod is held on both sides of
every lug. The rod sits still in the cheeks and the body turns on the bearings.
Small bosses on the cheeks touch only the bearings' inner rings, so nothing
plastic rubs. An M3 x 8 screw with an M3 washer at each end of the rod laps over
the rod's end and keeps it in.

Below the base top, each lug is a disc round the hinge axis, so it turns inside
a round pocket in the base and never pinches anything. The cheeks run down to
the base's bottom and back into it, and each lug is braced up the front wall at
about 45°, so both print without supports.

The shell and base come out 182 mm deep with the 8 mm rod. For a 180 x 180 mm
bed (Bambu A1 mini, Prusa MINI), set `hrod_d = 5` and `brg_d = 11` and use a 5 mm
rod with 685ZZ bearings (5 x 11 x 5 mm): that brings both parts to 179.6 mm.

## Reset button

The A7Z has no reset or power button, so the console has one in the MK4's place
below the knob: a round pad cut free in the face on three sides, hinged on a
thinned neck. A post under it presses SW1 on the hat.

SW1 needs hat **v5**: the v4 board plus a TS-1187A tact switch (SW1, LCSC
C318884) and a 100 nF capacitor (C14) between header pin 35 (PB6) and ground.
Without SW1 the pad does nothing.

The switch is read by a small service, `../system/gatoino-reset-button.py`:

- press and let go: reboot,
- hold for 4 seconds: power off (unplug and replug the USB-C to start again).

Presses shorter than 0.15 s are ignored. It uses the SoC's internal pull-up, so
the hat needs no resistor. To install it on the A7Z:

```sh
sudo apt install python3-libgpiod        # or: pip install gpiod
sudo install -m 755 ../system/gatoino-reset-button.py /usr/local/bin/
sudo install -m 644 ../system/gatoino-reset-button.service /etc/systemd/system/
sudo systemctl enable --now gatoino-reset-button
```

It watches `/dev/gpiochip0` line 38 (bank B × 32 + 6, the same numbering the
app's `config.cpp` uses). If `gpioinfo` shows PB6 elsewhere, change `--line`
in the service file; `--dry-run` logs presses without acting on them. A hung
system can't see the button; for that, set `RuntimeWatchdogSec=15s` in
`/etc/systemd/system.conf` if the kernel provides `/dev/watchdog`.

## USB-C power

![The USB-C plug sunk in the right wall, the cable's slot running down into the base](renders/usb_side.png)

Use a USB-C cable with a 90° "up/down angle" plug. Its head plugs into the hat's
USB-C on the right and sinks into a pocket in the right wall, about 2.7 mm below
its surface, so nothing sticks out to lever on the socket. The right wall sits
6 mm further out than the left to make room: the pocket and the cable's channel
are in a solid block inside it, and the rest of that wall is hollow like the
others. USB-C is reversible: turn the plug so the cable points down. The cable
snaps through a slot into a channel inside the wall that runs down to the
bottom of the body, and from there it can leave three ways:

- **Right:** straight on down through the base, in the same kind of channel
  and slot, and out under the base's edge.
- **Under the screen:** into a groove under the floor plate, out under the
  back wall.
- **Left:** the same groove, out under the left wall.

The grooves are narrower at the mouth than the cable, so it clicks in and stays.
A pull on the cable lands on the case, not on the plug, and pulls the toy back
toward you. Nothing runs out the front under the laser and camera, where a yank
could pull the toy off a ledge.

The pocket takes a head up to 14 mm wide and 7.5 mm thick, reaching up to 5 mm
above the plug's centre line and 24 mm below it, and a cable 3.5 to 4.5 mm
thick.

## Cable routing

![The floor plate: lanes for the leads and the camera ribbon](renders/floor.png)

- **Servo and laser leads.** A lane with a 3 mm slot along its top runs behind
  the scanner and back along the left wall to a riser in the back-left corner,
  which takes the leads up behind the hat's near edge to its servo and laser
  headers. Push the leads in through the slot anywhere along it; a servo plug
  (7.6 x 2.6 mm) also fits through the lane end to end.
- **Camera ribbon.** A flat lane with low walls and three bridges runs along
  the right side from behind the camera to under the A7Z; slide the ribbon under
  the bridges.

## Printed parts

![Every printed part, in print orientation](renders/parts.png)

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
| `stl/gatoino_rotor_a.stl` | 1 | Small mirror. Drum end down, axle vertical. |
| `stl/gatoino_rotor_b.stl` | 1 | Long mirror. Stands on its drum end; use a brim. |
| `stl/gatoino_capstan.stl` | 2 | Servo end down, no support. The same part for both servos. |

All STLs are already in print orientation and need no supports. PETG is the
better choice for a toy that may be knocked off a shelf; PLA also works. Use
0.2 mm layers, 3 walls, 15 % infill; print the scanner frame with 4 walls and
40 % infill, and the rotors and capstans at 0.12 mm layers with 100 % infill so
the bearing seats are round and the capstan groove is clean. The shell and the
base need a bed of at least 165 x 185 mm (an Ender 3, a Prusa MK3/MK4 or a
Bambu A1/P1 is fine). For a 180 x 180 mm bed, use the 5 mm hinge rod described
under [Hinge](#hinge).

The shell has a few bridges: 58 mm over the laser window, about 30 mm over the
thumbwheel slot, 14 mm in the USB pocket and short ones over the vents. Good
cooling keeps them flat, and any sag over the laser window is hidden behind the
acrylic.

## Parts to buy

The kit electronics (A7Z, hat, screen, EC11) and the original gimbal parts that
are reused (mirrors, servos with their screws, laser diode, acrylic window) are
not listed. Prices are approximate, from the linked pages when this was
written.

| Part | Qty | What to get | Example source | About |
|---|---|---|---|---|
| Camera | 1 | Radxa Camera 4K (IMX415, 32 x 32 mm, M12 lens, 75° wide). Comes with the 150 mm, 31-pin 0.3 mm ribbon cable the A7Z needs. | [AmeriDroid](https://ameridroid.com/products/radxa-camera-4k) ($31.95, sold out when checked), [TinyTronics](https://www.tinytronics.nl/en/sensors/optical/cameras-and-scanners/radxa-camera-4k-imx415) (€52, 2 to 4 weeks). | $32 to $55 |
| USB-C cable | 1 | USB-C with a 90° **up/down angle** plug (cable leaves the plug's broad face). Head up to 14 x 7.5 mm, cable 3.5 to 4.5 mm. | Search "USB-C up down angle cable"; many brands. | $6 to $12 |
| Ball bearings | 4 | 623ZZ, 3 x 10 x 4 mm. | [10-pack on eBay](https://www.ebay.com/itm/314826144654) ($12.41). | $12 per 10 |
| Line | about 1 m | Braided PE (Dyneema) fishing line, 0.3 mm, 20 to 30 lb. | Any fishing shop, [for example](https://www.walmart.com/ip/WARKNIFE-4-Braided-100m-109-Yard-Vigorous-Horsefish-Line-Camouflage-Green-Blue-Multicolor-PE-Line-6lb-100lb-Tension-Braided-Fishing-Line/14871570332). | $5 to $10 per spool |
| M3 threaded rod | 74 mm | Long mirror axle; plus 2 M3 hex nuts. | Hardware store; cut from a 300 mm or 1 m rod. | $2 |
| Barrel nut | 1 | M6 cross dowel, steel, 10 mm across, 16 mm long. | Furniture fittings, [for example B&Q](https://www.diy.com/departments/cross-dowel-zinc-plated-6x16-5pc/3663602744962_BQ.prd) (5 for £4.26). A 13 mm one also works: set `barrel_l = 13`. | $1 to $5 |
| M6 threaded rod | 56 mm | Tilt rod (55 to 57 mm). | [M6 threaded rod, 1 m](https://www.zoro.com/zoro-select-fully-threaded-rod-m6-1mm-1-m-steel-class-48-zinc-plated-finish-m203800601000/i/G2276970/), or any hardware store. | $1 to $6 |
| M6 hex nut | 1 | DIN 934, 10 mm across flats, pressed into the wheel. | Hardware store. | $0.20 |
| M6 washers | 2 | DIN 125, 6.4 x 12 x 1.6 mm. | Hardware store. | $0.20 |
| Hinge rod | 1 | 8 mm steel rod (linear shaft, h8), 100 mm long. Or 5 mm for a 180 mm bed (see [Hinge](#hinge)). | Sold for 3D printer axes: search "8mm x 100mm linear shaft", or cut a longer smooth rod. | $5 to $10 |
| Hinge bearings | 4 | 688ZZ, 8 x 16 x 5 mm (685ZZ, 5 x 11 x 5 mm, with a 5 mm rod). | [DFRobot 10-pack](https://dfrobot.com/product-807.html), [VXB 10-pack](https://vxb.com/products/688zz-8x16-shielded-8x16x5-miniature-bearing-pack). | $6 to $12 per 10 |
| M3 screws | 2 | M3 x 8, each with an M3 washer (7 mm across): keep the hinge rod in. | Any M3 assortment. | |
| M3 screws | 2 | M3 x 50 socket head: tilt channel rails. | Any M3 assortment or hardware store. | |
| M3 screws | 1 | M3 x 30: small mirror axle. | | |
| M3 screws | 4 | M3 x 8: hat to shell and console. | | |
| M3 screws | 3 | M3 x 10: 2 for the console, 1 diode clamp. | | |
| M3 screws | 2 | M3 x 6: line tensioners. | | |
| M3 countersunk screws | 6 | M3 x 8 flat head: scanner to floor. | | |
| M3 countersunk screws | 4 | M3 x 12 flat head: floor plate. | | |
| Screen standoffs | 4 | M3 nylon, 11 mm (or 10 mm plus an M3 nylon washer), with 8 M3 x 5 nylon screws. They go through the hat's four screen slots and stop the screen flexing on its header when you press the touch panel. | Any M3 nylon standoff kit. | $8 per kit |
| Thread-locker | a drop | Medium strength (blue), for the barrel nut and the axle rod's nuts. | | |
| Thin double-sided tape | a few cm | To stick the mirrors to their seats (or a drop of clear glue on the back). | | |
| Hook-up wire | 20 cm | Two-core, 26 to 28 AWG, and heat-shrink, if the diode's leads don't reach J5. | | |

The suction cups hold the toy on a smooth floor, shelf or glass table. Without
them, the base sits on its own flat bottom; stick-on rubber bumpers under the
corners also work.

| Optional | Qty | What to get | Example source | About |
|---|---|---|---|---|
| Suction cups | 4 | 30 to 40 mm, M4 stud at least 6 mm long, with a thumb nut or M4 nut. | [40 mm M4 thumb-screw cups](https://www.walmart.com/ip/40Mm-Thumb-Screw-Clear-Suction-Cups-Nut-Rubber-Suckers-M4-Plastic-Suction-Cup/3695911459); 6 mm and 10 mm stud versions exist, [for example these](https://www.sprintis.com/en/point-of-sale/hanging-systems/suction-cups/thumb-screw-suction-cups-30-mm-m4-6-mm-long-knurled-nut-made-of-white-plastic.html?cur=1). | $10 |

## Assembly

1. **Scanner rotors.** Press two 623ZZ bearings into each rotor, one in each
   end, until they sit on their lips. Stick the small mirror on rotor A and the
   long mirror on rotor B, shiny side out.
2. **Small mirror.** Fit rotor A between its two supports and push the
   M3 x 30 through from the back; it threads into both supports.
3. **Long mirror.** Fit rotor B between the two posts and push the M3 rod
   through post, bearings and post. Screw a nut on each end, with a drop of
   thread-locker, so it sits in the hex pocket on the outside of each post, and
   tighten until the rod clamps both posts.
4. **Servos.** Centre both servos (power them once with the app, or any servo
   tester). Lay each one on its side against its wall, tabs on the wall, and
   screw it on with its own tab screws. Push a capstan onto each spline, slot
   up, turned so the slot runs square to the line from the capstan to the
   mirror's axle, and screw it down with the servo's horn screw. Do this before
   the line goes on: the line crosses over the screw head.
5. **Lines.** Set both mirrors at 45°. For each drive, cut 45 cm of line and
   stiffen one end with a drop of thin CA glue, cut at a slant like a needle.
   1. Tie a double overhand knot near the other end. Push the stiff end through
      the small hole at the end of the drum's rim from the drum's outer face
      (away from the mirror) and pull until the knot sits against the drum.
   2. Lay the line over the end of the rim into the drum's groove nearer the
      mirror, and along it toward the capstan.
   3. Cross to the capstan's far side and wind toward the servo, in the
      capstan's groove. After about 1¼ turns you reach the lock hole: push the
      line straight through the capstan and pull it snug.
   4. Keep winding the same way, in the groove, about 1¼ turns more, to the
      flange nearest the servo.
   5. Cross back to the drum (the two runs make an X), into its other groove,
      along it to the other end of the rim and over the lug.
   6. Wrap the line twice clockwise round the M3 x 6 under its head, pull it hard
      by hand and tighten the screw.
   7. Sweep the servo end to end: the mirror follows, both runs stay tight and in
      their grooves. Put a marker dot on the line at the lock hole; if it ever
      moves away from the hole, the line has slipped.
6. **Diode.** Push the diode into its clamp, pointing at the small mirror, and
   tighten the M3 x 10.
7. **Floor.** Screw the scanner to the floor plate with 6 countersunk M3 x 8
   from below. Plug the ribbon cable into the camera, then slide the camera
   board down into the cradle's grooves, lens forward, ribbon at the bottom.
   Lay the ribbon in the lane along the right side, under its bridges. Push the
   servo and laser leads into the slotted lane behind the scanner, along the
   left wall and up the riser in the back-left corner.
8. **Base.** Push each suction cup's stud up through a corner hole and tighten
   its nut in the round pocket from above. Drop the barrel nut into the square
   hole on the left, near the front, and slide it back under the slot. Push the
   two M3 x 50 into the holes in the base's front face, through the channel, and
   screw them into the plastic behind it. Screw the M6 rod down through the slot
   into the barrel nut with a drop of thread-locker, until its end is 1.5 mm
   short of coming out of the barrel.
9. **Shell and console.** Set the console on the shell. Turn both over
   together and drive two M3 x 10 through the bay top into the console's far
   wall. Slide the acrylic window down into its rails behind the front wall.
10. **Hat.** Fit the screen standoffs, plug the screen into J8 and the A7Z into
    J1. Plug the camera ribbon into the A7Z's camera connector (contacts as in
    [Radxa's guide](https://docs.radxa.com/en/cubie/a7z/accessories/camera-4k)),
    the pan servo (small mirror) into J3, the tilt servo (long mirror) into J4
    and the laser leads into J5. Lower the stack into the shell, screen first,
    and screw the hat on with 4 M3 x 8: the two holes nearest you go into the
    shell's corner columns, the two far ones into the console.
11. **Thumbwheel.** Press the M6 nut into the wheel. With the shell upside
    down, put a washer on the end of the wheel's column, then the wheel, nut
    side toward the column, so the rim pokes out through the left wall, then the
    second washer.
12. **Floor in.** Lower the floor plate into the shell, the camera lens into
    the front hole and the ring onto the lower washer, and screw it on with 4
    countersunk M3 x 12.
13. **Hinge and tilt.** Press two 688ZZ bearings into each body lug, one from
    each face, flush with the faces. Lower the body onto the base so the lugs
    drop into their pockets between the cheeks and the tilt rod enters the hole
    under the wheel; turn the wheel to catch the thread. Push the 8 mm rod in
    from one side through all four cheeks and both pairs of bearings until it
    is flush at both ends, then fit an M3 x 8 with a washer below each end so
    the washer laps over the rod.
14. **Knob.** Push the knob onto the EC11 shaft.
15. **Power.** Plug the USB-C into the hat through the pocket in the right wall,
    cable down, press the head into its pocket and the cable into the channel
    below it. Leave the cable going straight down for the right exit, or tilt
    the body up and press it into the groove under the floor for the back or
    left exit.

Then run the Hardware check in the app: it fixes the screen and touch
orientation, the knob direction, and which way each servo turns. The original
kit's 9 g servos are usually analog (SG90 style); if so, start the app with
`--analog` (see the getting-started guide). Install the reset button service as
described under [Reset button](#reset-button).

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
- **Servos.** Sized for SG90 / MG90S bodies (`sv_*`). The capstan's bore
  (`sv_spd`) is a push fit on the spline; open it up 0.1 mm if it splits.
  The lock hole is 7.4 mm above the servo's top face, so the horn screw's head
  must be no taller than 1.8 mm (SG90 and MG90S horn screws are about 1.3 mm).
- **Bearings.** The seats are 10.1 mm (`brg_fit`), a light press fit for
  623ZZ. If yours drop in loose, use 10.0.
- **USB-C plug.** The pocket fits heads up to 14 x 7.5 mm (`usb_head`). Measure
  yours.
- **Hinge bearings.** The seats in the body lugs are 16.15 mm, a light press
  fit for 688ZZ (`brg_d` + 0.15). If yours drop in loose, take off 0.1.
- **Barrel nut.** Set `barrel_l` to its length; the channel must be only
  0.5 mm wider so the nut can't turn.
- **EC11.** The knob assumes an EC11 with a 20 mm shaft, often sold as a
  "20 mm handle": 20 mm from the top of its 6.5 mm body, so the tip stands
  26.5 mm above the hat. The knob grips the top 7 mm of the shaft (the D flat or
  the knurl, `enc_grip`) and clears the round part below it. For a 15 mm or
  25 mm shaft, change `enc_tip`. The knob stands 12 mm above the face; change
  `knob_up` for a taller or shorter one.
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
`knob_knurled`, `scanner_frame`, `rotor_a`, `rotor_b`, `capstan`. The
previews `assembly` (set `tilt`), `cutaway`, `section`, `parts` and `scanner` are only for
looking at.

## Licence

Everything in this folder, the laser scanner included, was drawn new. Nothing
is copied or derived from the original Gatoino models, which are
SmallBatchFactory's and licensed for private use only. The scanner only reuses
the kit's bought parts: mirrors, servos, diode and acrylic sheet.
