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
- the 10 x 10 mm and 50 x 10 mm glass mosaic mirror tiles (1 to 3 mm thick),
- the two 9 g servos (SG90 or MG90S size).

How it steers: the diode shines sideways onto the small mirror, which folds
the beam straight up. The small mirror turns about the front-to-back axis, so
the rising beam leans left or right (pan). The long mirror above folds the beam
forward out of the case and turns about the side-to-side axis to aim it up or
down (tilt).

Built to survive a fall:

- **Steel joints.** Each mirror rotor runs on two 623ZZ ball bearings
  (3 x 10 x 4 mm). The small mirror's axle is an M3 x 30 screw threaded into
  both of its supports. The long mirror's axle is an 80 mm piece of M3 threaded
  rod through both posts: it turns into a nut held in a hex pocket on the
  outside of one post, and a washer and a nyloc nut on the other end clamp
  both posts onto the bearings' inner rings, so the rod also ties the posts
  together and can't work loose.
- **Capstan drives, no gears.** Each servo carries a small printed capstan
  with a helical groove, one turn of groove per wrap of line. A braided PE
  (Dyneema) line pulls on a drum sector on the mirror rotor: knotted through
  the drum at one end, it winds about three turns down the capstan's groove,
  passing straight through the capstan's centre on the way (a 1.2 mm lock hole,
  so the line can't creep round the capstan), and is clamped under an M3 x 6 screw
  on the drum that sets the tension. The two runs cross between drum and
  capstan, each in its own groove on the drum. A tight line has no backlash
  and no teeth to strip. The ratio, 4.65 : 10.65, is close to the old 14:35
  gears: one servo degree moves the beam about 0.9°.
- **Tension pins.** Two printed pins hold the mirrors square while you
  tension the lines: pin A goes through a tower on the small mirror's back
  support into an ear on its drum, pin B through the long mirror's post into
  its drum. Pull them once the lines are tight; keep them for re-tensioning.
- **Servos flat on the base.** Both servos lie on their sides on the base
  plate, screwed by their tabs to low walls that are part of the plate. The
  long mirror's posts are A-frames joined to those walls, and six M3 screws
  hold the plate to the case floor.

![The small mirror's capstan drive: the line from the knot, round the capstan and through its lock hole, to the tension screw](renders/capstan_drive.png)

![Inside the capstan: the line passes straight through the centre, above the horn screw](renders/capstan_section.png)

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
the hat needs no resistor. The app's arm64 package (assembly step 7) installs
and enables it, and pulls in `python3-libgpiod`. Without the package, install
it by hand:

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

Power comes from any USB-C charger through a USB-C to USB-C cable with a 90°
"up/down angle" plug on one end. The angled head plugs into the hat's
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

A printed TPU grip clips onto the cable through its slit, just under the plug's
head, and snaps into a round pocket in the channel there. Its three inner ribs
bite on the cable, so a yank stops at the grip and never reaches the plug. (A
ratchet cable tie doesn't print reliably in TPU; a split collar does.)

**microSD card.** The A7Z's card slot is on its underside at the end by the
plug, and the card comes out along the board toward the right wall. The plug's
block sits 5 mm past the card's end, so a hatch in the floor couldn't get it
out; instead a 2.5 mm slot runs from the bottom of the plug's pocket through
the block, as wide as the card. With the USB-C cable and its grip pulled out,
press the card's end with a toothpick (if the slot is push-to-release, it
springs out), grip it with tweezers and pull it straight out through the
pocket. A new card goes in label down, contacts up, and is pushed home with the
toothpick. Settings and Hardware check results live on the card. A freshly
written card needs step 7's software setup again, which needs the A7Z's ports,
so the hat has to come out (undo steps 24 back to 18; the knob and the hinge
bearings can stay). To avoid that, once the toy runs, copy the working card
onto a spare with balenaEtcher (Clone drive) and keep it.

![The microSD card coming out through the slot under the USB-C pocket](renders/microsd.png)

## Cable routing

![The floor plate: lanes for the leads and the camera ribbon](renders/floor.png)

![Wiring map: the servo and laser leads along the slotted lane and up the riser, the camera ribbon under its bridges](renders/wiring.png)

| Lead | Route | Plugs into |
|---|---|---|
| Small-mirror servo | Lane behind the scanner, left wall, riser | 150 mm extension lead on J3 (PAN) |
| Long-mirror servo | Lane behind the scanner, left wall, riser | 150 mm extension lead on J4 (TILT) |
| Laser diode | Lane behind the scanner, left wall, riser | short lead soldered into J5 (LASER) from below |
| Camera ribbon | Right side under a bridge, fold B, diagonal under two bridges, fold C | A7Z camera socket (underside), through the hatch |

On the hat, J3 and J4 are printed S, +, − beside the pins: orange on S, red on
+, brown on −. J5's two pads are printed + and −: red in +, brown in −. Brown
always meets brown at every joint.

- **Servo and laser leads.** A lane with a 3 mm slot along its top runs behind
  the scanner and back along the left wall to a riser in the back-left corner,
  which takes the leads up behind the hat's near edge to its servo and laser
  headers. Push the leads in through the slot anywhere along it; a servo plug
  (7.6 x 2.6 mm) also fits through the lane end to end.
- **Servo extension leads.** J3 and J4 are under the console once the hat is
  in, so a 150 mm extension lead goes on each before the hat goes in; its free
  end hangs over the hat's back edge and is joined to the servo's own plug just
  before the floor plate goes on.
- **Camera ribbon.** The A7Z's camera socket is on its underside, at the end
  away from the microSD, facing the middle of the case. A 200 mm, 31-pin
  0.3 mm ribbon with its contacts on the same side at both ends runs from the
  camera's socket (lens side, bottom edge) down and back under the camera,
  straight back under a bridge, folds flat at B, runs diagonally under two
  more bridges, and folds again at C to go straight into the A7Z's socket. Two
  folds keep its contacts facing the board at both ends. The camera's own
  150 mm ribbon is too short.
- **Hatch.** A 37 x 17.5 mm hatch in the floor plate sits under the A7Z's
  camera socket: the ribbon is plugged in through it once the floor plate is on,
  and a flush cover closes it with two countersunk M3 x 8.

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
| `stl/gatoino_tension_pin.stl` | 2 | Flat. Holds a mirror square while its line is tensioned. |
| `stl/gatoino_cable_grip.stl` | 1 | TPU (95A), 100 % infill. Clips onto the USB-C cable. |
| `stl/gatoino_hatch.stl` | 1 | Outer face on the bed. Closes the camera hatch in the floor plate. |

All STLs are already in print orientation and need no supports. PETG is the
better choice for a toy that may be knocked off a shelf; PLA also works. The
cable grip is the only TPU part. Use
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

Everything except the hat PCB and the printed parts. Prices are in US dollars, read
from the linked pages on 18 December 2026; "about" marks a typical price where
the link is a search or the page had no fixed price. UK prices are converted at
$1.27 to the pound. The [assembly manual](#assembly) has the same list.

| | One build | Per build, shared packs |
|---|---:|---:|
| Electronics | $198.13 | $162.56 |
| Optics | $8.88 | $1.60 |
| Mechanical | $124.30 | $28.27 |
| **Total** | **$331.31** | **$192.43** |

"One build" buys every pack whole (a 10-pack of bearings, a 1 m rod, a sheet of
mirror). "Per build" is what one build uses of each pack, for when several
builds share them.

**Electronics**

| Part | Qty | What to get | Where | Pack price | Per build |
|---|---|---|---|---:|---:|
| Radxa Cubie A7Z | 1 | 2 GB, with the 40-pin header fitted (sold out when checked) | [AmeriDroid](https://ameridroid.com/products/radxa-cubie-a7z) | $53.95 | $53.95 |
| microSD card | 1 | 32 GB, A1 (SanDisk Ultra or similar) | [Walmart](https://www.walmart.com/ip/724798945) | $13.40 | $13.40 |
| USB-C charger, 20 W or more | 1 | any USB-C wall charger whose label lists 5V 3A, such as Anker's 20 W (A2654); most phone chargers from 20 W up, and laptop chargers, qualify. Skip it if you have one | [Best Buy](https://bestbuy.com/product/anker-20w-wall-charger-white/JJ858R2K65) | $11.99 | $11.99 |
| Radxa Heatsink 6530B | 1 | the A7Z's own heatsink with PWM fan, 65 x 30 x 11.5 mm; screws and thermal pads in the box (part AE032B) | [Allnet China](https://shop.allnetchina.cn/collections/radxa-cubie) | $10.99 | $10.99 |
| 4.0 in SPI touchscreen | 1 | ST7796S, 480 x 320, resistive touch, 14-pin (MSP4021) (from; pick the touch version) | [Elecrow](https://www.elecrow.com/4-inch-480-320-spi-tft-lcd-module-with-st7796-driver.html) | $13.50 | $13.50 |
| Rotary encoder | 1 | EC11 with push switch, 20 mm shaft (incl. $5.58 shipping) | [eBay, 5 pieces](https://www.ebay.com/itm/183788805816) | $7.89 | $1.58 |
| Micro servo | 2 | MG90S, metal gears ($2.59 each) | [Waveshare](https://www.waveshare.com/mg90s-servo.htm) | $5.18 | $5.18 |
| Laser diode module | 1 | 6 mm, 5 V, 650 nm red dot (5 mW, Class 3R) | [Abra](https://abra-electronics.com/opto-illumination/lasers/laser-red-650nm-laser-diode-red-5v-dot-6mm-5mw.html) | $2.08 | $2.08 |
| Camera | 1 | Radxa Camera 4K (its own 150 mm ribbon is too short: see the next row) (sold out when checked; TinyTronics has it) | [AmeriDroid](https://ameridroid.com/products/radxa-camera-4k) | $31.95 | $31.95 |
| Camera ribbon, 200 mm | 1 | 31-pin, 0.3 mm pitch FPC, contacts on the SAME side at both ends (often sold as type A or forward) | [AliExpress search](https://www.aliexpress.com/w/wholesale-31pin-0.3mm-fpc-cable-200mm.html) | about $4 | $2.00 |
| Servo extension leads | 2 + 1 | JR/Futaba 3-pin, brown-red-orange: two 150 mm (servos to J3, J4), one 300 mm (cut for the laser) (packs of 10) | [Amazon search](https://www.amazon.com/s?k=servo+extension+lead+150mm+300mm) | about $12 | $2.40 |
| USB-C cable, 90 degree | 1 | USB-C to USB-C, 1 m (3 ft), rated 3 A (60 W) or more, one end an up/down-angle plug: head up to 14 x 7.5 mm, cable 3.5 to 4.5 mm thick. For 2 m, pick a 5 A (100 W) one: its wires are thicker | [Amazon search](https://www.amazon.com/s?k=usb+c+to+usb+c+cable+90+degree+up+down+angle) | about $8 | $8.00 |
| Capacitor (optional C1) | 1 | electrolytic, 470 to 1000 uF, 10 V or more, radial: 10 mm across, 5 mm lead spacing, no taller than 13 mm (optional; pack) | [Amazon search](https://www.amazon.com/s?k=470uf+16v+electrolytic+capacitor+10x12.5) | about $6 | $0.60 |
| Extended female header 2 x 20 | 1 | 2.54 mm, 13.5 mm tall, for J1: holds the A7Z 16 mm under the hat, clear of the fan | [SparkFun 16764](https://www.sparkfun.com/extended-gpio-female-header-2x20-pin-13-5mm-9-80mm.html) | $3.25 | $3.25 |
| Female header strip 1 x 36 | 1 pack | 2.54 mm; cut a 1 x 14 for J8 (the screen) | [Adafruit 598 (5 pack)](https://www.adafruit.com/products/598) | $2.95 | $0.59 |
| Male header strip 1 x 40 | 1 | 2.54 mm; break off two 1 x 3 for J3, J4 (servos) | [Pololu 965](https://www.pololu.com/product/965) | about $1 | $0.10 |
| Screen standoffs | 4 | M3 nylon, 11 mm (or 10 mm + an M3 nylon washer), M3 x 5 nylon screws | [Walmart, nylon standoff kits](https://www.walmart.com/c/kp/nylon-standoff) | about $10 | $1.00 |

**Optics**

| Part | Qty | What to get | Where | Pack price | Per build |
|---|---|---|---|---:|---:|
| Mirror tiles, 10 x 10 mm | 1 pack | 100 glass mosaic mirror tiles, the original kit's small mirror; pick the 10 mm option and use one | [AliExpress](https://www.aliexpress.us/item/3256809413568592.html) | $2.59 | $0.03 |
| Mirror strips, 50 x 10 mm | 1 pack | 50 glass mosaic mirror strips, 5 x 1 cm, the original kit's long mirror; use one | [AliExpress](https://www.aliexpress.us/item/3256805302189968.html) | $3.29 | $0.07 |
| Clear acrylic | 1 sheet | 2 mm; pick the 100 x 100 x 2 mm option and cut the 84 x 42 mm window from it | [AliExpress](https://www.aliexpress.us/item/3256809681084141.html) | about $3 | $1.50 |

**Mechanical**

| Part | Qty | What to get | Where | Pack price | Per build |
|---|---|---|---|---:|---:|
| Ball bearings 623ZZ | 4 | 3 x 10 x 4 mm, scanner rotors | [eBay, 10 pack](https://www.ebay.com/itm/314826144654) | about $12 | $4.96 |
| Ball bearings 688ZZ | 4 | 8 x 16 x 5 mm, hinge | [DFRobot, 10 pack](https://dfrobot.com/product-807.html) | about $9 | $3.60 |
| Hinge rod | 1 | 8 mm hardened steel, 100 mm (GBP 2.54) | [Technobots (UK)](https://technobotsonline.com/hardened-and-chromed-steel-rod-8mm-x-100mm.html) | $3.23 | $3.23 |
| M3 threaded rod | 80 mm | long mirror axle, with an M3 nut and a washer from the kit | [Zoro search](https://www.zoro.com/search?q=m3%20threaded%20rod) | about $4 | $0.50 |
| M3 nyloc nut | 1 | nylon-insert lock nut, DIN 985: clamps the long mirror axle | [Zoro search](https://www.zoro.com/search?q=m3%20nylon%20insert%20lock%20nut) | about $5 | $0.10 |
| M6 threaded rod | 56 mm | tilt rod | [Zoro, 1 m](https://www.zoro.com/zoro-select-fully-threaded-rod-m6-1mm-1-m-steel-class-48-zinc-plated-finish-m203800601000/i/G2276970/) | about $6 | $0.40 |
| M6 nuts and washers | 2 + 2 | DIN 934 nuts (one for the thumbwheel, one to help turn the tilt rod in), DIN 125 washers 6.4 x 12 x 1.6 | [Hardware store](https://www.zoro.com/search?q=m6%20hex%20nut) | about $1 | $0.50 |
| Barrel nut | 1 | M6 cross dowel, 10 mm across, 16 mm long (GBP 4.26) | [B&Q, 5 pack (UK)](https://www.diy.com/departments/cross-dowel-zinc-plated-6x16-5pc/3663602744962_BQ.prd) | about $5 | $1.08 |
| M3 socket head screw kit | 1 kit | covers 2 x M3x6, 6 x M3x8, 3 x M3x10, 1 x M3x30, nuts, washers | [Zoro, M3 to M6 assortment](https://www.zoro.com/zoro-select-screw-assortment-m3-to-m6-stainless-steel-plain-jbdl24bsr25wln/i/G3761368) | about $15 | $1.50 |
| M3 x 50 socket head | 2 | tilt channel rails | [Zoro, 50 pack](https://www.zoro.com/zoro-select-m3-050-socket-head-cap-screw-socket-plain-316-stainless-steel-50-mm-length-50-pk-m550500300050/i/G9905625) | $12.25 | $0.50 |
| M3 flat head screws | 8 + 4 | countersunk socket, 8 mm (scanner, hatch) and 12 mm (floor) (two packs) | [Zoro, 8 mm 50 pack (and 12 mm)](https://www.zoro.com/zoro-select-m3-050-socket-head-cap-screw-flat-plain-18-8-stainless-steel-8-mm-length-50-pk-m510600300008/i/G9464497) | about $18 | $0.80 |
| Braided line | 1 m | PE (Dyneema) fishing line, 0.3 mm, 20 to 30 lb | [Walmart](https://www.walmart.com/ip/WARKNIFE-4-Braided-100m-109-Yard-Vigorous-Horsefish-Line-Camouflage-Green-Blue-Multicolor-PE-Line-6lb-100lb-Tension-Braided-Fishing-Line/14871570332) | about $8 | $0.10 |
| Suction cups | 4 | 40 mm, M4 stud, thumb nut (optional) | [Walmart](https://www.walmart.com/ip/40Mm-Thumb-Screw-Clear-Suction-Cups-Nut-Rubber-Suckers-M4-Plastic-Suction-Cup/3695911459) | about $10 | $10.00 |
| Glue, tape, thread-locker, heat-shrink |  | thin CA glue, thin double-sided tape, blue (medium) thread-locker, 3 mm heat-shrink tube | [Hardware store](https://www.zoro.com/search?q=loctite%20243) | about $15 | $1.00 |

- **Power.** The hat's USB-C port is a plain 5 V input with 5.1 kΩ resistors
  on CC, so any USB-C charger gives it 5 V, and it takes up to 3 A: enough for
  the A7Z, the screen and both servos moving at once. Use any USB-C charger of
  20 W or more whose label lists 5V⎓3A (most phone chargers from 20 W up, and
  laptop chargers, do; a charger you already have will do). One that only
  gives 5 V at 2 A or less can reset the A7Z when both servos move. The
  charger and the 90 degree cable together cost about $20, against about $26
  for the Raspberry Pi 27W supply, whose fixed cable needed an extension to
  reach the angled plug; the separate cable also lets you pick its length and
  replace it.
- **C1.** The capacitor is optional. It steadies the 5 V when both servos start
  at once; fit it if the A7Z ever resets as the servos move. It has to be 10 mm
  across and no taller than 13 mm to clear the console above it.
- **Heatsink.** Radxa's own Heatsink 6530B, with its PWM fan, goes on the A7Z
  with the screws and thermal pads in its box; the fan plugs into the A7Z's fan
  socket. J1 is a 13.5 mm tall extended header, which holds the A7Z 16 mm under
  the hat and leaves 4.5 mm of air over the fan. A standard 8.5 mm header
  doesn't leave room for it.
- **Laser.** The usual 5 mW, 650 nm 6 mm module is Class 3R. Never look into
  the beam and never point it at eyes, the cat's included.
- **Mirrors.** These are the original kit's mirrors: glass mosaic tiles,
  10 x 10 and 50 x 10 mm, so nothing needs cutting. They are mirrored on the
  back, so a faint second dot can show beside the main one. For a single sharp
  dot, cut front-surface mirror glass to size instead
  ([Stained Glass Express](https://www.stainedglassexpress.com/products/front-surface-mirror-glass),
  $12.53 for a 6 x 8 in sheet; you also need a glass cutter and running
  pliers).
- **Original kit.** If you have the original Gatoino kit, its mirrors, servos,
  diode and acrylic window fit; skip those rows.
- **Stock.** The A7Z and the camera were sold out at AmeriDroid when checked;
  the camera is also at [TinyTronics](https://www.tinytronics.nl/en/sensors/optical/cameras-and-scanners/radxa-camera-4k-imx415).
  Check other Radxa resellers for the A7Z.
- **Suction cups** are optional: without them the base sits on its own flat
  bottom, and stick-on rubber bumpers under the corners also work. They are
  in the totals.
- **Screws.** The M3 kit covers 2 x M3 x 6 (line tensioners), 6 x M3 x 8 (4 for
  the hat, 2 with washers to keep the hinge rod in), 3 x M3 x 10 (2 for the
  console, 1 diode clamp), 1 x M3 x 30 (small mirror axle), and the M3 nut and
  washer for the long mirror's rod. Its other end takes an M3 nyloc nut.
- **Leads.** The hat's servo pins (J3, J4) can't be reached once the hat is in
  the case, so each servo joins the hat through a 150 mm extension lead fitted
  first. The laser takes a 300 mm extension cut in two: the short piece is
  soldered into J5 from below, the long piece onto the diode's wires.
- **Camera ribbon.** The A7Z's camera socket is on its underside at the end
  away from the microSD. The camera's own 150 mm ribbon can't reach it; a
  200 mm one with its contacts on the same side at both ends can, folded twice.

### The hat PCB

The hat is a custom board, made and partly assembled by JLCPCB. Upload the
Gerber zip (`gatoino_a7z_hat_v5_gerbers.zip`), keep the defaults (2 layers,
1.6 mm), switch on PCB Assembly for the top side and upload the bill of
materials (`gatoino_v5_BOM_JLC.csv`) and placement file
(`gatoino_v5_CPL_JLC.csv`). JLCPCB fits the surface-mount parts: U1
(PCA9685), J2 (USB-C), Q1 to Q3, SW1 and the resistors and capacitors. The
minimum is 5 boards, 2 of them assembled; the price is shown at checkout and
isn't in the totals above. The through-hole parts (J1, J3, J4, J8, the EC11
and the optional C1) are on the list above and soldered in step 2. J5 takes no
part: the laser's lead is soldered straight into its holes.

The three files are on the
[gatoino-hat-v5 release](https://github.com/countofkrakow/ai-sdk/releases/tag/gatoino-hat-v5)
of this repository, under Assets.

## Assembly

A picture-by-picture version of these steps, with cutaways of every joint and
the line, is in the assembly manual that goes with this case.

The manual also has the hat's connector map and a diagram of every lead from
end to end.

Directions: the front is the side with the laser window and the camera, which
faces the cat; the back has the screen and knob, where you sit. Left and right
are as seen from your seat with the case the right way up, even when a step has
it upside down.

Tools: 2.5 mm and 2 mm hex keys, 5.5 mm and 10 mm spanners, a small Phillips
screwdriver, a soldering iron with solder and wire strippers, 3 mm heat-shrink
and a lighter or heat gun, side cutters, scissors, tweezers, a toothpick, a
steel ruler and craft knife, safety glasses, a small hacksaw, a metal file and
a vise or clamp, thin CA glue, blue thread-locker, thin double-sided tape,
masking tape, a fine marker, and a computer with a microSD reader. For the
software step: a monitor with a micro HDMI cable, a USB keyboard, a USB-C to
USB-A adapter, and a small USB hub if you want a mouse too.

1. **Cut.** The mirrors need no cutting: they are mosaic tiles, already
   10 x 10 and 50 x 10 mm. With safety glasses on, mark an 84 x 42 mm window in
   a corner of the acrylic sheet (film on), score each line six times with a
   craft knife against a steel ruler and snap it over a table edge. Run a nut onto each rod, mark it, clamp it and saw
   on the waste side of the mark: the M6 rod to 56 mm, the M3 rod to 80 mm. File
   the ends and unscrew the nuts to clean the threads.
2. **Solder the hat.** J1 (the 2 x 20 socket, 13.5 mm tall) goes in from the
   side printed *Cubie A7Z mounts on this side* and is soldered on top. From
   the top, soldered underneath: J8 (a 1 x 14 socket cut from the strip), J3
   and J4 (two 1 x 3 pin headers), the EC11 (three legs toward the screen) and,
   if you fit it, C1 (470 to 1000 µF, long leg in the square pad).
3. **Laser lead.** Cut the 300 mm servo extension 9 cm from its male end and
   cut its orange wire short at both new ends. Solder the 9 cm piece into J5
   from below: red in the pad printed +, brown in −. Solder the long piece to
   the laser's wires, red to red, brown to black (or blue), with heat-shrink.
4. **A7Z.** On your computer, download Radxa's Debian 13 image for microSD
   (`radxa-a733_trixie_kde_r9.output_512.img.xz`, from
   [radxa-build/radxa-a733 releases](https://github.com/radxa-build/radxa-a733/releases)),
   and write it to the card with balenaEtcher, which takes the `.xz` as it is.
   Push the card into the
   slot on the A7Z's underside, label away from the board. Fit the Radxa 6530B
   fan heatsink to the top face with its thermal pads and four M2 x 4 screws
   from below, and plug its fan into the fan socket on the top face, at the
   end away from the microSD.
5. **Screen.** Screw the four standoffs into the hat's screen slots with nylon
   screws, press the screen's pins into J8 with its VCC pin on the square pad
   (printed TFT 1=VCC), and screw it to the standoffs.
6. **A7Z and servo leads onto the hat.** Plug the A7Z into J1 from below,
   heatsink toward the hat, its ports along the hat's back edge (the edge
   printed PAN, TILT, LASER). Push a 150 mm extension lead onto J3 and another
   onto J4: orange on S, red on +, brown on −. Bend them over the back edge and
   tag their ends J3 and J4.
7. **Software, on the bench.** Do this now: once the hat is in the case, the
   A7Z's ports can't be reached.
   1. Plug the camera in with its own 150 mm ribbon (gold contacts toward each
      board) and a monitor into the A7Z's micro HDMI. Plug the keyboard,
      through the USB-C to USB-A adapter, into the middle port: the USB-C 3.1
      between the micro HDMI and the other USB-C. For a mouse as well, put a
      small USB hub on the adapter. Power the stack through the hat's USB-C
      (J2) with the USB-C charger and the 90° cable.
   2. Log in as `radxa` / `radxa`. Open a terminal with Ctrl+Alt+T (or Konsole
      from the app menu); when `sudo` asks for a password, type `radxa`
      (nothing shows as you type). Join your Wi-Fi (network icon, or
      `sudo nmtui`). `hostname -I` gives the address for SSH later.
   3. `sudo rsetup` → Overlays → Manage overlays: switch on **TWI7**, **Enable
      spidev on SPI1** and **Enable Radxa Camera 4K**, then reboot. Check that
      `sudo i2cdetect -y 7` shows 40, `/dev/spidev1.0` exists and
      `ls /dev/video*` lists the camera (if not, try `sudo modprobe vin_v4l2`;
      if rsetup lists one camera option per port, try the other).
   4. Install the app from this repository's latest release:
      `wget https://github.com/countofkrakow/ai-sdk/releases/latest/download/gatoino_arm64_trixie.deb`,
      then, in the same folder, `sudo apt install ./gatoino_arm64_trixie.deb`.
      It installs the services that start the toy and watch the reset button
      at every boot, and sets `--analog` for the MG90S servos in
      `/etc/default/gatoino`.
   5. Check the camera with `sudo gatoino /etc/npu/gatoino/model/yolov5.nb
      --camera-test`: it prints the frame rate (about 30 fps) and saves what
      the toy sees to `/tmp/gatoino-camera.jpg` (open it from the file
      manager). If it's upside down or
      mirrored, that's set in the Hardware check at the end.
   6. Plug one servo into each lead, brown to brown; the two servos are the
      same, so which goes where doesn't matter yet. Keep the laser unplugged.
      Run `sudo gatoino /etc/npu/gatoino/model/yolov5.nb --test --analog`:
      three circles, then both servos stop at centre. Unplug them without
      turning the splines, `sudo poweroff`, and unplug the power and the bench
      ribbon. Keep the hat stack, charger, cable, monitor and keyboard handy: the line
      checks in step 12 run the servo test again.
8. **Scanner rotors.** Press two 623ZZ bearings into each rotor, one in each
   end, until they sit on their lips. Each mirror tile has a shiny glass face
   and a grey painted back. Peel off any film and, holding the tiles by their
   edges, put thin double-sided tape on their grey backs. Press the small
   mirror into its seat on rotor A and the long one into rotor B, shiny glass
   face out. (Front-surface mirrors cut from a sheet instead? Their mirror face
   is the one where a pen tip touches its own reflection; that face goes out.)
9. **Small mirror.** Set rotor A between its two supports and screw the
   M3 x 30 in from the back with the 2.5 mm hex key: it cuts its own thread in
   the first support, passes through both bearings and threads into the second
   support. Stop when the head touches. The rotor spins freely and doesn't
   slide end to end.
10. **Long mirror.** Drop an M3 nut into the hex pocket on the outside of the
    right-hand post. Fit rotor B between the two posts, push the 80 mm M3 rod in
    from the left through post, both bearings and post, and turn it into the nut
    until its end is flush with the nut. Put a drop of thread-locker where the
    rod meets the nut and give it 20 minutes. Then put a washer and the nyloc
    nut (nylon ring outward) on the left end and tighten it with the 5.5 mm
    spanner until the rotor has no end play but still spins freely.
11. **Servos.** The servos are centred from step 7, and they are the same, so
    either can go on either wall. Lay each one on its side against its wall,
    tabs on the wall, and screw it on with its own tab screws. Push a capstan
    onto each spline, slot up. If the slot isn't at 90° to the line from the
    capstan's centre to the mirror's axle, lift the capstan off, turn it a tooth
    or two and push it back on; never twist it while it's on the spline, as that
    turns the servo. Screw it down with the servo's horn screw (head no taller
    than 1.8 mm: it sits under the lock hole). Do this before the line goes on:
    the line crosses over the screw head. Don't turn the splines by hand after
    this.
12. **Lines.** With the servos still centred, push pin A in from the back,
    through the tower on the small mirror's back support into the hole in its
    drum's ear, and pin B in from the right, through the post into the long
    mirror's drum. Rock a mirror a hair if its pin won't drop in. The pins hold
    both mirrors square while you tension. For each drive, cut 45 cm of line and
    stiffen one end with a drop of thin CA glue, cut at a slant like a needle.
    Start the M3 x 6 two turns into the hole in the drum's lug so its head
    stands off.
    1. Tie a double overhand knot near the other end. Push the stiff end through
       the small hole at the end of the drum's rim from the drum's outer face
       (the servo side) and pull until the knot sits against the drum.
    2. Lay the line over the end of the rim into the drum's groove nearer the
       mirror, and along it toward the capstan.
    3. Cross to the capstan's far side and wind toward the servo, in the
       capstan's groove. After about 1¼ turns you reach the lock hole: push the
       line straight through the capstan and pull it snug.
    4. Keep winding the same way, in the groove, about 1¼ turns more, to the
       flange nearest the servo.
    5. Cross back to the drum (the two runs make an X), into its other groove,
       along it to the other end of the rim and over the lug.
    6. Wrap the line twice clockwise round the M3 x 6 under its head, pull it
       hard by hand and tighten the screw. Cut the spare to 5 mm.
    7. Pull that mirror's pin. Plug the servo into its lead on the hat, power
       the hat stack and log in as in step 7, stop the toy with `sudo systemctl
       stop gatoino`, and run the servo test from step 7 again: the mirror
       follows the circles, both runs stay tight and in their grooves, and it
       stops at centre, where the pin slides back in without moving the
       mirror. Put a marker dot on the line at the lock hole; if it ever moves
       away from the hole, the line has slipped: centre the servo (run the
       servo test), push the pin back in, loosen the M3 x 6, pull the line
       tight, tighten and pull the pin again. If the pin won't slide back in
       with the servo centred, the mirror isn't square: rock it until the pin
       goes in, then do the same.
13. **Diode.** Push the diode into its clamp, pointing at the small mirror, and
    tighten the M3 x 10.
14. **Floor.** Screw the scanner to the floor plate with 6 countersunk M3 x 8
    from below. Plug the 200 mm ribbon into the camera's socket (lens side,
    bottom edge), gold contacts toward the board, and close its latch. Slide
    the camera board down into the cradle's grooves, lens forward, and tape its
    top edge to both uprights with masking tape so it stays put when the floor
    plate goes in upside down (leave the tape on). Bend the
    ribbon back under the board, lay it straight back under the first bridge,
    fold it flat just past it so it heads for the hatch, and slide it under the
    next two bridges; leave its end loose over the hatch. Tag the servo leads A
    (small mirror) and B (long mirror), push them and the laser lead into the
    slotted lane behind the scanner, along the left wall and up the riser in the
    back-left corner, and leave the plugs loose at the top.
15. **Base.** Push each suction cup's stud up through a corner hole and tighten
    its nut in the round pocket from above. Drop the barrel nut into the square
    hole on the left, near the front, and slide it back under the slot. Push the
    two M3 x 50 into the holes in the base's front face, through the channel,
    and screw them into the plastic behind it. Put a drop of thread-locker on
    one end of the M6 rod and screw that end down through the slot into the
    barrel nut by hand. Count from the moment it bites: give it 8½ turns and
    stop. Its end then sits 1.5 mm short of the barrel's bottom. If it gets
    stiff, run both M6 nuts onto its top end, tighten them against each other
    and turn the upper one with a 10 mm spanner; then take them off.
16. **Shell and console.** Set the console into the opening in the shell's
    top. Turn both over together and, from inside the shell, drive two M3 x 10
    up through the two holes at the front edge of that opening, into the
    console. Peel the protective film off both faces of the acrylic window and
    slide it down into its rails behind the front wall.
17. **Thumbwheel.** Press an M6 nut into the wheel's hex. With the shell upside
    down, put a washer on the end of the wheel's column, then the wheel, nut
    side toward the column, so the rim pokes out through the slot in the left
    wall beside it, then the second washer. The floor plate's ring holds this
    stack in place in step 20. Keep the shell upside down.
18. **Hat.** Lower the hat stack into the upside-down shell, screen first, A7Z
    facing up, the hat's back edge at the shell's back wall, the leads hanging
    over it. Screw it on with 4 M3 x 8 from the A7Z side: the two holes on the
    back edge into the shell's corner columns, the two by the screen into the
    console.
19. **Join the leads.** Stand the floor plate on its back edge behind the shell.
    Servo A onto the lead tagged J3, servo B onto J4, the laser's plug onto the
    short lead from J5, brown to brown each time. Lay the joints flat on the
    floor plate in front of the riser.
20. **Floor in.** Push the ribbon's end through the hatch opening so it sticks
    out underneath. Turn the floor plate over and lower it into the shell, the
    camera lens into the front hole and the ring on the floor plate onto the
    washer you put on last in step 17, and
    screw it on with 4 countersunk M3 x 12. Two small posts on the floor stop
    just under the A7Z, so a drop can't shake it off J1.
21. **Ribbon and hatch.** Through the hatch, flip open the latch of the A7Z's
    camera socket (the white one nearest the middle of the case). Fold the
    ribbon's end flat so it points into the socket, push it fully in, gold
    contacts toward the A7Z, and close the latch. Screw the hatch cover on, flat
    face out, with 2 countersunk M3 x 8.
22. **Hinge and tilt.** Turn the body the right way up: screen and knob on
    top. Press two 688ZZ bearings into each body lug, one from
    each face, flush with the faces. Lower the body onto the base so the lugs
    drop into their pockets between the cheeks and the tilt rod enters the hole
    under the wheel; turn the wheel to catch the thread. Push the 8 mm rod in
    from one side through all four cheeks and both pairs of bearings until it
    is flush at both ends, then fit an M3 x 8 with a washer below each end so
    the washer laps over the rod.
23. **Knob.** Line up the knob's flat with the EC11 shaft's flat and push it
    on until it stops. If the shaft is knurled (fine ribs, no flat), use
    `gatoino_knob_knurled.stl` instead.
24. **Power.** Clip the TPU grip onto the USB-C cable, slit first,
    2 mm under the angled plug. Plug the angled plug into the hat through the
    pocket in the right wall, cable down, press the head into its pocket, the grip into the round
    pocket below it until it clicks, and the cable into the channel. Leave the
    cable going straight down for the right exit, or tilt the body up and press
    it into the groove under the floor for the back or left exit. Plug the
    cable's other end into the USB-C charger (see [Parts to buy](#parts-to-buy)).

Keep the cat out of the room and plug in the power: the toy starts by itself.
Press the knob in (it clicks), open **Hardware check** and run its tests in order (Screen,
Knob, Servos, Laser & camera, Calibrate aim, Touch): they set the screen and
touch orientation, the knob direction and which way each servo turns. If the
picture in Laser & camera is upside down or mirrored, set **Camera picture**
(further down the list) before Calibrate aim. Then check the reset button:
from your computer, on the same Wi-Fi, run `ssh radxa@ADDRESS` with the address
from step 7 (password `radxa`). `systemctl status gatoino-reset-button` should
say **active (running)**. Press the pad below the knob: the toy restarts.

**Re-tightening a line.** If a marker dot has left its lock hole, that line has
slipped, and the scanner is inside the case. Unplug the power, take the hinge
rod out and lift the body off the base. Turn the body upside down, unplug the
ribbon through the hatch and take out the floor plate's four screws. Stand the
floor plate beside the shell as in step 19, leads still joined, and plug the
power back in. Over SSH, stop the toy with `sudo systemctl stop gatoino` and
run the servo test from step 7: it ends with both servos at centre. Push that
mirror's pin in, loosen its M3 x 6, pull the line tight, tighten and pull the
pin (a new line goes on as in step 12). Put everything back in reverse order:
floor plate, ribbon and hatch cover, body onto the base, hinge rod.

## Camera software

The Radxa Camera 4K plugs into the A7Z's MIPI CSI port, not USB. Turn it on
with `rsetup` → Overlays → Manage overlays → "Enable Radxa Camera 4K", then
reboot. Radxa's guide lists `/dev/video0` as the 1080p stream. The app finds
the camera by itself and reads it through GStreamer with Radxa's ISP options
(`en-awisp=1`), as Radxa's guide does; it also starts without a camera, with
the laser off.

Step 7 of the assembly checks the camera on the bench, with its own 150 mm
ribbon, before the A7Z goes into the case (`--camera-test`). The camera hasn't
been tried on a real A7Z yet. On the Radxa forum,
[one A7Z owner](https://forum.radxa.com/t/radxa-cubie-a7z-and-radxa-4k-camera/28768)
needed `sudo modprobe vin_v4l2` and got black-and-white only (September 2025),
and [another](https://forum.radxa.com/t/radxa-camera-4k-imx415-on-cubie-a7z-sensor-i-c-fails-chip-id-0x0-twi-bus-error-no-frames/31131)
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
- **A7Z camera socket.** Placed from Radxa's v1.10 drawing: on the underside,
  at the end away from the microSD (`a7z_csi`). The ribbon's route is 192 mm,
  so a 200 mm ribbon has 8 mm to spare.
- **Mirrors.** The seats are drawn for 1 mm mirrors (`sc_tmir`). Mosaic tiles
  are usually 2 to 3 mm thick and stand that much proud of the seat: at 2 and
  3 mm, both rotors were checked at all four corners of their travel against
  the frame, the capstans, the servos, the diode and the shell, with no
  contact. The thicker glass only moves the beam slightly; the app's closed
  loop takes care of that.
- **Servos.** Sized for SG90 / MG90S bodies (`sv_*`). The capstan's bore
  (`sv_spd`) is a push fit on the spline; open it up 0.1 mm if it splits.
  The lock hole is 7.4 mm above the servo's top face, so the horn screw's head
  must be no taller than 1.8 mm (SG90 and MG90S horn screws are about 1.3 mm).
- **Bearings.** The seats are 10.1 mm (`brg_fit`), a light press fit for
  623ZZ. If yours drop in loose, use 10.0.
- **Tension pins.** The pins are 2.8 mm (`pin_d`) in 3.05 mm holes
  (`pin_hole`): they should slide in by hand. Sand them or open the holes if
  they bind.
- **Fan heatsink.** The room under the hat is set by `j1_h` (the J1 header's
  body, 13.5 mm) and `hs_size` (the 6530B, 65 x 30 x 11.5 mm). With a standard
  8.5 mm header the fan would touch the hat.
- **Cable grip.** The grip is 8.4 mm across in an 8.6 mm pocket (`grip_d`)
  with a 7.6 mm mouth (`grip_mouth`). If your TPU is stiff and won't snap in,
  open `grip_mouth` to 7.8.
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
