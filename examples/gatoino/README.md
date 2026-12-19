# Gatoino: a laser cat toy that plays on its own

Gatoino watches the room through a camera and plays with your cat by itself.
It recognises cats and people, moves a red laser dot with two small motors to
lead the cat on a chase, keeps the dot off everyone, and ends each game by
letting the cat catch it. A small touchscreen and a knob run its menus, it
keeps statistics for every game, and a simulator lets you try all of it on a
PC or in a browser without the hardware.

- **New to it?** [Getting started](docs/GETTING_STARTED.md) takes you from a
  bare board, or no board at all, to a toy that plays.
- **Changing the code?** The [developer guide](docs/DEVELOPING.md) covers
  build options, command-line flags, the source layout and the pin map.

This page describes what the toy does and why, without going into the code.
Numbers in brackets are the defaults. Almost all of them can be changed in
the menus.

## The big picture

The toy repeats the same three steps about 30 times a second.

1. **See.** A neural network on the board's NPU (YOLOv5) finds the cats and
   people in each camera frame. A separate, simpler finder looks for the
   laser dot: a small, round, bright red spot.
2. **Decide.** The toy's *mood* decides whether to play at all. While it
   plays, the current *game mode* picks where the dot should go next.
3. **Move.** A safety layer checks every target against where the cats and
   people are. The motors then step the dot toward the target, and the
   camera confirms where it actually landed so the next step can correct
   it.

Two rules hold over everything else. The dot never goes onto a cat or a
person, and the laser is off whenever the toy isn't sure it should be on.

The toy starts by itself when it's plugged in, with or without its camera,
and starts again if it ever stops with an error (a camera that hung, say).
Shutting the board down turns the laser off before anything else. On the v5
hat, the button below the knob restarts the board, and holding it for 4
seconds powers it off.

## Moods: from waiting to playing and back

Only a cat starts play. A person alone never wakes the toy.

| Mood (status screen) | What the toy does | Moves on when |
|---|---|---|
| **Waiting for a cat** | Laser off, motors centred. It checks for cats a few times a second to save power. | A cat appears. |
| **Looking around** | A cat has appeared. The toy checks more often to make sure it's real, and sweeps the motors at random with the laser off. | The cat stays in view for a quarter second, and play starts. Without it, the toy goes back to waiting after 1.5 s. |
| **Chase** (see [A game](#a-game)) | Plays with the cat. | The cat leaves. |
| **Bait: luring the cat** | The cat has stepped out of view in the last minute and a person is still in the room. The dot traces small loops where the cat was last seen, to bring it back. | The cat returns (chase again) or the minute is up. |
| **Waiting for the cat** | The cat is out of view and nobody else is around. The laser stays off while the toy waits. | The cat returns, or the room has been empty for 30 s. |
| **Cooling down** | Laser off. If the cat comes back within 10 s, play picks up again. | 10 s pass. |
| **Going to sleep** | Settles back to waiting. | At once. |

Seeing is smoothed so that one missed frame doesn't end a game. A cat or
person counts as present after 2 sightings in a row, and as gone after 8
looks without them. These times are under Settings > Timing and
Settings > Detection.

## A game

A game starts when the toy begins playing. It ends when the cat leaves for
good, when play time runs out (the game ends with a catch, see below), when
play is switched off, when the camera is lost, or when the app stops. Short
cool-downs don't split a game, and games under 5 s aren't kept.

### Game modes

There are three chase patterns, plus pauses and a reflex that works on top
of all of them.

- **Circling.** The dot orbits the cat just outside its keep-out zone
  (0.65 laps a second).
- **Stare & dart.** The dot sits still near the cat for 1.5 to 6 s, then
  darts up to 3 body lengths away.
- **Zig-zag.** Quick side-to-side shakes in front of the cat (2.5 s), then a
  run to the far side, around the cat.
- **Pause.** With Rest breaks on, the dot goes still for 5 to 12 s about
  every 2 minutes, the way a real toy would stop moving.
- **Dodge reflex.** The toy follows how the cat moves from frame to frame.
  When the cat closes on the dot fast (1 body length a second) or reaches
  it, the dot jumps 1.6 body lengths to one side, so the chase goes on.

In **Auto** (the default) the toy runs one mode for 10 to 25 s, then picks
another from the modes that are switched on. You can also fix it to a single
mode. Main menu > Game modes holds the mode choice and each mode's settings,
and the status screen shows which one is running ("Chase: zig-zag").

### Engagement: which games your cat likes

Engagement measures the cat, not the dot. It is how fast the cat moves, with
movement toward the dot counting double. A cat closing on the dot at 1.5
body lengths a second scores 1.0. The toy tracks engagement separately for
circling, stare & dart and zig-zag, and shows it in each game's summary and
in the history.

In Auto, the next mode leans toward the ones your cat engages with most
(Favour engaging, 50 %). The lean is mild on purpose. If stare & dart scores
twice what zig-zag does, it is picked about 58 % of the time instead of
50 %. A mode with under 5 s of play counts as average, so every mode keeps
getting tried. The averages cover roughly the last five minutes of each mode
and start from the saved history, so the toy remembers across restarts.

### Speed

Settings > Motion > Avg speed is an average, not a fixed speed. Every 0.4 to
1.5 s the toy draws a new speed around it, from slow creeps to fast bursts,
and eases into it. Speed variation (40 %) sets how wide the spread is, and 0
gives a steady speed. Dodges are always at least 1.4 times the average.
Speeds are measured in real time, so the toy plays the same on a fast or a
slow board.

### Ending with a catch

A game doesn't stop with the dot vanishing mid-chase. When the game's time
is up, the dot slows to a creep and settles on the floor beside the cat's
paws or in front of it, on the side nearest the dot and never above the cat.
It stays just outside the keep-out zone, then holds still with a small
twitch every 1.6 s.

- If the cat moves onto it, the laser goes off at once. The cat caught it,
  and the game ends "Caught the dot".
- If the cat doesn't go for it within 8 s (Catch wait), the laser goes off
  anyway and the game ends "Time's up".
- If time runs out while there's no cat to chase (luring, cooling down), the
  game just ends, "Time's up".

The dot still never goes onto the cat. The catch is the cat moving onto a dot
that stays put.

## Play time: rests, a daily limit and play hours

Settings > Play time decides how long the toy plays and when. The aim is a
few short games a day that each end with a win, rather than one long chase
every time the cat walks past.

| Setting | Default | What it does |
|---|---|---|
| Game length | 10 min | After this much play, the game ends with a catch. "No limit" turns this off. |
| Catch wait | 8 s | How long the dot holds still by the cat, waiting for the pounce. |
| Rest between games | 20 min | After a game ends that way, no new game starts for this long, even with the cat in view. |
| Daily limit | No limit | The most play per day. When it is used up, the game ends with a catch and the toy rests until midnight. |
| Play hours | Any time | Or Set hours: play only between Start at (8:00) and Stop at (22:00). A Stop at earlier than Start at runs past midnight. A game still running at Stop at ends with a catch. |

While the toy rests, the status screen says why and until when ("Resting
until 14:20", "Done for today", "Plays from 8:00"). The laser stays off and
the motors centre, but aiming by hand still works. Today's play and the
current rest are worked out from the game history when the app starts, so a
restart doesn't reset them. They use the board's clock, so the board needs
the right time.

## Safety: keeping the laser off cats and people

Every cat and person the camera sees, plus a margin around them (24 px), is
a **keep-out zone**. Every target the toy picks, whether from a game, from
luring or from your finger, passes through a planner before the motors move.

- A target inside a zone moves to the nearest point outside it. If several
  zones overlap (a person moving their arms), it moves out past all of them.
- If the straight path to the target crosses a zone, the dot goes around it,
  corner to corner, by the shortest way.
- If a cat or person moves onto the dot, the laser switches off at once. The
  dot then leaves the zone on the side that leads to its target, never
  across the cat or person, and aims a little past the edge so a following
  cat doesn't keep it inside.
- Detours stay within the motors' reach, so the dot isn't sent somewhere it
  can't go.
- People are remembered for a second after they were last seen, so a moving
  arm or a swaying person doesn't open a gap.

When the laser can be on at all:

- Only while playing or luring, with play switched on, inside play time, with
  a cat or person in the room, and with the camera working. Or while someone
  is aiming by hand and the recogniser is up to date.
- Never while waiting, cooling down, sleeping or resting.
- If the camera stops delivering frames for 2 s, a **deadman** switch centres
  the motors, cuts their power and turns the laser off until the frames come
  back. With no camera at all, it stays that way. If a camera that was
  working hangs for good, the toy shuts down cleanly and starts again by
  itself, which usually brings it back.

There is one limit. The camera and the recogniser see a cat or person a
frame or two late. A cat pouncing faster than the dot can move, or someone
stepping straight into the beam, can be lit for those frames before the
laser switches off.

## Knowing where the dot is

When the camera can see the dot, the toy uses that position directly. When it
can't (the laser is off, or the dot is hidden behind something), the toy
estimates the position from the motor angles. It learns how far the dot
moves per degree from earlier sightings, and starts from the Hardware check
calibration. The motors always step toward the target until the dot the
camera sees sits on it, so small errors in mounting or calibration correct
themselves while the toy plays.

Laser brightness below 100 % switches the laser on and off quickly, so the
dot blinks rather than dims.

## Aiming by hand

On the live view, put a finger on the picture. The dot goes there and follows
as you drag. After you lift your finger it stays put for 3 s (Touch hold; a
ring around the crosshair counts down), then the toy goes back to playing on
its own. Leaving the live view hands control back at once.

- Aiming works whatever the toy is doing, even with play off or while it
  rests. Only a lost camera stops it. If the recogniser stops reporting who
  is in view, the laser stays off ("Laser off: can't see who's there")
  until it is back, since the dot can't be kept off anyone it can't see.
- The keep-out rules still apply. Aim at a cat or person and the dot stops at
  the nearest spot outside their zone (the crosshair turns yellow and reads
  "Keeping off cat/person").
- Time spent aiming during a game shows as "By hand" in that game's mode mix.

## The screen and the knob

The screen is a 4.0" touchscreen of 480 x 320 pixels. It works by touch and
by the knob.

- **Status screen.** What the toy is doing now ("Chase: stare & dart", "Bait:
  luring the cat", "Resting until 14:20"), which game mode is set, cats and
  people in view, whether the laser is on, and a small live picture. During
  a game it shows the play time out of the game length, plus the catches and
  pounces so far. Between games it shows the last game.
- **Live view.** The camera picture with boxes around cats and people, the
  dot and its target. Touch it to aim.
- **Menus.** Every menu row has a line of help at the bottom saying what it
  does, and the value editor shows the setting's description.
- **Game summary.** When a game ends, its summary shows for 2 minutes. Any
  touch or knob input closes it. If you're in a menu or aiming at the time,
  it waits until you're done.

The knob works the way a Prusa 3D printer's does.

| On | Turn | Click | Long press |
|---|---|---|---|
| Status screen | Show the live view | Open the menu | |
| Menus | Move | Open, edit or toggle | Back |
| Value editor | Change the value (applied live) | Save | Cancel |

Every submenu starts with `< Back`, and menus return to the status screen
after 30 s without input. By touch, tap a row to open it and tap the title
bar to go back. The value editor has `-`, `OK` and `+` buttons.

**Main menu**

| Row | What it's for |
|---|---|
| Status screen, Live view | The two main pages |
| Game modes | Auto or a fixed mode, and each mode's settings |
| Play | Auto (play when a cat comes) or Off |
| Laser brightness | Quick access to the brightness |
| Game history | Today's total and the last 100 games |
| Settings | Everything else (below) |
| Hardware check | Tests and fixes for bringing up a new toy |
| Info | Where the settings and history are kept, the servo timing and the camera |
| Record a clip | Records a short clip for tuning the dot finder |

## Settings

Settings are saved the moment you change them, and stay across restarts. The
three marked `*` in the menus (analog servos, knob direction and long-press
time) take effect after a restart.

| Group | What it covers |
|---|---|
| Laser | Brightness, how long the dot holds after you lift your finger, and the keep-out margin |
| Motion | Average speed and its variation, how firmly the motors correct toward the target, how far they may turn, how fast they look around while waking, analog or digital servos* |
| Play time | Game length, catch wait, rests, daily limit, play hours |
| Timing | How long it lures, waits in an empty room, and cools down, how quickly it wakes, and the camera deadman |
| Detection | How many sightings make a cat or person present or gone, and how often it looks while waiting |
| Dot finder | What counts as the laser dot: colour depth, brightness, hue range, size, roundness and redness |
| Bait | The speed and size of the luring loops |
| Knob | Reverse direction*, long-press time* |
| Screen | Menu timeout, how long the game summary stays up |
| Clips | Clip length and how many clips to keep |
| Restore defaults | Puts every setting back, except the Hardware check fixes and calibration |

## Game stats and history

For each game the toy records:

| Stat | Meaning |
|---|---|
| Play time | Time spent playing, with cool-downs left out |
| Catches | Times the cat got onto the dot. Mid-game the laser switches off and the dot escapes. The game's final catch counts too. |
| Pounces | Bursts of fast cat movement (over 2.5 body lengths a second) |
| Cat active | The share of the time the cat was moving rather than sitting or watching |
| Engagement | How much the cat moved, with movement toward the dot counting double, overall and per mode |
| Laser on | Time the laser was on |
| Mode mix | Time in each mode: circling, stare & dart, zig-zag, pause, dodge, bait, waiting, by hand |
| Ended | Cat left, caught the dot, time's up, play turned off, camera lost, stopped |

Main menu > Game history shows today's total and the last 100 games, newest
first. Open one to see its summary, and turn the knob there to step through
older and newer games. "Clear history" asks before it deletes anything. The
history is a plain spreadsheet file (CSV) on the toy.

## Hardware check

Main menu > Hardware check is for the first power-up of a new toy, and for
after you rebuild one. While it's open the toy stops playing and holds still,
and each test drives the motors and laser itself. As in play, the laser
never lights a cat or person: it only comes on while neither is in view of
the camera, and a red bar shows while it waits. So keep the cat out of the
room while you run the tests.

| Test | What it does |
|---|---|
| Screen | Colour bars named for their colours. If they don't match, or the writing is upside down, turn the knob until it's right and click to save. The fix applies to touches too, so taps still land on what they show. |
| Knob | Counts turns each way and clicks. A marker should follow the knob. Holding the knob leaves the test, which also tests the long press. |
| Servos | Turn the knob to move pan, click for tilt, click again to sweep both. Touching the square points both at once. Laser off. |
| Laser & camera | Shows the camera's picture. Click turns the laser on and off, and turning the knob pans. Shows how often the camera sees the dot with the laser on, and how often it "sees" one with the laser off. |
| Calibrate aim | Lights the dot at 9 spots and finds each one with the camera, after checking that nothing red shows with the laser off. From where the spots land it works out whether each motor turns the right way, whether the two are plugged into each other's sockets, and how far the dot moves per degree. Click saves. |
| Touch | Tap 5 crosses. If the taps land off the crosses, or line up better with the panel turned or mirrored, the test works out a fix and click applies it; tap again to check. |

Below the tests are the fixes they set, which you can also change by hand:
Reverse pan, Reverse tilt, Swap pan & tilt, Screen fix, Touch orientation,
Camera picture and Reverse knob. Calibrate aim fixes reversed or swapped
motors, so you never need to rewire them. Camera picture is the one to set
by eye: if the camera is mounted upside down, or looks out through a
mirror, pick Turned 180, Mirror L-R or Mirror U-D so its picture shows the
room the right way round, then run Calibrate aim again.

The toy doesn't need its camera to start, which helps while building it.
Without one the screen says **No camera** and the laser stays off, but the
menus work, and so do the Screen, Knob, Servos and Touch tests: the Servos
test is the way to centre and check the motors before the camera is in.
The toy picks the camera up by itself once it's plugged in (the Radxa
Camera 4K on the board's camera socket, or a USB camera).

## Clips: tuning the dot finder on your own floor

The dot finder's defaults were chosen on the simulator's drawn dot. A real
laser on a real floor, or a red toy lying in the room, may need different
settings. Clips let you tune them on footage from your own room.

1. **Record.** Set Laser brightness to 100 % first (a dimmer laser blinks).
   Main menu > Record a clip goes back to the status screen and records while
   the toy plays as usual, for 60 s. A red `REC` chip shows,
   and the same menu row stops it early. Running Hardware check > Calibrate
   aim while recording gives the best footage, because the laser goes on and
   off at known spots.
2. **Replay on a PC.** Copy the clip folder over and open it in the
   simulator. The clip plays through the real toy logic, using the cats and
   people the toy saw while recording. A bar shows how well the current Dot
   finder settings do: how often they find the dot while the laser was on,
   and how often they "find" one while it was off. Change the settings and
   the count starts again.
3. **Or let it search.** The simulator can try the Dot finder settings one
   at a time and keep the best. It clears look-alikes first while still
   finding the real dot, so it never "fixes" false dots by losing the real
   one.

Clips stay on the toy. They are only recorded when you start one from the
menu, they include whoever is in view, and only the newest 5 are kept.

## Desktop simulator

Everything except the hardware drivers also runs on a PC, against a
simulated room. The room has a cartoon cat that wanders, chases the dot when
it's close, pounces, pins the dot under its paws and gets bored. A person
can be added, and the laser dot is drawn where the virtual motors point. The
real moods, game modes, safety planner, dot finder, menus and statistics run
unchanged. Only the camera, the NPU and the motors are swapped out.

- **Window.** The camera view and the toy's screen side by side. Keys (or
  the mouse wheel) stand in for the knob, and the mouse is the finger. You can make the cat leave or
  the person come in, drag the cat around, and click the camera view to aim
  the laser.
- **Windows.** A ready-to-run `gatoino-sim.exe`; see
  [windows/README.md](windows/README.md).
- **Browser.** The same simulator compiled to WebAssembly, with on-screen
  knob and room buttons. The toy's screen sits in a low-poly model of the
  toy itself, made from its case, whose knob turns and presses and whose
  reset button restarts it. It has every menu and setting except Record a
  clip.
- **Checks.** Scripted runs without a window play a game, walk the menus and
  run every Hardware check test on a deliberately miswired rig. They print a
  summary that includes how many frames the lit dot touched the cat or a
  person.
- **Clips.** The simulator can record its own clips, and replays clips
  recorded on the toy (above).

How to start it is in [Getting started](docs/GETTING_STARTED.md#try-it-on-a-pc-first),
and every flag is in the [developer guide](docs/DEVELOPING.md#desktop-simulator).

## Limits

- The dot finder's defaults come from the simulator. Tune them on a clip
  from your room.
- Brightness below 100 % blinks rather than dims.
- The camera sees cats and people a frame or two late (see Safety).
- Replaying a clip on a PC uses the cats and people the toy found while
  recording. The PC can't run the recogniser again.
- The thresholds for pounces and cat activity are first guesses and should
  be tuned on real footage.
