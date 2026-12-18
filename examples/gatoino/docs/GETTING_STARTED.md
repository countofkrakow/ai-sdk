# Getting started with Gatoino

There are two ways in. You can try the simulator on a PC in a few minutes,
with no hardware. Or you can set up the real toy, which takes about an hour
the first time. What the toy does once it's running is described in the
[README](../README.md).

- [Try it on a PC first](#try-it-on-a-pc-first)
- [Set up the toy](#set-up-the-toy)
- [Troubleshooting](#troubleshooting)

## Try it on a PC first

### Windows

1. Open the [gatoino sim (Windows)](https://github.com/countofkrakow/ai-sdk/actions/workflows/gatoino-sim-windows.yml)
   workflow, open its newest green run and download `gatoino-sim-windows`
   under **Artifacts** (you need to be signed in to GitHub). Tagged releases
   also have it on the [Releases page](https://github.com/countofkrakow/ai-sdk/releases).
2. Unzip it anywhere and double-click `gatoino-sim.exe`. Nothing needs
   installing.
3. The first time, Windows may say "Windows protected your PC" because the
   .exe isn't signed. Click **More info**, then **Run anyway**.

To build it yourself with Visual Studio, see [windows/README.md](../windows/README.md).

### Linux (or WSL on Windows)

```sh
sudo apt install g++ make pkg-config libopencv-dev git
git clone https://github.com/countofkrakow/ai-sdk.git
cd ai-sdk/examples/gatoino
make sim
./gatoino-sim
```

### What to try

The window shows the room's camera on the left and the toy's screen on the
right. Wait a few seconds and the toy wakes up and starts chasing the cartoon
cat. The screen says which game it's playing.

| Key / mouse | Does |
|---|---|
| `a` / `d` or the arrow keys | Turn the knob |
| Enter or space | Click the knob |
| Esc, `b` or Backspace | Long press (back) |
| `c` | The cat leaves or comes back |
| `p` | A person leaves or comes in |
| Drag the cat | Move it by hand |
| Click the camera view | Aim the laser |
| Click the toy's screen | Touch |
| Mouse wheel over the toy's screen | Turn the knob |
| `x` | The camera stalls or recovers |
| `q` | Quit |

Some things to try:

- Press Enter to open the menu, go to **Game modes** and fix the toy to one
  mode.
- Press `p` and watch the dot steer around the person.
- Drag the cat onto the dot.
- Set **Settings > Play time > Game length** to 0.5 minutes to see a game
  end with a catch.
- Open **Game history** after a game.
- Open **Hardware check** and run its tests, as on a new toy.

Settings and history are kept between runs, in `gatoino-sim.conf` and
`gatoino-sim-history.csv` in the current folder (on Windows, in
`%APPDATA%\Gatoino`).

## Set up the toy

### What you need

- A Radxa Cubie A7Z (Allwinner A733, with the NPU) running Radxa's Debian
  image.
- The Gatoino v4 hat. It carries the PCA9685 servo driver, the switches for
  the laser and the servo power, the EC11 knob and the 4.0" touchscreen
  (480 x 320).
- Two servos, one for pan and one for tilt. Digital servos are the default,
  and analog ones work too.
- A laser module, a USB camera, and a power supply for the servos.

Mount the camera and the laser close together, both looking at the same
patch of floor. The dot has to land inside the camera's picture for the toy
to see it.

### 1. Prepare the board

Turn on the servo driver's I2C bus and the screen's SPI bus. Run
`sudo rsetup`, go to Overlays, enable **TWI7** (header pins 3 and 5) and
**Enable spidev on SPI1** (header pins 19, 21, 23 and 24), and reboot. Then
check that the servo driver answers and the screen's bus is there:

```sh
sudo apt install i2c-tools
sudo i2cdetect -y 7        # should show 40
ls /dev/spidev1.0          # should exist
```

Check which Debian the board runs (Radxa's Cubie A7Z images are Debian 11
"bullseye" or Debian 13 "trixie"):

```sh
grep VERSION_CODENAME /etc/os-release
```

### 2. Install the app

**The easy way: the ready-made package.** Open the
[gatoino toy (arm64 package)](https://github.com/countofkrakow/ai-sdk/actions/workflows/gatoino-toy-arm64.yml)
workflow, open its newest green run and download the artifact for your
Debian (`gatoino-arm64-bullseye` or `gatoino-arm64-trixie`; you need to be
signed in to GitHub). Unzip it, copy the `.deb` to the board and install it:

```sh
sudo apt install ./gatoino_*_arm64.deb
```

apt fetches what it needs (OpenCV and so on). The package installs `gatoino`
in `/usr/bin`, the recogniser model in `/etc/npu/gatoino/model/`, and a
service that starts the toy at every boot (from the next boot on, so nothing
moves while you finish setting up). To update later, install a newer `.deb`
the same way.

**Or build it on the board.** Install the build tools and libraries:

```sh
sudo apt install build-essential git cmake pkg-config libopencv-dev libjpeg-dev
```

The app also needs [c-periphery](https://github.com/vsergeev/c-periphery) for
the GPIO pins and I2C. Debian doesn't package it, so build it from source. If
the board already built the old yolov5 laser demo, it's already there.

```sh
git clone https://github.com/vsergeev/c-periphery.git
cd c-periphery
make periphery.a
sudo install -d /usr/local/include/periphery
sudo install -m 0644 src/*.h /usr/local/include/periphery/
sudo install -m 0644 periphery.a /usr/local/lib/libperiphery.a
cd ..
```

Then build and install the app, and the service that starts it at boot:

```sh
git clone https://github.com/countofkrakow/ai-sdk.git
cd ai-sdk/examples/gatoino
make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/
sudo make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/ install
sudo make install-service
```

- Keep `AI_SDK_PLATFORM=a733` in both `make` commands. It picks the NPU
  libraries that match the board.
- Leave the `ai-sdk` folder where it is. The app loads the NPU libraries
  from it. (The package doesn't need it.)
- `make AI_SDK_PLATFORM=a733 INSTALL_PREFIX=/ STAGING_DIR=/ deb` makes the
  same `.deb` as the download, for other boards on the same Debian.

### 3. Test the motors and the screen

```sh
sudo gatoino /etc/npu/gatoino/model/yolov5.nb --test
```

The laser should trace three smooth circles and the app then exits. The log
ends with `Servo test mode complete.` For analog servos, add `--analog` here
and every time you start the app.

```sh
sudo gatoino /etc/npu/gatoino/model/yolov5.nb --screen-test
```

The screen should light up with four bars named Red, Green, Blue and White,
and an orange corner at the top left. Touch it: a cross follows your finger
and each touch is printed. Ctrl-C ends the test. Don't worry if the colours
are wrong, the picture is upside down or the cross is off your finger; the
hardware check (step 5) fixes all three.

### 4. Start it

```sh
sudo systemctl start gatoino
```

The toy's screen shows the status page, and from now on the toy starts by
itself whenever the board boots. `sudo systemctl stop gatoino` stops it
(laser off, servos powered down), and `journalctl -u gatoino -f` shows its
log. If the camera isn't `/dev/video0`, or the servos are analog, put that in
`/etc/default/gatoino` (for example `GATOINO_ARGS="/dev/video2 --analog"`)
and `sudo systemctl restart gatoino`.

To run it in a terminal instead, for example to watch its log as it goes,
stop the service first (only one copy can drive the hat at a time):

```sh
sudo systemctl stop gatoino
sudo gatoino /etc/npu/gatoino/model/yolov5.nb
```

Ctrl-C quits, and the laser goes off. The same goes for `--test` and
`--screen-test` once the service is running.

To watch the camera too, run it from a terminal on the board's desktop
with `sudo -E gatoino ...` (or over `ssh -X`). Two windows then open as
well: **Gatoino** is the camera view, with boxes around cats and people, and
**Gatoino screen** is a copy of the toy's screen, where a mouse click acts as
a touch. `q` or Esc in a window quits too.

### 5. Run the hardware check (once)

Keep the cat out of the room for these tests. The laser tests hold the
laser off while a cat or person is in the camera's view (a red bar says so),
so they can't finish with the cat watching.

Click the knob to open the menu, then open **Hardware check** and run the
tests in this order:

1. **Screen.** Five bars named Red, Green, Blue, White and Black. If they
   don't match their names, or the writing is upside down, turn the knob
   until both are right, and click to save.
2. **Knob.** Turn both ways and click. The marker should follow the knob. If
   it goes the wrong way, switch on **Reverse knob** further down the list.
   Hold the knob to leave.
3. **Servos.** Turning should move the dot left and right, and a click
   switches to up and down. Don't worry if a direction is wrong; the next
   steps fix it.
4. **Laser & camera.** Click to turn the laser on. The screen shows how
   often the camera finds the dot. It should be close to 100 % with the
   laser on and close to 0 % with it off.
5. **Calibrate aim.** Make sure no cat or person is in the camera's view,
   and clear away anything red. The dot visits
   9 spots, and the toy works out which way each motor turns, whether
   they're swapped, and how far the dot moves per degree. Click to save.
6. **Touch.** Tap the 5 crosses, dead centre, with a fingernail. If the
   taps land off the crosses, or the screen is mounted turned, the test
   offers a fix: click to apply it, then tap the crosses again to check.

Everything is saved, so this only needs doing again if you rebuild the toy.

### 6. Let it play

Go back to the status screen and let the cat in. The toy plays on its own:
it wakes up when the cat appears, plays games of 10 minutes that each end
with a catch, and rests 20 minutes between games. Things you may want to
change:

- **Settings > Play time.** Game length, rest, a daily limit, or play hours
  (for example 8:00 to 22:00 only).
- **Main menu > Game modes.** Fix the toy to one game, or switch a game off.
- **Main menu > Laser brightness.**
- Setting **Play** in the main menu to Off stops it playing. Aiming by hand
  on the live view still works.

After each game the summary comes up. **Game history** shows which games
your cat likes most.

### 7. If the toy can't find the dot reliably

Red objects in the room, or a floor that reflects the laser oddly, can
confuse the dot finder. Record a clip on the toy and tune the Dot finder on a
PC:

1. On the toy, set **Laser brightness** to 100 % (a dimmer laser blinks,
   which spoils the clip), go to Main menu > **Record a clip**, then run
   Hardware check > Calibrate aim while it records.
2. Copy the clip to the PC:
   `scp -r <toy>:/var/lib/gatoino/clips/clip-<date>-<time> .`
3. Copy the toy's settings as well, and let the simulator search for better
   Dot finder values:
   ```sh
   scp <toy>:/etc/gatoino/settings.conf toy.conf
   ./gatoino-sim --replay clip-<date>-<time> --tune-dot --config toy.conf
   ```
4. Type the printed values into Settings > Dot finder on the toy, or copy
   `toy.conf` back to `/etc/gatoino/settings.conf` and restart the app
   (`sudo systemctl restart gatoino`).

### Where the toy keeps things

| What | Where |
|---|---|
| Settings | `/etc/gatoino/settings.conf` |
| Game history | `/var/lib/gatoino/history.csv` |
| Clips | `/var/lib/gatoino/clips/` |

## Troubleshooting

| Problem | What to do |
|---|---|
| `error while loading shared libraries: libNBGlinker.so` (or `libVIPhal.so`) | With a build of your own: rebuild with `make clean`, then the `make` line from step 2, keeping `AI_SDK_PLATFORM=a733`, and check the `ai-sdk` folder hasn't been moved. Or install the package instead. |
| The toy doesn't start at boot | `systemctl status gatoino` and `journalctl -u gatoino -b` say why. It retries every 10 s, so a camera plugged in late is picked up. |
| `Servo init failed`, `can't open ... line`, or "busy" when running a test by hand | The service is already running the toy. `sudo systemctl stop gatoino` first. |
| apt says the package needs libraries it can't find | The `.deb` is for the other Debian release. Download the one named after yours (step 1). |
| On Debian 11, apt fails with `404  Not Found` for `debian-security` files | Debian 11's support ended in August 2026 and its security updates moved to archive.debian.org. Run `sudo sed -i 's#deb.debian.org/debian-security#archive.debian.org/debian-security#' /etc/apt/sources.list`, then `sudo apt update` and install again. A Radxa image on Debian 13 avoids this. |
| `Servo init failed` at startup | The servo driver didn't answer. Check that TWI7 is enabled and that `sudo i2cdetect -y 7` shows `40`. |
| Servos click or buzz but don't move | Usually power. Check for a shared ground between the board, the hat and the servo supply, and measure the voltage at the servo plug while it moves. |
| The dot moves the wrong way, or the axes are swapped | Run Hardware check > Calibrate aim. |
| `Screen: can't open /dev/spidev1.0` | Enable **Enable spidev on SPI1** in `sudo rsetup` > Overlays and reboot. |
| The screen stays dark or white | Run the screen test (step 3) and read its `Screen:` lines: each pin is listed with the GPIO line it opened. Compare them with `sudo gpioinfo` (from `sudo apt install gpiod`), and check the hat's screen socket. If the picture shows noise, lower the screen's SPI clock (`lcd_spi_hz` in `src/config.cpp`). |
| Wrong colours, or the picture is upside down | Hardware check > Screen. |
| Touches land off where you tap | Hardware check > Touch. |
| No windows open on the desktop | Start the app from a terminal on the board's desktop, and keep the `-E` in `sudo -E`. The toy works without them. |
| The laser never comes on | The status screen says why. It could be Play is off, Resting, Outside play hours, Done for today, or Waiting for a cat. Also check Laser brightness isn't 0 %. |
| The knob does nothing or skips | Run Hardware check > Knob. A log line `Encoder: ... with pull-up failed` means the knob pins' pull-ups couldn't be set, and the hat has none of its own. That needs Linux 5.10 or newer and a recent c-periphery (rebuild it from the latest source). |
| Laser & camera finds a dot with the laser off | Something red is in view. Move it, or tune the Dot finder (step 7). |
| A setting made things worse | Change it back, or use Settings > Restore defaults. Restoring keeps the Hardware check fixes and calibration. |

More detail on the build, the command-line flags and the wiring is in the
[developer guide](DEVELOPING.md).
