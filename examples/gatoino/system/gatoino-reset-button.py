#!/usr/bin/env python3
"""Gatoino reset button (SW1 on the v5 hat, A7Z header pin 35 / PB6).

The Cubie A7Z has no reset or power button of its own, so the hat's button
does it in software, like the reset button under the knob on a Prusa MK4:

  press and let go          -> reboot
  hold for 4 seconds        -> power off (unplug and replug USB-C to start again)

Presses shorter than 0.15 s are ignored, so a bump or a paw brushing past
does nothing. The switch pulls the line to ground; the SoC's internal pull-up
holds it high otherwise, so the hat needs no resistor.

Works with libgpiod's Python bindings, version 1 (python3-libgpiod on Debian
and Ubuntu) or version 2 (pip install gpiod). Run it as root, from the
systemd unit next to it.
"""

import argparse
import logging
import subprocess
import sys
import time

POLL_S = 0.02
MIN_PRESS_S = 0.15
HOLD_OFF_S = 4.0


def open_line(chip, line):
    """Return a function that reads True while the button is pressed."""
    import gpiod

    if hasattr(gpiod, "request_lines"):  # libgpiod 2.x
        from gpiod.line import Bias, Direction, Value

        req = gpiod.request_lines(
            chip,
            consumer="gatoino-reset",
            config={line: gpiod.LineSettings(direction=Direction.INPUT, bias=Bias.PULL_UP)},
        )
        return lambda: req.get_value(line) == Value.INACTIVE

    # libgpiod 1.x
    c = gpiod.Chip(chip)
    ln = c.get_line(line)
    flags = getattr(gpiod, "LINE_REQ_FLAG_BIAS_PULL_UP", 0)
    if not flags:
        logging.warning("libgpiod < 1.5: cannot ask for the pull-up; the line may float")
    ln.request(consumer="gatoino-reset", type=gpiod.LINE_REQ_DIR_IN, flags=flags)
    return lambda: ln.get_value() == 0


def watch(pressed, act, clock=time.monotonic, sleep=time.sleep, stop=lambda: False):
    """Poll the button and call act("reboot") or act("poweroff")."""
    down_at = None
    while not stop():
        now = clock()
        if pressed():
            if down_at is None:
                down_at = now
            elif now - down_at >= HOLD_OFF_S:
                act("poweroff")
                down_at = None
                while pressed() and not stop():   # wait for release so it fires once
                    sleep(POLL_S)
        elif down_at is not None:
            if now - down_at >= MIN_PRESS_S:
                act("reboot")
            down_at = None
        sleep(POLL_S)


def systemctl(action):
    logging.info("reset button: %s", action)
    subprocess.run(["systemctl", action], check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chip", default="/dev/gpiochip0")
    ap.add_argument("--line", type=int, default=38, help="PB6 = 32 + 6 (default 38)")
    ap.add_argument("--dry-run", action="store_true", help="log the action instead of doing it")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        pressed = open_line(args.chip, args.line)
    except Exception as e:  # missing bindings, wrong chip or line in use
        logging.error("cannot open %s line %d: %s", args.chip, args.line, e)
        return 1
    logging.info("watching %s line %d", args.chip, args.line)
    act = (lambda a: logging.info("would run: systemctl %s", a)) if args.dry_run else systemctl
    watch(pressed, act)
    return 0


if __name__ == "__main__":
    sys.exit(main())
