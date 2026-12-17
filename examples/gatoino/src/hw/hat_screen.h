#ifndef GATOINO_HW_HAT_SCREEN_H_
#define GATOINO_HW_HAT_SCREEN_H_

/*
 * The v4 hat's 4.0" touchscreen: a 480 x 320 ST7796S display and an XPT2046
 * resistive touch controller sharing SPI1. Runs from user space through
 * spidev and GPIO lines, so it needs no kernel display driver; enable SPI1
 * with rsetup (Overlays > "Enable spidev on SPI1").
 *
 * A thread of its own owns the bus: it sends each new picture (only the rows
 * that changed) and reads the touch controller about 100 times a second, so
 * the control loop never waits for the screen.
 */

#include <signal.h>

#include <opencv2/core.hpp>

#include "config.h"
#include "hw/hat_screen_proto.h"
#include "ui/input.h"

class HatScreen {
public:
    HatScreen();
    ~HatScreen();

    // Opens the SPI device and pins, resets the display, lights the
    // backlight and starts the thread. False (with the reason printed) when
    // the screen can't be reached.
    bool open(const HardwareConfig *hw);
    void close();
    bool is_open() const;

    // Queues a 480 x 320 BGR picture and returns at once; if the thread is
    // still sending an older one, the newest queued picture is sent next.
    void show(const cv::Mat &bgr);

    // The next touch event, in screen pixels as the panel reports them (the
    // UI turns and corrects them; see Hardware check > Touch).
    bool poll_touch(InputEvent *event);

    // The latest touch reading while a finger is down; false when none.
    bool last_reading(TouchSample *raw, cv::Point *screen) const;

private:
    struct Impl;
    Impl *impl_;

    HatScreen(const HatScreen &);
    HatScreen &operator=(const HatScreen &);
};

// gatoino --screen-test: colour bars and a cross that follows the finger on
// the hat's screen, with each touch printed, until Ctrl+C (stop set).
int hat_screen_test(const HardwareConfig *hw, volatile sig_atomic_t *stop);

#endif
