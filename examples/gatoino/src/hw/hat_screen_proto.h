#ifndef GATOINO_HW_HAT_SCREEN_PROTO_H_
#define GATOINO_HW_HAT_SCREEN_PROTO_H_

/*
 * The hat's 4.0" screen without the hardware: what the ST7796S display
 * controller and the XPT2046 touch controller are sent, and how their
 * answers are read. hat_screen.cpp moves these bytes over SPI; keeping the
 * protocol here lets tests/hat_screen_test.cpp check it on a PC.
 */

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include <opencv2/core.hpp>

#include "ui/input.h"

static const int kHatScreenWidth = 480;
static const int kHatScreenHeight = 320;

// Where the display controller's bytes go. command() sends one byte with
// D/C low; data() sends bytes with D/C high.
class LcdBus {
public:
    virtual ~LcdBus() {}
    virtual void command(uint8_t cmd) = 0;
    virtual void data(const uint8_t *bytes, size_t count) = 0;
    virtual void sleep_ms(int ms) = 0;
};

// Wakes the ST7796S after a hardware reset and sets it up for 480 x 320
// landscape, 16-bit colour (RGB565). Ends with the display on.
void st7796_init(LcdBus *bus);

// Sets the drawing window to columns x0..x1 and rows y0..y1 (inclusive) and
// starts a memory write: the following data() bytes fill it row by row,
// two bytes a pixel, and wrap to its first pixel when it is full.
void st7796_window(LcdBus *bus, int x0, int y0, int x1, int y1);

// A 480 x 320 BGR picture as the display wants it: RGB565, high byte first.
void rgb565_from_bgr(const cv::Mat &bgr, std::vector<uint8_t> *out);

// Rows y0 .. y1-1 that changed.
struct RowSpan {
    int y0;
    int y1;
};

// The rows that differ between two RGB565 frames of width x height, as
// spans. Spans closer than merge_gap rows are joined: a few unchanged rows
// cost less to resend than a new window. prev == NULL: the whole frame.
std::vector<RowSpan> dirty_rows(const uint8_t *prev, const uint8_t *next, int width, int height, int merge_gap);

// Sends pictures to the display and remembers what the panel shows.
//
// The display and the touch controller share the SPI bus, and the display
// is selected on every transfer, touch reads included (hat_screen.cpp), so
// it hears the touch bytes too. park() makes that harmless: it sets the
// window to one pixel (the bottom-right corner) and leaves a memory write
// open, so stray bytes can only repaint that pixel; repaint_parked() puts it
// back. Touch reads are whole pixels long (xpt2046_request), so no pixel is
// left half written.
class LcdFramer {
public:
    explicit LcdFramer(LcdBus *bus);

    // Paints the whole panel black (after st7796_init) and parks.
    void clear();
    // Sends the rows of a 480 x 320 BGR picture that changed, kBandRows at a
    // time. between_bands(user) runs after each band: the place for touch
    // reads during a long picture (park() first). Parks at the end.
    void send(const cv::Mat &bgr, void (*between_bands)(void *), void *user);
    void park();
    // After the display heard bytes meant for the touch controller.
    void repaint_parked();
    bool parked() const { return parked_; }
    const std::vector<uint8_t> &shown() const { return shown_; }

    static const int kBandRows = 24;
    static const int kMergeGap = 6;   // see dirty_rows()

private:
    LcdBus *bus_;
    std::vector<uint8_t> shown_;      // what the panel shows, RGB565
    std::vector<uint8_t> next_;
    bool parked_;
};

// ---- XPT2046 touch controller

// One reading: the median of several samples per axis, in the controller's
// 12-bit units, and the pressure measurement z1 (0 when not touched).
struct TouchSample {
    int x;
    int y;
    int z1;
    int spread;   // largest gap between the middle samples of an axis; big = noisy
};

// Bytes to send, with the touch chip selected, for one reading of `samples`
// samples per axis. Each conversion is 4 bytes (command, two result bytes,
// one spare), so the total stays even: the display, which shares the bus
// (see hat_screen.cpp), only ever receives whole pixels.
std::vector<uint8_t> xpt2046_request(int samples);

// Reads what came back for xpt2046_request(samples). The first sample of
// each axis is dropped (the plates are still settling). False if rx is short.
bool xpt2046_decode(const uint8_t *rx, size_t count, int samples, TouchSample *out);

// Raw touch range: what the controller reads at the screen's edges.
struct TouchRange {
    int x_min;
    int x_max;
    int y_min;
    int y_max;
};

// A raw reading in screen pixels: raw x across the width, raw y down the
// height, clamped to the screen. How the panel is turned, and a fine
// correction, are applied by the UI (Hardware check > Touch).
cv::Point touch_raw_to_screen(int raw_x, int raw_y, const TouchRange &range, int width, int height);

// Turns per-poll touch readings into TOUCH_DOWN / MOVE / UP events.
// A press needs two pressed polls in a row and a release two released polls,
// so a single glitch makes no event; small wobbles of a still finger are
// smoothed out.
class TouchTracker {
public:
    TouchTracker();
    // pressed: a finger is on the panel this poll; p: where (screen pixels),
    // ignored when not pressed. Appends events to out.
    void feed(bool pressed, const cv::Point &p, std::vector<InputEvent> *out);
    bool down() const { return down_; }

private:
    bool down_;
    int pressed_polls_;
    int released_polls_;
    cv::Point2f pos_;          // smoothed
    cv::Point last_sent_;
};

#endif
