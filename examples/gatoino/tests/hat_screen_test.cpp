/*
 * Checks the hat screen's protocol code (src/hw/hat_screen_proto.cpp) on a
 * PC, against a pretend ST7796S that keeps its own picture: `make
 * hat-screen-test`. Prints one line per check and exits non-zero on a failure.
 */

#include <stdio.h>
#include <string.h>

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "hw/hat_screen_proto.h"

namespace {

int g_failures = 0;

void check(bool ok, const char *what) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) g_failures++;
}

// An ST7796S as far as drawing goes: column and row windows, memory writes
// that wrap inside the window, two bytes a pixel. Logs every command.
class PretendPanel : public LcdBus {
public:
    PretendPanel() : memory_(kHatScreenWidth * kHatScreenHeight, 0xFFFF), cmd_(0), half_(-1),
                     x0_(0), x1_(kHatScreenWidth - 1), y0_(0), y1_(kHatScreenHeight - 1), x_(0), y_(0),
                     bytes_(0) {}

    void command(uint8_t cmd) override {
        cmd_ = cmd;
        params_.clear();
        commands_.push_back(cmd);
        if (cmd == 0x2C) {
            x_ = x0_;
            y_ = y0_;
            half_ = -1;
        }
    }

    void data(const uint8_t *bytes, size_t count) override {
        bytes_ += count;
        for (size_t i = 0; i < count; ++i) {
            const uint8_t b = bytes[i];
            if (cmd_ == 0x2C) {
                if (half_ < 0) {
                    half_ = b;
                    continue;
                }
                memory_[(size_t)y_ * kHatScreenWidth + x_] = (uint16_t)((half_ << 8) | b);
                half_ = -1;
                if (++x_ > x1_) {
                    x_ = x0_;
                    if (++y_ > y1_) y_ = y0_;
                }
                continue;
            }
            params_.push_back(b);
            if (cmd_ == 0x2A && params_.size() == 4) {
                x0_ = (params_[0] << 8) | params_[1];
                x1_ = (params_[2] << 8) | params_[3];
            } else if (cmd_ == 0x2B && params_.size() == 4) {
                y0_ = (params_[0] << 8) | params_[1];
                y1_ = (params_[2] << 8) | params_[3];
            } else if (cmd_ == 0x36 && params_.size() == 1) {
                madctl_ = b;
            } else if (cmd_ == 0x3A && params_.size() == 1) {
                colmod_ = b;
            }
        }
    }

    void sleep_ms(int ms) override { slept_ms_ += ms; }

    bool shows(const std::vector<uint8_t> &rgb565) const {
        for (size_t i = 0; i < memory_.size(); ++i) {
            if (memory_[i] != (uint16_t)((rgb565[2 * i] << 8) | rgb565[2 * i + 1])) return false;
        }
        return true;
    }

    std::vector<uint16_t> memory_;
    std::vector<uint8_t> commands_;
    std::vector<uint8_t> params_;
    uint8_t cmd_;
    int half_;
    int x0_, x1_, y0_, y1_, x_, y_;
    size_t bytes_;
    int madctl_ = -1;
    int colmod_ = -1;
    int slept_ms_ = 0;
};

// What the panel hears while the touch controller is read.
struct TouchRead {
    LcdFramer *framer;
    PretendPanel *panel;
    int reads;
};

void touch_read(void *user) {
    TouchRead *t = (TouchRead *)user;
    t->framer->park();
    std::vector<uint8_t> tx = xpt2046_request(5);
    for (size_t i = 0; i < tx.size(); ++i) tx[i] ^= (uint8_t)(i * 37);   // anything at all
    t->panel->data(tx.data(), tx.size());
    t->framer->repaint_parked();
    t->reads++;
}

// One XPT2046 conversion result as it comes back: 12 bits, MSB first, after
// one busy clock.
void put_conversion(std::vector<uint8_t> *rx, int index, int value) {
    const int v = value << 3;
    (*rx)[(size_t)index * 4 + 1] = (uint8_t)(v >> 8);
    (*rx)[(size_t)index * 4 + 2] = (uint8_t)v;
}

}  // namespace

int main() {
    // Display set-up.
    {
        PretendPanel panel;
        st7796_init(&panel);
        check(!panel.commands_.empty() && panel.commands_.front() == 0x01, "init starts with a software reset");
        check(panel.commands_.back() == 0x29, "init ends with display on");
        check(panel.madctl_ == 0x28, "landscape, BGR panel order (MADCTL 0x28)");
        check(panel.colmod_ == 0x55, "16-bit colour");
        check(panel.slept_ms_ >= 240, "waits after reset and sleep out");
    }

    // Colours.
    {
        cv::Mat px(1, 4, CV_8UC3);
        px.at<cv::Vec3b>(0, 0) = cv::Vec3b(0, 0, 255);      // red (BGR)
        px.at<cv::Vec3b>(0, 1) = cv::Vec3b(0, 255, 0);      // green
        px.at<cv::Vec3b>(0, 2) = cv::Vec3b(255, 0, 0);      // blue
        px.at<cv::Vec3b>(0, 3) = cv::Vec3b(255, 255, 255);  // white
        std::vector<uint8_t> out;
        rgb565_from_bgr(px, &out);
        const uint8_t want[] = {0xF8, 0x00, 0x07, 0xE0, 0x00, 0x1F, 0xFF, 0xFF};
        check(out.size() == 8 && memcmp(out.data(), want, 8) == 0, "RGB565, high byte first");
    }

    // Changed rows.
    {
        const int w = 4, h = 40;
        std::vector<uint8_t> a((size_t)w * h * 2, 0), b = a;
        std::vector<RowSpan> s = dirty_rows(NULL, a.data(), w, h, 6);
        check(s.size() == 1 && s[0].y0 == 0 && s[0].y1 == h, "first picture: every row");
        s = dirty_rows(a.data(), b.data(), w, h, 6);
        check(s.empty(), "same picture: no rows");
        b[(size_t)10 * w * 2] = 1;
        b[(size_t)13 * w * 2] = 1;
        b[(size_t)30 * w * 2] = 1;
        s = dirty_rows(a.data(), b.data(), w, h, 6);
        check(s.size() == 2 && s[0].y0 == 10 && s[0].y1 == 14 && s[1].y0 == 30 && s[1].y1 == 31,
              "nearby changed rows join, far ones don't");
    }

    // Pictures reach the panel intact, with touch reads in between.
    {
        PretendPanel panel;
        LcdFramer framer(&panel);
        framer.clear();
        std::vector<uint8_t> black((size_t)kHatScreenWidth * kHatScreenHeight * 2, 0);
        check(panel.shows(black) && framer.parked(), "clear: black, parked");

        cv::Mat a(kHatScreenHeight, kHatScreenWidth, CV_8UC3);
        cv::randu(a, cv::Scalar::all(0), cv::Scalar::all(256));
        TouchRead reads = {&framer, &panel, 0};
        framer.send(a, &touch_read, &reads);
        std::vector<uint8_t> want;
        rgb565_from_bgr(a, &want);
        check(panel.shows(want), "a full picture, with touch reads between bands, shows exactly");
        check(reads.reads == (kHatScreenHeight + LcdFramer::kBandRows - 1) / LcdFramer::kBandRows,
              "a touch read fits between every band");
        check(framer.parked(), "parked after a picture");

        cv::Mat b = a.clone();
        cv::rectangle(b, cv::Rect(100, 100, 200, 40), cv::Scalar(10, 200, 30), cv::FILLED);
        b.at<cv::Vec3b>(kHatScreenHeight - 1, kHatScreenWidth - 1) = cv::Vec3b(1, 2, 3);  // the parked pixel
        const size_t before = panel.bytes_;
        reads.reads = 0;
        framer.send(b, &touch_read, &reads);
        touch_read(&reads);   // and one more while idle
        rgb565_from_bgr(b, &want);
        check(panel.shows(want), "a changed picture shows exactly, parked pixel included");
        check(panel.bytes_ - before < want.size() / 3, "only the changed rows are sent");
    }

    // Touch controller.
    {
        const int samples = 5;
        std::vector<uint8_t> tx = xpt2046_request(samples);
        check(tx.size() == 52 && tx.size() % 2 == 0, "touch read: 13 conversions, a whole number of pixels");
        check(tx[0] == 0xB0 && tx[4] == 0xD0 && tx[24] == 0xD0 && tx[28] == 0x90 && tx[48] == 0x90,
              "touch read: z1, then x and y with one spare sample each");

        std::vector<uint8_t> rx(tx.size(), 0);
        put_conversion(&rx, 0, 900);                    // z1
        const int xs[] = {4000, 1990, 2010, 2000, 2400, 1000};   // first one dropped; median 2000
        const int ys[] = {10, 1500, 1495, 1505, 1502, 1498};     // median 1500
        for (int i = 0; i <= samples; ++i) {
            put_conversion(&rx, 1 + i, xs[i]);
            put_conversion(&rx, 2 + samples + i, ys[i]);
        }
        TouchSample s;
        const bool ok = xpt2046_decode(rx.data(), rx.size(), samples, &s);
        check(ok && s.x == 2000 && s.y == 1500 && s.z1 == 900, "touch decode: median, first sample dropped");
        check(ok && s.spread == 20, "touch decode: spread of the middle samples");
        check(!xpt2046_decode(rx.data(), rx.size() - 4, samples, &s), "touch decode: short answer refused");

        const TouchRange r = {250, 3850, 250, 3850};
        check(touch_raw_to_screen(250, 250, r, 480, 320) == cv::Point(0, 0), "raw corner -> (0, 0)");
        check(touch_raw_to_screen(3850, 3850, r, 480, 320) == cv::Point(479, 319), "raw corner -> (479, 319)");
        check(touch_raw_to_screen(4095, 0, r, 480, 320) == cv::Point(479, 0), "raw outside -> clamped");
        check(touch_raw_to_screen(2050, 2050, r, 480, 320) == cv::Point(240, 160), "raw middle -> middle");
    }

    // Touch events.
    {
        TouchTracker t;
        std::vector<InputEvent> e;
        t.feed(true, cv::Point(100, 100), &e);
        check(e.empty(), "one pressed poll: nothing yet");
        t.feed(true, cv::Point(101, 100), &e);
        check(e.size() == 1 && e[0].type == INPUT_TOUCH_DOWN, "two pressed polls: down");
        e.clear();
        t.feed(true, cv::Point(102, 100), &e);
        check(e.empty(), "a still finger's wobble: no move");
        t.feed(true, cv::Point(200, 150), &e);
        check(e.size() == 1 && e[0].type == INPUT_TOUCH_MOVE && e[0].x == 200 && e[0].y == 150,
              "a real move follows the finger");
        e.clear();
        t.feed(false, cv::Point(), &e);
        check(e.empty(), "one released poll: still down");
        t.feed(true, cv::Point(200, 151), &e);
        t.feed(false, cv::Point(), &e);
        t.feed(false, cv::Point(), &e);
        check(e.size() == 1 && e[0].type == INPUT_TOUCH_UP && e[0].x == 200, "two released polls: up where it was");
        e.clear();
        t.feed(true, cv::Point(5, 5), &e);
        t.feed(false, cv::Point(), &e);
        t.feed(false, cv::Point(), &e);
        check(e.empty(), "a one-poll blip: no events");
    }

    printf("%s: %d failed\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
