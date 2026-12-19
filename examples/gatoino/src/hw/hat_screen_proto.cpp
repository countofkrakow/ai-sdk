#include "hw/hat_screen_proto.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

namespace {

// ST7796S commands.
const uint8_t kSwReset = 0x01;
const uint8_t kSleepOut = 0x11;
const uint8_t kDisplayOn = 0x29;
const uint8_t kColumnSet = 0x2A;
const uint8_t kRowSet = 0x2B;
const uint8_t kMemoryWrite = 0x2C;
const uint8_t kMadctl = 0x36;
const uint8_t kPixelFormat = 0x3A;
const uint8_t kCommandSet = 0xF0;

// MADCTL for landscape with the panel's blue-green-red order: rows and
// columns swapped (MV) and BGR. A screen that comes out upside down or in the
// wrong colours is fixed in software (Hardware check > Screen).
const uint8_t kMadctlLandscape = 0x20 | 0x08;

// XPT2046 control bytes: start bit, channel, 12-bit, differential, and
// power-down between conversions with the pen interrupt left on.
const uint8_t kReadX = 0xD0;
const uint8_t kReadY = 0x90;
const uint8_t kReadZ1 = 0xB0;
const int kConversionBytes = 4;

void send(LcdBus *bus, uint8_t cmd, const uint8_t *bytes, size_t count) {
    bus->command(cmd);
    if (count > 0) bus->data(bytes, count);
}

void send1(LcdBus *bus, uint8_t cmd, uint8_t value) {
    send(bus, cmd, &value, 1);
}

int conversion(const uint8_t *rx, int index) {
    const uint8_t *p = rx + index * kConversionBytes;
    return (((int)p[1] << 8) | (int)p[2]) >> 3 & 0x0FFF;
}

// Median of samples first..first+n-1 (n odd), and the spread of the middle
// three around it.
int median(const uint8_t *rx, int first, int n, int *spread) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) v.push_back(conversion(rx, first + i));
    std::sort(v.begin(), v.end());
    const int mid = n / 2;
    const int lo = v[std::max(0, mid - 1)];
    const int hi = v[std::min(n - 1, mid + 1)];
    *spread = std::max(*spread, hi - lo);
    return v[mid];
}

}  // namespace

void st7796_init(LcdBus *bus) {
    bus->command(kSwReset);
    bus->sleep_ms(120);
    bus->command(kSleepOut);
    bus->sleep_ms(120);

    send1(bus, kCommandSet, 0xC3);           // unlock extension command set, part 1
    send1(bus, kCommandSet, 0x96);           // ... part 2
    send1(bus, kMadctl, kMadctlLandscape);
    send1(bus, kPixelFormat, 0x55);          // 16 bits a pixel
    send1(bus, 0xB4, 0x01);                  // 1-dot inversion
    const uint8_t function_control[] = {0x80, 0x02, 0x3B};
    send(bus, 0xB6, function_control, sizeof(function_control));
    const uint8_t output_adjust[] = {0x40, 0x8A, 0x00, 0x00, 0x29, 0x19, 0xA5, 0x33};
    send(bus, 0xE8, output_adjust, sizeof(output_adjust));
    send1(bus, 0xC1, 0x06);                  // power control 2
    send1(bus, 0xC2, 0xA7);                  // power control 3
    send1(bus, 0xC5, 0x18);                  // VCOM
    bus->sleep_ms(120);
    const uint8_t gamma_pos[] = {0xF0, 0x09, 0x0B, 0x06, 0x04, 0x15, 0x2F, 0x54, 0x42, 0x3C, 0x17, 0x14, 0x18, 0x1B};
    send(bus, 0xE0, gamma_pos, sizeof(gamma_pos));
    const uint8_t gamma_neg[] = {0xE0, 0x09, 0x0B, 0x06, 0x04, 0x03, 0x2B, 0x43, 0x42, 0x3B, 0x16, 0x14, 0x17, 0x1B};
    send(bus, 0xE1, gamma_neg, sizeof(gamma_neg));
    bus->sleep_ms(120);
    send1(bus, kCommandSet, 0x3C);           // lock the extension commands again
    send1(bus, kCommandSet, 0x69);
    bus->sleep_ms(120);
    bus->command(kDisplayOn);
    bus->sleep_ms(20);
}

void st7796_window(LcdBus *bus, int x0, int y0, int x1, int y1) {
    const uint8_t cols[] = {(uint8_t)(x0 >> 8), (uint8_t)x0, (uint8_t)(x1 >> 8), (uint8_t)x1};
    const uint8_t rows[] = {(uint8_t)(y0 >> 8), (uint8_t)y0, (uint8_t)(y1 >> 8), (uint8_t)y1};
    send(bus, kColumnSet, cols, sizeof(cols));
    send(bus, kRowSet, rows, sizeof(rows));
    bus->command(kMemoryWrite);
}

void rgb565_from_bgr(const cv::Mat &bgr, std::vector<uint8_t> *out) {
    out->resize((size_t)bgr.rows * (size_t)bgr.cols * 2);
    uint8_t *o = out->data();
    for (int y = 0; y < bgr.rows; ++y) {
        const uint8_t *p = bgr.ptr<uint8_t>(y);
        for (int x = 0; x < bgr.cols; ++x, p += 3, o += 2) {
            const unsigned v = ((unsigned)(p[2] & 0xF8) << 8) | ((unsigned)(p[1] & 0xFC) << 3) | (p[0] >> 3);
            o[0] = (uint8_t)(v >> 8);
            o[1] = (uint8_t)v;
        }
    }
}

std::vector<RowSpan> dirty_rows(const uint8_t *prev, const uint8_t *next, int width, int height, int merge_gap) {
    std::vector<RowSpan> spans;
    const size_t row_bytes = (size_t)width * 2;
    for (int y = 0; y < height; ++y) {
        const size_t at = (size_t)y * row_bytes;
        if (prev != NULL && memcmp(prev + at, next + at, row_bytes) == 0) continue;
        if (!spans.empty() && y - spans.back().y1 < merge_gap) {
            spans.back().y1 = y + 1;
        } else {
            RowSpan s;
            s.y0 = y;
            s.y1 = y + 1;
            spans.push_back(s);
        }
    }
    return spans;
}

LcdFramer::LcdFramer(LcdBus *bus)
    : bus_(bus), shown_((size_t)kHatScreenWidth * kHatScreenHeight * 2, 0), parked_(false) {}

void LcdFramer::clear() {
    std::fill(shown_.begin(), shown_.end(), 0);
    parked_ = false;
    st7796_window(bus_, 0, 0, kHatScreenWidth - 1, kHatScreenHeight - 1);
    bus_->data(shown_.data(), shown_.size());
    park();
}

void LcdFramer::park() {
    if (parked_) return;
    st7796_window(bus_, kHatScreenWidth - 1, kHatScreenHeight - 1, kHatScreenWidth - 1, kHatScreenHeight - 1);
    repaint_parked();
    parked_ = true;
}

void LcdFramer::repaint_parked() {
    bus_->data(&shown_[shown_.size() - 2], 2);
}

void LcdFramer::send(const cv::Mat &bgr, void (*between_bands)(void *), void *user) {
    rgb565_from_bgr(bgr, &next_);
    if (next_.size() != shown_.size()) return;
    const std::vector<RowSpan> spans =
        dirty_rows(shown_.data(), next_.data(), kHatScreenWidth, kHatScreenHeight, kMergeGap);
    const size_t row_bytes = (size_t)kHatScreenWidth * 2;
    for (size_t i = 0; i < spans.size(); ++i) {
        for (int y = spans[i].y0; y < spans[i].y1; y += kBandRows) {
            const int y1 = std::min(spans[i].y1, y + kBandRows);
            const size_t at = (size_t)y * row_bytes, n = (size_t)(y1 - y) * row_bytes;
            parked_ = false;
            st7796_window(bus_, 0, y, kHatScreenWidth - 1, y1 - 1);
            bus_->data(&next_[at], n);
            memcpy(&shown_[at], &next_[at], n);
            if (between_bands != NULL) between_bands(user);
        }
    }
    park();
}

std::vector<uint8_t> xpt2046_request(int samples) {
    // z1 once, then x and y, each with one extra sample to drop.
    const int conversions = 1 + 2 * (samples + 1);
    std::vector<uint8_t> tx((size_t)conversions * kConversionBytes, 0);
    tx[0] = kReadZ1;
    for (int i = 0; i <= samples; ++i) {
        tx[(size_t)(1 + i) * kConversionBytes] = kReadX;
        tx[(size_t)(2 + samples + i) * kConversionBytes] = kReadY;
    }
    return tx;
}

bool xpt2046_decode(const uint8_t *rx, size_t count, int samples, TouchSample *out) {
    const int conversions = 1 + 2 * (samples + 1);
    if (samples < 1 || count < (size_t)conversions * kConversionBytes) return false;
    out->spread = 0;
    out->z1 = conversion(rx, 0);
    out->x = median(rx, 2, samples, &out->spread);
    out->y = median(rx, 3 + samples, samples, &out->spread);
    return true;
}

cv::Point touch_raw_to_screen(int raw_x, int raw_y, const TouchRange &range, int width, int height) {
    const int dx = range.x_max != range.x_min ? range.x_max - range.x_min : 1;
    const int dy = range.y_max != range.y_min ? range.y_max - range.y_min : 1;
    int x = (int)lround((double)(raw_x - range.x_min) * (width - 1) / dx);
    int y = (int)lround((double)(raw_y - range.y_min) * (height - 1) / dy);
    x = std::max(0, std::min(width - 1, x));
    y = std::max(0, std::min(height - 1, y));
    return cv::Point(x, y);
}

TouchTracker::TouchTracker()
    : down_(false), pressed_polls_(0), released_polls_(0), pos_(0.0f, 0.0f), last_sent_(0, 0) {}

void TouchTracker::feed(bool pressed, const cv::Point &p, std::vector<InputEvent> *out) {
    InputEvent e;
    e.delta = 0;
    if (pressed) {
        released_polls_ = 0;
        if (!down_) {
            // The first poll of a press may catch the finger still landing:
            // start from the second one.
            pressed_polls_++;
            pos_ = cv::Point2f((float)p.x, (float)p.y);
            if (pressed_polls_ < 2) return;
            down_ = true;
            last_sent_ = p;
            e.type = INPUT_TOUCH_DOWN;
            e.x = p.x;
            e.y = p.y;
            out->push_back(e);
            return;
        }
        // Follow a moving finger closely and a still one smoothly.
        const float jump = (float)cv::norm(cv::Point2f((float)p.x, (float)p.y) - pos_);
        const float a = jump > 12.0f ? 1.0f : 0.5f;
        pos_ = pos_ * (1.0f - a) + cv::Point2f((float)p.x, (float)p.y) * a;
        const cv::Point now((int)lroundf(pos_.x), (int)lroundf(pos_.y));
        if (std::abs(now.x - last_sent_.x) + std::abs(now.y - last_sent_.y) >= 2) {
            last_sent_ = now;
            e.type = INPUT_TOUCH_MOVE;
            e.x = now.x;
            e.y = now.y;
            out->push_back(e);
        }
        return;
    }
    pressed_polls_ = 0;
    if (!down_) return;
    if (++released_polls_ < 2) return;
    down_ = false;
    released_polls_ = 0;
    e.type = INPUT_TOUCH_UP;
    e.x = last_sent_.x;
    e.y = last_sent_.y;
    out->push_back(e);
}
