#include "hw/hat_screen.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "hw/periphery_compat.h"
#include "util/common.h"

namespace {

const int kWidth = kHatScreenWidth;
const int kHeight = kHatScreenHeight;
const int kTouchSamples = 5;         // per axis, per reading
const int kTouchSpreadMax = 80;      // noisier readings are skipped
const int kTouchZ1Min = 60;          // without the pen interrupt: pressure that counts as a touch
const double kTouchPollSec = 0.010;
const size_t kMaxQueuedTouches = 64;

// ---- GPIO lines, by pin name

// "PL5" -> bank 11, index 5. False if spec isn't a pin name.
bool parse_pin_name(const char *spec, int *bank, int *index) {
    if (spec == NULL || spec[0] != 'P' || spec[1] < 'A' || spec[1] > 'Z') return false;
    char *end = NULL;
    const long n = strtol(spec + 2, &end, 10);
    if (end == spec + 2 || *end != '\0' || n < 0 || n > 31) return false;
    *bank = spec[1] - 'A';
    *index = (int)n;
    return true;
}

// Opens a line given as "PL5" (found by name on any gpiochip, or by its
// usual place: ports A..K on gpiochip0, L and up on gpiochip1, 32 lines a
// port) or as "gpiochipN:line". where says which line it got, for the log.
gpio_t *open_pin(const char *spec, gpio_config_t config, std::string *where) {
    if (spec == NULL || spec[0] == '\0') return NULL;
    gpio_t *gpio = gpio_new();
    if (gpio == NULL) return NULL;
    char path[64];

    const char *colon = strchr(spec, ':');
    if (colon != NULL) {
        const std::string chip(spec, (size_t)(colon - spec));
        snprintf(path, sizeof(path), "%s%s", chip.compare(0, 5, "/dev/") == 0 ? "" : "/dev/", chip.c_str());
        const unsigned int line = (unsigned int)strtoul(colon + 1, NULL, 10);
        if (gpio_open_advanced(gpio, path, line, &config) == 0) {
            *where = std::string(path) + " line " + std::to_string(line);
            return gpio;
        }
        fprintf(stderr, "Screen: can't open %s line %u: %s\n", path, line, gpio_errmsg(gpio));
        gpio_free(gpio);
        return NULL;
    }

    int bank = 0, index = 0;
    if (!parse_pin_name(spec, &bank, &index)) {
        fprintf(stderr, "Screen: '%s' is not a pin name (like PL5) or gpiochipN:line\n", spec);
        gpio_free(gpio);
        return NULL;
    }
    for (int chip = 0; chip < 8; ++chip) {
        snprintf(path, sizeof(path), "/dev/gpiochip%d", chip);
        if (access(path, F_OK) != 0) continue;
        if (gpio_open_name_advanced(gpio, path, spec, &config) == 0) {
            *where = std::string(path) + " \"" + spec + "\"";
            return gpio;
        }
    }
    // No line carries the name: use the usual numbering.
    const int chip = bank >= 'L' - 'A' ? 1 : 0;
    const unsigned int line = (unsigned int)((chip == 1 ? bank - ('L' - 'A') : bank) * 32 + index);
    snprintf(path, sizeof(path), "/dev/gpiochip%d", chip);
    if (gpio_open_advanced(gpio, path, line, &config) == 0) {
        *where = std::string(path) + " line " + std::to_string(line);
        return gpio;
    }
    fprintf(stderr, "Screen: can't open %s (%s line %u): %s. Check it with gpioinfo.\n", spec, path, line,
            gpio_errmsg(gpio));
    gpio_free(gpio);
    return NULL;
}

void close_pin(gpio_t **gpio) {
    if (*gpio != NULL) {
        gpio_close(*gpio);
        gpio_free(*gpio);
        *gpio = NULL;
    }
}

gpio_config_t pin_config(gpio_direction_t direction, const char *label) {
    gpio_config_t c;
    memset(&c, 0, sizeof(c));
    c.direction = direction;
    c.edge = GPIO_EDGE_NONE;
    c.bias = GPIO_BIAS_DEFAULT;
    c.label = label;
    return c;
}

// spidev's largest transfer (module parameter bufsiz, 4096 unless changed).
size_t spidev_chunk() {
    FILE *f = fopen("/sys/module/spidev/parameters/bufsiz", "r");
    unsigned long n = 0;
    if (f != NULL) {
        if (fscanf(f, "%lu", &n) != 1) n = 0;
        fclose(f);
    }
    return n >= 64 ? (size_t)n : 4096;
}

}  // namespace

// The display's chip select is SPI1's own CS0, which spidev drives on every
// transfer, touch reads included; the touch chip select is a GPIO that only
// touch reads pull low. LcdFramer parks the display so it ignores them.
struct HatScreen::Impl : public LcdBus {
    HardwareConfig hw;
    int fd = -1;
    size_t chunk = 4096;
    gpio_t *dc = NULL;
    gpio_t *reset = NULL;
    gpio_t *backlight = NULL;
    gpio_t *touch_cs = NULL;
    gpio_t *touch_irq = NULL;
    bool dc_high = false;
    bool spi_failed = false;

    std::thread thread;
    mutable std::mutex mutex;
    std::condition_variable wake;
    bool stop = false;
    cv::Mat pending;                 // newest picture not yet sent
    std::deque<InputEvent> touches;
    TouchSample last_raw;
    cv::Point last_screen;
    bool have_reading = false;

    // Owned by the thread.
    LcdFramer framer{this};
    TouchTracker tracker;
    TouchRange range;
    std::vector<uint8_t> touch_tx;
    std::vector<uint8_t> touch_rx;
    double next_touch_sec = 0.0;

    // ---- bus

    bool transfer(const uint8_t *tx, uint8_t *rx, size_t count, unsigned int hz) {
        while (count > 0) {
            const size_t n = count < chunk ? count : chunk;
            struct spi_ioc_transfer t;
            memset(&t, 0, sizeof(t));
            t.tx_buf = (__u64)(uintptr_t)tx;
            t.rx_buf = (__u64)(uintptr_t)rx;
            t.len = (unsigned int)n;
            t.speed_hz = hz;
            t.bits_per_word = 8;
            if (ioctl(fd, SPI_IOC_MESSAGE(1), &t) < 0) {
                if (!spi_failed) fprintf(stderr, "Screen: SPI transfer failed: %s\n", strerror(errno));
                spi_failed = true;
                return false;
            }
            tx += n;
            if (rx != NULL) rx += n;
            count -= n;
        }
        return true;
    }

    void set_dc(bool high) {
        if (dc_high == high) return;
        gpio_write(dc, high);
        dc_high = high;
    }

    void command(uint8_t cmd) override {
        set_dc(false);
        transfer(&cmd, NULL, 1, hw.lcd_spi_hz);
    }

    void data(const uint8_t *bytes, size_t count) override {
        set_dc(true);
        transfer(bytes, NULL, count, hw.lcd_spi_hz);
    }

    void sleep_ms(int ms) override { usleep((useconds_t)ms * 1000); }

    static void between_bands(void *self) {
        Impl *impl = (Impl *)self;
        // Keep touches flowing during a long picture.
        if (monotonic_time_sec() >= impl->next_touch_sec) impl->poll_touch();
    }

    // ---- touch

    bool irq_low() {
        bool level = true;
        if (gpio_read(touch_irq, &level) < 0) return false;
        return !level;
    }

    void poll_touch() {
        next_touch_sec = monotonic_time_sec() + kTouchPollSec;
        if (touch_cs == NULL) return;
        std::vector<InputEvent> events;
        bool pressed = false;
        cv::Point p(0, 0);
        TouchSample s;
        memset(&s, 0, sizeof(s));
        // With the pen interrupt, an untouched panel costs no bus traffic.
        const bool maybe = touch_irq == NULL || irq_low();
        bool skip = false;
        if (maybe) {
            framer.park();
            gpio_write(touch_cs, false);
            const bool ok = transfer(touch_tx.data(), touch_rx.data(), touch_tx.size(), hw.touch_spi_hz);
            gpio_write(touch_cs, true);
            framer.repaint_parked();
            if (ok && xpt2046_decode(touch_rx.data(), touch_rx.size(), kTouchSamples, &s)) {
                // A finger lifting mid-reading reads wrong: only trust a
                // reading the interrupt (or the pressure) still agrees with.
                pressed = touch_irq != NULL ? irq_low() : s.z1 >= kTouchZ1Min;
                if (pressed && s.spread > kTouchSpreadMax) skip = true;
                p = touch_raw_to_screen(s.x, s.y, range, kWidth, kHeight);
            }
        }
        if (!skip) tracker.feed(pressed, p, &events);
        std::lock_guard<std::mutex> lock(mutex);
        if (pressed && !skip) {
            last_raw = s;
            last_screen = p;
            have_reading = true;
        } else if (!tracker.down()) {
            have_reading = false;
        }
        for (size_t i = 0; i < events.size(); ++i) {
            if (touches.size() >= kMaxQueuedTouches) touches.pop_front();
            touches.push_back(events[i]);
        }
    }

    void run() {
        cv::Mat picture;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                const double wait = next_touch_sec - monotonic_time_sec();
                if (!stop && pending.empty() && wait > 0.0) {
                    wake.wait_for(lock, std::chrono::microseconds((long)(wait * 1e6)));
                }
                if (stop) return;
                picture = pending;
                pending.release();
            }
            if (!picture.empty()) framer.send(picture, &Impl::between_bands, this);
            if (monotonic_time_sec() >= next_touch_sec) poll_touch();
        }
    }

    // ---- bring-up

    bool open_all(const HardwareConfig *config) {
        hw = *config;
        range.x_min = hw.touch_x_min;
        range.x_max = hw.touch_x_max;
        range.y_min = hw.touch_y_min;
        range.y_max = hw.touch_y_max;
        touch_tx = xpt2046_request(kTouchSamples);
        touch_rx.assign(touch_tx.size(), 0);

        fd = ::open(hw.lcd_spi_device, O_RDWR);
        if (fd < 0) {
            fprintf(stderr,
                    "Screen: can't open %s (%s). Turn on SPI1 with rsetup (Overlays > Enable spidev on SPI1) "
                    "and reboot.\n",
                    hw.lcd_spi_device, strerror(errno));
            return false;
        }
        uint8_t mode = SPI_MODE_0;
        uint8_t bits = 8;
        uint32_t speed = hw.lcd_spi_hz;
        if (ioctl(fd, SPI_IOC_WR_MODE, &mode) < 0 || ioctl(fd, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0 ||
            ioctl(fd, SPI_IOC_WR_MAX_SPEED_HZ, &speed) < 0) {
            fprintf(stderr, "Screen: can't set up %s: %s\n", hw.lcd_spi_device, strerror(errno));
            return false;
        }
        chunk = spidev_chunk();

        std::string where;
        // The touch chip must be deselected before the display hears anything.
        touch_cs = open_pin(hw.touch_cs_pin, pin_config(GPIO_DIR_OUT_HIGH, "gatoino-touch-cs"), &where);
        if (touch_cs != NULL) fprintf(stderr, "Screen: touch CS %s = %s\n", hw.touch_cs_pin, where.c_str());
        else fprintf(stderr, "Screen: no touch chip select, so no touch.\n");
        dc = open_pin(hw.lcd_dc_pin, pin_config(GPIO_DIR_OUT_LOW, "gatoino-lcd-dc"), &where);
        if (dc == NULL) return false;
        fprintf(stderr, "Screen: D/C %s = %s\n", hw.lcd_dc_pin, where.c_str());
        reset = open_pin(hw.lcd_reset_pin, pin_config(GPIO_DIR_OUT_HIGH, "gatoino-lcd-reset"), &where);
        if (reset != NULL) fprintf(stderr, "Screen: reset %s = %s\n", hw.lcd_reset_pin, where.c_str());
        backlight = open_pin(hw.lcd_backlight_pin, pin_config(GPIO_DIR_OUT_LOW, "gatoino-lcd-backlight"), &where);
        if (backlight != NULL) fprintf(stderr, "Screen: backlight %s = %s\n", hw.lcd_backlight_pin, where.c_str());
        if (touch_cs != NULL) {
            gpio_config_t irq = pin_config(GPIO_DIR_IN, "gatoino-touch-irq");
            irq.bias = GPIO_BIAS_PULL_UP;
            touch_irq = open_pin(hw.touch_irq_pin, irq, &where);
            if (touch_irq == NULL) {
                irq.bias = GPIO_BIAS_DEFAULT;   // older kernels can't set bias
                touch_irq = open_pin(hw.touch_irq_pin, irq, &where);
            }
            if (touch_irq != NULL) fprintf(stderr, "Screen: touch IRQ %s = %s\n", hw.touch_irq_pin, where.c_str());
            else fprintf(stderr, "Screen: no touch interrupt; reading the touch pressure instead.\n");
        }

        dc_high = false;
        if (reset != NULL) {
            gpio_write(reset, true);
            usleep(5000);
            gpio_write(reset, false);
            usleep(20000);
            gpio_write(reset, true);
            usleep(150000);
        }
        st7796_init(this);
        framer.clear();   // from black, so the first picture can be sent as a diff
        if (spi_failed) return false;
        if (backlight != NULL) gpio_write(backlight, true);
        fprintf(stderr, "Screen: %s at %.1f MHz, touch at %.1f MHz\n", hw.lcd_spi_device, hw.lcd_spi_hz / 1e6,
                hw.touch_spi_hz / 1e6);
        return true;
    }

    void close_all() {
        if (backlight != NULL) gpio_write(backlight, false);
        if (fd >= 0 && dc != NULL && !spi_failed) {
            command(0x28);   // display off
            command(0x10);   // sleep in
        }
        close_pin(&backlight);
        close_pin(&touch_irq);
        close_pin(&touch_cs);
        close_pin(&reset);
        close_pin(&dc);
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
};

HatScreen::HatScreen() : impl_(NULL) {}

HatScreen::~HatScreen() { close(); }

bool HatScreen::open(const HardwareConfig *hw) {
    close();
    impl_ = new Impl();
    if (!impl_->open_all(hw)) {
        impl_->close_all();
        delete impl_;
        impl_ = NULL;
        return false;
    }
    impl_->thread = std::thread(&Impl::run, impl_);
    return true;
}

void HatScreen::close() {
    if (impl_ == NULL) return;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->stop = true;
    }
    impl_->wake.notify_all();
    if (impl_->thread.joinable()) impl_->thread.join();
    impl_->close_all();
    delete impl_;
    impl_ = NULL;
}

bool HatScreen::is_open() const { return impl_ != NULL; }

void HatScreen::show(const cv::Mat &bgr) {
    if (impl_ == NULL || bgr.empty()) return;
    cv::Mat copy;
    if (bgr.cols == kWidth && bgr.rows == kHeight && bgr.type() == CV_8UC3) {
        copy = bgr.clone();
    } else {
        cv::resize(bgr, copy, cv::Size(kWidth, kHeight));
        if (copy.type() != CV_8UC3) return;
    }
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->pending = copy;
    }
    impl_->wake.notify_one();
}

bool HatScreen::poll_touch(InputEvent *event) {
    if (impl_ == NULL) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->touches.empty()) return false;
    *event = impl_->touches.front();
    impl_->touches.pop_front();
    return true;
}

bool HatScreen::last_reading(TouchSample *raw, cv::Point *screen) const {
    if (impl_ == NULL) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->have_reading) return false;
    *raw = impl_->last_raw;
    *screen = impl_->last_screen;
    return true;
}

// ---- gatoino --screen-test

static void draw_test_card(cv::Mat &img, const cv::Point *finger, int touches) {
    img.create(kHeight, kWidth, CV_8UC3);
    img.setTo(cv::Scalar(24, 24, 24));
    struct Bar { const char *name; cv::Scalar bgr; };
    static const Bar kBars[] = {
        {"Red", cv::Scalar(0, 0, 255)}, {"Green", cv::Scalar(0, 255, 0)}, {"Blue", cv::Scalar(255, 0, 0)},
        {"White", cv::Scalar(255, 255, 255)},
    };
    const int n = (int)(sizeof(kBars) / sizeof(kBars[0]));
    const int bar_w = (kWidth - 40) / n;
    for (int i = 0; i < n; ++i) {
        const cv::Rect r(20 + i * bar_w, 70, bar_w - 8, 120);
        cv::rectangle(img, r, kBars[i].bgr, cv::FILLED);
        cv::putText(img, kBars[i].name, cv::Point(r.x + 8, r.br().y + 28), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(235, 235, 235), 2, cv::LINE_AA);
    }
    cv::putText(img, "Gatoino screen test", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.9,
                cv::Scalar(235, 235, 235), 2, cv::LINE_AA);
    // Top-left marker: shows which way up the picture is.
    cv::fillConvexPoly(img, std::vector<cv::Point>{cv::Point(0, 0), cv::Point(14, 0), cv::Point(0, 14)},
                       cv::Scalar(0, 200, 255), cv::LINE_AA);
    char line[96];
    snprintf(line, sizeof(line), "Touch the screen (%d so far). Ctrl+C to stop.", touches);
    cv::putText(img, line, cv::Point(20, 296), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(200, 200, 200), 1,
                cv::LINE_AA);
    if (finger != NULL) {
        cv::line(img, *finger - cv::Point(20, 0), *finger + cv::Point(20, 0), cv::Scalar(0, 200, 255), 2);
        cv::line(img, *finger - cv::Point(0, 20), *finger + cv::Point(0, 20), cv::Scalar(0, 200, 255), 2);
    }
}

int hat_screen_test(const HardwareConfig *hw, volatile sig_atomic_t *stop) {
    HatScreen screen;
    if (!screen.open(hw)) {
        fprintf(stderr, "Screen test: the screen didn't start (see above).\n");
        return -1;
    }
    fprintf(stderr,
            "Screen test: the screen shows four bars named Red, Green, Blue and White, with an orange corner at "
            "the top left. Touch it: each touch is printed. Ctrl+C to stop.\n");
    cv::Mat img;
    bool down = false;
    cv::Point finger(0, 0);
    int touches = 0;
    double last_print = 0.0;
    draw_test_card(img, NULL, 0);
    screen.show(img);
    while (!*stop) {
        InputEvent e;
        bool changed = false;
        while (screen.poll_touch(&e)) {
            finger = cv::Point(e.x, e.y);
            if (e.type == INPUT_TOUCH_DOWN) {
                down = true;
                touches++;
            } else if (e.type == INPUT_TOUCH_UP) {
                down = false;
                fprintf(stderr, "Screen test: touch up at (%d, %d)\n", e.x, e.y);
            }
            changed = true;
        }
        TouchSample raw;
        cv::Point at;
        const double now = monotonic_time_sec();
        if (screen.last_reading(&raw, &at) && now - last_print >= 0.2) {
            fprintf(stderr, "Screen test: raw x=%4d y=%4d z1=%4d spread=%3d -> screen (%3d, %3d)\n", raw.x, raw.y,
                    raw.z1, raw.spread, at.x, at.y);
            last_print = now;
        }
        if (changed) {
            draw_test_card(img, down ? &finger : NULL, touches);
            screen.show(img);
        }
        usleep(10000);
    }
    screen.close();
    fprintf(stderr, "Screen test: %d touches.\n", touches);
    return 0;
}
