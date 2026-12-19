/*
 * Gatoino desktop simulator.
 *
 * Runs the real control loop, supervisor and play behaviours against a
 * simulated room (sim/sim_world.cpp) so the app can be developed and tested
 * on a PC with no board, NPU or hat. Build with `make sim` on Linux, or with
 * CMake on Windows (see windows/README.md).
 *
 *   gatoino-sim                      interactive window
 *   gatoino-sim --headless [--seconds N] [--snapshots DIR]
 *                                    scripted run, prints a summary
 *   gatoino-sim --replay CLIP_DIR    plays a clip recorded on the toy
 */

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <deque>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app/clip.h"
#include "app/clip_recorder.h"
#include "app/control_loop.h"
#include "app/hw_check.h"
#include "app/ports.h"
#include "config.h"
#include "settings.h"
#include "sim/replay.h"
#include "sim/sim_world.h"
#include "ui/ui.h"
#include "util/common.h"
#include "util/platform.h"
#include "vision/inference_worker.h"

static volatile sig_atomic_t g_stop = 0;

static void handle_sigint(int signum) {
    (void)signum;
    g_stop = 1;
}

static const char *kWindow = "Gatoino sim";
static const double kScreenScale = 1.5;  // the 480x320 UI is drawn 1.5x on the desktop

// Camera debug view on the left, the hat's screen (scaled) on the right.
static cv::Mat compose(const cv::Mat &debug_view, const cv::Mat &screen) {
    cv::Mat big;
    cv::resize(screen, big, cv::Size(), kScreenScale, kScreenScale, cv::INTER_NEAREST);
    const int h = std::max(debug_view.rows, big.rows);
    cv::Mat out(h, debug_view.cols + big.cols, CV_8UC3, cv::Scalar(20, 20, 20));
    debug_view.copyTo(out(cv::Rect(0, 0, debug_view.cols, debug_view.rows)));
    big.copyTo(out(cv::Rect(debug_view.cols, 0, big.cols, big.rows)));
    return out;
}

static const char *kHelp =
    "Keys: a/d or arrows = turn knob, Enter/space = click, Esc/b/Backspace = long press (back)\n"
    "      c = cat in/out, p = person in/out, x = stall camera, q or close window = quit\n"
    "Mouse: in the camera view (left) drag the cat to move it, or click/drag anywhere else to aim the laser;\n"
    "       click/tap on the screen panel (right) = touch; the wheel turns the knob.\n";

// Interactive window: shows the debug view, maps keys to knob events and sim
// controls, and lets the mouse drag the cat or aim the laser in the camera view.
class DesktopFrontend : public Frontend {
public:
    // world is NULL while replaying a clip (set_replay).
    explicit DesktopFrontend(SimWorld *world)
        : world_(world), replay_(NULL), dragging_(false), aiming_(false), touching_(false), window_seen_(false),
          live_view_(false), debug_width_(640), display_scale_(1.0) {
        cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback(kWindow, &DesktopFrontend::on_mouse, this);
    }

    // The camera view is the live feed: next to the toy's screen while that
    // shows its menus, and alone while the toy's live view is open.
    bool shows_camera() const override { return true; }
    void set_live_view_open(bool open) override { live_view_ = open; }
    void set_replay(const ReplaySource *replay) { replay_ = replay; }

    bool present(const cv::Mat &debug_view, const cv::Mat &screen) override {
        debug_width_ = debug_view.cols;
        cv::Mat view = debug_view.clone();
        if (replay_ != NULL) {
            replay_->draw_overlay(view);
        } else {
            char line[160];
            snprintf(line, sizeof(line), "cat: %s  person: %s%s",
                     world_->cat_mode_name(),
                     world_->person_visible() ? "in" : "out",
                     world_->camera_stalled() ? "  CAMERA STALLED" : "");
            cv::putText(view, line, cv::Point(8, view.rows - 10), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(30, 30, 30), 1);
        }
        if (live_view_) {
            const char *hint = "LIVE VIEW   Esc/b or a/d: back to the menu";
            const cv::Size ts = cv::getTextSize(hint, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, NULL);
            const cv::Point at(view.cols - ts.width - 10, 22);
            cv::rectangle(view, cv::Rect(at.x - 6, at.y - ts.height - 6, ts.width + 12, ts.height + 12),
                          cv::Scalar(43, 35, 31), cv::FILLED);
            cv::putText(view, hint, at, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(239, 234, 232), 1, cv::LINE_AA);
            show(view);
        } else {
            show(compose(view, screen));
        }

        const int key = cv::waitKeyEx(1);
        // Closing the window quits (once the backend has reported it visible,
        // so a backend without the property never quits by itself).
        const double visible = cv::getWindowProperty(kWindow, cv::WND_PROP_VISIBLE);
        if (visible >= 1) window_seen_ = true;
        if (window_seen_ && visible < 1) return false;
        return handle_key(key);
    }

    bool poll_input(InputEvent &event) override {
        if (pending_.empty()) return false;
        event = pending_.front();
        pending_.pop_front();
        return true;
    }

private:
    void push(InputEventType type, int delta, int x = 0, int y = 0) {
        InputEvent e;
        e.type = type;
        e.delta = delta;
        e.x = x;
        e.y = y;
        pending_.push_back(e);
    }

    bool handle_key(int key) {
        if (key < 0) return true;
        switch (key) {
            case 'q': case 'Q': return false;
            // Left/up scroll up a menu, right/down scroll down (GTK / Windows key codes).
            case 'a': case 65361: case 2424832: case 65362: case 2490368: push(INPUT_ROTATE, -1); break;
            case 'd': case 65363: case 2555904: case 65364: case 2621440: push(INPUT_ROTATE, +1); break;
            case 13: case 10: case ' ': push(INPUT_CLICK, 0); break;
            case 27: case 'b': case 8: push(INPUT_BACK, 0); break;   // Esc, b, Backspace
            case 'c': if (world_) world_->set_cat_visible(!world_->cat_visible()); break;
            case 'p': if (world_) world_->set_person_visible(!world_->person_visible()); break;
            case 'x': if (world_) world_->set_camera_stalled(!world_->camera_stalled()); break;
            default: break;
        }
        return true;
    }

    // Shows a frame, shrunk to fit the desktop when it is bigger: the camera
    // and screen side by side are 1360 px wide, more than a laptop at 150%
    // scaling has, and a window cannot grow past the screen. on_mouse maps
    // clicks back to full-size coordinates.
    void show(const cv::Mat &image) {
        int work_w = 0, work_h = 0;
        display_scale_ = 1.0;
        if (platform_desktop_work_area(&work_w, &work_h)) {
            // Leave room for the window's title bar and borders.
            display_scale_ = std::min(1.0, std::min((work_w - 32) / (double)image.cols,
                                                   (work_h - 64) / (double)image.rows));
        }
        if (display_scale_ < 1.0) {
            cv::Mat fitted;
            cv::resize(image, fitted, cv::Size(), display_scale_, display_scale_, cv::INTER_AREA);
            cv::imshow(kWindow, fitted);
        } else {
            cv::imshow(kWindow, image);
        }
    }

    static void on_mouse(int event, int x, int y, int flags, void *userdata) {
        DesktopFrontend *self = (DesktopFrontend *)userdata;
        x = (int)(x / self->display_scale_);
        y = (int)(y / self->display_scale_);

        // The wheel over the screen panel turns the knob (down = clockwise).
        if (event == cv::EVENT_MOUSEWHEEL) {
            const int wheel = cv::getMouseWheelDelta(flags);
            if (wheel != 0 && !self->live_view_) self->push(INPUT_ROTATE, wheel > 0 ? -1 : +1, 0, 0);
            return;
        }

        // Aiming from the camera view: follows the mouse until the button is
        // let go, even past the edge (the UI clamps to the frame).
        if (self->aiming_) {
            if (event == cv::EVENT_MOUSEMOVE) {
                self->push(INPUT_AIM_MOVE, 0, x, y);
            } else if (event == cv::EVENT_LBUTTONUP) {
                self->aiming_ = false;
                self->push(INPUT_AIM_UP, 0, x, y);
            }
            return;
        }

        // Right-hand panel: the hat's touchscreen (hidden in the live view).
        if ((x >= self->debug_width_ && !self->live_view_) || self->touching_) {
            const int sx = (int)((x - self->debug_width_) / kScreenScale);
            const int sy = (int)(y / kScreenScale);
            if (event == cv::EVENT_LBUTTONDOWN && x >= self->debug_width_) {
                self->touching_ = true;
                self->push(INPUT_TOUCH_DOWN, 0, sx, sy);
            } else if (event == cv::EVENT_MOUSEMOVE && self->touching_) {
                self->push(INPUT_TOUCH_MOVE, 0, sx, sy);
            } else if (event == cv::EVENT_LBUTTONUP && self->touching_) {
                self->touching_ = false;
                self->push(INPUT_TOUCH_UP, 0, sx, sy);
            }
            return;
        }

        // Camera view: a press on the cat grabs it, anywhere else aims the laser.
        if (event == cv::EVENT_LBUTTONDOWN) {
            const SimTruth t = self->world_ ? self->world_->truth() : SimTruth();
            if (self->world_ && t.cat_visible && t.cat.contains(cv::Point2f((float)x, (float)y))) {
                self->dragging_ = true;
            } else {
                self->aiming_ = true;
                self->push(INPUT_AIM_DOWN, 0, x, y);
            }
        } else if (event == cv::EVENT_MOUSEMOVE && self->dragging_) {
            self->world_->drag_cat_to((float)x, (float)y);
        } else if (event == cv::EVENT_LBUTTONUP && self->dragging_) {
            self->dragging_ = false;
            self->world_->release_cat();
        }
    }

    SimWorld *world_;
    const ReplaySource *replay_;
    bool dragging_;
    bool aiming_;
    bool touching_;
    bool window_seen_;
    bool live_view_;
    int debug_width_;
    double display_scale_;  // shown size / full size, below 1 on small screens
    std::deque<InputEvent> pending_;
};

// How --touch-skew's pretend panel is off: the correction that undoes it.
const float kSkewScaleX = 0.92f, kSkewOffsetX = 14.0f, kSkewScaleY = 1.06f, kSkewOffsetY = -10.0f;

// No window: plays a fixed scenario (room script plus a knob walk through the
// menus) for regression runs and CI, optionally saving snapshots. With
// hw_check it runs every Hardware check test instead; touch_turned is how
// its pretend touch panel is turned (TouchOrientation bits), and touch_skew
// makes it a little stretched and shifted too, as resistive panels are.
class HeadlessFrontend : public Frontend {
public:
    HeadlessFrontend(SimWorld *world, double seconds, const char *snapshot_dir, double snapshot_every,
                     bool hw_check, int touch_turned, bool touch_skew)
        : world_(world), seconds_(seconds), snapshot_dir_(snapshot_dir), snapshot_every_(snapshot_every),
          start_sec_(monotonic_time_sec()), next_snapshot_sec_(0.0), script_step_(0),
          knob_index_(0), live_view_(false), hw_check_(hw_check), touch_turned_(touch_turned),
          touch_skew_(touch_skew) {}

    // Snapshots look like the desktop window.
    bool shows_camera() const override { return true; }
    void set_live_view_open(bool open) override { live_view_ = open; }

    bool present(const cv::Mat &debug_view, const cv::Mat &screen) override {
        const double t = monotonic_time_sec() - start_sec_;
        run_script(t);
        if (snapshot_dir_ != NULL && t >= next_snapshot_sec_) {
            char path[512];
            snprintf(path, sizeof(path), "%s/sim_%05.1fs.png", snapshot_dir_, t);
            cv::imwrite(path, live_view_ ? debug_view : compose(debug_view, screen));
            next_snapshot_sec_ += snapshot_every_;
        }
        return t < seconds_;
    }

    bool poll_input(InputEvent &event) override {
        // Scripted knob walk through the menus: open Settings > Motion, edit
        // tracking gain, toggle play off (ends the first game) and on, close
        // its summary, visit the live view, browse Game history, aim the
        // laser by dragging a finger across the live view, aim it again from
        // the camera view while a menu opens, then open Game modes, pin
        // Circling and look at its settings.
        struct Step { double t; InputEventType type; int delta; int x; int y; };
        static const Step kKnob[] = {
            {3.0, INPUT_CLICK, 0, 0, 0},  {3.4, INPUT_ROTATE, 6, 0, 0}, {3.8, INPUT_CLICK, 0, 0, 0},
            {4.2, INPUT_ROTATE, 2, 0, 0}, {4.6, INPUT_CLICK, 0, 0, 0},  {5.0, INPUT_ROTATE, 1, 0, 0},
            {5.4, INPUT_CLICK, 0, 0, 0},  {5.8, INPUT_ROTATE, 4, 0, 0}, {6.2, INPUT_CLICK, 0, 0, 0},
            {6.6, INPUT_BACK, 0, 0, 0},   {7.0, INPUT_BACK, 0, 0, 0},   {7.4, INPUT_ROTATE, -3, 0, 0},
            {7.8, INPUT_CLICK, 0, 0, 0},  {10.0, INPUT_CLICK, 0, 0, 0}, {10.4, INPUT_BACK, 0, 0, 0},
            {12.0, INPUT_CLICK, 0, 0, 0}, {12.4, INPUT_ROTATE, 1, 0, 0}, {14.0, INPUT_ROTATE, 1, 0, 0},
            {16.0, INPUT_CLICK, 0, 0, 0}, {16.4, INPUT_ROTATE, 5, 0, 0}, {16.8, INPUT_CLICK, 0, 0, 0},
            {17.2, INPUT_ROTATE, 2, 0, 0}, {17.6, INPUT_CLICK, 0, 0, 0}, {18.6, INPUT_ROTATE, 1, 0, 0},
            {19.6, INPUT_CLICK, 0, 0, 0}, {20.0, INPUT_BACK, 0, 0, 0},   {20.4, INPUT_BACK, 0, 0, 0},
            {22.0, INPUT_ROTATE, 1, 0, 0},
            {22.5, INPUT_TOUCH_DOWN, 0, 80, 230},  {23.0, INPUT_TOUCH_MOVE, 0, 160, 200},
            {23.5, INPUT_TOUCH_MOVE, 0, 240, 170}, {24.0, INPUT_TOUCH_MOVE, 0, 320, 150},
            {24.5, INPUT_TOUCH_MOVE, 0, 400, 180}, {25.0, INPUT_TOUCH_UP, 0, 400, 180},
            {29.0, INPUT_ROTATE, 1, 0, 0},
            {29.3, INPUT_AIM_DOWN, 0, 600, 60}, {29.6, INPUT_AIM_MOVE, 0, 560, 90},
            {29.9, INPUT_AIM_MOVE, 0, 520, 120}, {30.2, INPUT_AIM_UP, 0, 520, 120},
            {30.0, INPUT_CLICK, 0, 0, 0}, {30.4, INPUT_ROTATE, 2, 0, 0}, {30.8, INPUT_CLICK, 0, 0, 0},
            {31.2, INPUT_ROTATE, 1, 0, 0}, {31.6, INPUT_CLICK, 0, 0, 0}, {32.0, INPUT_ROTATE, 4, 0, 0},
            {32.4, INPUT_CLICK, 0, 0, 0}, {32.8, INPUT_ROTATE, 2, 0, 0}, {33.6, INPUT_BACK, 0, 0, 0},
            {34.0, INPUT_BACK, 0, 0, 0},  {34.4, INPUT_BACK, 0, 0, 0},
        };
        // Hardware check: calibrate the aim (a person walks through mid-way)
        // and save, laser on and off, tap the touch crosses (x = -1 - cross),
        // apply the fix found and tap again, the knob, the servos, then turn
        // the screen 180 in the Screen test (trying two other fixes first).
        static const Step kHwCheck[] = {
            {1.0, INPUT_CLICK, 0, 0, 0},  {1.3, INPUT_ROTATE, 7, 0, 0}, {1.6, INPUT_CLICK, 0, 0, 0},
            {1.9, INPUT_ROTATE, 2, 0, 0}, {2.2, INPUT_CLICK, 0, 0, 0},  {2.5, INPUT_CLICK, 0, 0, 0},
            {22.0, INPUT_CLICK, 0, 0, 0}, {23.0, INPUT_BACK, 0, 0, 0},
            {23.3, INPUT_ROTATE, 2, 0, 0}, {23.6, INPUT_CLICK, 0, 0, 0}, {24.0, INPUT_CLICK, 0, 0, 0},
            {26.5, INPUT_CLICK, 0, 0, 0}, {28.0, INPUT_BACK, 0, 0, 0},
            {28.3, INPUT_ROTATE, 1, 0, 0}, {28.6, INPUT_CLICK, 0, 0, 0},
            {29.0, INPUT_TOUCH_DOWN, 0, -1, 0}, {29.1, INPUT_TOUCH_UP, 0, -1, 0},
            {29.4, INPUT_TOUCH_DOWN, 0, -2, 0}, {29.5, INPUT_TOUCH_UP, 0, -2, 0},
            {29.8, INPUT_TOUCH_DOWN, 0, -3, 0}, {29.9, INPUT_TOUCH_UP, 0, -3, 0},
            {30.2, INPUT_TOUCH_DOWN, 0, -4, 0}, {30.3, INPUT_TOUCH_UP, 0, -4, 0},
            {30.6, INPUT_TOUCH_DOWN, 0, -5, 0}, {30.7, INPUT_TOUCH_UP, 0, -5, 0},
            {31.2, INPUT_CLICK, 0, 0, 0},
            {31.6, INPUT_TOUCH_DOWN, 0, -1, 0}, {31.7, INPUT_TOUCH_UP, 0, -1, 0},
            {32.0, INPUT_TOUCH_DOWN, 0, -2, 0}, {32.1, INPUT_TOUCH_UP, 0, -2, 0},
            {32.4, INPUT_TOUCH_DOWN, 0, -3, 0}, {32.5, INPUT_TOUCH_UP, 0, -3, 0},
            {32.8, INPUT_TOUCH_DOWN, 0, -4, 0}, {32.9, INPUT_TOUCH_UP, 0, -4, 0},
            {33.2, INPUT_TOUCH_DOWN, 0, -5, 0}, {33.3, INPUT_TOUCH_UP, 0, -5, 0},
            {33.8, INPUT_BACK, 0, 0, 0},
            {34.1, INPUT_ROTATE, 1, 0, 0}, {34.4, INPUT_CLICK, 0, 0, 0}, {34.7, INPUT_ROTATE, 2, 0, 0},
            {35.0, INPUT_ROTATE, -1, 0, 0}, {35.3, INPUT_CLICK, 0, 0, 0}, {35.8, INPUT_BACK, 0, 0, 0},
            {36.1, INPUT_ROTATE, -3, 0, 0}, {36.4, INPUT_CLICK, 0, 0, 0}, {36.7, INPUT_ROTATE, 3, 0, 0},
            {37.0, INPUT_CLICK, 0, 0, 0}, {37.3, INPUT_ROTATE, -2, 0, 0}, {37.6, INPUT_CLICK, 0, 0, 0},
            {39.6, INPUT_BACK, 0, 0, 0},
            {39.9, INPUT_ROTATE, -2, 0, 0}, {40.2, INPUT_CLICK, 0, 0, 0}, {40.5, INPUT_ROTATE, 1, 0, 0},
            {40.8, INPUT_ROTATE, 2, 0, 0}, {41.1, INPUT_ROTATE, -2, 0, 0}, {41.4, INPUT_CLICK, 0, 0, 0},
            {41.7, INPUT_BACK, 0, 0, 0},  {42.0, INPUT_BACK, 0, 0, 0},
        };
        const Step *steps = hw_check_ ? kHwCheck : kKnob;
        const size_t count = hw_check_ ? sizeof(kHwCheck) / sizeof(kHwCheck[0]) : sizeof(kKnob) / sizeof(kKnob[0]);
        const double t = monotonic_time_sec() - start_sec_;
        if (knob_index_ >= count || t < steps[knob_index_].t) return false;
        event.type = steps[knob_index_].type;
        event.delta = steps[knob_index_].delta;
        event.x = steps[knob_index_].x;
        event.y = steps[knob_index_].y;
        if ((event.type == INPUT_TOUCH_DOWN || event.type == INPUT_TOUCH_UP) && event.x < 0) {
            // A finger on a Hardware check touch cross, as a turned panel reports it.
            const cv::Point raw = untouch(HwCheck::touch_target(-1 - event.x));
            event.x = raw.x;
            event.y = raw.y;
        }
        fprintf(stderr, "SIM t=%.1fs: input %s %d (%d,%d)\n", t, input_event_name(event.type), event.delta,
                event.x, event.y);
        knob_index_++;
        return true;
    }

private:
    // Where a panel turned by touch_turned_ (and skewed by touch_skew_)
    // reports a touch on screen point p: the inverse of the touch fixes that
    // would line it up (undo the skew, mirror, then swap).
    cv::Point untouch(const cv::Point &p) const {
        const float w = (float)Ui::kWidth, h = (float)Ui::kHeight;
        float x = (float)p.x, y = (float)p.y;
        if (touch_skew_) {
            x = (x - kSkewOffsetX) / kSkewScaleX;
            y = (y - kSkewOffsetY) / kSkewScaleY;
        }
        if (touch_turned_ & TOUCH_MIRROR_X) x = w - 1.0f - x;
        if (touch_turned_ & TOUCH_MIRROR_Y) y = h - 1.0f - y;
        if (touch_turned_ & TOUCH_SWAP_XY) {
            const float nx = y * w / h;
            const float ny = x * h / w;
            x = nx;
            y = ny;
        }
        return cv::Point((int)lroundf(x), (int)lroundf(y));
    }

    // Scenario, as fractions of the run: cat plays alone, a person arrives,
    // the cat leaves (bait), then everyone leaves. The Hardware check run
    // starts with the room empty, as the tests ask, and has the cat and then
    // a person walk through mid-calibration.
    void run_script(double t) {
        if (hw_check_) {
            if (script_step_ == 0) { log_step(t, "cat out"); world_->set_cat_visible(false); script_step_++; }
            if (script_step_ == 1 && t >= 5.0) { log_step(t, "cat in"); world_->set_cat_visible(true); script_step_++; }
            if (script_step_ == 2 && t >= 6.5) { log_step(t, "cat out"); world_->set_cat_visible(false); script_step_++; }
            if (script_step_ == 3 && t >= 7.0) { log_step(t, "person in"); world_->set_person_visible(true); script_step_++; }
            if (script_step_ == 4 && t >= 8.5) { log_step(t, "person out"); world_->set_person_visible(false); script_step_++; }
            return;
        }
        const double f = t / seconds_;
        if (script_step_ == 0 && f >= 0.0) { log_step(t, "cat in"); world_->set_cat_visible(true); script_step_++; }
        if (script_step_ == 1 && f >= 0.45) { log_step(t, "person in"); world_->set_person_visible(true); script_step_++; }
        if (script_step_ == 2 && f >= 0.55) { log_step(t, "cat out"); world_->set_cat_visible(false); script_step_++; }
        if (script_step_ == 3 && f >= 0.80) { log_step(t, "person out"); world_->set_person_visible(false); script_step_++; }
    }

    void log_step(double t, const char *what) {
        fprintf(stderr, "SIM t=%.1fs: %s\n", t, what);
    }

    SimWorld *world_;
    double seconds_;
    const char *snapshot_dir_;
    double snapshot_every_;
    double start_sec_;
    double next_snapshot_sec_;
    int script_step_;
    size_t knob_index_;
    bool live_view_;
    bool hw_check_;
    int touch_turned_;
    bool touch_skew_;
};

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--headless] [--seconds N] [--snapshots DIR] [--snapshot-every S] [--config FILE|none]\n"
            "          [--history FILE|none] [--analog] [--seed N] [--brightness P]\n"
            "          [--miswire pan,tilt,swap] [--hw-check [--touch-turned N] [--touch-skew]]\n"
            "          [--camera-turned N] [--camera-flip N] [--no-camera]\n"
            "          [--clips DIR|none] [--record] [--replay CLIP_DIR [--tune-dot]]\n"
            "  --miswire: pretend the servos turn the wrong way (pan, tilt) or are plugged into\n"
            "             each other's sockets (swap), for Hardware check > Calibrate aim.\n"
            "  --hw-check: headless only; run every Hardware check test instead of the play script.\n"
            "  --touch-turned: how that run's pretend touch panel is turned (0-7, as Touch orientation).\n"
            "  --touch-skew: and it reads a little stretched and shifted, as a real resistive panel does.\n"
            "  --camera-turned: pretend the camera is mounted turned (0-3, as Camera picture).\n"
            "  --camera-flip: set Hardware check > Camera picture (0-3) for this run.\n"
            "  --no-camera: no camera at all, as on the bench before it is plugged in.\n"
            "  --clips: where Record a clip saves (default gatoino-sim-clips; headless: none).\n"
            "  --record: start recording a clip right away.\n"
            "  --replay: play a clip recorded on the toy (a clip-... folder) and score the Dot finder\n"
            "            settings on it; with --headless, just print the score.\n"
            "  --tune-dot: with --replay, search for the Dot finder settings that suit the clip best,\n"
            "              print them and save them to the --config file if one is given.\n%s",
            argv0, kHelp);
}

// Where interactive runs keep settings and game history between runs: the
// working directory on Linux, %APPDATA%\Gatoino on Windows (so it does not
// matter where the .exe was unzipped). settings/history saving creates the
// folder on first save.
static std::string sim_data_path(const char *name) {
#ifdef _WIN32
    const char *appdata = getenv("APPDATA");
    if (appdata != NULL && appdata[0] != '\0') return std::string(appdata) + "/Gatoino/" + name;
#endif
    return name;
}

static void print_dot_finder(const char *label, const DotFinderConfig &d) {
    fprintf(stderr,
            "%s: dot.min_saturation=%d dot.min_brightness=%d dot.hue_width=%d dot.min_area=%.0f "
            "dot.max_area=%.0f dot.min_roundness=%.2f dot.min_redness=%.0f\n",
            label, d.min_saturation, d.min_brightness, d.hue_width, d.min_area, d.max_area, d.min_roundness,
            d.min_redness);
}

static void print_dot_score(const char *label, const DotScore &s) {
    fprintf(stderr,
            "%s: found %.0f%% of %d laser-on frames%s, false dot in %.0f%% of %d laser-off frames%s\n", label,
            100.0f * s.found_rate(), s.on_frames, s.calibrated ? " near the aim" : "", 100.0f * s.false_rate(),
            s.off_frames, s.calibrated ? "" : " (clip not calibrated: positions not checked)");
}

static void tune_progress(float done, void *user) {
    int *last = (int *)user;
    const int pct = (int)(done * 100.0f);
    if (pct / 10 != *last / 10) fprintf(stderr, "Tuning... %d%%\n", pct);
    *last = pct;
}

// --replay: score or tune the Dot finder on a recorded clip, or play it
// through the control loop in the window.
static int run_replay(GatoinoConfig *config, const char *dir, bool headless, bool tune, bool save_tuned) {
    Clip clip;
    std::string error;
    if (!clip_load(dir, &clip, &error)) {
        fprintf(stderr, "Replay: %s\n", error.c_str());
        return -1;
    }
    fprintf(stderr, "Replay: %s, %zu frames over %.0f s, %dx%d%s\n", clip.dir.c_str(), clip.rows.size(),
            clip.seconds(), clip.size.width, clip.size.height,
            clip.calibrated ? ", calibrated" : ", not calibrated");

    if (tune) {
        DotFinderConfig finder = config->dot;
        DotScore before, after;
        int last = -1;
        if (!clip_tune_dot_finder(clip, &finder, &before, &after, &error, tune_progress, &last)) {
            fprintf(stderr, "Replay: can't tune on this clip: %s\n", error.c_str());
            return -1;
        }
        print_dot_finder("DOT FINDER BEFORE", config->dot);
        print_dot_score("DOT FINDER SCORE BEFORE", before);
        print_dot_finder("DOT FINDER AFTER", finder);
        print_dot_score("DOT FINDER SCORE AFTER", after);
        config->dot = finder;
        // Saved only to a settings file named with --config: give it a copy
        // of the toy's own settings file, then copy that back to the toy.
        if (save_tuned && config->settings_path != NULL) {
            if (settings_save(config, config->settings_path) != 0) return -1;
            fprintf(stderr, "Saved to %s. Copy it back to the toy (/etc/gatoino/settings.conf) and restart the app.\n",
                    config->settings_path);
        } else {
            fprintf(stderr, "Not saved (no --config file). Set these in the toy's Settings > Dot finder.\n");
        }
        if (after.found_rate() < 0.5f) {
            fprintf(stderr, "The dot finder still misses the dot in most frames. Is the laser bright enough for the "
                            "camera, and does the clip show the dot?\n");
        }
        return 0;
    }
    if (headless) {
        print_dot_finder("DOT FINDER", config->dot);
        print_dot_score("DOT FINDER SCORE", clip_score_dot_finder(clip, config->dot));
        return 0;
    }

    ReplaySource replay(&clip, config);
    InferenceWorker worker;
    if (inference_worker_start(&worker, ReplaySource::detect, &replay) < 0) {
        fprintf(stderr, "Failed to start inference thread.\n");
        return -1;
    }
    fputs("Replay: the clip loops. Change Settings > Dot finder on the right and watch the score at the bottom\n"
          "        of the camera view. The servo and laser commands go nowhere.\n", stderr);
    DesktopFrontend frontend(NULL);
    frontend.set_replay(&replay);
    const int rc = run_control_loop(config, replay, &worker, replay, frontend, &g_stop);
    cv::destroyAllWindows();
    inference_worker_stop(&worker);
    return rc;
}

int main(int argc, char **argv) {
    signal(SIGINT, handle_sigint);

    bool headless = false;
    double seconds = 40.0;
    const char *snapshot_dir = NULL;
    double snapshot_every = 2.0;
    int brightness_arg = -1;
    bool analog_arg = false;
    bool config_given = false;
    bool history_given = false;
    unsigned int seed = (unsigned int)time(NULL);
    const char *miswire = "";
    bool hw_check = false;
    bool seconds_given = false;
    int touch_turned = 0;
    bool touch_skew = false;
    int camera_turned = 0;
    int camera_flip_arg = -1;
    bool no_camera = false;
    const char *clips_arg = NULL;
    bool record = false;
    const char *replay_dir = NULL;
    bool tune_dot = false;

    GatoinoConfig config;
    config_set_defaults(&config);
    config.model_path = "sim";
    config.hardware.camera_device = "sim";

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--headless") == 0) {
            headless = true;
        } else if (strcmp(arg, "--seconds") == 0 && i + 1 < argc) {
            seconds = atof(argv[++i]);
            seconds_given = true;
        } else if (strcmp(arg, "--miswire") == 0 && i + 1 < argc) {
            miswire = argv[++i];
        } else if (strcmp(arg, "--hw-check") == 0) {
            hw_check = true;
        } else if (strcmp(arg, "--clips") == 0 && i + 1 < argc) {
            clips_arg = argv[++i];
        } else if (strcmp(arg, "--record") == 0) {
            record = true;
        } else if (strcmp(arg, "--replay") == 0 && i + 1 < argc) {
            replay_dir = argv[++i];
        } else if (strcmp(arg, "--tune-dot") == 0) {
            tune_dot = true;
        } else if (strcmp(arg, "--camera-turned") == 0 && i + 1 < argc) {
            camera_turned = atoi(argv[++i]) % CAMERA_FLIP_COUNT;
        } else if (strcmp(arg, "--camera-flip") == 0 && i + 1 < argc) {
            camera_flip_arg = atoi(argv[++i]) % CAMERA_FLIP_COUNT;
        } else if (strcmp(arg, "--no-camera") == 0) {
            no_camera = true;
        } else if (strcmp(arg, "--touch-skew") == 0) {
            touch_skew = true;
        } else if (strcmp(arg, "--touch-turned") == 0 && i + 1 < argc) {
            touch_turned = atoi(argv[++i]) & (TOUCH_ORIENTATION_COUNT - 1);
        } else if (strcmp(arg, "--snapshots") == 0 && i + 1 < argc) {
            snapshot_dir = argv[++i];
            mkdir(snapshot_dir, 0755);
        } else if (strcmp(arg, "--snapshot-every") == 0 && i + 1 < argc) {
            snapshot_every = atof(argv[++i]);
        } else if (strcmp(arg, "--config") == 0 && i + 1 < argc) {
            const char *path = argv[++i];
            config.settings_path = strcmp(path, "none") == 0 ? NULL : path;
            config_given = true;
        } else if (strcmp(arg, "--history") == 0 && i + 1 < argc) {
            const char *path = argv[++i];
            config.history_path = strcmp(path, "none") == 0 ? NULL : path;
            history_given = true;
        } else if (strcmp(arg, "--analog") == 0) {
            analog_arg = true;
        } else if (strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--brightness") == 0 && i + 1 < argc) {
            brightness_arg = (int)strtoul(argv[++i], NULL, 10);
        } else {
            print_usage(argv[0]);
            return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0 ? 0 : -1;
        }
    }

    // Interactive runs remember settings and game history (see sim_data_path);
    // headless runs only touch a file when one is named, so runs stay repeatable.
    const std::string default_settings = sim_data_path("gatoino-sim.conf");
    const std::string default_history = sim_data_path("gatoino-sim-history.csv");
    if (!config_given) config.settings_path = headless ? NULL : default_settings.c_str();
    if (!history_given) config.history_path = headless ? NULL : default_history.c_str();
    if (settings_load(&config, config.settings_path) < 0) return -1;
    // CLI flags win over the settings file.
    if (brightness_arg >= 0) config.laser.brightness_percent = (unsigned int)brightness_arg;
    if (analog_arg) config.servo.analog_mode = true;
    if (camera_flip_arg >= 0) config.hardware.camera_flip = camera_flip_arg;
    // Clips go next to the binary; headless runs only record when asked.
    config.clips_dir = (headless && !record) ? NULL : "gatoino-sim-clips";
    if (clips_arg != NULL) config.clips_dir = strcmp(clips_arg, "none") == 0 ? NULL : clips_arg;

    if (replay_dir != NULL) return run_replay(&config, replay_dir, headless, tune_dot, config_given) == 0 ? 0 : 1;
    if (tune_dot) {
        fprintf(stderr, "--tune-dot needs --replay CLIP_DIR\n");
        return 1;
    }

    srand(seed);
    fprintf(stderr, "Gatoino sim: seed=%u %s\n", seed, headless ? "headless" : "interactive");
    if (!headless) fputs(kHelp, stderr);

    SimWorld world(640, 480, seed);
    world.set_rails(true);  // the device powers the rails during rig bring-up
    world.set_miswired(strstr(miswire, "pan") != NULL, strstr(miswire, "tilt") != NULL,
                       strstr(miswire, "swap") != NULL);
    if (miswire[0]) fprintf(stderr, "Gatoino sim: servos miswired (%s)\n", miswire);
    world.set_camera_turned(camera_turned);
    if (camera_turned) fprintf(stderr, "Gatoino sim: camera mounted turned (%d)\n", camera_turned);
    // No camera at all: as on the bench before it is plugged in.
    if (no_camera) world.set_camera_stalled(true);
    if (hw_check && !seconds_given) seconds = 43.0;

    InferenceWorker worker;
    if (inference_worker_start(&worker, sim_detect, &world) < 0) {
        fprintf(stderr, "Failed to start inference thread.\n");
        return -1;
    }

    ClipRecorder recorder(&config);
    ClipRecorder *clips = config.clips_dir != NULL ? &recorder : NULL;
    if (record && (clips == NULL || !clips->start(monotonic_time_sec()))) {
        fprintf(stderr, "%s\n", clips ? clips->last_result().c_str() : "Can't record: --clips none");
    }

    int rc;
    if (headless) {
        HeadlessFrontend frontend(&world, seconds, snapshot_dir, snapshot_every, hw_check, touch_turned, touch_skew);
        rc = run_control_loop(&config, world, &worker, world, frontend, &g_stop, clips);
    } else {
        DesktopFrontend frontend(&world);
        rc = run_control_loop(&config, world, &worker, world, frontend, &g_stop, clips);
        cv::destroyAllWindows();
    }
    inference_worker_stop(&worker);
    if (clips != NULL && clips->recording()) clips->stop();

    if (headless && hw_check) {
        fprintf(stderr,
                "HW CHECK RESULT reverse_pan=%d reverse_tilt=%d swap_axes=%d calibration=(%.5f, %.5f, %.3f, %.3f) "
                "touch_orientation=%d touch_fix=(x*%.3f%+.1f, y*%.3f%+.1f) screen_fix=%d camera_flip=%d\n",
                config.servo.reverse_pan, config.servo.reverse_tilt, config.servo.swap_axes,
                config.calibration.x_per_deg, config.calibration.y_per_deg, config.calibration.center_x,
                config.calibration.center_y, config.ui.touch_orientation, config.ui.touch_scale_x,
                config.ui.touch_offset_x, config.ui.touch_scale_y, config.ui.touch_offset_y, config.ui.screen_fix,
                config.hardware.camera_flip);
    }

    const SimStats s = world.stats();
    const double denom = s.frames > 0 ? (double)s.frames : 1.0;
    fprintf(stderr,
            "SIM SUMMARY frames=%lu laser_on=%.0f%% laser_near_cat=%.0f%% cat_chasing=%.0f%% pounces=%lu "
            "catches=%lu dot_on_cat_frames=%lu dot_on_person_frames=%lu\n",
            s.frames, 100.0 * s.laser_on_frames / denom, 100.0 * s.laser_near_cat_frames / denom,
            100.0 * s.chase_frames / denom, s.pounces, s.catches, s.laser_on_cat_frames,
            s.laser_on_person_frames);
    if (no_camera) {
        fprintf(stderr, "NO CAMERA servo_moves=%lu laser_on=%lu\n", s.servo_moves_no_camera, s.laser_on_no_camera);
    }
    return rc;
}
