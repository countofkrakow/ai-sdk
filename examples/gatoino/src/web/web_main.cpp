/*
 * Gatoino in the browser.
 *
 * The desktop simulator (sim/sim_main.cpp) compiled to WebAssembly with
 * Emscripten: the same control loop, behaviours, UI and simulated room.
 * The page (web/index.html) draws the camera view and the toy's screen on
 * two canvases and forwards keys, taps and drags to the functions below.
 * Settings and game history live in the browser's IndexedDB, so they
 * survive a reload. Build with `make web`.
 *
 * The control loop is a plain while loop. Asyncify lets present() hand the
 * browser its turn (drawing, input) once per tick and pick up where it was.
 */

#include <emscripten.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <deque>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "app/control_loop.h"
#include "app/ports.h"
#include "config.h"
#include "settings.h"
#include "sim/sim_world.h"
#include "util/common.h"
#include "vision/inference_worker.h"

namespace {

const double kTickSec = 0.033;          // about the camera's frame rate
const double kPersistEverySec = 3.0;    // how often settings and history are flushed to IndexedDB

volatile sig_atomic_t g_stop = 0;

// Mounts IndexedDB at /data and loads what an earlier visit saved. Returns
// 0 when storage is unavailable (private mode, a sandboxed frame): the app
// still runs, it just forgets settings on reload.
EM_ASYNC_JS(int, mount_storage, (), {
    try { FS.mkdir('/data'); } catch (e) {}
    try { FS.mount(IDBFS, {}, '/data'); } catch (e) { return 0; }
    return await new Promise(function(resolve) {
        FS.syncfs(true, function(err) { resolve(err ? 0 : 1); });
    });
});

EM_JS(void, persist_storage, (), {
    if (Module.gatoinoSyncing) return;
    Module.gatoinoSyncing = true;
    FS.syncfs(false, function(err) { Module.gatoinoSyncing = false; });
});

// Hands an RGBA image to the page, which draws it on the named canvas.
EM_JS(void, draw_rgba, (int which, const unsigned char *pixels, int width, int height), {
    if (Module.gatoinoDraw) {
        Module.gatoinoDraw(which, new Uint8ClampedArray(HEAPU8.buffer, pixels, width * height * 4), width, height);
    }
});

class WebFrontend : public Frontend {
public:
    explicit WebFrontend(bool persist)
        : persist_(persist), live_view_(false), last_tick_end_sec_(monotonic_time_sec()),
          last_persist_sec_(last_tick_end_sec_) {}

    // The page shows the camera as the live feed: beside the toy's screen
    // while that shows its menus, and alone, full size, while the toy's
    // live view is open.
    bool shows_camera() const override { return true; }
    void set_live_view_open(bool open) override {
        if (open == live_view_) return;
        live_view_ = open;
        EM_ASM({ if (Module.gatoinoLiveView) Module.gatoinoLiveView($0); }, open ? 1 : 0);
    }

    bool present(const cv::Mat &debug_view, const cv::Mat &screen) override {
        draw(0, debug_view);
        if (!live_view_) draw(1, screen);

        const double now = monotonic_time_sec();
        if (persist_ && now - last_persist_sec_ >= kPersistEverySec) {
            persist_storage();
            last_persist_sec_ = now;
        }

        // Give the browser its turn until the next tick is due.
        const double wait_sec = kTickSec - (now - last_tick_end_sec_);
        emscripten_sleep(wait_sec > 0.001 ? (unsigned int)(wait_sec * 1000.0) : 1);
        last_tick_end_sec_ = monotonic_time_sec();
        return true;
    }

    bool poll_input(InputEvent &event) override {
        if (pending_.empty()) return false;
        event = pending_.front();
        pending_.pop_front();
        return true;
    }

    void push(InputEventType type, int delta, int x, int y) {
        InputEvent e;
        e.type = type;
        e.delta = delta;
        e.x = x;
        e.y = y;
        pending_.push_back(e);
    }

private:
    void draw(int which, const cv::Mat &bgr) {
        cv::Mat &rgba = which == 0 ? rgba_camera_ : rgba_screen_;
        cv::cvtColor(bgr, rgba, cv::COLOR_BGR2RGBA);
        draw_rgba(which, rgba.data, rgba.cols, rgba.rows);
    }

    bool persist_;
    bool live_view_;
    double last_tick_end_sec_;
    double last_persist_sec_;
    cv::Mat rgba_camera_;
    cv::Mat rgba_screen_;
    std::deque<InputEvent> pending_;
};

SimWorld *g_world = NULL;
WebFrontend *g_frontend = NULL;
bool g_dragging_cat = false;

}  // namespace

// Called by the page. They run between ticks, while the loop is paused.
extern "C" {

// The knob: kind 0 = turn by delta detents, 1 = press, 2 = long press (back).
EMSCRIPTEN_KEEPALIVE void gatoino_knob(int kind, int delta) {
    if (g_frontend == NULL) return;
    if (kind == 0) g_frontend->push(INPUT_ROTATE, delta, 0, 0);
    else if (kind == 1) g_frontend->push(INPUT_CLICK, 0, 0, 0);
    else g_frontend->push(INPUT_BACK, 0, 0, 0);
}

// The touchscreen, in screen pixels (480x320): phase 0 = down, 1 = move, 2 = up.
EMSCRIPTEN_KEEPALIVE void gatoino_touch(int phase, int x, int y) {
    if (g_frontend == NULL) return;
    const InputEventType type = phase == 0 ? INPUT_TOUCH_DOWN : (phase == 1 ? INPUT_TOUCH_MOVE : INPUT_TOUCH_UP);
    g_frontend->push(type, 0, x, y);
}

// Aiming the laser from the camera view, in camera pixels (640x480): phase
// 0 = press, 1 = move, 2 = release. Opens the live view on the toy's screen.
EMSCRIPTEN_KEEPALIVE void gatoino_aim(int phase, int x, int y) {
    if (g_frontend == NULL) return;
    const InputEventType type = phase == 0 ? INPUT_AIM_DOWN : (phase == 1 ? INPUT_AIM_MOVE : INPUT_AIM_UP);
    g_frontend->push(type, 0, x, y);
}

// Dragging the cat around the camera view, in camera pixels (640x480):
// phase 0 = grab (returns 1 when the point is on the cat), 1 = move, 2 = let
// go, 3 = only ask whether the point is on the cat (for the cursor).
EMSCRIPTEN_KEEPALIVE int gatoino_drag_cat(int phase, float x, float y) {
    if (g_world == NULL) return 0;
    if (phase == 3) {
        const SimTruth t = g_world->truth();
        return t.cat_visible && t.cat.contains(cv::Point2f(x, y)) ? 1 : 0;
    }
    if (phase == 0) {
        const SimTruth t = g_world->truth();
        g_dragging_cat = t.cat_visible && t.cat.contains(cv::Point2f(x, y));
    } else if (phase == 1 && g_dragging_cat) {
        g_world->drag_cat_to(x, y);
    } else if (phase == 2 && g_dragging_cat) {
        g_dragging_cat = false;
        g_world->release_cat();
    }
    return g_dragging_cat ? 1 : 0;
}

// Room controls: 0 = cat in/out, 1 = person in/out, 2 = person waves.
EMSCRIPTEN_KEEPALIVE void gatoino_room(int what) {
    if (g_world == NULL) return;
    if (what == 0) {
        g_world->set_cat_visible(!g_world->cat_visible());
    } else if (what == 1) {
        const bool in = !g_world->person_visible();
        g_world->set_person_visible(in);
        if (!in) g_world->set_person_waving(false);
    } else if (what == 2) {
        g_world->set_person_visible(true);
        g_world->set_person_waving(!g_world->person_waving());
    }
}

// Bit 0 = cat in, bit 1 = person in, bit 2 = person waving.
EMSCRIPTEN_KEEPALIVE int gatoino_room_state(void) {
    if (g_world == NULL) return 0;
    return (g_world->cat_visible() ? 1 : 0) | (g_world->person_visible() ? 2 : 0) |
           (g_world->person_waving() ? 4 : 0);
}

// Flushes settings and history now (the page calls this when it is hidden).
EMSCRIPTEN_KEEPALIVE void gatoino_persist(void) {
    persist_storage();
}

}  // extern "C"

int main() {
    const bool persist = mount_storage() != 0;
    if (!persist) fprintf(stderr, "Storage unavailable: settings and history last until the page is closed.\n");

    GatoinoConfig config;
    config_set_defaults(&config);
    config.model_path = "sim";
    config.hardware.camera_device = "sim";
    config.settings_path = "/data/gatoino-sim.conf";
    config.history_path = "/data/gatoino-sim-history.csv";
    if (settings_load(&config, config.settings_path) < 0) {
        config_set_defaults(&config);
        config.settings_path = "/data/gatoino-sim.conf";
        config.history_path = "/data/gatoino-sim-history.csv";
    }
    // The frontend paces the loop (and yields to the browser), not usleep.
    config.loop.loop_sleep_us = 0;

    const unsigned int seed = (unsigned int)time(NULL);
    srand(seed);
    fprintf(stderr, "Gatoino web: seed=%u\n", seed);

    static SimWorld world(640, 480, seed);
    world.set_rails(true);  // the device powers the rails during rig bring-up
    g_world = &world;

    static InferenceWorker worker;
    inference_worker_start(&worker, sim_detect, &world);

    static WebFrontend frontend(persist);
    g_frontend = &frontend;
    EM_ASM({ if (Module.gatoinoStarted) Module.gatoinoStarted(); });

    return run_control_loop(&config, world, &worker, world, frontend, &g_stop);
}
