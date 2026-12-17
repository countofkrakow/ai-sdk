/*
 * Gatoino desktop simulator.
 *
 * Runs the real control loop, supervisor and play behaviours against a
 * simulated room (sim/sim_world.cpp) so the app can be developed and tested
 * on a PC with no board, NPU or hat. Build with `make sim`.
 *
 *   gatoino-sim                      interactive window
 *   gatoino-sim --headless [--seconds N] [--snapshots DIR]
 *                                    scripted run, prints a summary
 */

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include <deque>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app/control_loop.h"
#include "app/ports.h"
#include "config.h"
#include "sim/sim_world.h"
#include "util/common.h"
#include "vision/inference_worker.h"

static volatile sig_atomic_t g_stop = 0;

static void handle_sigint(int signum) {
    (void)signum;
    g_stop = 1;
}

static const char *kWindow = "Gatoino sim";

static const char *kHelp =
    "Keys: a/d or arrows = turn knob, Enter/space = click, b/Backspace = long press (back)\n"
    "      c = cat in/out, p = person in/out, w = person waves, x = stall camera, q/Esc = quit\n"
    "Mouse: drag the cat.\n";

// Interactive window: shows the debug view, maps keys to knob events and sim
// controls, and lets the mouse drag the cat.
class DesktopFrontend : public Frontend {
public:
    explicit DesktopFrontend(SimWorld *world) : world_(world), dragging_(false) {
        cv::namedWindow(kWindow, cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback(kWindow, &DesktopFrontend::on_mouse, this);
    }

    bool present(const cv::Mat &debug_view) override {
        cv::Mat view = debug_view.clone();
        char line[160];
        snprintf(line, sizeof(line), "cat: %s  person: %s%s%s",
                 world_->cat_mode_name(),
                 world_->person_visible() ? "in" : "out",
                 world_->person_waving() ? " (waving)" : "",
                 world_->camera_stalled() ? "  CAMERA STALLED" : "");
        cv::putText(view, line, cv::Point(8, view.rows - 10), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(30, 30, 30), 1);
        cv::imshow(kWindow, view);

        const int key = cv::waitKeyEx(1);
        return handle_key(key);
    }

    bool poll_input(InputEvent &event) override {
        if (pending_.empty()) return false;
        event = pending_.front();
        pending_.pop_front();
        return true;
    }

    // The control loop only presents while frames arrive; keep the window
    // responsive during a simulated camera stall.
    bool pump_while_stalled() {
        return handle_key(cv::waitKeyEx(30));
    }

private:
    void push(InputEventType type, int delta) {
        InputEvent e;
        e.type = type;
        e.delta = delta;
        e.x = 0;
        e.y = 0;
        pending_.push_back(e);
    }

    bool handle_key(int key) {
        if (key < 0) return true;
        switch (key) {
            case 'q': case 'Q': case 27: return false;
            case 'a': case 65361: case 2424832: push(INPUT_ROTATE, -1); break;   // left arrow (GTK / Win)
            case 'd': case 65363: case 2555904: push(INPUT_ROTATE, +1); break;   // right arrow
            case 13: case 10: case ' ': push(INPUT_CLICK, 0); break;
            case 'b': case 8: push(INPUT_BACK, 0); break;
            case 'c': world_->set_cat_visible(!world_->cat_visible()); break;
            case 'p': world_->set_person_visible(!world_->person_visible()); break;
            case 'w':
                world_->set_person_visible(true);
                world_->set_person_waving(!world_->person_waving());
                break;
            case 'x': world_->set_camera_stalled(!world_->camera_stalled()); break;
            default: break;
        }
        return true;
    }

    static void on_mouse(int event, int x, int y, int flags, void *userdata) {
        (void)flags;
        DesktopFrontend *self = (DesktopFrontend *)userdata;
        if (event == cv::EVENT_LBUTTONDOWN) {
            const SimTruth t = self->world_->truth();
            if (t.cat_visible && t.cat.contains(cv::Point2f((float)x, (float)y))) {
                self->dragging_ = true;
            }
        } else if (event == cv::EVENT_MOUSEMOVE && self->dragging_) {
            self->world_->drag_cat_to((float)x, (float)y);
        } else if (event == cv::EVENT_LBUTTONUP && self->dragging_) {
            self->dragging_ = false;
            self->world_->release_cat();
        }
    }

    SimWorld *world_;
    bool dragging_;
    std::deque<InputEvent> pending_;
};

// No window: plays a fixed scenario for regression runs and CI, optionally
// saving the debug view every two seconds.
class HeadlessFrontend : public Frontend {
public:
    HeadlessFrontend(SimWorld *world, double seconds, const char *snapshot_dir)
        : world_(world), seconds_(seconds), snapshot_dir_(snapshot_dir),
          start_sec_(monotonic_time_sec()), next_snapshot_sec_(0.0), script_step_(0),
          knob_script_done_(false) {}

    bool present(const cv::Mat &debug_view) override {
        const double t = monotonic_time_sec() - start_sec_;
        run_script(t);
        if (snapshot_dir_ != NULL && t >= next_snapshot_sec_) {
            char path[512];
            snprintf(path, sizeof(path), "%s/sim_%05.1fs.jpg", snapshot_dir_, t);
            cv::imwrite(path, debug_view);
            next_snapshot_sec_ += 2.0;
        }
        return t < seconds_;
    }

    bool poll_input(InputEvent &event) override {
        // Exercise the input plumbing once, a few seconds in.
        const double t = monotonic_time_sec() - start_sec_;
        if (knob_script_done_ || t < 3.0) return false;
        static const InputEventType kScript[] = {INPUT_ROTATE, INPUT_CLICK, INPUT_BACK};
        static int index = 0;
        event.type = kScript[index];
        event.delta = (kScript[index] == INPUT_ROTATE) ? 1 : 0;
        event.x = 0;
        event.y = 0;
        if (++index == 3) knob_script_done_ = true;
        return true;
    }

private:
    // Scenario, as fractions of the run: cat plays alone, a person arrives,
    // the cat leaves (bait), the person waves, then everyone leaves.
    void run_script(double t) {
        const double f = t / seconds_;
        if (script_step_ == 0 && f >= 0.0) { log_step(t, "cat in"); world_->set_cat_visible(true); script_step_++; }
        if (script_step_ == 1 && f >= 0.45) { log_step(t, "person in"); world_->set_person_visible(true); script_step_++; }
        if (script_step_ == 2 && f >= 0.55) { log_step(t, "cat out"); world_->set_cat_visible(false); script_step_++; }
        if (script_step_ == 3 && f >= 0.70) { log_step(t, "person waves"); world_->set_person_waving(true); script_step_++; }
        if (script_step_ == 4 && f >= 0.80) {
            log_step(t, "person out");
            world_->set_person_waving(false);
            world_->set_person_visible(false);
            script_step_++;
        }
    }

    void log_step(double t, const char *what) {
        fprintf(stderr, "SIM t=%.1fs: %s\n", t, what);
    }

    SimWorld *world_;
    double seconds_;
    const char *snapshot_dir_;
    double start_sec_;
    double next_snapshot_sec_;
    int script_step_;
    bool knob_script_done_;
};

// Wraps the world as FrameSource so the window keeps pumping events while
// the simulated camera is stalled.
class InteractiveFrames : public FrameSource {
public:
    InteractiveFrames(SimWorld *world, DesktopFrontend *frontend) : world_(world), frontend_(frontend) {}
    bool read(cv::Mat &frame) override {
        if (world_->read(frame)) return true;
        if (!frontend_->pump_while_stalled()) g_stop = 1;
        return false;
    }

private:
    SimWorld *world_;
    DesktopFrontend *frontend_;
};

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [--headless] [--seconds N] [--snapshots DIR] [--analog] [--seed N] [--brightness P]\n%s",
            argv0, kHelp);
}

int main(int argc, char **argv) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sigint;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);

    bool headless = false;
    double seconds = 40.0;
    const char *snapshot_dir = NULL;
    unsigned int seed = (unsigned int)time(NULL);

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
        } else if (strcmp(arg, "--snapshots") == 0 && i + 1 < argc) {
            snapshot_dir = argv[++i];
            mkdir(snapshot_dir, 0755);
        } else if (strcmp(arg, "--analog") == 0) {
            config.servo.analog_mode = true;
        } else if (strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--brightness") == 0 && i + 1 < argc) {
            config.laser.brightness_percent = (unsigned int)strtoul(argv[++i], NULL, 10);
        } else {
            print_usage(argv[0]);
            return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0 ? 0 : -1;
        }
    }

    srand(seed);
    fprintf(stderr, "Gatoino sim: seed=%u %s\n", seed, headless ? "headless" : "interactive");
    if (!headless) fputs(kHelp, stderr);

    SimWorld world(640, 480, seed);
    world.set_rails(true);  // the device powers the rails during rig bring-up

    InferenceWorker worker;
    if (inference_worker_start(&worker, sim_detect, &world) < 0) {
        fprintf(stderr, "Failed to start inference thread.\n");
        return -1;
    }

    int rc;
    if (headless) {
        HeadlessFrontend frontend(&world, seconds, snapshot_dir);
        rc = run_control_loop(&config, world, &worker, world, frontend, &g_stop);
    } else {
        DesktopFrontend frontend(&world);
        InteractiveFrames frames(&world, &frontend);
        rc = run_control_loop(&config, frames, &worker, world, frontend, &g_stop);
        cv::destroyAllWindows();
    }
    inference_worker_stop(&worker);

    const SimStats s = world.stats();
    const double denom = s.frames > 0 ? (double)s.frames : 1.0;
    fprintf(stderr,
            "SIM SUMMARY frames=%lu laser_on=%.0f%% laser_near_cat=%.0f%% cat_chasing=%.0f%% pounces=%lu\n",
            s.frames, 100.0 * s.laser_on_frames / denom, 100.0 * s.laser_near_cat_frames / denom,
            100.0 * s.chase_frames / denom, s.pounces);
    return rc;
}
