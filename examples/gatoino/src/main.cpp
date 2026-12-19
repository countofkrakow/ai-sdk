/*
 * Gatoino: camera-guided laser cat toy (device build).
 *
 * - The main thread runs the control loop (app/control_loop.cpp): capture,
 *   laser-dot detection, supervisor, behaviour, and is the only writer to
 *   servos and laser.
 * - The inference worker runs YOLOv5 on the NPU on the latest submitted frame
 *   and publishes cat/person detections back.
 *
 * This file wires the loop to the real camera, the v4 hat, its screen and
 * the knob. The desktop simulator (sim/sim_main.cpp) wires the same loop to
 * a fake room.
 */

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <deque>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <awnn_lib.h>

#include "app/clip_recorder.h"
#include "app/control_loop.h"
#include "app/hw_check.h"
#include "app/ports.h"
#include "config.h"
#include "hw/camera.h"
#include "hw/encoder.h"
#include "hw/hat_screen.h"
#include "hw/rig.h"
#include "settings.h"
#include "ui/ui.h"
#include "vision/inference_worker.h"
#include "vision/npu_detector.h"

static volatile sig_atomic_t g_sigint_received = 0;

static void handle_sigint(int signum) {
    (void)signum;
    g_sigint_received = 1;
}

class RigActuators : public Actuators {
public:
    explicit RigActuators(Rig *rig) : rig_(rig) {}
    int set_angles(float pan_deg, float tilt_deg) override { return rig_set_angles(rig_, pan_deg, tilt_deg); }
    int set_rails(bool powered) override { return rig_set_rails(rig_, powered); }
    int set_laser(bool on) override { return rig_set_laser(rig_, on); }

private:
    Rig *rig_;
};

// The toy's screen on the hat (with its touchscreen) and the EC11 knob. When
// the board has a desktop (DISPLAY or WAYLAND_DISPLAY set, e.g. ssh -X), the
// annotated camera view and a copy of the screen also open as windows, and
// the mouse works the copy like a finger.
class DeviceFrontend : public Frontend {
public:
    DeviceFrontend(Encoder *encoder, HatScreen *hat, bool windows, const UiConfig *ui)
        : encoder_(encoder), hat_(hat), windows_(windows), ui_(ui), touching_(false) {
        if (windows_) {
            cv::namedWindow("Gatoino screen", cv::WINDOW_AUTOSIZE);
            cv::setMouseCallback("Gatoino screen", &DeviceFrontend::on_mouse, this);
        }
    }

    bool present(const cv::Mat &debug_view, const cv::Mat &screen) override {
        if (hat_ != NULL) hat_->show(screen);
        if (!windows_) return true;
        cv::imshow("Gatoino", debug_view);
        cv::imshow("Gatoino screen", screen);
        const int key = cv::waitKey(1);
        return !(key == 'q' || key == 'Q' || key == 27);
    }

    bool poll_input(InputEvent &event) override {
        if (hat_ != NULL && hat_->poll_touch(&event)) {
            return true;
        }
        if (!mouse_events_.empty()) {
            event = mouse_events_.front();
            mouse_events_.pop_front();
            return true;
        }
        EncoderEvent raw;
        if (!encoder_poll_event(encoder_, &raw)) {
            return false;
        }
        event.x = 0;
        event.y = 0;
        event.delta = raw.delta;
        switch (raw.type) {
            case ENCODER_EVENT_ROTATE: event.type = INPUT_ROTATE; break;
            case ENCODER_EVENT_CLICK: event.type = INPUT_CLICK; break;
            case ENCODER_EVENT_LONG_PRESS: event.type = INPUT_BACK; break;
        }
        return true;
    }

private:
    static void on_mouse(int type, int x, int y, int flags, void *userdata) {
        (void)flags;
        DeviceFrontend *self = (DeviceFrontend *)userdata;
        InputEvent e;
        e.delta = 0;
        e.x = x;
        e.y = y;
        if (type == cv::EVENT_LBUTTONDOWN) {
            self->touching_ = true;
            e.type = INPUT_TOUCH_DOWN;
        } else if (type == cv::EVENT_MOUSEMOVE && self->touching_) {
            e.type = INPUT_TOUCH_MOVE;
        } else if (type == cv::EVENT_LBUTTONUP && self->touching_) {
            self->touching_ = false;
            e.type = INPUT_TOUCH_UP;
        } else {
            return;
        }
        // The UI corrects touches for the hat's panel (Hardware check >
        // Touch); undo that for the mouse, so a click lands where it points.
        const cv::Point raw = touch_panel_point(self->ui_, Ui::kWidth, Ui::kHeight, cv::Point(e.x, e.y));
        e.x = raw.x;
        e.y = raw.y;
        self->mouse_events_.push_back(e);
    }

    Encoder *encoder_;
    HatScreen *hat_;
    bool windows_;
    const UiConfig *ui_;
    bool touching_;
    std::deque<InputEvent> mouse_events_;
};

static bool has_desktop() {
    const char *x = getenv("DISPLAY");
    const char *w = getenv("WAYLAND_DISPLAY");
    return (x != NULL && x[0] != '\0') || (w != NULL && w[0] != '\0');
}

int main(int argc, char **argv) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sigint;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    // systemd stops the service with SIGTERM: shut down the same way, laser off first.
    sigaction(SIGTERM, &sa, NULL);

    // Defaults, then the settings file, then CLI flags (which win). The CLI
    // is parsed twice: first only to find --config.
    GatoinoConfig config;
    config_set_defaults(&config);
    if (config_parse_args(&config, argc, argv) < 0) {
        return -1;
    }
    const char *settings_path = config.settings_path;
    config_set_defaults(&config);
    config.settings_path = settings_path;
    if (settings_load(&config, settings_path) < 0) {
        return -1;
    }
    config_parse_args(&config, argc, argv);

    fprintf(stderr,
            "Runtime config: camera=%s laser_brightness=%u%% servo_pwm=%uHz (%s) speed=%.0fdeg/s\n",
            config.hardware.camera_device, config.laser.brightness_percent,
            config_servo_frequency_hz(&config),
            config.servo.analog_mode ? "analog" : "digital", config_servo_speed_deg_per_sec(&config));

    srand((unsigned int)time(NULL));

    // The screen on its own, before the camera and the NPU: for bringing up a new hat.
    if (config.screen_test_mode) {
        return hat_screen_test(&config.hardware, &g_sigint_received) == 0 ? 0 : -1;
    }
    // Likewise the camera, before the NPU and the hat.
    if (config.camera_test_mode) {
        return camera_test(&config.hardware, &g_sigint_received) == 0 ? 0 : -1;
    }

    awnn_init();
    Awnn_Context_t *context = awnn_create(config.model_path);
    if (context == NULL) {
        fprintf(stderr, "Failed to create NPU context with nbg: %s\n", config.model_path);
        awnn_uninit();
        return -1;
    }

    Rig rig;
    if (rig_open(&rig, &config.hardware, config_servo_frequency_hz(&config)) < 0) {
        awnn_destroy(context);
        awnn_uninit();
        return -1;
    }
    usleep(150000);

    rig_probe_signs_of_life(&rig);

    int rc = 0;
    bool camera_hung = false;
    if (config.servo_test_mode) {
        rig_run_servo_test(&rig);
    } else {
        // The toy still plays without the knob, so an encoder failure is not fatal.
        Encoder encoder;
        if (encoder_open(&encoder, &config.hardware, &config.encoder) < 0) {
            fprintf(stderr, "Encoder unavailable; continuing without knob input.\n");
        }

        InferenceWorker worker;
        if (inference_worker_start(&worker, npu_detect, context) < 0) {
            fprintf(stderr, "Failed to start inference thread.\n");
            rc = -1;
        } else {
            // A missing camera isn't fatal either: the toy waits for it,
            // with its screen, knob and Hardware check working (laser off).
            CameraSource frames(&config.hardware);
            frames.start();
            RigActuators actuators(&rig);
            // Like the knob, the screen is not needed to play.
            HatScreen hat;
            const bool hat_ok = hat.open(&config.hardware);
            const bool windows = has_desktop();
            if (!hat_ok && !windows) {
                fprintf(stderr, "No screen: the toy still plays, but its menus can't be seen.\n");
            }
            DeviceFrontend frontend(&encoder, hat_ok ? &hat : NULL, windows, &config.ui);
            // Main menu > Record a clip saves under config.clips_dir (--clips).
            ClipRecorder recorder(&config);
            rc = run_control_loop(&config, frames, &worker, actuators, frontend, &g_sigint_received,
                                  config.clips_dir != NULL ? &recorder : NULL);
            inference_worker_stop(&worker);
            // A camera that hung for good: exit with an error so systemd
            // starts the toy again.
            if (frames.wedged()) {
                rc = 1;
                camera_hung = true;
            }
        }
        encoder_close(&encoder);
    }

    // Laser off, then servo pulses off before rails are cut (inside rig_close).
    rig_set_laser(&rig, false);
    awnn_destroy(context);
    awnn_uninit();
    rig_close(&rig);
    if (camera_hung) {
        // The camera's thread is still stuck inside the driver; a normal
        // exit could wait on it in library teardown, so leave right away.
        fflush(NULL);
        _exit(1);
    }
    if (has_desktop()) cv::destroyAllWindows();
    return rc;
}
