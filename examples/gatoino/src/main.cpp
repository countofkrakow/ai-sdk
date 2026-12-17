/*
 * Gatoino: camera-guided laser cat toy (device build).
 *
 * - The main thread runs the control loop (app/control_loop.cpp): capture,
 *   laser-dot detection, supervisor, behaviour, and is the only writer to
 *   servos and laser.
 * - The inference worker runs YOLOv5 on the NPU on the latest submitted frame
 *   and publishes cat/person detections back.
 *
 * This file wires the loop to the real camera, the v4 hat and the knob. The
 * desktop simulator (sim/sim_main.cpp) wires the same loop to a fake room.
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
#include "app/ports.h"
#include "config.h"
#include "hw/encoder.h"
#include "settings.h"
#include "hw/rig.h"
#include "vision/inference_worker.h"
#include "vision/npu_detector.h"

static volatile sig_atomic_t g_sigint_received = 0;

static void handle_sigint(int signum) {
    (void)signum;
    g_sigint_received = 1;
}

class CameraSource : public FrameSource {
public:
    explicit CameraSource(cv::VideoCapture &camera) : camera_(camera) {}
    bool read(cv::Mat &frame) override { return camera_.read(frame); }

private:
    cv::VideoCapture &camera_;
};

class RigActuators : public Actuators {
public:
    explicit RigActuators(Rig *rig) : rig_(rig) {}
    int set_angles(float pan_deg, float tilt_deg) override { return rig_set_angles(rig_, pan_deg, tilt_deg); }
    int set_rails(bool powered) override { return rig_set_rails(rig_, powered); }
    int set_laser(bool on) override { return rig_set_laser(rig_, on); }

private:
    Rig *rig_;
};

// Debug window and a window showing the 480x320 UI, plus the EC11 knob.
// The UI window moves to the hat's SPI display (and the mouse to its
// touchscreen) once the display driver lands.
class DeviceFrontend : public Frontend {
public:
    explicit DeviceFrontend(Encoder *encoder) : encoder_(encoder), touching_(false) {
        cv::namedWindow("Gatoino screen", cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback("Gatoino screen", &DeviceFrontend::on_mouse, this);
    }

    bool present(const cv::Mat &debug_view, const cv::Mat &screen) override {
        cv::imshow("Gatoino", debug_view);
        cv::imshow("Gatoino screen", screen);
        const int key = cv::waitKey(1);
        return !(key == 'q' || key == 'Q' || key == 27);
    }

    bool poll_input(InputEvent &event) override {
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
        self->mouse_events_.push_back(e);
    }

    Encoder *encoder_;
    bool touching_;
    std::deque<InputEvent> mouse_events_;
};

int main(int argc, char **argv) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sigint;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);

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

    cv::VideoCapture camera(config.hardware.camera_device, cv::CAP_V4L2);
    if (!camera.isOpened()) {
        fprintf(stderr, "Failed to open webcam device: %s\n", config.hardware.camera_device);
        return -1;
    }

    awnn_init();
    Awnn_Context_t *context = awnn_create(config.model_path);
    if (context == NULL) {
        fprintf(stderr, "Failed to create NPU context with nbg: %s\n", config.model_path);
        camera.release();
        awnn_uninit();
        return -1;
    }

    Rig rig;
    if (rig_open(&rig, &config.hardware, config_servo_frequency_hz(&config)) < 0) {
        awnn_destroy(context);
        awnn_uninit();
        camera.release();
        return -1;
    }
    usleep(150000);

    rig_probe_signs_of_life(&rig);

    int rc = 0;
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
            CameraSource frames(camera);
            RigActuators actuators(&rig);
            DeviceFrontend frontend(&encoder);
            // Main menu > Record a clip saves under config.clips_dir (--clips).
            ClipRecorder recorder(&config);
            rc = run_control_loop(&config, frames, &worker, actuators, frontend, &g_sigint_received,
                                  config.clips_dir != NULL ? &recorder : NULL);
            inference_worker_stop(&worker);
        }
        encoder_close(&encoder);
    }

    // Laser off, then servo pulses off before rails are cut (inside rig_close).
    rig_set_laser(&rig, false);
    awnn_destroy(context);
    awnn_uninit();
    rig_close(&rig);
    camera.release();
    cv::destroyAllWindows();
    return rc;
}
