/*
 * Gatoino: camera-guided laser cat toy.
 *
 * - The main thread captures frames, detects the laser dot, runs the
 *   supervisor state machine and is the only writer to servos and laser.
 * - The inference worker runs YOLOv5 on the NPU on the latest submitted frame
 *   and publishes cat/person detections back.
 * - Behaviours (chase algorithms, bait, wake scan) turn detections into a
 *   target point; the servo loop closes on the observed laser dot.
 */

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <awnn_lib.h>

#include "behavior/bait.h"
#include "behavior/play_algorithms.h"
#include "behavior/random_scan.h"
#include "behavior/supervisor.h"
#include "behavior/wave_detector.h"
#include "config.h"
#include "hw/encoder.h"
#include "hw/rig.h"
#include "ui/debug_view.h"
#include "util/common.h"
#include "vision/inference_worker.h"
#include "vision/tracking_utils.h"

static volatile sig_atomic_t g_sigint_received = 0;

static void handle_sigint(int signum) {
    (void)signum;
    g_sigint_received = 1;
}

// All behaviour state that is reset together when the deadman engages.
struct BehaviorState {
    CatPlayState play;
    MultiCatTrackState multi_cat_track;
    LaserTrackState laser_track;
    RandomScanState random_scan;
    BaitState bait;
    PersonWaveState wave;
    SupervisorContext supervisor;
};

static void reset_behavior_state(BehaviorState *b, const GatoinoConfig *config, double now_sec) {
    init_cat_play_state(&b->play);
    b->multi_cat_track = MultiCatTrackState();
    b->laser_track = LaserTrackState();
    init_bait_state(&b->bait, &config->bait);
    reset_wave_state(&b->wave);
    init_supervisor_context(&b->supervisor, now_sec);
}

static int inference_divider_for_state(enum SupervisorState state, const LoopConfig *loop) {
    switch (state) {
        case SUPERVISOR_IDLE:
        case SUPERVISOR_SLEEP:
            return loop->inference_divider_idle;
        case SUPERVISOR_DETECT:
        case SUPERVISOR_DISENGAGE_TIMEOUT:
            return loop->inference_divider_detect;
        case SUPERVISOR_WAKE:
        case SUPERVISOR_PLAY:
        default:
            return loop->inference_divider_active;
    }
}

static int run_control_loop(const GatoinoConfig *config,
                            cv::VideoCapture &camera,
                            Rig *rig,
                            InferenceWorker *worker,
                            Encoder *encoder) {
    const LoopConfig *loop = &config->loop;
    const float servo_max_step_deg = config_servo_max_step_deg(config);
    const unsigned int laser_pwm_on_ticks =
        (config->laser.brightness_percent * config->laser.pwm_cycle_ticks) / 100;
    unsigned int laser_pwm_tick = 0;

    ServoState servo_state = {0.0f, 0.0f};
    BehaviorState behavior;
    reset_behavior_state(&behavior, config, monotonic_time_sec());
    retarget_random_scan(&behavior.random_scan, &config->scan);
    SupervisorContext &supervisor = behavior.supervisor;

    // Deadman: if the camera stream stalls, centre servos and cut power.
    time_t last_frame_time = time(NULL);
    int servo_rails_powered = 1;
    int deadman_active = 0;
    unsigned long frame_tick = 0;

    while (!g_sigint_received) {
        cv::Mat raw_frame;
        if (!camera.read(raw_frame) || raw_frame.empty()) {
            if (difftime(time(NULL), last_frame_time) > loop->camera_deadman_sec && !deadman_active) {
                rig_set_angles(rig, 0.0f, 0.0f);
                rig_set_rails(rig, false);
                rig_set_laser(rig, false);
                servo_rails_powered = 0;
                deadman_active = 1;
                inference_worker_invalidate(worker);
                reset_behavior_state(&behavior, config, monotonic_time_sec());
                fprintf(stderr, "Deadman engaged: camera stalled, servo rails powered off.\n");
            }
            usleep(100000);
            continue;
        }

        if (deadman_active && !servo_rails_powered) {
            if (rig_set_rails(rig, true) < 0) {
                fprintf(stderr, "Deadman recovery failed: unable to re-enable servo rails.\n");
                usleep(100000);
                continue;
            }
            // Keep laser OFF until the supervisor re-arms play after recovery.
            rig_set_laser(rig, false);
            servo_rails_powered = 1;
            deadman_active = 0;
            fprintf(stderr, "Deadman cleared: camera recovered, servo rails re-enabled.\n");
        }

        cv::Mat frame = raw_frame;
        if (frame.channels() == 4) cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
        else if (frame.channels() == 1) cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
        if (frame.channels() != 3) continue;

        last_frame_time = time(NULL);

        const double now_sec = monotonic_time_sec();
        const double state_elapsed_sec = now_sec - supervisor.state_since_sec;

        // ---- inference hand-off (cadence drops while idle)
        frame_tick++;
        const int divider = inference_divider_for_state(supervisor.state, loop);
        if ((frame_tick % (unsigned long)divider) == 0) {
            inference_worker_submit(worker, frame);
        }

        InferenceSnapshot snapshot;
        inference_worker_snapshot(worker, &snapshot);

        const double scene_fresh_timeout_sec =
            (supervisor.state == SUPERVISOR_IDLE || supervisor.state == SUPERVISOR_SLEEP)
                ? loop->scene_fresh_idle_sec
                : loop->scene_fresh_active_sec;
        const int scene_is_fresh = snapshot.has_scene_info &&
            ((now_sec - snapshot.scene_time_sec) <= scene_fresh_timeout_sec);
        const Yolov5SceneDetections *scene_ptr = scene_is_fresh ? &snapshot.scene : NULL;

        // ---- perception -> supervisor
        update_wave_state(&behavior.wave, scene_ptr, now_sec, frame.cols, &config->wave);

        Yolov5CatTrackInfo smoothed = select_multi_cat_track(&behavior.multi_cat_track, scene_ptr);
        if (!snapshot.has_track_info && !scene_is_fresh) {
            smoothed.has_cat = 0;
        }

        update_supervisor_presence(&supervisor, scene_ptr, &smoothed,
                                   wave_is_active(&behavior.wave, now_sec), now_sec, &config->presence);
        const int actions = supervisor_step(&supervisor, now_sec, state_elapsed_sec, &config->supervisor);
        if (actions & SUPERVISOR_ACTION_RESET_CHASE) {
            init_cat_play_state(&behavior.play);
        }
        if (actions & SUPERVISOR_ACTION_RESET_BAIT) {
            init_bait_state(&behavior.bait, &config->bait);
        }

        LaserDotObservation raw_laser = detect_laser_dot(frame);
        LaserDotObservation stable_laser = stabilize_laser_observation(&behavior.laser_track, raw_laser);
        cv::Point2f current_laser = stable_laser.detected
            ? stable_laser.center
            : cv::Point2f((float)frame.cols * 0.5f, (float)frame.rows * 0.5f);

        // ---- behaviour -> target
        cv::Point2f target_point((float)frame.cols * 0.5f, (float)frame.rows * 0.5f);
        const char *algo_name = "idle";
        bool laser_enabled = false;
        const bool outputs_allowed = !supervisor.room_empty_confirmed && !deadman_active;
        const bool in_play = supervisor.state == SUPERVISOR_PLAY;

        if (outputs_allowed && in_play &&
            supervisor.play_mode == PLAY_LOOP_CHASE && smoothed.has_cat) {
            target_point = build_cat_play_target(&behavior.play, smoothed, current_laser,
                                                 (int)frame_tick, frame.cols, frame.rows,
                                                 loop->control_dt_sec, &algo_name);
            laser_enabled = true;
        } else if (outputs_allowed && in_play &&
                   supervisor.play_mode == PLAY_LOOP_BAIT &&
                   (now_sec - supervisor.cat_last_seen_sec) <= config->supervisor.bait_window_sec) {
            target_point = build_bait_target(&behavior.bait, &supervisor.last_cat_track,
                                             frame.cols, frame.rows, loop->control_dt_sec, &config->bait);
            algo_name = "bait";
            laser_enabled = true;
        } else if (outputs_allowed &&
                   (supervisor.state == SUPERVISOR_WAKE || supervisor.state == SUPERVISOR_DETECT)) {
            update_random_scan_servo(&servo_state, &behavior.random_scan, loop->control_dt_sec,
                                     &config->scan, config->servo.limit_deg);
            algo_name = "wake_scan";
        } else {
            servo_state.pan_deg = 0.0f;
            servo_state.tilt_deg = 0.0f;
        }

        // ---- actuation
        if (in_play && laser_enabled) {
            update_servo_state(&servo_state, current_laser, target_point, frame.cols, frame.rows,
                               servo_max_step_deg, config->servo.tracking_gain, config->servo.limit_deg);
        }
        rig_set_angles(rig, servo_state.pan_deg, servo_state.tilt_deg);

        if (!outputs_allowed || supervisor.state == SUPERVISOR_IDLE ||
            supervisor.state == SUPERVISOR_SLEEP) {
            laser_enabled = false;
        }

        const bool laser_on_this_tick = laser_enabled && (laser_pwm_on_ticks > 0) &&
            (laser_pwm_tick < laser_pwm_on_ticks);
        rig_set_laser(rig, laser_on_this_tick);
        laser_pwm_tick = (laser_pwm_tick + 1) % config->laser.pwm_cycle_ticks;

        fprintf(stderr,
                "state=%s mode=%s cats=%d humans=%d wave=%d target=(%.1f,%.1f) servo=(%.2f,%.2f)%s\n",
                supervisor_state_name(supervisor.state),
                algo_name,
                scene_ptr ? scene_ptr->cat_count : 0,
                scene_ptr ? scene_ptr->person_count : 0,
                supervisor.wave_detected,
                target_point.x, target_point.y,
                servo_state.pan_deg, servo_state.tilt_deg,
                snapshot.inference_running ? " inference_busy" : "");

        // ---- input (menus arrive in a later phase; log for now)
        EncoderEvent input;
        while (encoder_poll_event(encoder, &input)) {
            fprintf(stderr, "input=%s delta=%d\n", encoder_event_name(input.type), input.delta);
        }

        // ---- debug window (replaced by the on-device UI in a later phase)
        DebugViewInfo view = {scene_ptr, &smoothed, stable_laser.detected, current_laser,
                              target_point, supervisor_state_name(supervisor.state), algo_name};
        cv::imshow("Gatoino", render_debug_view(frame, &view));

        int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q' || key == 27) break;
        usleep(loop->loop_sleep_us);
    }

    return 0;
}

int main(int argc, char **argv) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sigint;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);

    GatoinoConfig config;
    config_set_defaults(&config);
    if (config_parse_args(&config, argc, argv) < 0) {
        return -1;
    }

    fprintf(stderr,
            "Runtime config: camera=%s laser_brightness=%u%% servo_pwm=%uHz (%s) max_step=%.1fdeg\n",
            config.hardware.camera_device, config.laser.brightness_percent,
            config_servo_frequency_hz(&config),
            config.servo.analog_mode ? "analog" : "digital", config_servo_max_step_deg(&config));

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
        if (inference_worker_start(&worker, context) < 0) {
            fprintf(stderr, "Failed to start inference thread.\n");
            rc = -1;
        } else {
            rc = run_control_loop(&config, camera, &rig, &worker, &encoder);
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
