#include "app/control_loop.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include <utility>

#include <opencv2/imgproc.hpp>

#include "app/hw_check.h"
#include "app/play_clock.h"
#include "behavior/bait.h"
#include "behavior/finale.h"
#include "behavior/keep_out.h"
#include "behavior/play_algorithms.h"
#include "behavior/random_scan.h"
#include "behavior/servo_tracking.h"
#include "behavior/speed_profile.h"
#include "behavior/supervisor.h"
#include "stats/game_history.h"
#include "stats/game_stats.h"
#include "ui/debug_view.h"
#include "ui/ui.h"
#include "util/common.h"
#include "util/platform.h"
#include "vision/tracking_utils.h"

// All behaviour state that is reset together when the deadman engages.
struct BehaviorState {
    CatPlayState play;
    MultiCatTrackState multi_cat_track;
    LaserTrackState laser_track;
    RandomScanState random_scan;
    BaitState bait;
    SupervisorContext supervisor;
    SpeedProfile speed;
    DotEstimate dot;
    bool dot_ready;            // dot estimate set up for the frame size
    PeopleHistory people;      // recent person boxes, for the keep-out zones
    FinaleState finale;        // the catch that ends a game (Settings > Play time)
};

static void reset_behavior_state(BehaviorState *b, const GatoinoConfig *config, double now_sec) {
    init_cat_play_state(&b->play);
    b->multi_cat_track = MultiCatTrackState();
    b->laser_track = LaserTrackState();
    init_bait_state(&b->bait, &config->bait);
    init_supervisor_context(&b->supervisor, now_sec);
    init_speed_profile(&b->speed);
    b->dot_ready = false;
    init_people_history(&b->people);
    init_finale(&b->finale);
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

// Keep-out zones use detections up to this old, so a missed detection or two
// does not open a gap for the dot to cross a cat or person.
static const double kKeepOutSceneSec = 1.5;
// Speed limits around the variable play speed: dodges and escapes off a box
// are never slow, and the tracking gain is not pushed past what stays stable.
static const float kDodgeSpeedFactor = 1.4f;
static const float kEscapeSpeedFactor = 1.5f;
static const float kMaxGainFactor = 1.75f;

// Hardware check > Camera picture: undoes a camera mounted upside down or
// seen through a mirror, in place.
void camera_flip(int flip, cv::Mat &frame) {
    int code;
    switch (flip) {
        case CAMERA_FLIP_TURN_180: code = -1; break;
        case CAMERA_FLIP_MIRROR_X: code = 1; break;
        case CAMERA_FLIP_MIRROR_Y: code = 0; break;
        default: return;
    }
    cv::Mat turned;
    cv::flip(frame, turned, code);
    frame = turned;
}

// The control code works in camera terms (+pan moves the dot right, +tilt
// moves it down); the wiring fixes from Hardware check map that onto the
// servo channels as they are mounted.
static int send_angles(Actuators &actuators, const GatoinoConfig *config, float pan_deg, float tilt_deg) {
    const float p = config->servo.reverse_pan ? -pan_deg : pan_deg;
    const float t = config->servo.reverse_tilt ? -tilt_deg : tilt_deg;
    return config->servo.swap_axes ? actuators.set_angles(t, p) : actuators.set_angles(p, t);
}

// A game ended: log it, keep it in the history file and show the summary.
static void record_game(const GameSummary &game, GameHistory *history, const GatoinoConfig *config,
                        Ui *ui, double now_sec, PlayClock *clock) {
    char dur[16];
    format_game_duration(game.play_sec, dur, sizeof(dur));
    char modes[GAME_CHASE_MODE_COUNT][8];
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
        if (game.mode_engagement[m] >= 0.0f) snprintf(modes[m], sizeof(modes[m]), "%.0f%%", 100.0 * game.mode_engagement[m]);
        else snprintf(modes[m], sizeof(modes[m]), "-");
    }
    fprintf(stderr,
            "Game over: played %s, %d catches, %d pounces, cat active %.0f%%, engagement %.0f%% "
            "(circling %s, stare & dart %s, zig-zag %s), ended: %s\n",
            dur, game.catches, game.pounces,
            game.cat_seen_sec > 0.0 ? 100.0 * game.cat_active_sec / game.cat_seen_sec : 0.0,
            100.0 * game.engagement_avg, modes[0], modes[1], modes[2], game_end_reason_label(game.end_reason));
    history->add(game);
    if (config->history_path != NULL) history->save(config->history_path);
    if (clock != NULL) clock->game_ended(game, time(NULL));
    if (ui != NULL) ui->show_game_over(game, now_sec);
}

// Feeds pending input to the UI, draws it and hands both views to the
// frontend. Returns false when the frontend asks to quit.
static bool update_frontend(Frontend &frontend, Ui &ui, const UiStatus &status,
                            const cv::Mat &debug_view, double now_sec) {
    InputEvent input;
    while (frontend.poll_input(input)) {
        ui.handle_input(input, now_sec);
    }
    cv::Mat screen;
    ui.render(screen, status, debug_view, now_sec);
    frontend.set_live_view_open(ui.live_view_open());
    return frontend.present(debug_view, screen);
}

int run_control_loop(GatoinoConfig *config,
                     FrameSource &frames,
                     InferenceWorker *worker,
                     Actuators &actuators,
                     Frontend &frontend,
                     volatile sig_atomic_t *stop_requested,
                     ClipSink *clips) {
    // The UI edits *config in place on this thread, so values are re-read
    // every tick rather than cached.
    const LoopConfig *loop = &config->loop;
    unsigned int laser_pwm_tick = 0;
    GameHistory history;
    history.load(config->history_path);
    GameTracker games;
    GameSummary finished_game;
    PlayClock play_clock(config);
    play_clock.load(history, time(NULL));
    Ui ui(config, &history, monotonic_time_sec());
    ui.set_play_clock(&play_clock);
    ui.set_status_live_picture(!frontend.shows_camera());
    HwCheck hw_check(config);
    ui.set_hw_check(&hw_check);
    ui.set_clips(clips);
    bool was_checking = false;
    cv::Mat last_debug_view(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat no_camera_view;   // shown by a Hardware check run without the camera

    ServoState servo_state = {0.0f, 0.0f};
    // Which modes this cat engages with: survives resets and games, and
    // starts from the saved history so Auto's lean carries over restarts.
    ModePreference mode_preference;
    init_mode_preference(&mode_preference);
    for (size_t i = history.size(); i-- > 0;) {   // oldest first
        const GameSummary &g = history.recent(i);
        for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
            // Weighted by the mode's own time, dodges included; rows from
            // older builds only have the time without dodges.
            const double sec = g.mode_sec[m] >= 0.0 ? g.mode_sec[m] : g.activity_sec[m];
            add_mode_engagement(&mode_preference, m, g.mode_engagement[m], (float)sec);
        }
    }
    BehaviorState behavior;
    reset_behavior_state(&behavior, config, monotonic_time_sec());
    retarget_random_scan(&behavior.random_scan, &config->scan);
    SupervisorContext &supervisor = behavior.supervisor;

    double last_tick_sec = 0.0;

    // Deadman: if the camera stream stalls, centre servos and cut power.
    time_t last_frame_time = time(NULL);
    int servo_rails_powered = 1;
    int deadman_active = 0;
    unsigned long frame_tick = 0;

    while (!*stop_requested) {
        cv::Mat raw_frame;
        if (!frames.read(raw_frame) || raw_frame.empty()) {
            if (difftime(time(NULL), last_frame_time) > loop->camera_deadman_sec && !deadman_active) {
                actuators.set_angles(0.0f, 0.0f);
                actuators.set_rails(false);
                actuators.set_laser(false);
                servo_rails_powered = 0;
                deadman_active = 1;
                inference_worker_invalidate(worker);
                reset_behavior_state(&behavior, config, monotonic_time_sec());
                fprintf(stderr, "Deadman engaged: camera stalled, servo rails powered off.\n");
                if (games.finish(GAME_END_CAMERA_LOST, &finished_game)) {
                    record_game(finished_game, &history, config, &ui, monotonic_time_sec(), &play_clock);
                }
            }
            // Hardware check without a camera (on the bench, before it is
            // plugged in, so the deadman is on): the screen, touch, knob and
            // servo tests still work. The laser stays off, since with no
            // picture nobody can be ruled out of its way; the servos get
            // power only in the Servos test. (A frame that is merely late
            // doesn't come here.)
            if (deadman_active && (hw_check.active() || ui.in_hardware_check())) {
                const double now_sec = monotonic_time_sec();
                if (!was_checking) {
                    was_checking = true;
                    if (games.finish(GAME_END_PLAY_OFF, &finished_game)) {
                        record_game(finished_game, &history, config, &ui, now_sec, &play_clock);
                    }
                }
                hw_check.set_camera(false);
                const bool servos = hw_check.test() == HW_TEST_SERVOS;
                if (servos != (servo_rails_powered != 0)) {
                    if (!servos) actuators.set_angles(0.0f, 0.0f);
                    actuators.set_rails(servos);
                    servo_rails_powered = servos ? 1 : 0;
                }
                LaserDotObservation no_dot;
                no_dot.detected = 0;
                no_dot.center = cv::Point2f(0.0f, 0.0f);
                no_dot.area = 0.0f;
                const HwOutput out = hw_check.tick(now_sec, cv::Size(last_debug_view.cols, last_debug_view.rows),
                                                   no_dot, true);
                if (servos) {
                    if (out.raw) actuators.set_angles(out.pan_deg, out.tilt_deg);
                    else send_angles(actuators, config, out.pan_deg, out.tilt_deg);
                }
                actuators.set_laser(false);
                if (no_camera_view.empty()) {
                    no_camera_view = cv::Mat(last_debug_view.size(), CV_8UC3, cv::Scalar(40, 40, 40));
                    cv::putText(no_camera_view, "No camera", cv::Point(no_camera_view.cols / 2 - 120, no_camera_view.rows / 2),
                                cv::FONT_HERSHEY_SIMPLEX, 1.4, cv::Scalar(200, 200, 200), 2, cv::LINE_AA);
                }
                UiStatus status = {"CHECK", "hw_check", 0, 0, false, true, config->play.mode == PLAY_MODE_AUTO, NULL};
                if (!update_frontend(frontend, ui, status, no_camera_view, now_sec)) {
                    break;
                }
                usleep(loop->loop_sleep_us);
                continue;
            }
            if (deadman_active && servo_rails_powered) {
                // Out of a camera-less Servos test: power back off.
                actuators.set_angles(0.0f, 0.0f);
                actuators.set_rails(false);
                servo_rails_powered = 0;
            }
            // Keep the screen and knob alive while the camera is gone.
            UiStatus stalled = {supervisor_state_name(supervisor.state), "idle", 0, 0, false,
                                deadman_active != 0, config->play.mode == PLAY_MODE_AUTO, NULL};
            if (!update_frontend(frontend, ui, stalled, last_debug_view, monotonic_time_sec())) {
                break;
            }
            usleep(100000);
            continue;
        }

        if (deadman_active) {
            // (The rails may already be on, from a Servos test run without
            // the camera.)
            if (!servo_rails_powered && actuators.set_rails(true) < 0) {
                fprintf(stderr, "Deadman recovery failed: unable to re-enable servo rails.\n");
                usleep(100000);
                continue;
            }
            // Keep laser OFF until the supervisor re-arms play after recovery.
            actuators.set_laser(false);
            servo_rails_powered = 1;
            deadman_active = 0;
            fprintf(stderr, "Deadman cleared: camera recovered, servo rails re-enabled.\n");
        }

        cv::Mat frame = raw_frame;
        if (frame.channels() == 4) cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
        else if (frame.channels() == 1) cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
        if (frame.channels() != 3) continue;
        // Hardware check > Camera picture: turn the picture back before
        // anything looks at it.
        camera_flip(config->hardware.camera_flip, frame);
        hw_check.set_camera(true);

        last_frame_time = time(NULL);

        const double now_sec = monotonic_time_sec();
        const double state_elapsed_sec = now_sec - supervisor.state_since_sec;
        // Behaviours and the servo step use the measured tick, so motion speed
        // does not depend on how fast the loop runs (slower boards, Windows
        // timers, a busy detector). Clamped so a stall does not cause a jump.
        const float tick_dt = last_tick_sec > 0.0
            ? clampf((float)(now_sec - last_tick_sec), 0.005f, 0.1f)
            : loop->control_dt_sec;
        last_tick_sec = now_sec;
        const unsigned int laser_pwm_on_ticks =
            (config->laser.brightness_percent * config->laser.pwm_cycle_ticks) / 100;
        const bool play_enabled = config->play.mode == PLAY_MODE_AUTO;

        // ---- hardware check: an open test drives the servos and laser itself;
        // in its menu the toy holds still with the laser off
        if (hw_check.active() || ui.in_hardware_check()) {
            if (!was_checking) {
                was_checking = true;
                if (games.finish(GAME_END_PLAY_OFF, &finished_game)) {
                    record_game(finished_game, &history, config, &ui, now_sec, &play_clock);
                }
            }
            // Detections at full rate: the laser waits while anyone is in view.
            inference_worker_submit(worker, frame);
            InferenceSnapshot snapshot;
            inference_worker_snapshot(worker, &snapshot);
            const bool scene_recent = snapshot.has_scene_info &&
                (now_sec - snapshot.scene_time_sec) <= kKeepOutSceneSec;
            const Yolov5SceneDetections *scene_ptr = scene_recent ? &snapshot.scene : NULL;
            // The laser test lights must never land on a cat or a person. With
            // no recent detections (detector stalled or failing) nobody can be
            // ruled out, so the laser waits then too.
            const bool someone_in_view =
                scene_ptr == NULL || scene_ptr->person_count > 0 || scene_ptr->cat_count > 0;
            const LaserDotObservation seen = detect_laser_dot(frame, config->dot);
            const HwOutput out = hw_check.tick(now_sec, frame.size(), seen, someone_in_view);
            if (out.raw) actuators.set_angles(out.pan_deg, out.tilt_deg);
            else send_angles(actuators, config, out.pan_deg, out.tilt_deg);
            // Same brightness as play, so the tests see the dot as play will.
            const bool hw_laser_on = out.laser && laser_pwm_on_ticks > 0 && laser_pwm_tick < laser_pwm_on_ticks;
            actuators.set_laser(hw_laser_on);
            laser_pwm_tick = (laser_pwm_tick + 1) % config->laser.pwm_cycle_ticks;
            if (clips != NULL && clips->recording()) {
                // Calibrate aim makes good tuning footage: the laser on and
                // off at known spots. Clips keep the aim in camera terms, so
                // channels driven raw are turned back through the wiring fixes.
                float pan = out.pan_deg, tilt = out.tilt_deg;
                if (out.raw) {
                    if (config->servo.swap_axes) std::swap(pan, tilt);
                    if (config->servo.reverse_pan) pan = -pan;
                    if (config->servo.reverse_tilt) tilt = -tilt;
                }
                const ClipTick tick = {now_sec, pan, tilt, hw_laser_on, "CHECK", &seen, scene_ptr};
                clips->add(frame, tick);
            }

            const Yolov5CatTrackInfo no_cat = Yolov5CatTrackInfo();
            DebugViewInfo view = {scene_ptr, &no_cat, seen.detected, seen.center,
                                  cv::Point2f(frame.cols * 0.5f, frame.rows * 0.5f), "CHECK", "hw_check", NULL};
            last_debug_view = render_debug_view(frame, &view);
            UiStatus status = {"CHECK", "hw_check", scene_ptr ? scene_ptr->cat_count : 0,
                               scene_ptr ? scene_ptr->person_count : 0, out.laser, false, play_enabled, NULL};
            if (!update_frontend(frontend, ui, status, last_debug_view, now_sec)) {
                break;
            }
            usleep(loop->loop_sleep_us);
            continue;
        }
        if (was_checking) {
            // Back from a hardware check: the servos were moved by hand and the
            // wiring fixes or calibration may have changed, so play starts afresh.
            was_checking = false;
            reset_behavior_state(&behavior, config, now_sec);
            servo_state.pan_deg = 0.0f;
            servo_state.tilt_deg = 0.0f;
        }

        // Someone aiming by touch on the live view overrides the behaviours.
        // It is an explicit action, so it works in any state and with play
        // off; only the camera deadman stops it.
        cv::Point2f manual_point;
        const bool manual = !deadman_active && ui.manual_target(now_sec, &manual_point);

        // ---- inference hand-off (cadence drops while idle, full rate while aiming)
        frame_tick++;
        const int divider = manual ? loop->inference_divider_active
                                   : inference_divider_for_state(supervisor.state, loop);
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
        Yolov5CatTrackInfo smoothed = select_multi_cat_track(&behavior.multi_cat_track, scene_ptr);
        if (!snapshot.has_track_info && !scene_is_fresh) {
            smoothed.has_cat = 0;
        }

        update_supervisor_presence(&supervisor, scene_ptr, &smoothed, now_sec, &config->presence);
        const int actions = supervisor_step(&supervisor, now_sec, state_elapsed_sec, &config->supervisor);
        if (actions & SUPERVISOR_ACTION_RESET_CHASE) {
            init_cat_play_state(&behavior.play);
        }
        if (actions & SUPERVISOR_ACTION_RESET_BAIT) {
            init_bait_state(&behavior.bait, &config->bait);
        }

        LaserDotObservation raw_laser = detect_laser_dot(frame, config->dot);
        LaserDotObservation stable_laser = stabilize_laser_observation(&behavior.laser_track, raw_laser);
        // Where the dot is: seen this frame, or dead-reckoned from the servo
        // angles since the last sighting (a held observation is stale once
        // the servos move, so it is not used here).
        if (!behavior.dot_ready) {
            init_dot_estimate(&behavior.dot, frame.cols, frame.rows, &config->calibration);
            behavior.dot_ready = true;
        }
        const bool dot_seen = stable_laser.detected && behavior.laser_track.hold_miss_frames == 0;
        update_dot_estimate(&behavior.dot, dot_seen, stable_laser.center,
                            servo_state.pan_deg, servo_state.tilt_deg, now_sec);
        const cv::Point2f current_laser = behavior.dot.pos;

        // Play speed wanders around the average setting (Settings > Motion).
        float speed_factor = update_speed_profile(&behavior.speed,
                                                  config->servo.speed_variation_percent / 100.0f, tick_dt);

        // ---- play time: may the toy play now, and is this game over?
        const time_t wall_now = time(NULL);
        FinaleState &finale = behavior.finale;
        const bool in_play = supervisor.state == SUPERVISOR_PLAY;
        if (games.active() && finale.phase == FINALE_OFF &&
            play_clock.game_over(wall_now, games.current().play_sec)) {
            if (play_enabled && !deadman_active && in_play && supervisor.play_mode == PLAY_LOOP_CHASE &&
                smoothed.has_cat) {
                start_finale(&finale, now_sec);   // end with a catch
                fprintf(stderr, "Play time: game over, ending with a catch\n");
            } else if (games.finish(GAME_END_TIME_UP, &finished_game)) {
                // No cat to catch anything (luring, cooling down): just stop.
                record_game(finished_game, &history, config, &ui, now_sec, &play_clock);
            }
        }
        const PlayGate gate = play_clock.gate(wall_now, games.active() ? games.current().play_sec : 0.0);
        const bool session_open = gate == PLAY_GATE_OPEN || finale_running(&finale);

        // ---- behaviour -> target
        cv::Point2f target_point((float)frame.cols * 0.5f, (float)frame.rows * 0.5f);
        const char *algo_name = "idle";
        bool laser_wanted = false;
        bool chasing = false;
        bool in_finale = false;
        const bool outputs_allowed = play_enabled && session_open && !supervisor.room_empty_confirmed &&
                                     !deadman_active;
        const cv::Rect2f reach = dot_reach(&behavior.dot, servo_state.pan_deg, servo_state.tilt_deg,
                                           config->servo.limit_deg, frame.cols, frame.rows);
        if (manual) {
            target_point = manual_point;
            algo_name = "manual";
            laser_wanted = true;
            speed_factor = 1.0f;
        } else if (finale_running(&finale) && outputs_allowed && in_play) {
            // The end of the game: settle by the cat and wait for the pounce.
            in_finale = true;
            target_point = update_finale(&finale, smoothed, current_laser, reach, config->laser.keep_out_margin_px,
                                         now_sec, config->play.catch_wait_sec, &speed_factor);
            algo_name = finale_name(&finale);
            laser_wanted = true;
        } else if (outputs_allowed && in_play &&
            supervisor.play_mode == PLAY_LOOP_CHASE && smoothed.has_cat) {
            chasing = true;
            target_point = build_cat_play_target(&behavior.play, smoothed, current_laser,
                                                 frame.cols, frame.rows, tick_dt, speed_factor,
                                                 &config->game, config->laser.keep_out_margin_px,
                                                 &mode_preference, &algo_name);
            if (strcmp(algo_name, "dodge") == 0) speed_factor = fmaxf(speed_factor, kDodgeSpeedFactor);
            laser_wanted = true;
        } else if (outputs_allowed && in_play &&
                   supervisor.play_mode == PLAY_LOOP_BAIT &&
                   (now_sec - supervisor.cat_last_seen_sec) <= config->supervisor.bait_window_sec) {
            target_point = build_bait_target(&behavior.bait, &supervisor.last_cat_track,
                                             frame.cols, frame.rows, tick_dt, &config->bait);
            algo_name = "bait";
            laser_wanted = true;
        } else if (outputs_allowed &&
                   (supervisor.state == SUPERVISOR_WAKE || supervisor.state == SUPERVISOR_DETECT)) {
            update_random_scan_servo(&servo_state, &behavior.random_scan, tick_dt,
                                     &config->scan, config->servo.limit_deg);
            algo_name = "wake_scan";
        } else {
            if (play_enabled && !session_open) {
                algo_name = gate == PLAY_GATE_RESTING ? "resting" : gate == PLAY_GATE_DAY_DONE ? "day_done"
                                                                                               : "off_hours";
            }
            servo_state.pan_deg = 0.0f;
            servo_state.tilt_deg = 0.0f;
        }
        // A finale with nobody left to play (cat gone, play off, a hardware
        // problem) ends without a catch.
        if (finale_running(&finale) && !in_finale && !manual) finale.phase = FINALE_TIMED_OUT;

        // ---- keep the dot off cats and people
        // Every target goes through the keep-out planner: it is moved out of
        // cat and person boxes (plus the margin), the path is routed around
        // them, and the laser is off while the dot is on one.
        const bool steering = (in_play && laser_wanted) || manual;
        const bool scene_recent = snapshot.has_scene_info &&
            (now_sec - snapshot.scene_time_sec) <= kKeepOutSceneSec;
        if (snapshot.has_scene_info) remember_people(&behavior.people, &snapshot.scene, snapshot.scene_time_sec);
        KeepOutZones zones;
        build_keep_out_zones(&zones, scene_recent ? &snapshot.scene : NULL, &smoothed, &behavior.people,
                             now_sec, config->laser.keep_out_margin_px);
        KeepOutPlan keep_out = {target_point, false, false, false, false, false, false};
        if (steering) {
            keep_out = plan_keep_out(&zones, current_laser, target_point, reach);
            target_point = keep_out.target;
            if (keep_out.blank) speed_factor = fmaxf(speed_factor, kEscapeSpeedFactor);
            if (manual && (keep_out.adjusted || keep_out.blank)) algo_name = "manual_avoid";
        }
        bool laser_enabled = laser_wanted && !keep_out.blank;
        // Aiming by hand skips the play gates, so it needs its own check that
        // the keep-out zones are current: with no recent detections (detector
        // stalled or failing) the laser stays off until they come back.
        if (manual && !scene_recent) {
            laser_enabled = false;
            algo_name = "manual_blind";
        }
        bool finale_caught = false;
        if (in_finale) {
            finale_caught = finale_check_catch(&finale, &zones, keep_out, current_laser, now_sec,
                                               config->play.catch_wait_sec);
            if (finale_caught) fprintf(stderr, "Play time: the cat caught the dot\n");
        }
        if (finale_done(&finale)) laser_enabled = false;   // caught, or the wait is over

        // ---- actuation
        if (steering) {
            const float servo_max_step_deg = config_servo_speed_deg_per_sec(config) * speed_factor * tick_dt;
            const float tracking_gain = config->servo.tracking_gain * (tick_dt / loop->control_dt_sec) *
                                        fminf(speed_factor, kMaxGainFactor);
            update_servo_state(&servo_state, current_laser, target_point, frame.cols, frame.rows,
                               servo_max_step_deg, tracking_gain, config->servo.limit_deg);
        }
        send_angles(actuators, config, servo_state.pan_deg, servo_state.tilt_deg);

        if (!manual && (!outputs_allowed || supervisor.state == SUPERVISOR_IDLE ||
                        supervisor.state == SUPERVISOR_SLEEP)) {
            laser_enabled = false;
        }

        const bool laser_on_this_tick = laser_enabled && (laser_pwm_on_ticks > 0) &&
            (laser_pwm_tick < laser_pwm_on_ticks);
        actuators.set_laser(laser_on_this_tick);
        laser_pwm_tick = (laser_pwm_tick + 1) % config->laser.pwm_cycle_ticks;

        if (clips != NULL && clips->recording()) {
            const ClipTick tick = {now_sec, servo_state.pan_deg, servo_state.tilt_deg, laser_on_this_tick,
                                   supervisor_state_name(supervisor.state), &raw_laser, scene_ptr};
            clips->add(frame, tick);
        }

        // ---- play statistics
        GameTick game_tick;
        game_tick.now_sec = now_sec;
        game_tick.state = supervisor.state;
        game_tick.play_enabled = play_enabled && session_open;
        game_tick.deadman = deadman_active != 0;
        game_tick.algo = algo_name;
        game_tick.laser_on = laser_enabled;
        game_tick.cat = smoothed;
        game_tick.cats = scene_ptr ? scene_ptr->cat_count : 0;
        game_tick.people = scene_ptr ? scene_ptr->person_count : 0;
        game_tick.laser_detected = stable_laser.detected != 0;
        game_tick.laser = stable_laser.center;
        game_tick.cat_on_dot = (steering && keep_out.on_cat && !manual) || finale_caught;
        game_tick.chase_mode = chasing ? cat_play_current_mode(&behavior.play) : -1;
        game_tick.engagement = behavior.play.engagement_score;
        if (games.update(game_tick, &finished_game)) {
            record_game(finished_game, &history, config, &ui, now_sec, &play_clock);
        }
        if (finale_done(&finale)) {
            const bool caught = finale.phase == FINALE_CAUGHT;
            init_finale(&finale);
            if (games.finish(caught ? GAME_END_CAUGHT : GAME_END_TIME_UP, &finished_game)) {
                record_game(finished_game, &history, config, &ui, now_sec, &play_clock);
            }
        }

        fprintf(stderr,
                "state=%s mode=%s cats=%d humans=%d target=(%.1f,%.1f) servo=(%.2f,%.2f) "
                "dot=(%.1f,%.1f%s) speed=%.0f%s%s%s\n",
                supervisor_state_name(supervisor.state),
                algo_name,
                scene_ptr ? scene_ptr->cat_count : 0,
                scene_ptr ? scene_ptr->person_count : 0,
                target_point.x, target_point.y,
                servo_state.pan_deg, servo_state.tilt_deg,
                current_laser.x, current_laser.y, dot_seen ? "" : " est",
                config_servo_speed_deg_per_sec(config) * speed_factor,
                keep_out.rerouted ? " keepout=route" : (keep_out.adjusted ? " keepout=moved" : ""),
                !keep_out.blank ? "" : keep_out.on_cat ? " blank=cat" : keep_out.on_person ? " blank=person"
                                     : keep_out.near_box ? " blank=near_box" : " blank=boxed_in",
                snapshot.inference_running ? " inference_busy" : "");

        // ---- screen: input, UI, debug view
        DebugViewInfo view = {scene_ptr, &smoothed, stable_laser.detected, current_laser,
                              target_point, supervisor_state_name(supervisor.state), algo_name,
                              steering ? &zones : NULL};
        last_debug_view = render_debug_view(frame, &view);
        UiStatus status = {supervisor_state_name(supervisor.state), algo_name,
                           scene_ptr ? scene_ptr->cat_count : 0,
                           scene_ptr ? scene_ptr->person_count : 0,
                           laser_enabled, false, play_enabled,
                           games.active() ? &games.current() : NULL};
        if (!update_frontend(frontend, ui, status, last_debug_view, now_sec)) {
            break;
        }
        usleep(loop->loop_sleep_us);
    }

    // Keep a game that was still running when the app was stopped.
    if (games.finish(GAME_END_STOPPED, &finished_game)) {
        record_game(finished_game, &history, config, NULL, monotonic_time_sec(), &play_clock);
    }
    return 0;
}

