#ifndef GATOINO_BEHAVIOR_SUPERVISOR_H_
#define GATOINO_BEHAVIOR_SUPERVISOR_H_

#include <opencv2/core.hpp>

#include "config.h"
#include "vision/yolov5_post_process.h"

/*
 * Detection-gated state machine that decides when the toy plays:
 *
 *   IDLE -> DETECT -> WAKE -> PLAY -> DISENGAGE_TIMEOUT -> SLEEP -> IDLE
 *
 * Wake signals are a confirmed cat or a human wave. In PLAY the mode is CHASE
 * while a cat is confirmed, or BAIT when a human is present and a cat was
 * seen within the bait window.
 */
enum SupervisorState {
    SUPERVISOR_IDLE = 0,
    SUPERVISOR_DETECT = 1,
    SUPERVISOR_WAKE = 2,
    SUPERVISOR_PLAY = 3,
    SUPERVISOR_DISENGAGE_TIMEOUT = 4,
    SUPERVISOR_SLEEP = 5,
};

enum PlayLoopMode {
    PLAY_LOOP_NONE = 0,
    PLAY_LOOP_CHASE = 1,
    PLAY_LOOP_BAIT = 2,
};

// Returned by supervisor_step(): behaviour state the caller must reset
// because a play mode was (re)entered this tick.
enum SupervisorAction {
    SUPERVISOR_ACTION_NONE = 0,
    SUPERVISOR_ACTION_RESET_CHASE = 1 << 0,
    SUPERVISOR_ACTION_RESET_BAIT = 1 << 1,
};

struct SupervisorContext {
    enum SupervisorState state;
    enum PlayLoopMode play_mode;
    double state_since_sec;
    double cat_last_seen_sec;
    double human_last_seen_sec;
    double room_empty_since_sec;
    double wake_signal_since_sec;
    int cat_present_frames;
    int cat_absent_frames;
    int human_present_frames;
    int human_absent_frames;
    int room_empty_confirmed;
    int cat_present_confirmed;
    int human_present_confirmed;
    int wave_detected;
    cv::Point2f last_cat_center;
    Yolov5CatTrackInfo last_cat_track;
};

void init_supervisor_context(SupervisorContext *supervisor, double now_sec);
const char *supervisor_state_name(enum SupervisorState state);

// Debounces cat/human presence from the latest detections.
void update_supervisor_presence(SupervisorContext *ctx,
                                const Yolov5SceneDetections *scene,
                                const Yolov5CatTrackInfo *tracked_cat,
                                int wave_active,
                                double now_sec,
                                const PresenceConfig *config);

// Advances the state machine one tick. state_elapsed_sec is measured at the
// start of the tick, before any transition. Returns SupervisorAction bits.
int supervisor_step(SupervisorContext *ctx,
                    double now_sec,
                    double state_elapsed_sec,
                    const SupervisorConfig *config);

#endif
