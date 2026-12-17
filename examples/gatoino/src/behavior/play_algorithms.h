#ifndef GATOINO_BEHAVIOR_PLAY_ALGORITHMS_H_
#define GATOINO_BEHAVIOR_PLAY_ALGORITHMS_H_

#include <opencv2/core.hpp>

#include "config.h"
#include "vision/yolov5_post_process.h"

enum CatPlayAlgorithm {
    CAT_PLAY_OVAL = 0,
    CAT_PLAY_STARE_DART = 1,
    CAT_PLAY_ZIGZAG_RETREAT = 2,
};

enum StareDartPhase {
    STARE_DART_HOLD = 0,
    STARE_DART_DART = 1,
};

enum ZigZagPhase {
    ZIGZAG_APPROACH = 0,
    ZIGZAG_SHAKE = 1,
    ZIGZAG_RETREAT = 2,
    ZIGZAG_RETURN = 3,
};

struct CatPlayState {
    enum CatPlayAlgorithm algorithm;
    // Each mode runs for a while, then another takes over, for variety.
    float mode_time_sec;
    float mode_switch_after_sec;

    cv::Point2f last_cat_center;
    float cat_still_time_sec;

    // Engagement: larger means cat is actively reacting to laser motion.
    float engagement_score;
    float prev_cat_laser_dist;
    float session_time_sec;
    float calm_time_sec;

    // Oval-mode orbit state: direction is +1/-1 for cw/ccw style phase motion.
    float oval_phase;
    int oval_direction;
    float oval_direction_cooldown_sec;

    // Dodge reflex: when the cat goes for the dot, the dot jumps away.
    bool have_prev_cat_center;
    cv::Point2f prev_cat_center;
    cv::Point2f cat_velocity;          // px/s, smoothed
    float dodge_time_sec;              // > 0 while dodging
    float dodge_cooldown_sec;
    cv::Point2f dodge_target;

    enum StareDartPhase stare_dart_phase;
    float stare_dart_hold_time_sec;
    float stare_dart_dart_time_sec;
    cv::Point2f stare_dart_hold_point;
    cv::Point2f stare_dart_dart_target;

    enum ZigZagPhase zigzag_phase;
    float zigzag_phase_time_sec;
    float zigzag_shake_clock;          // advances with the speed factor
    cv::Point2f zigzag_front_point;
    cv::Point2f zigzag_retreat_point;
};

// What Auto has learned about the cat: average engagement per chase mode,
// over roughly the last five minutes of that mode's play. Lives across games
// (seeded from the game history at startup) and biases Auto's next pick.
#define CAT_PLAY_MODE_COUNT 3
struct ModePreference {
    float engagement[CAT_PLAY_MODE_COUNT];   // 0..1
    float weight_sec[CAT_PLAY_MODE_COUNT];   // play time behind it, capped
};

void init_mode_preference(struct ModePreference *pref);
// Folds in sec seconds of a mode at the given average engagement.
void add_mode_engagement(struct ModePreference *pref, int mode, float engagement, float sec);

void init_cat_play_state(struct CatPlayState *state);

// One chase tick: where the dot should go next. speed_factor (around 1.0)
// scales the moving patterns along with the servo speed; keep_out_margin is
// how far the dot stays off the cat's box, so patterns are laid out clear of
// it (the keep-out planner still checks every target).
cv::Point2f build_cat_play_target(
    struct CatPlayState *state,
    const Yolov5CatTrackInfo &cat,
    const cv::Point2f &laser,
    int frame_w,
    int frame_h,
    float dt_sec,
    float speed_factor,
    const GameConfig *game,
    float keep_out_margin,
    struct ModePreference *pref,
    const char **algo_name_out);

// The chase mode in play (its dodges included), or -1 during a rest break.
int cat_play_current_mode(const struct CatPlayState *state);

// The chase mode that runs now: the fixed one, or in Auto the current pick.
const char *cat_play_algorithm_name(enum CatPlayAlgorithm algorithm);

#endif
