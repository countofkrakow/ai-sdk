#ifndef GATOINO_BEHAVIOR_FINALE_H_
#define GATOINO_BEHAVIOR_FINALE_H_

#include <opencv2/core.hpp>

#include "behavior/keep_out.h"
#include "vision/yolov5_post_process.h"

/*
 * The end of a game: instead of the dot vanishing mid-chase, it slows, settles
 * on the floor just outside the cat's keep-out margin (the side nearest the
 * dot, never above the cat), and holds still with an odd twitch so the cat
 * can pounce on it. When the cat gets onto it the laser goes off at once: the
 * cat caught it. If the cat doesn't go for it within the wait, the laser goes
 * off anyway.
 *
 * The dot still never goes onto the cat: the spot is outside the keep-out
 * zone, and the catch is the cat moving onto a dot that stays put.
 */
enum FinalePhase {
    FINALE_OFF = 0,
    FINALE_SETTLE = 1,     // creeping to the spot by the cat
    FINALE_WAIT = 2,       // holding still for the pounce
    FINALE_CAUGHT = 3,     // the cat got it: laser off, game over
    FINALE_TIMED_OUT = 4,  // no pounce in time: laser off, game over
};

struct FinaleState {
    FinalePhase phase;
    double started_sec;
    double wait_since_sec;
    cv::Point2f spot;
};

void init_finale(FinaleState *finale);
void start_finale(FinaleState *finale, double now_sec);
bool finale_running(const FinaleState *finale);   // SETTLE or WAIT
bool finale_done(const FinaleState *finale);      // CAUGHT or TIMED_OUT
const char *finale_name(const FinaleState *finale);  // "catch_settle", "catch_wait", ...

// While running: the dot's target this tick, and a slow speed factor.
// cat is the tracked cat (has_cat may be 0 for a moment: the spot holds).
cv::Point2f update_finale(FinaleState *finale, const Yolov5CatTrackInfo &cat, const cv::Point2f &dot,
                          const cv::Rect2f &reach, float margin_px, double now_sec, double wait_sec,
                          float *speed_factor);

// After the keep-out plan: did the cat get onto the dot? Moves the finale to
// CAUGHT (true) or, once the wait is over, TIMED_OUT.
bool finale_check_catch(FinaleState *finale, const KeepOutZones *zones, const KeepOutPlan &plan,
                        const cv::Point2f &dot, double now_sec, double wait_sec);

#endif
