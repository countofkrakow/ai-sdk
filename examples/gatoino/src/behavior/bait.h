#ifndef GATOINO_BEHAVIOR_BAIT_H_
#define GATOINO_BEHAVIOR_BAIT_H_

#include <opencv2/core.hpp>

#include "config.h"
#include "vision/yolov5_post_process.h"

/*
 * Bait mode: no cat in view but one was seen recently, so draw a lissajous
 * lure near where it was last seen to tempt it back.
 */
struct BaitState {
    float orbit_phase;
    float orbit_radius_x;
    float orbit_radius_y;
    int direction;
};

void init_bait_state(BaitState *bait_state, const BaitConfig *config);

// last_cat may have has_cat == 0, in which case the lure orbits frame centre.
cv::Point2f build_bait_target(BaitState *bait_state,
                              const Yolov5CatTrackInfo *last_cat,
                              int frame_w,
                              int frame_h,
                              float dt_sec,
                              const BaitConfig *config);

#endif
