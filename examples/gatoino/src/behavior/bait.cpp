#include "behavior/bait.h"

#include <math.h>

#include "util/common.h"

void init_bait_state(BaitState *bait_state, const BaitConfig *config) {
    bait_state->orbit_phase = 0.0f;
    bait_state->orbit_radius_x = config->default_radius_x;
    bait_state->orbit_radius_y = config->default_radius_y;
    bait_state->direction = 1;
}

cv::Point2f build_bait_target(BaitState *bait_state,
                              const Yolov5CatTrackInfo *last_cat,
                              int frame_w,
                              int frame_h,
                              float dt_sec,
                              const BaitConfig *config) {
    cv::Point2f anchor((float)frame_w * 0.5f, (float)frame_h * 0.5f);
    if (last_cat != NULL && last_cat->has_cat) {
        anchor.x = last_cat->x + last_cat->width * 0.5f;
        anchor.y = last_cat->y + last_cat->height * 0.35f;
        bait_state->orbit_radius_x = clampf(last_cat->width * 0.7f, 30.0f, 120.0f);
        bait_state->orbit_radius_y = clampf(last_cat->height * 0.45f, 18.0f, 70.0f);
    }

    bait_state->orbit_phase += dt_sec * config->orbit_speed * (float)bait_state->direction;
    if (bait_state->orbit_phase > 6.28318f || bait_state->orbit_phase < -6.28318f) {
        bait_state->orbit_phase = 0.0f;
        bait_state->direction = -bait_state->direction;
    }

    cv::Point2f lure(anchor.x + cosf(bait_state->orbit_phase) * bait_state->orbit_radius_x,
                     anchor.y + sinf(bait_state->orbit_phase * 1.7f) * bait_state->orbit_radius_y);
    return cv::Point2f(clampf(lure.x, 0.0f, (float)frame_w - 1.0f),
                       clampf(lure.y, 0.0f, (float)frame_h - 1.0f));
}
