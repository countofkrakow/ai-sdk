#ifndef GATOINO_BEHAVIOR_WAVE_DETECTOR_H_
#define GATOINO_BEHAVIOR_WAVE_DETECTOR_H_

#include <opencv2/core.hpp>

#include "config.h"
#include "vision/yolov5_post_process.h"

/*
 * Coarse "human wave" wake heuristic: follows one person bbox across
 * detections and latches a wave when its centre flips left/right quickly.
 * A pose model would do better; this is what the original demo shipped.
 */
struct PersonWaveState {
    int initialized;
    int has_tracked_person;
    cv::Point2f last_center;
    int last_direction;
    int direction_flips;
    double last_motion_time_sec;
    double wave_latched_until_sec;
    Yolov5TrackedBox tracked_person;
};

void reset_wave_state(PersonWaveState *wave_state);
void update_wave_state(PersonWaveState *wave_state,
                       const Yolov5SceneDetections *scene,
                       double now_sec,
                       int frame_w,
                       const WaveConfig *config);
int wave_is_active(const PersonWaveState *wave_state, double now_sec);

#endif
