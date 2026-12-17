#ifndef GATOINO_UI_DEBUG_VIEW_H_
#define GATOINO_UI_DEBUG_VIEW_H_

#include <opencv2/core.hpp>

#include "vision/yolov5_post_process.h"

struct DebugViewInfo {
    const Yolov5SceneDetections *scene;   // may be NULL when detections are stale
    const Yolov5CatTrackInfo *target_cat; // may be NULL or has_cat == 0
    int laser_detected;
    cv::Point2f laser;
    cv::Point2f target;
    const char *state_name;
    const char *mode_name;
};

// Draws cat (orange) and person (blue) boxes, the active cat, the detected
// laser dot and the current target onto a copy of the frame.
cv::Mat render_debug_view(const cv::Mat &frame, const DebugViewInfo *info);

#endif
