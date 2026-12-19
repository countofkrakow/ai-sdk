#ifndef GATOINO_VISION_TRACKING_UTILS_H_
#define GATOINO_VISION_TRACKING_UTILS_H_

#include <opencv2/core.hpp>
#include "config.h"
#include "vision/yolov5_post_process.h"

struct LaserDotObservation {
    int detected;
    cv::Point2f center;
    float area;
};

struct LaserTrackState {
    int stable_detect_frames;
    int hold_miss_frames;
    // Set after we have emitted at least one confirmed/stable observation.
    int has_valid_lock;
    cv::Point2f last_center;
    float last_area;
};

struct CatTrackFilterState {
    int initialized;
    Yolov5CatTrackInfo filtered;
    int hold_miss_frames;
    // Identity stickiness state: suppress rapid target swaps when multiple
    // cats are present and confidence fluctuates frame-to-frame.
    int identity_lock_frames;
};

struct MultiCatTrackState {
    int initialized;
    Yolov5CatTrackInfo filtered;
    int hold_miss_frames;
    int identity_lock_frames;
};

// Finds the laser dot: the best small, round, bright red blob that passes the
// Dot finder settings.
LaserDotObservation detect_laser_dot(const cv::Mat &frame_bgr, const DotFinderConfig &finder);
// The same, from the frame already converted to HSV (for tuning, which tries
// many settings on one frame). *score, if given, is the winning blob's score
// (higher is more dot-like), or -1 when nothing passed; *passing, if given,
// counts the blobs that passed (more than one means a look-alike in view).
LaserDotObservation detect_laser_dot_hsv(const cv::Mat &frame_bgr, const cv::Mat &hsv,
                                         const DotFinderConfig &finder, float *score = NULL,
                                         int *passing = NULL);
LaserDotObservation stabilize_laser_observation(LaserTrackState *state, const LaserDotObservation &raw);
Yolov5CatTrackInfo filter_cat_track(CatTrackFilterState *state, const Yolov5CatTrackInfo *raw_track);
Yolov5CatTrackInfo select_multi_cat_track(MultiCatTrackState *state, const Yolov5SceneDetections *scene);

#endif
