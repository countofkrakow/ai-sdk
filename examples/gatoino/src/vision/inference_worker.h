#ifndef GATOINO_VISION_INFERENCE_WORKER_H_
#define GATOINO_VISION_INFERENCE_WORKER_H_

#include <stdint.h>

#include <condition_variable>
#include <mutex>
#include <thread>

#include <opencv2/core.hpp>

#include "vision/yolov5_post_process.h"

/*
 * Runs a detector (YOLOv5 on the NPU on the device, ground truth in the
 * desktop simulator) in its own thread.
 *
 * The control loop submits the latest camera frame (newest wins, older
 * unprocessed frames are dropped) and reads back the most recent detections
 * with inference_worker_snapshot(). Frames stay in memory here; only Record a
 * clip (app/clip_recorder.h), when started from the menu, saves any.
 */
struct InferenceSnapshot {
    int has_track_info;
    int has_scene_info;
    Yolov5SceneDetections scene;
    double scene_time_sec;
    int inference_running;
};

// Detects cats and people in one frame. Must fill both outputs (zeroed when
// nothing is found). Returns 0 on success; on failure the outputs are still
// published as "nothing seen". Runs on the worker thread.
typedef int (*DetectorFn)(void *user,
                          const cv::Mat &frame,
                          Yolov5CatTrackInfo *track,
                          Yolov5SceneDetections *scene);

struct InferenceWorker {
    std::mutex mutex;
    std::condition_variable cond;
    std::thread thread;

    DetectorFn detect;
    void *detect_user;

    cv::Mat latest_frame;
    int has_new_frame;
    int stop;
    int inference_running;
    int has_cat_info;
    Yolov5CatTrackInfo latest_track;
    int has_scene_info;
    Yolov5SceneDetections latest_scene;
    double latest_scene_time_sec;
    // Bumped by invalidate so results from a frame captured before the
    // invalidation are discarded rather than published.
    uint64_t publish_generation;
};

int inference_worker_start(InferenceWorker *worker, DetectorFn detect, void *detect_user);
void inference_worker_stop(InferenceWorker *worker);

void inference_worker_submit(InferenceWorker *worker, const cv::Mat &frame);
void inference_worker_snapshot(InferenceWorker *worker, InferenceSnapshot *out);

// Drops any pending frame and published detections (used by the deadman).
void inference_worker_invalidate(InferenceWorker *worker);

#endif
