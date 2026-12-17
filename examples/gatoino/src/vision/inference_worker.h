#ifndef GATOINO_VISION_INFERENCE_WORKER_H_
#define GATOINO_VISION_INFERENCE_WORKER_H_

#include <pthread.h>
#include <stdint.h>

#include <opencv2/core.hpp>

#include <awnn_lib.h>

#include "vision/yolov5_post_process.h"

/*
 * Runs YOLOv5 on the NPU in its own thread.
 *
 * The control loop submits the latest camera frame (newest wins, older
 * unprocessed frames are dropped) and reads back the most recent detections
 * with inference_worker_snapshot(). Frames never touch the disk.
 */
struct InferenceSnapshot {
    int has_track_info;
    int has_scene_info;
    Yolov5SceneDetections scene;
    double scene_time_sec;
    int inference_running;
};

struct InferenceWorker {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    pthread_t thread;
    int thread_started;

    Awnn_Context_t *context;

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

int inference_worker_start(InferenceWorker *worker, Awnn_Context_t *context);
void inference_worker_stop(InferenceWorker *worker);

void inference_worker_submit(InferenceWorker *worker, const cv::Mat &frame);
void inference_worker_snapshot(InferenceWorker *worker, InferenceSnapshot *out);

// Drops any pending frame and published detections (used by the deadman).
void inference_worker_invalidate(InferenceWorker *worker);

#endif
