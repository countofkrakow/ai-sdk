/*
 * Browser build of the inference worker: the same API and behaviour as
 * vision/inference_worker.cpp, without a thread.
 *
 * A web page only gets threads when its server sends cross-origin isolation
 * headers, which game hosts generally don't. So detection runs on the main
 * thread: a submitted frame is detected straight away and the result is
 * held back for kLatencySec (about the NPU's inference time) before it is
 * published. Frames submitted meanwhile wait, newest wins, as with the thread.
 */

#include "vision/inference_worker.h"

#include <string.h>

#include "util/common.h"

namespace {

const double kLatencySec = 0.06;

// The detection "in flight". The app runs a single worker.
struct InFlight {
    bool busy;
    double ready_sec;
    uint64_t generation;
    Yolov5CatTrackInfo track;
    Yolov5SceneDetections scene;
};

InFlight g_job;

void start_job(InferenceWorker *worker, const cv::Mat &frame, double now_sec) {
    g_job.busy = true;
    g_job.ready_sec = now_sec + kLatencySec;
    g_job.generation = worker->publish_generation;
    g_job.track = (Yolov5CatTrackInfo){0, 0, 0, 0, 0, 0};
    memset(&g_job.scene, 0, sizeof(g_job.scene));
    if (!frame.empty() && worker->detect(worker->detect_user, frame, &g_job.track, &g_job.scene) != 0) {
        g_job.track = (Yolov5CatTrackInfo){0, 0, 0, 0, 0, 0};
        memset(&g_job.scene, 0, sizeof(g_job.scene));
    }
    worker->inference_running = 1;
}

// Publishes a finished detection and starts the next pending frame.
void pump(InferenceWorker *worker) {
    const double now_sec = monotonic_time_sec();
    if (g_job.busy && now_sec >= g_job.ready_sec) {
        if (g_job.generation == worker->publish_generation) {
            worker->latest_track = g_job.track;
            worker->has_cat_info = 1;
            worker->latest_scene = g_job.scene;
            worker->has_scene_info = 1;
            worker->latest_scene_time_sec = now_sec;
        }
        g_job.busy = false;
        worker->inference_running = 0;
    }
    if (!g_job.busy && worker->has_new_frame && !worker->stop) {
        cv::Mat frame = worker->latest_frame;
        worker->latest_frame.release();
        worker->has_new_frame = 0;
        start_job(worker, frame, now_sec);
    }
}

}  // namespace

int inference_worker_start(InferenceWorker *worker, DetectorFn detect, void *detect_user) {
    worker->detect = detect;
    worker->detect_user = detect_user;
    worker->latest_frame.release();
    worker->has_new_frame = 0;
    worker->stop = 0;
    worker->inference_running = 0;
    worker->has_cat_info = 0;
    worker->latest_track = (Yolov5CatTrackInfo){0, 0, 0, 0, 0, 0};
    worker->has_scene_info = 0;
    memset(&worker->latest_scene, 0, sizeof(worker->latest_scene));
    worker->latest_scene_time_sec = 0.0;
    worker->publish_generation = 1;
    worker->thread_started = 1;
    g_job.busy = false;
    return 0;
}

void inference_worker_stop(InferenceWorker *worker) {
    worker->stop = 1;
    worker->thread_started = 0;
    g_job.busy = false;
}

void inference_worker_submit(InferenceWorker *worker, const cv::Mat &frame) {
    worker->latest_frame = frame.clone();
    worker->has_new_frame = 1;
    pump(worker);
}

void inference_worker_snapshot(InferenceWorker *worker, InferenceSnapshot *out) {
    pump(worker);
    out->scene = worker->latest_scene;
    out->has_track_info = worker->has_cat_info;
    out->has_scene_info = worker->has_scene_info;
    out->scene_time_sec = worker->latest_scene_time_sec;
    out->inference_running = worker->inference_running;
}

void inference_worker_invalidate(InferenceWorker *worker) {
    worker->latest_frame.release();
    worker->has_new_frame = 0;
    worker->has_cat_info = 0;
    worker->has_scene_info = 0;
    worker->latest_track = (Yolov5CatTrackInfo){0, 0, 0, 0, 0, 0};
    memset(&worker->latest_scene, 0, sizeof(worker->latest_scene));
    worker->latest_scene_time_sec = 0.0;
    // A detection in flight belongs to the old generation and is dropped.
    worker->publish_generation++;
}
