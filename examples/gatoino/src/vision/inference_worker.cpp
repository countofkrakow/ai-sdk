#include "vision/inference_worker.h"

#include <stdlib.h>
#include <string.h>

#include <system_error>

#include "util/common.h"

typedef std::unique_lock<std::mutex> Lock;

static void inference_thread_main(InferenceWorker *worker) {
    while (1) {
        cv::Mat frame;

        Lock lock(worker->mutex);
        worker->cond.wait(lock, [worker] { return worker->has_new_frame || worker->stop; });

        if (worker->stop) {
            break;
        }

        frame = worker->latest_frame.clone();
        const uint64_t publish_generation = worker->publish_generation;
        worker->has_new_frame = 0;
        worker->inference_running = 1;
        lock.unlock();

        Yolov5CatTrackInfo track_info = Yolov5CatTrackInfo();
        Yolov5SceneDetections scene_info;
        memset(&scene_info, 0, sizeof(scene_info));

        // A failed detection publishes nothing: the last scene then goes
        // stale, and everything that needs to know who is in view treats a
        // stale scene as unknown rather than as an empty room.
        const bool ok = !frame.empty() &&
            worker->detect(worker->detect_user, frame, &track_info, &scene_info) == 0;

        lock.lock();
        if (ok && publish_generation == worker->publish_generation) {
            worker->latest_track = track_info;
            worker->has_cat_info = 1;
            worker->latest_scene = scene_info;
            worker->has_scene_info = 1;
            worker->latest_scene_time_sec = monotonic_time_sec();
        }
        worker->inference_running = 0;
    }
}

int inference_worker_start(InferenceWorker *worker, DetectorFn detect, void *detect_user) {
    worker->detect = detect;
    worker->detect_user = detect_user;
    worker->latest_frame.release();
    worker->has_new_frame = 0;
    worker->stop = 0;
    worker->inference_running = 0;
    worker->has_cat_info = 0;
    worker->latest_track = Yolov5CatTrackInfo();
    worker->has_scene_info = 0;
    memset(&worker->latest_scene, 0, sizeof(worker->latest_scene));
    worker->latest_scene_time_sec = 0.0;
    worker->publish_generation = 1;

    try {
        worker->thread = std::thread(inference_thread_main, worker);
    } catch (const std::system_error &) {
        return -1;
    }
    return 0;
}

void inference_worker_stop(InferenceWorker *worker) {
    if (!worker->thread.joinable()) {
        return;
    }
    {
        Lock lock(worker->mutex);
        worker->stop = 1;
    }
    worker->cond.notify_one();
    worker->thread.join();
}

void inference_worker_submit(InferenceWorker *worker, const cv::Mat &frame) {
    {
        Lock lock(worker->mutex);
        worker->latest_frame = frame.clone();
        worker->has_new_frame = 1;
    }
    worker->cond.notify_one();
}

void inference_worker_snapshot(InferenceWorker *worker, InferenceSnapshot *out) {
    Lock lock(worker->mutex);
    out->scene = worker->latest_scene;
    out->has_track_info = worker->has_cat_info;
    out->has_scene_info = worker->has_scene_info;
    out->scene_time_sec = worker->latest_scene_time_sec;
    out->inference_running = worker->inference_running;
}

void inference_worker_invalidate(InferenceWorker *worker) {
    Lock lock(worker->mutex);
    worker->latest_frame.release();
    worker->has_new_frame = 0;
    worker->has_cat_info = 0;
    worker->has_scene_info = 0;
    worker->latest_track = Yolov5CatTrackInfo();
    memset(&worker->latest_scene, 0, sizeof(worker->latest_scene));
    worker->latest_scene_time_sec = 0.0;
    worker->publish_generation++;
}
