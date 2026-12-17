#include "vision/inference_worker.h"

#include <stdlib.h>
#include <string.h>

#include "util/common.h"
#include "vision/yolov5_pre_process.h"

static void *inference_thread_main(void *arg) {
    InferenceWorker *worker = (InferenceWorker *)arg;

    while (1) {
        cv::Mat frame;

        pthread_mutex_lock(&worker->mutex);
        while (!worker->has_new_frame && !worker->stop) {
            pthread_cond_wait(&worker->cond, &worker->mutex);
        }

        if (worker->stop) {
            pthread_mutex_unlock(&worker->mutex);
            break;
        }

        frame = worker->latest_frame.clone();
        const uint64_t publish_generation = worker->publish_generation;
        worker->has_new_frame = 0;
        worker->inference_running = 1;
        pthread_mutex_unlock(&worker->mutex);

        Yolov5CatTrackInfo track_info = {0, 0, 0, 0, 0, 0};
        Yolov5SceneDetections scene_info;
        memset(&scene_info, 0, sizeof(scene_info));

        if (!frame.empty()) {
            unsigned int tensor_size = 0;
            unsigned char *tensor = yolov5_pre_process(frame, &tensor_size);
            if (tensor != NULL) {
                void *input_buffers[] = {tensor};
                awnn_set_input_buffers(worker->context, input_buffers);
                awnn_run(worker->context);
                float **results = awnn_get_output_buffers(worker->context);
                yolov5_post_process(frame, results, &track_info, &scene_info);
                free(tensor);
            }
        }

        pthread_mutex_lock(&worker->mutex);
        if (publish_generation == worker->publish_generation) {
            worker->latest_track = track_info;
            worker->has_cat_info = 1;
            worker->latest_scene = scene_info;
            worker->has_scene_info = 1;
            worker->latest_scene_time_sec = monotonic_time_sec();
        }
        worker->inference_running = 0;
        pthread_mutex_unlock(&worker->mutex);
    }

    return NULL;
}

int inference_worker_start(InferenceWorker *worker, Awnn_Context_t *context) {
    worker->context = context;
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
    worker->thread_started = 0;

    pthread_mutex_init(&worker->mutex, NULL);
    pthread_cond_init(&worker->cond, NULL);

    if (pthread_create(&worker->thread, NULL, inference_thread_main, worker) != 0) {
        pthread_mutex_destroy(&worker->mutex);
        pthread_cond_destroy(&worker->cond);
        return -1;
    }
    worker->thread_started = 1;
    return 0;
}

void inference_worker_stop(InferenceWorker *worker) {
    if (!worker->thread_started) {
        return;
    }
    pthread_mutex_lock(&worker->mutex);
    worker->stop = 1;
    pthread_cond_signal(&worker->cond);
    pthread_mutex_unlock(&worker->mutex);
    pthread_join(worker->thread, NULL);
    pthread_mutex_destroy(&worker->mutex);
    pthread_cond_destroy(&worker->cond);
    worker->thread_started = 0;
}

void inference_worker_submit(InferenceWorker *worker, const cv::Mat &frame) {
    pthread_mutex_lock(&worker->mutex);
    worker->latest_frame = frame.clone();
    worker->has_new_frame = 1;
    pthread_cond_signal(&worker->cond);
    pthread_mutex_unlock(&worker->mutex);
}

void inference_worker_snapshot(InferenceWorker *worker, InferenceSnapshot *out) {
    pthread_mutex_lock(&worker->mutex);
    out->scene = worker->latest_scene;
    out->has_track_info = worker->has_cat_info;
    out->has_scene_info = worker->has_scene_info;
    out->scene_time_sec = worker->latest_scene_time_sec;
    out->inference_running = worker->inference_running;
    pthread_mutex_unlock(&worker->mutex);
}

void inference_worker_invalidate(InferenceWorker *worker) {
    pthread_mutex_lock(&worker->mutex);
    worker->latest_frame.release();
    worker->has_new_frame = 0;
    worker->has_cat_info = 0;
    worker->has_scene_info = 0;
    worker->latest_track = (Yolov5CatTrackInfo){0, 0, 0, 0, 0, 0};
    memset(&worker->latest_scene, 0, sizeof(worker->latest_scene));
    worker->latest_scene_time_sec = 0.0;
    worker->publish_generation++;
    pthread_mutex_unlock(&worker->mutex);
}
