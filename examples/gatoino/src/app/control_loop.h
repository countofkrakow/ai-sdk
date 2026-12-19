#ifndef GATOINO_APP_CONTROL_LOOP_H_
#define GATOINO_APP_CONTROL_LOOP_H_

#include <signal.h>

#include "app/ports.h"
#include "config.h"
#include "vision/inference_worker.h"

/*
 * The ~30 ms control loop: frame -> detections -> supervisor -> behaviour
 * target -> servo step -> laser, plus the camera deadman. Shared by the
 * device build and the desktop simulator. Also runs the on-device UI, which
 * edits *config live. Returns when *stop_requested is set or the frontend
 * asks to quit. clips, if given, offers Main menu > Record a clip.
 */
// Turns a camera picture by a CameraFlip (Hardware check > Camera picture).
// Each one undoes itself.
void camera_flip(int flip, cv::Mat &frame);

int run_control_loop(GatoinoConfig *config,
                     FrameSource &frames,
                     InferenceWorker *worker,
                     Actuators &actuators,
                     Frontend &frontend,
                     volatile sig_atomic_t *stop_requested,
                     ClipSink *clips = NULL);

#endif
