#ifndef GATOINO_VISION_NPU_DETECTOR_H_
#define GATOINO_VISION_NPU_DETECTOR_H_

#include <opencv2/core.hpp>

#include <awnn_lib.h>

#include "vision/yolov5_post_process.h"

// YOLOv5 on the Allwinner NPU. Matches DetectorFn; user is an Awnn_Context_t*.
int npu_detect(void *user,
               const cv::Mat &frame,
               Yolov5CatTrackInfo *track,
               Yolov5SceneDetections *scene);

#endif
