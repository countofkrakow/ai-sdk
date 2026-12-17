#ifndef GATOINO_VISION_YOLOV5_PRE_PROCESS_H_
#define GATOINO_VISION_YOLOV5_PRE_PROCESS_H_

#include <opencv2/core.hpp>

// Letterboxes a BGR (or grayscale) frame to 640x640 and returns a malloc'd
// uint8 NCHW RGB tensor for the NPU. Caller frees. NULL on failure.
unsigned char *yolov5_pre_process(const cv::Mat &frame, unsigned int *file_size);

#endif
