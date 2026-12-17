#include "vision/npu_detector.h"

#include <stdlib.h>

#include "vision/yolov5_pre_process.h"

int npu_detect(void *user,
               const cv::Mat &frame,
               Yolov5CatTrackInfo *track,
               Yolov5SceneDetections *scene) {
    Awnn_Context_t *context = (Awnn_Context_t *)user;
    unsigned int tensor_size = 0;
    unsigned char *tensor = yolov5_pre_process(frame, &tensor_size);
    if (tensor == NULL) {
        return -1;
    }
    void *input_buffers[] = {tensor};
    awnn_set_input_buffers(context, input_buffers);
    awnn_run(context);
    float **results = awnn_get_output_buffers(context);
    const int rc = yolov5_post_process(frame, results, track, scene);
    free(tensor);
    return rc;
}
