#include "behavior/servo_tracking.h"

#include "util/common.h"

void update_servo_state(
    ServoState *servo_state,
    const cv::Point2f &current_laser,
    const cv::Point2f &target,
    int frame_width,
    int frame_height,
    float max_step_deg,
    float gain,
    float limit_deg) {
    const float pan_gain = gain;
    const float tilt_gain = gain;

    float err_x = (target.x - current_laser.x) / (float)frame_width;
    float err_y = (target.y - current_laser.y) / (float)frame_height;

    float pan_delta = clampf(err_x * pan_gain, -max_step_deg, max_step_deg);
    float tilt_delta = clampf(err_y * tilt_gain, -max_step_deg, max_step_deg);

    servo_state->pan_deg = clampf(servo_state->pan_deg + pan_delta, -limit_deg, limit_deg);
    servo_state->tilt_deg = clampf(servo_state->tilt_deg + tilt_delta, -limit_deg, limit_deg);
}
