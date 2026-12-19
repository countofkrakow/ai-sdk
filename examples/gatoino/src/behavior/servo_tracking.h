#ifndef GATOINO_BEHAVIOR_SERVO_TRACKING_H_
#define GATOINO_BEHAVIOR_SERVO_TRACKING_H_

#include <opencv2/core.hpp>

// Commanded pan/tilt angles in degrees (0, 0 = centred).
struct ServoState {
    float pan_deg;
    float tilt_deg;
};

// Closed-loop step: nudges pan/tilt so the observed laser dot moves toward
// the target, at most max_step_deg per axis per call.
void update_servo_state(
    ServoState *servo_state,
    const cv::Point2f &current_laser,
    const cv::Point2f &target,
    int frame_width,
    int frame_height,
    float max_step_deg,
    float gain,
    float limit_deg);

#endif
