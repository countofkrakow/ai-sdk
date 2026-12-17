#ifndef GATOINO_HW_SERVO_CONTROL_H_
#define GATOINO_HW_SERVO_CONTROL_H_

#include <stdbool.h>
#include <opencv2/core.hpp>

#include "hw/periphery_compat.h"

struct ServoState {
    float pan_deg;
    float tilt_deg;
};

// A GPIO line driving a low-side MOSFET (servo rail or laser).
struct MosfetPowerGpio {
    gpio_t *handle;
    const char *chip_path;
    unsigned int line;
    bool active_low;
};

// Maps -45..+45 degrees onto a 1.0..2.0 ms servo pulse (clamped).
unsigned long long servo_angle_to_pulse_ns(float angle_deg);

int mosfet_gpio_open(struct MosfetPowerGpio *mosfet_gpio, const char *chip_path, unsigned int line, bool active_low);
int mosfet_gpio_set(struct MosfetPowerGpio *mosfet_gpio, bool enabled);
void mosfet_gpio_close(struct MosfetPowerGpio *mosfet_gpio);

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
