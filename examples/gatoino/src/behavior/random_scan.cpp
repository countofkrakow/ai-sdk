#include "behavior/random_scan.h"

#include <math.h>
#include <stdlib.h>

#include "util/common.h"

void retarget_random_scan(RandomScanState *scan_state, const ScanConfig *config) {
    scan_state->target_pan_deg = random_float_range(-config->pan_range_deg, config->pan_range_deg);
    scan_state->target_tilt_deg = random_float_range(-config->tilt_range_deg, config->tilt_range_deg);
    scan_state->speed_deg_per_sec = random_float_range(
        config->min_speed_deg_per_sec,
        config->max_speed_deg_per_sec);
    scan_state->frames_until_retarget = 25 + (rand() % 70);
}

void update_random_scan_servo(ServoState *servo_state,
                              RandomScanState *scan_state,
                              float dt_sec,
                              const ScanConfig *config,
                              float limit_deg) {
    if (scan_state->frames_until_retarget <= 0) {
        retarget_random_scan(scan_state, config);
    }

    float dx = scan_state->target_pan_deg - servo_state->pan_deg;
    float dy = scan_state->target_tilt_deg - servo_state->tilt_deg;
    float distance = sqrtf(dx * dx + dy * dy);
    const float max_step = scan_state->speed_deg_per_sec * dt_sec;

    if (distance < 0.8f) {
        retarget_random_scan(scan_state, config);
    } else if (distance <= max_step || max_step <= 0.001f) {
        servo_state->pan_deg = scan_state->target_pan_deg;
        servo_state->tilt_deg = scan_state->target_tilt_deg;
        scan_state->frames_until_retarget--;
    } else {
        const float scale = max_step / distance;
        servo_state->pan_deg += dx * scale;
        servo_state->tilt_deg += dy * scale;
        scan_state->frames_until_retarget--;
    }

    servo_state->pan_deg = clampf(servo_state->pan_deg, -limit_deg, limit_deg);
    servo_state->tilt_deg = clampf(servo_state->tilt_deg, -limit_deg, limit_deg);
}
