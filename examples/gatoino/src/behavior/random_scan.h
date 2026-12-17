#ifndef GATOINO_BEHAVIOR_RANDOM_SCAN_H_
#define GATOINO_BEHAVIOR_RANDOM_SCAN_H_

#include "config.h"
#include "behavior/servo_tracking.h"

/*
 * Open-loop random sweeps used while the supervisor is waking up
 * (laser off, servos wander so the rig looks alive).
 */
struct RandomScanState {
    float target_pan_deg;
    float target_tilt_deg;
    float speed_deg_per_sec;
    int frames_until_retarget;
};

void retarget_random_scan(RandomScanState *scan_state, const ScanConfig *config);
void update_random_scan_servo(ServoState *servo_state,
                              RandomScanState *scan_state,
                              float dt_sec,
                              const ScanConfig *config,
                              float limit_deg);

#endif
