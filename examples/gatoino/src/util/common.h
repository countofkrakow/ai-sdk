#ifndef GATOINO_UTIL_COMMON_H_
#define GATOINO_UTIL_COMMON_H_

#include <stdlib.h>

#include <chrono>

static inline float clampf(float value, float min_v, float max_v) {
    return (value < min_v) ? min_v : ((value > max_v) ? max_v : value);
}

static inline float random_float_range(float min_v, float max_v) {
    const float r = (float)rand() / (float)RAND_MAX;
    return min_v + (max_v - min_v) * r;
}

// Seconds on a clock that never jumps (CLOCK_MONOTONIC on Linux).
static inline double monotonic_time_sec(void) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#endif
