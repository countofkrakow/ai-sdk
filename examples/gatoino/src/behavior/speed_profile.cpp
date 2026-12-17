#include "behavior/speed_profile.h"

#include <math.h>

#include "util/common.h"

const float kSpeedFactorMin = 0.2f;
const float kSpeedFactorMax = 3.0f;

// Time the multiplier takes to settle on a new draw.
static const float kEaseSec = 0.15f;

static float standard_normal() {
    // Box-Muller; 1 - u keeps the log argument above zero.
    const float u1 = 1.0f - random_float_range(0.0f, 1.0f) * 0.999999f;
    const float u2 = random_float_range(0.0f, 1.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

float draw_speed_factor(float variation) {
    if (variation <= 0.0f) return 1.0f;
    // Log-normal with mean 1: sigma^2 = ln(1 + cv^2), mu = -sigma^2 / 2.
    const float sigma2 = logf(1.0f + variation * variation);
    const float sigma = sqrtf(sigma2);
    const float f = expf(-0.5f * sigma2 + sigma * standard_normal());
    return clampf(f, kSpeedFactorMin, kSpeedFactorMax);
}

void init_speed_profile(SpeedProfile *profile) {
    profile->factor = 1.0f;
    profile->target_factor = 1.0f;
    profile->hold_sec = 0.0f;
}

float update_speed_profile(SpeedProfile *profile, float variation, float dt_sec) {
    profile->hold_sec -= dt_sec;
    if (profile->hold_sec <= 0.0f) {
        profile->target_factor = draw_speed_factor(variation);
        profile->hold_sec = random_float_range(0.4f, 1.5f);
    }
    const float k = clampf(dt_sec / kEaseSec, 0.0f, 1.0f);
    profile->factor += (profile->target_factor - profile->factor) * k;
    return profile->factor;
}
