#ifndef GATOINO_BEHAVIOR_SPEED_PROFILE_H_
#define GATOINO_BEHAVIOR_SPEED_PROFILE_H_

/*
 * Variable play speed. Every 0.4-1.5 s a new speed multiplier is drawn from a
 * log-normal distribution with mean 1 and the configured spread, and the
 * current multiplier eases toward it. Multiplying the average speed setting
 * by it gives slow creeps and fast bursts whose average is the setting.
 */
struct SpeedProfile {
    float factor;          // current multiplier
    float target_factor;   // the last draw, eased toward
    float hold_sec;        // time left before the next draw
};

void init_speed_profile(SpeedProfile *profile);

// Advances by dt and returns the multiplier for this tick. variation is the
// standard deviation as a fraction of the mean (0 = always 1.0).
float update_speed_profile(SpeedProfile *profile, float variation, float dt_sec);

// One log-normal draw with mean 1 and the given spread, clamped to
// [kSpeedFactorMin, kSpeedFactorMax].
float draw_speed_factor(float variation);

extern const float kSpeedFactorMin;
extern const float kSpeedFactorMax;

#endif
