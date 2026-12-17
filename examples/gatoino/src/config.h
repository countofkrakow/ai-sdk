#ifndef GATOINO_CONFIG_H_
#define GATOINO_CONFIG_H_

/*
 * Every runtime tunable in one place.
 *
 * Defaults reproduce the behaviour of the original examples/yolov5 laser demo
 * exactly. Later phases expose these through the on-device menus and persist
 * them to a config file; for now only the CLI flags listed in
 * config_parse_args() can change them.
 */

struct HardwareConfig {
    const char *camera_device;

    unsigned int pan_pwm_chip;
    unsigned int pan_pwm_channel;
    unsigned int tilt_pwm_chip;
    unsigned int tilt_pwm_channel;

    const char *gpiochip_path;
    unsigned int pan_power_gpio_line;
    unsigned int tilt_power_gpio_line;
    unsigned int laser_gpio_line;
};

struct ServoConfig {
    bool analog_mode;                     // 50 Hz analog servos instead of 333 Hz digital
    unsigned long long digital_period_ns;
    unsigned long long analog_period_ns;
    float digital_max_step_deg;           // per-tick tracking step limit
    float analog_max_step_deg;
    float tracking_gain;                  // degrees per full-frame error, both axes
    float limit_deg;                      // mechanical clamp for pan and tilt
};

struct LaserConfig {
    unsigned int brightness_percent;      // 0..100, software duty cycle
    unsigned int pwm_cycle_ticks;         // control ticks per software PWM cycle
};

struct LoopConfig {
    float control_dt_sec;                 // nominal control tick used by behaviours
    unsigned int loop_sleep_us;
    double camera_deadman_sec;            // camera stall before rails are cut
    int inference_divider_idle;           // run inference every Nth frame in IDLE/SLEEP
    int inference_divider_detect;         // ... in DETECT/DISENGAGE_TIMEOUT
    int inference_divider_active;         // ... in WAKE/PLAY
    double scene_fresh_idle_sec;          // max detection age in IDLE/SLEEP
    double scene_fresh_active_sec;        // max detection age otherwise
};

struct PresenceConfig {
    int confirm_frames;                   // consecutive detections to confirm presence
    int absent_frames;                    // consecutive misses to clear presence
};

struct SupervisorConfig {
    double detect_confirm_sec;            // DETECT -> WAKE when wake signal holds this long
    double detect_timeout_sec;            // DETECT -> IDLE without a wake signal
    double wake_timeout_sec;              // WAKE -> DISENGAGE_TIMEOUT without a play reason
    double bait_window_sec;               // bait allowed this long after the last cat sighting
    double empty_room_timeout_sec;        // PLAY -> DISENGAGE_TIMEOUT once nobody seen this long
    double disengage_timeout_sec;         // DISENGAGE_TIMEOUT -> SLEEP
    double sleep_to_idle_sec;             // SLEEP -> IDLE
};

struct WaveConfig {
    float min_motion_fraction;            // horizontal move (fraction of frame width) to count
    double flip_window_sec;               // max gap between direction flips
    int flips_to_trigger;
    double latch_sec;                     // how long a detected wave stays active
};

struct BaitConfig {
    float default_radius_x;
    float default_radius_y;
    float orbit_speed;                    // radians per second
};

struct ScanConfig {
    float min_speed_deg_per_sec;
    float max_speed_deg_per_sec;
    float pan_range_deg;
    float tilt_range_deg;
};

struct GatoinoConfig {
    const char *model_path;
    bool servo_test_mode;

    HardwareConfig hardware;
    ServoConfig servo;
    LaserConfig laser;
    LoopConfig loop;
    PresenceConfig presence;
    SupervisorConfig supervisor;
    WaveConfig wave;
    BaitConfig bait;
    ScanConfig scan;
};

void config_set_defaults(GatoinoConfig *config);

// Returns 0 on success, -1 on a usage error (message already printed).
int config_parse_args(GatoinoConfig *config, int argc, char **argv);

unsigned long long config_servo_period_ns(const GatoinoConfig *config);
unsigned int config_servo_frequency_hz(const GatoinoConfig *config);
float config_servo_max_step_deg(const GatoinoConfig *config);

#endif
