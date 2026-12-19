#ifndef GATOINO_CONFIG_H_
#define GATOINO_CONFIG_H_

/*
 * Every runtime tunable in one place.
 *
 * Defaults reproduce the behaviour of the original examples/yolov5 laser demo.
 * The user-facing subset is listed in settings.cpp, which the menus edit and
 * which is saved to the settings file. Load order at startup: defaults, then
 * the settings file, then CLI flags.
 */

// Which kind of camera HardwareConfig::camera_device is (hw/camera.h).
enum CameraType {
    CAMERA_AUTO = 0,     // by the V4L2 node's driver
    CAMERA_V4L2 = 1,     // a USB (UVC) camera, read through V4L2
    CAMERA_CSI = 2,      // the Radxa Camera 4K on the CSI port, through GStreamer and the ISP
};

// How the camera's picture is turned before anything looks at it, for a
// camera mounted upside down or seen in a mirror (Hardware check > Camera
// picture). Applied in every build.
enum CameraFlip {
    CAMERA_FLIP_NONE = 0,
    CAMERA_FLIP_TURN_180 = 1,
    CAMERA_FLIP_MIRROR_X = 2,   // left-right
    CAMERA_FLIP_MIRROR_Y = 3,   // up-down
    CAMERA_FLIP_COUNT = 4,
};

// Pin map for the Gatoino v4 hat on a Radxa Cubie A7Z. gpiochip0 line
// numbers are 32 * bank + index (PA = 0, PB = 1, ...).
struct HardwareConfig {
    const char *camera_device;            // V4L2 node, or a GStreamer pipeline (contains '!')
    int camera_type;                      // CameraType
    int camera_flip;                      // CameraFlip

    // Servos: PCA9685 on header pins 3/5 (PJ23/PJ22, TWI7).
    const char *i2c_device;
    unsigned int pca9685_address;
    unsigned int pca9685_osc_hz;
    unsigned int pan_servo_channel;
    unsigned int tilt_servo_channel;

    const char *gpiochip_path;
    unsigned int pan_power_gpio_line;
    unsigned int tilt_power_gpio_line;
    unsigned int laser_gpio_line;

    // EC11 encoder (common pin to GND, internal pull-ups).
    unsigned int encoder_a_gpio_line;
    unsigned int encoder_b_gpio_line;
    unsigned int encoder_switch_gpio_line;

    // Screen: 4.0" 480 x 320 TFT (ST7796S) with resistive touch (XPT2046),
    // both on SPI1 (header pins 19 MOSI, 21 MISO, 23 SCLK). The display's
    // chip select is SPI1 CS0 (pin 24), so it is spidev1.0; the touch chip
    // select is a plain GPIO. Pins are named as on the A7Z ("PL5" = port L,
    // pin 5) and looked up by name, or given as "gpiochipN:line".
    const char *lcd_spi_device;
    unsigned int lcd_spi_hz;              // display clock
    unsigned int touch_spi_hz;            // touch clock (the XPT2046 tops out near 2 MHz)
    const char *lcd_dc_pin;               // header pin 22: data / command
    const char *lcd_reset_pin;            // header pin 29
    const char *lcd_backlight_pin;        // header pin 32, high = on
    const char *touch_cs_pin;             // header pin 26, low = selected
    const char *touch_irq_pin;            // header pin 28, low while touched
    // What the touch controller reads at the screen's edges (12-bit). The
    // Touch test in Hardware check fits the rest.
    int touch_x_min;
    int touch_x_max;
    int touch_y_min;
    int touch_y_max;
};

struct ServoConfig {
    bool analog_mode;                     // 50 Hz analog servos instead of 333 Hz digital
    unsigned int digital_frequency_hz;
    unsigned int analog_frequency_hz;
    float digital_speed_deg_per_sec;      // average laser speed while playing, per axis
    float analog_speed_deg_per_sec;
    float speed_variation_percent;        // spread of the play speed around the average (std dev, % of it)
    float tracking_gain;                  // degrees per full-frame error per 30 ms, both axes
    float limit_deg;                      // mechanical clamp for pan and tilt
    // Wiring fixes found by Hardware check > Calibrate aim. The control code
    // works in camera terms (+pan moves the dot right, +tilt moves it down);
    // these map that onto the servo channels as they are mounted.
    bool reverse_pan;
    bool reverse_tilt;
    bool swap_axes;                       // the pan channel moves the dot up and down
};

// Where the laser lands, measured by Hardware check > Calibrate aim. All in
// fractions of the camera frame so a resolution change keeps them usable.
// x_per_deg == 0 means not calibrated: the dot estimate starts from rough
// defaults and learns as it goes.
struct CalibrationConfig {
    float x_per_deg;                      // frame widths the dot moves per degree of pan
    float y_per_deg;                      // frame heights per degree of tilt
    float center_x;                       // the dot at centred servos
    float center_y;
};

struct LaserConfig {
    unsigned int brightness_percent;      // 0..100, software duty cycle
    unsigned int pwm_cycle_ticks;         // control ticks per software PWM cycle
    double touch_hold_sec;                // touch aiming: dot stays put this long after lifting the finger
    float keep_out_margin_px;             // the dot and its path stay this far outside cat and person boxes
};

struct LoopConfig {
    float control_dt_sec;                 // nominal control tick; behaviours use the measured tick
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

struct EncoderConfig {
    int transitions_per_detent;           // quadrature edges per click (EC11: 4)
    bool reverse;                         // swap rotation direction
    unsigned int switch_debounce_ms;
    unsigned int long_press_ms;           // hold time that counts as "back"
};

enum PlayMode {
    PLAY_MODE_AUTO = 0,   // supervisor decides when to play
    PLAY_MODE_OFF = 1,    // laser off, servos centred, still watching
};

struct PlayConfig {
    int mode;                             // PlayMode
    // Play time (Settings > Play time): how long and when the toy plays.
    double game_minutes;                  // a game ends with a catch after this; 0 = no limit
    double catch_wait_sec;                // how long the dot waits by the cat for the pounce
    double rest_minutes;                  // no new game this long after one ends with a catch
    double daily_minutes;                 // most play in a day; 0 = no limit
    int hours;                            // PlayHours
    int start_hour;                       // 0..23, local time
    int end_hour;                         // 0..23; before start_hour = past midnight
};

enum PlayHours {
    PLAY_HOURS_ANY = 0,
    PLAY_HOURS_SET = 1,                   // only from start_hour to end_hour
};

enum GameModeSelect {
    GAME_MODE_AUTO = 0,                   // rotate through the modes switched on below
    GAME_MODE_CIRCLING = 1,               // always run this one mode
    GAME_MODE_STARE_DART = 2,
    GAME_MODE_ZIGZAG = 3,
};

// Chase game modes (Main menu > Game modes).
struct GameConfig {
    int mode;                             // GameModeSelect
    bool circling_enabled;                // in the auto rotation
    bool stare_dart_enabled;
    bool zigzag_enabled;
    bool dodge_enabled;                   // dot jumps away when the cat goes for it (all modes)
    bool rest_enabled;                    // a short still break about every 2 minutes
    float switch_min_sec;                 // auto: time in a mode before the next one
    float switch_max_sec;
    float engagement_bias_percent;        // auto: lean toward modes the cat engages with (0 = random)
    float circling_laps_per_sec;          // average; varies with the speed variation
    float circling_size;                  // orbit size, x the smallest orbit that clears the keep-out zone
    float stare_min_sec;                  // stare & dart: how long the dot holds still
    float stare_max_sec;
    float dart_distance_bodies;           // furthest dart from the cat, in body lengths
    float zigzag_shake_sec;               // zig-zag: shake time before running off
    float zigzag_width_bodies;            // shake half-width, in cat body widths
    float dodge_trigger_bodies_per_sec;   // cat speed toward the dot that sets off a dodge
    float dodge_distance_bodies;          // average dodge jump, in body lengths
};

struct UiConfig {
    double menu_timeout_sec;              // idle time before menus return to the status screen
    double summary_sec;                   // how long the game summary stays up; 0 = do not show
    int touch_orientation;                // TouchOrientation bits: how raw touches map onto the screen
    // Fine touch correction found by the Touch test, applied after
    // touch_orientation: screen = raw * scale + offset, per axis, in pixels.
    float touch_scale_x;
    float touch_offset_x;
    float touch_scale_y;
    float touch_offset_y;
    int screen_fix;                       // ScreenFix bits: how the picture is changed for the panel
};

// Bits of UiConfig::screen_fix, for a panel that shows the picture upside
// down or in the wrong colours (Hardware check > Screen). Applied to the
// screen picture in every build, and to touches, so taps still land on what
// they show.
enum ScreenFix {
    SCREEN_UPSIDE_DOWN = 1,
    SCREEN_INVERT = 2,
    SCREEN_SWAP_RED_BLUE = 4,
    SCREEN_FIX_COUNT = 8,
};

// Bits of UiConfig::touch_orientation, applied in this order: swap the axes
// (scaled to the screen's shape), then mirror.
enum TouchOrientation {
    TOUCH_MIRROR_X = 1,
    TOUCH_MIRROR_Y = 2,
    TOUCH_SWAP_XY = 4,
    TOUCH_ORIENTATION_COUNT = 8,
};

// How the camera tells the laser dot from other red things (detect_laser_dot).
// The defaults suit a drawn dot; tune them on a clip recorded on the toy.
struct DotFinderConfig {
    int min_saturation;   // 0..255: how deep the red must be
    int min_brightness;   // 0..255: how bright
    int hue_width;        // hue steps either side of pure red (OpenCV hue is 0..179)
    float min_area;       // blob size, square pixels
    float max_area;
    float min_roundness;  // 1 = a perfect circle
    float min_redness;    // red minus the mean of green and blue at the blob centre
};

// Main menu > Record a clip: the camera picture plus what the toy did, saved
// on the toy for replaying in the simulator.
struct ClipConfig {
    double seconds;       // length of one clip
    int keep;             // newest clips kept; older ones are deleted
};

struct GatoinoConfig {
    const char *model_path;
    bool servo_test_mode;
    bool screen_test_mode;                // --screen-test: check the hat's screen and touch, then exit
    bool camera_test_mode;                // --camera-test: check the camera alone, then exit
    const char *settings_path;            // NULL: do not load or save settings
    const char *history_path;             // game history CSV; NULL: keep history in memory only
    const char *clips_dir;                // recorded clips; NULL: recording is not offered

    HardwareConfig hardware;
    ServoConfig servo;
    CalibrationConfig calibration;
    LaserConfig laser;
    DotFinderConfig dot;
    ClipConfig clip;
    LoopConfig loop;
    PresenceConfig presence;
    SupervisorConfig supervisor;
    BaitConfig bait;
    ScanConfig scan;
    EncoderConfig encoder;
    PlayConfig play;
    GameConfig game;
    UiConfig ui;
};

void config_set_defaults(GatoinoConfig *config);

// Returns 0 on success, -1 on a usage error (message already printed).
int config_parse_args(GatoinoConfig *config, int argc, char **argv);

unsigned int config_servo_frequency_hz(const GatoinoConfig *config);
float config_servo_speed_deg_per_sec(const GatoinoConfig *config);

#endif
