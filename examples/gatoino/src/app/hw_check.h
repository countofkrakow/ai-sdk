#ifndef GATOINO_APP_HW_CHECK_H_
#define GATOINO_APP_HW_CHECK_H_

#include <deque>
#include <vector>

#include <opencv2/core.hpp>

#include "config.h"
#include "vision/tracking_utils.h"

/*
 * Main menu > Hardware check: tests for the first power-up of a new toy,
 * run from the knob or the touchscreen. While a test is open it drives the
 * servos and the laser itself (the control loop hands them over and play
 * stops).
 *
 *   Calibrate aim   lights the laser at 9 spots and finds the dot with the
 *                   camera, then works out which way each servo moves the
 *                   dot, whether the channels are swapped, how far the dot
 *                   moves per degree and where it sits at centre.
 *   Servos          jog pan or tilt with the knob, point both by touch, or
 *                   sweep them. Laser off.
 *   Laser & camera  switch the laser on and off and see how often the camera
 *                   finds the dot, and whether it finds one that is not there.
 *   Screen          colour bars: turn the knob until they match their names
 *                   and read the right way up (ui.screen_fix).
 *   Touch           tap 5 crosses; finds how the touch panel is turned and
 *                   fits a fine correction.
 *   Knob            counts turns each way and clicks.
 *
 * The laser only comes on while no cat or person is in view of the camera.
 */

enum HwTest {
    HW_TEST_NONE = 0,
    HW_TEST_SCREEN,
    HW_TEST_CALIBRATE,
    HW_TEST_SERVOS,
    HW_TEST_LASER,
    HW_TEST_TOUCH,
    HW_TEST_KNOB,
};

// What Calibrate aim found. Angles are in camera terms after the fixes:
// +pan moves the dot right, +tilt moves it down.
struct HwCalibration {
    bool ok;                   // enough spots seen and the numbers make sense
    const char *problem;       // why not, when !ok
    int found;                 // spots where the camera saw the dot
    int total;
    bool false_dot;            // the camera saw a "dot" with the laser off
    bool reverse_pan;
    bool reverse_tilt;
    bool swap_axes;
    float px_per_deg_x;
    float px_per_deg_y;
    cv::Point2f center;        // dot at centred servos, frame pixels
    cv::Size frame;
    float cross;               // 0..1: how much each servo also moves the dot the other way
    float rms_px;              // how far the spots sit from the fitted mapping
};

// One spot of the calibration grid.
struct HwSpot {
    float pan_deg;             // as sent to the pan channel
    float tilt_deg;
    bool done;
    bool found;
    cv::Point2f dot;           // median of the sightings, frame pixels
};

// What the control loop sends to the rig this tick.
struct HwOutput {
    float pan_deg;
    float tilt_deg;
    bool raw;                  // angles go straight to the channels, without the wiring fixes
    bool laser;
};

// Raw touch coordinates turned by a TouchOrientation (config.h) on a w x h
// screen.
cv::Point touch_orient(int orientation, int w, int h, const cv::Point &raw);

// A raw touch on a w x h screen, through every fix: the panel's orientation
// and fine correction (both from the Touch test), then the screen fix (a
// picture shown turned 180 turns touches too). Clamped to the screen.
cv::Point touch_map(const UiConfig *ui, int w, int h, const cv::Point &raw);

// Where a panel with ui's orientation and correction reports a finger at
// point p of the picture it shows: touch_map's inverse, for a mouse on a copy
// of the screen.
cv::Point touch_panel_point(const UiConfig *ui, int w, int h, const cv::Point &p);

// Changes the screen picture for the panel (ui.screen_fix: turned 180,
// inverted, red and blue swapped). Every build does this just before showing it.
void screen_apply_fix(int fix, cv::Mat &screen);

// A touch orientation and correction that line the Touch test's taps up.
struct TouchFit {
    int orientation;           // TouchOrientation bits
    float scale_x;
    float offset_x;
    float scale_y;
    float offset_y;
    float err;                 // worst miss with it, screen pixels
};

class HwCheck {
public:
    explicit HwCheck(const GatoinoConfig *config);

    void start(HwTest test, double now_sec);
    void stop();
    bool active() const { return test_ != HW_TEST_NONE; }
    HwTest test() const { return test_; }

    // Knob input while a test is open (a long press closes it; the UI does that).
    void rotate(int delta);
    void click(double now_sec);
    // Servos: point both servos at once (touch pad), camera-terms degrees.
    void point_servos(float pan_deg, float tilt_deg);
    // Touch: a tap, in raw touch pixels (before ui.touch_orientation).
    void tap(const cv::Point &raw);

    // Once per control tick while a test is open. someone_in_view (a cat or
    // a person) keeps the laser off.
    HwOutput tick(double now_sec, const cv::Size &frame, const LaserDotObservation &dot, bool someone_in_view);

    // ---- for the screens
    // The laser is held off because a cat or person is in view.
    bool laser_blocked() const { return blocked_; }
    // Whether the camera is delivering pictures (the control loop says).
    // Without it the laser tests wait, and the screen says why.
    void set_camera(bool ok) { camera_ok_ = ok; }
    bool camera_ok() const { return camera_ok_; }

    // Calibrate aim.
    enum CalPhase { CAL_READY, CAL_DARK, CAL_MOVE, CAL_MEASURE, CAL_DONE };
    CalPhase cal_phase() const { return cal_phase_; }
    int cal_spot() const { return cal_index_; }
    const std::vector<HwSpot> &cal_spots() const { return spots_; }
    const HwCalibration &calibration() const { return result_; }
    bool calibration_saved() const { return saved_; }
    void set_calibration_saved() { saved_ = true; }

    // Servos.
    enum ServoMode { SERVO_PAN, SERVO_TILT, SERVO_SWEEP };
    ServoMode servo_mode() const { return servo_mode_; }
    float servo_pan() const { return out_pan_; }
    float servo_tilt() const { return out_tilt_; }
    float limit_deg() const;

    // Laser & camera.
    bool laser_on() const { return laser_on_; }
    float laser_pan() const { return laser_pan_; }
    // Share of recent frames with a dot seen, while on / while off; -1 = no frames yet.
    float seen_while_on() const;
    float seen_while_off() const;
    bool dot_seen() const { return last_dot_.detected != 0; }
    cv::Point2f dot() const { return last_dot_.center; }

    // Touch.
    static const int kTouchTargets = 5;
    // Where the crosses are on a 480 x 320 screen.
    static cv::Point touch_target(int i);
    int touch_taps() const { return (int)taps_.size(); }
    const std::vector<cv::Point> &touch_raw_taps() const { return taps_; }
    // After all taps: the worst miss with the fixes in ui (screen pixels on a
    // w x h screen), and in *best the orientation and correction that miss
    // least. False before all the taps are in.
    bool touch_fit(const UiConfig *ui, int w, int h, float *current_err, TouchFit *best) const;

    // Knob.
    int knob_right() const { return knob_right_; }
    int knob_left() const { return knob_left_; }
    int knob_clicks() const { return knob_clicks_; }
    int knob_position() const { return knob_pos_; }

private:
    void start_calibration(double now_sec);
    void finish_calibration();
    static float median(std::vector<float> v);

    const GatoinoConfig *config_;
    HwTest test_;
    bool camera_ok_;
    bool blocked_;
    double now_sec_;

    // Calibrate aim.
    CalPhase cal_phase_;
    double phase_start_sec_;
    int cal_index_;
    std::vector<HwSpot> spots_;
    std::vector<cv::Point2f> samples_;
    int dark_frames_;
    int dark_hits_;
    cv::Size frame_;
    HwCalibration result_;
    bool saved_;

    // Servos.
    ServoMode servo_mode_;
    float jog_pan_;
    float jog_tilt_;
    double sweep_start_sec_;
    float out_pan_;
    float out_tilt_;

    // Laser & camera.
    bool laser_on_;
    float laser_pan_;
    double laser_settle_until_sec_;
    double laser_on_since_sec_;
    std::deque<bool> seen_on_;
    std::deque<bool> seen_off_;
    LaserDotObservation last_dot_;

    // Touch.
    std::vector<cv::Point> taps_;

    // Knob.
    int knob_right_;
    int knob_left_;
    int knob_clicks_;
    int knob_pos_;
};

#endif
