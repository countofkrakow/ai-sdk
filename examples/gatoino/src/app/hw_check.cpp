#include "app/hw_check.h"

#include <math.h>
#include <stdio.h>

#include <algorithm>

#include "util/common.h"

namespace {

// Calibrate aim timing. The laser is off while the servos travel to a spot,
// then on while the camera looks for it. The first frames after switching
// on still show the old picture (camera latency), so they are skipped.
const double kDarkWaitSec = 0.4;       // laser off at centre before looking for false dots
const double kDarkSampleSec = 0.6;
const double kSettleSec = 0.6;         // servo travel, laser off
const double kLatencySec = 0.35;       // laser on, frames skipped
const double kSampleSec = 0.45;        // laser on, frames used
const size_t kMinSightings = 3;        // sightings for a spot to count
const int kMinSpots = 5;               // spots for a fit

// Laser & camera.
const double kLaserLatencySec = 0.35;  // after the laser or servos change
const double kLaserAutoOffSec = 60.0;
const size_t kSeenWindow = 60;         // frames behind the percentages

const float kJogStepDeg = 3.0f;

const cv::Point kTouchCrosses[HwCheck::kTouchTargets] = {
    cv::Point(60, 70), cv::Point(420, 70), cv::Point(420, 262), cv::Point(60, 262), cv::Point(240, 166),
};

float share(const std::deque<bool> &d) {
    if (d.empty()) return -1.0f;
    int n = 0;
    for (size_t i = 0; i < d.size(); ++i) n += d[i] ? 1 : 0;
    return (float)n / (float)d.size();
}

void push_capped(std::deque<bool> *d, bool v) {
    d->push_back(v);
    while (d->size() > kSeenWindow) d->pop_front();
}

}  // namespace

cv::Point touch_orient(int orientation, int w, int h, const cv::Point &raw) {
    float x = (float)raw.x;
    float y = (float)raw.y;
    if (orientation & TOUCH_SWAP_XY) {
        const float nx = y * (float)w / (float)h;
        const float ny = x * (float)h / (float)w;
        x = nx;
        y = ny;
    }
    if (orientation & TOUCH_MIRROR_X) x = (float)(w - 1) - x;
    if (orientation & TOUCH_MIRROR_Y) y = (float)(h - 1) - y;
    return cv::Point((int)lroundf(x), (int)lroundf(y));
}

HwCheck::HwCheck(const GatoinoConfig *config)
    : config_(config),
      test_(HW_TEST_NONE),
      blocked_(false),
      now_sec_(0.0),
      cal_phase_(CAL_READY),
      phase_start_sec_(0.0),
      cal_index_(0),
      dark_frames_(0),
      dark_hits_(0),
      frame_(640, 480),
      result_(),
      saved_(false),
      servo_mode_(SERVO_PAN),
      jog_pan_(0.0f),
      jog_tilt_(0.0f),
      sweep_start_sec_(0.0),
      out_pan_(0.0f),
      out_tilt_(0.0f),
      laser_on_(false),
      laser_pan_(0.0f),
      laser_settle_until_sec_(0.0),
      laser_on_since_sec_(0.0),
      last_dot_(),
      knob_right_(0),
      knob_left_(0),
      knob_clicks_(0),
      knob_pos_(0) {}

float HwCheck::limit_deg() const {
    return config_->servo.limit_deg;
}

void HwCheck::start(HwTest test, double now_sec) {
    test_ = test;
    now_sec_ = now_sec;
    blocked_ = false;
    last_dot_ = LaserDotObservation();
    cal_phase_ = CAL_READY;
    spots_.clear();
    result_ = HwCalibration();
    saved_ = false;
    servo_mode_ = SERVO_PAN;
    jog_pan_ = jog_tilt_ = 0.0f;
    out_pan_ = out_tilt_ = 0.0f;
    laser_on_ = false;
    laser_pan_ = 0.0f;
    laser_settle_until_sec_ = now_sec + kLaserLatencySec;
    seen_on_.clear();
    seen_off_.clear();
    taps_.clear();
    knob_right_ = knob_left_ = knob_clicks_ = knob_pos_ = 0;
}

void HwCheck::stop() {
    test_ = HW_TEST_NONE;
    laser_on_ = false;
    blocked_ = false;
}

void HwCheck::rotate(int delta) {
    const float limit = limit_deg();
    switch (test_) {
        case HW_TEST_SERVOS:
            if (servo_mode_ == SERVO_PAN) jog_pan_ = clampf(jog_pan_ + kJogStepDeg * delta, -limit, limit);
            else if (servo_mode_ == SERVO_TILT) jog_tilt_ = clampf(jog_tilt_ + kJogStepDeg * delta, -limit, limit);
            break;
        case HW_TEST_LASER:
            laser_pan_ = clampf(laser_pan_ + kJogStepDeg * delta, -limit, limit);
            laser_settle_until_sec_ = now_sec_ + kLaserLatencySec;
            break;
        case HW_TEST_KNOB:
            if (delta > 0) knob_right_ += delta;
            else knob_left_ -= delta;
            knob_pos_ = std::max(-10, std::min(10, knob_pos_ + delta));
            break;
        default:
            break;
    }
}

void HwCheck::click(double now_sec) {
    now_sec_ = now_sec;
    switch (test_) {
        case HW_TEST_CALIBRATE:
            if (cal_phase_ == CAL_READY || cal_phase_ == CAL_DONE) start_calibration(now_sec);
            break;
        case HW_TEST_SERVOS:
            if (servo_mode_ == SERVO_PAN) {
                servo_mode_ = SERVO_TILT;
            } else if (servo_mode_ == SERVO_TILT) {
                servo_mode_ = SERVO_SWEEP;
                sweep_start_sec_ = now_sec;
            } else {
                servo_mode_ = SERVO_PAN;
                jog_pan_ = jog_tilt_ = 0.0f;   // back to centre
            }
            break;
        case HW_TEST_LASER:
            laser_on_ = !laser_on_;
            laser_on_since_sec_ = now_sec;
            laser_settle_until_sec_ = now_sec + kLaserLatencySec;
            break;
        case HW_TEST_TOUCH:
            taps_.clear();
            break;
        case HW_TEST_KNOB:
            knob_clicks_++;
            break;
        default:
            break;
    }
}

void HwCheck::point_servos(float pan_deg, float tilt_deg) {
    if (test_ != HW_TEST_SERVOS) return;
    const float limit = limit_deg();
    if (servo_mode_ == SERVO_SWEEP) servo_mode_ = SERVO_PAN;
    jog_pan_ = clampf(pan_deg, -limit, limit);
    jog_tilt_ = clampf(tilt_deg, -limit, limit);
}

void HwCheck::tap(const cv::Point &raw) {
    if (test_ == HW_TEST_TOUCH && (int)taps_.size() < kTouchTargets) taps_.push_back(raw);
}

cv::Point HwCheck::touch_target(int i) {
    return kTouchCrosses[std::max(0, std::min(kTouchTargets - 1, i))];
}

int HwCheck::touch_best(int current, int w, int h, float *best_err, float *current_err) const {
    *best_err = -1.0f;
    *current_err = -1.0f;
    if ((int)taps_.size() < kTouchTargets) return current;
    int best = current;
    for (int o = 0; o < TOUCH_ORIENTATION_COUNT; ++o) {
        float worst = 0.0f;
        for (int i = 0; i < kTouchTargets; ++i) {
            const cv::Point p = touch_orient(o, w, h, taps_[i]);
            const cv::Point d = p - kTouchCrosses[i];
            worst = std::max(worst, sqrtf((float)(d.x * d.x + d.y * d.y)));
        }
        if (o == current) *current_err = worst;
        if (*best_err < 0.0f || worst < *best_err - 0.5f) {
            *best_err = worst;
            best = o;
        }
    }
    // Keep the current setting when it is as good as the best.
    if (*current_err <= *best_err + 0.5f) {
        best = current;
        *best_err = *current_err;
    }
    return best;
}

float HwCheck::seen_while_on() const { return share(seen_on_); }
float HwCheck::seen_while_off() const { return share(seen_off_); }

void HwCheck::start_calibration(double now_sec) {
    // A 3 x 3 grid, visited in a snake so no move crosses the whole range.
    const float limit = limit_deg();
    const float p = std::min(20.0f, 0.6f * limit);
    const float t = std::min(12.0f, 0.6f * limit);
    const float grid[9][2] = {
        {-p, -t}, {0.0f, -t}, {p, -t},
        {p, 0.0f}, {0.0f, 0.0f}, {-p, 0.0f},
        {-p, t}, {0.0f, t}, {p, t},
    };
    spots_.clear();
    for (int i = 0; i < 9; ++i) {
        HwSpot s;
        s.pan_deg = grid[i][0];
        s.tilt_deg = grid[i][1];
        s.done = false;
        s.found = false;
        s.dot = cv::Point2f(0.0f, 0.0f);
        spots_.push_back(s);
    }
    cal_phase_ = CAL_DARK;
    phase_start_sec_ = now_sec;
    cal_index_ = 0;
    dark_frames_ = 0;
    dark_hits_ = 0;
    samples_.clear();
    result_ = HwCalibration();
    saved_ = false;
    fprintf(stderr, "Hardware check: calibrating aim at %d spots (pan +-%.0f, tilt +-%.0f deg)\n",
            (int)spots_.size(), p, t);
}

float HwCheck::median(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    return v[mid];
}

void HwCheck::finish_calibration() {
    HwCalibration r = HwCalibration();
    r.total = (int)spots_.size();
    r.frame = frame_;
    r.center = cv::Point2f(frame_.width * 0.5f, frame_.height * 0.5f);
    r.false_dot = dark_frames_ > 0 && dark_hits_ * 10 >= dark_frames_ * 3;

    std::vector<const HwSpot *> found;
    float pan_lo = 1e9f, pan_hi = -1e9f, tilt_lo = 1e9f, tilt_hi = -1e9f;
    for (size_t i = 0; i < spots_.size(); ++i) {
        if (!spots_[i].found) continue;
        found.push_back(&spots_[i]);
        pan_lo = std::min(pan_lo, spots_[i].pan_deg);
        pan_hi = std::max(pan_hi, spots_[i].pan_deg);
        tilt_lo = std::min(tilt_lo, spots_[i].tilt_deg);
        tilt_hi = std::max(tilt_hi, spots_[i].tilt_deg);
    }
    r.found = (int)found.size();

    if (r.found < kMinSpots || pan_hi - pan_lo < 1.0f || tilt_hi - tilt_lo < 1.0f) {
        r.problem = "The camera saw the dot at too few spots. Is the laser on, and pointing where the camera looks?";
    } else {
        // dot = centre + per-degree slopes, fitted to the spots seen.
        const int n = r.found;
        cv::Mat A(n, 3, CV_32F), bx(n, 1, CV_32F), by(n, 1, CV_32F);
        for (int i = 0; i < n; ++i) {
            A.at<float>(i, 0) = 1.0f;
            A.at<float>(i, 1) = found[i]->pan_deg;
            A.at<float>(i, 2) = found[i]->tilt_deg;
            bx.at<float>(i, 0) = found[i]->dot.x;
            by.at<float>(i, 0) = found[i]->dot.y;
        }
        cv::Mat fx, fy;
        cv::solve(A, bx, fx, cv::DECOMP_SVD);
        cv::solve(A, by, fy, cv::DECOMP_SVD);
        const float x0 = fx.at<float>(0), x_pan = fx.at<float>(1), x_tilt = fx.at<float>(2);
        const float y0 = fy.at<float>(0), y_pan = fy.at<float>(1), y_tilt = fy.at<float>(2);

        // The channel that mostly moves the dot sideways is the pan axis.
        r.swap_axes = fabsf(x_tilt) + fabsf(y_pan) > fabsf(x_pan) + fabsf(y_tilt);
        const float sx = r.swap_axes ? x_tilt : x_pan;      // sideways, per degree of the sideways channel
        const float sy = r.swap_axes ? y_pan : y_tilt;      // up/down, per degree of the other one
        const float sx_cross = r.swap_axes ? y_tilt : y_pan;  // the sideways channel's up/down drift
        const float sy_cross = r.swap_axes ? x_pan : x_tilt;
        r.reverse_pan = sx < 0.0f;
        r.reverse_tilt = sy < 0.0f;
        r.px_per_deg_x = fabsf(sx);
        r.px_per_deg_y = fabsf(sy);
        r.center = cv::Point2f(x0, y0);
        r.cross = std::max(r.px_per_deg_x > 0.0f ? fabsf(sx_cross) / r.px_per_deg_x : 1.0f,
                           r.px_per_deg_y > 0.0f ? fabsf(sy_cross) / r.px_per_deg_y : 1.0f);
        double sq = 0.0;
        for (int i = 0; i < n; ++i) {
            const float ex = x0 + x_pan * found[i]->pan_deg + x_tilt * found[i]->tilt_deg - found[i]->dot.x;
            const float ey = y0 + y_pan * found[i]->pan_deg + y_tilt * found[i]->tilt_deg - found[i]->dot.y;
            sq += ex * ex + ey * ey;
        }
        r.rms_px = (float)sqrt(sq / n);

        if (r.px_per_deg_x < 1.0f || r.px_per_deg_y < 1.0f) {
            r.problem = "The dot hardly moves when the servos turn. Are both servos powered and plugged in?";
        } else if (r.px_per_deg_x > 60.0f || r.px_per_deg_y > 60.0f) {
            r.problem = "The dot jumps too far per degree. Is the camera very close to where the laser points?";
        } else if (r.cross > 0.5f) {
            r.problem = "Each servo moves the dot at a slant. Check the laser head and camera are mounted square.";
        } else if (r.rms_px > std::max(8.0f, 0.03f * frame_.width)) {
            r.problem = "The spots don't line up. Something red in view may be confusing the camera.";
        }
    }
    // A red thing that is there with the laser off explains most failures.
    if (r.problem != NULL && config_->laser.brightness_percent == 0) {
        r.problem = "Laser brightness is 0%, so the laser never lights. Raise it in Settings > Laser, then try again.";
    } else if (r.problem != NULL && r.false_dot) {
        r.problem = "Something red in view looks like the dot, even with the laser off. Move it out of view or "
                    "dim the lights, then try again.";
    }
    r.ok = r.problem == NULL;
    result_ = r;
    fprintf(stderr,
            "Hardware check: calibration %s: dot found at %d/%d spots, swap=%d reverse_pan=%d reverse_tilt=%d "
            "px/deg=(%.2f, %.2f) centre=(%.1f, %.1f) cross=%.2f rms=%.1fpx false_dot=%d%s%s\n",
            r.ok ? "ok" : "failed", r.found, r.total, r.swap_axes, r.reverse_pan, r.reverse_tilt,
            r.px_per_deg_x, r.px_per_deg_y, r.center.x, r.center.y, r.cross, r.rms_px, r.false_dot,
            r.problem ? ": " : "", r.problem ? r.problem : "");
}

HwOutput HwCheck::tick(double now_sec, const cv::Size &frame, const LaserDotObservation &dot, bool someone_in_view) {
    HwOutput out = {0.0f, 0.0f, false, false};
    now_sec_ = now_sec;
    frame_ = frame;
    last_dot_ = dot;
    blocked_ = false;

    switch (test_) {
        case HW_TEST_CALIBRATE: {
            out.raw = true;   // measure the channels as wired
            const double t = now_sec - phase_start_sec_;
            if (cal_phase_ == CAL_DARK) {
                if (t >= kDarkWaitSec) {
                    dark_frames_++;
                    if (dot.detected) dark_hits_++;
                }
                if (t >= kDarkWaitSec + kDarkSampleSec) {
                    cal_phase_ = CAL_MOVE;
                    phase_start_sec_ = now_sec;
                }
            } else if (cal_phase_ == CAL_MOVE) {
                out.pan_deg = spots_[cal_index_].pan_deg;
                out.tilt_deg = spots_[cal_index_].tilt_deg;
                if (t >= kSettleSec) {
                    cal_phase_ = CAL_MEASURE;
                    phase_start_sec_ = now_sec;
                    samples_.clear();
                }
            } else if (cal_phase_ == CAL_MEASURE) {
                HwSpot &spot = spots_[cal_index_];
                out.pan_deg = spot.pan_deg;
                out.tilt_deg = spot.tilt_deg;
                if (someone_in_view) {
                    // Laser off and this spot starts over once no cat or person is in view.
                    blocked_ = true;
                    phase_start_sec_ = now_sec;
                    samples_.clear();
                    break;
                }
                out.laser = true;
                if (t >= kLatencySec && dot.detected) samples_.push_back(dot.center);
                if (t >= kLatencySec + kSampleSec) {
                    spot.done = true;
                    spot.found = samples_.size() >= kMinSightings;
                    if (spot.found) {
                        std::vector<float> xs, ys;
                        for (size_t i = 0; i < samples_.size(); ++i) {
                            xs.push_back(samples_[i].x);
                            ys.push_back(samples_[i].y);
                        }
                        spot.dot = cv::Point2f(median(xs), median(ys));
                    }
                    out.laser = false;
                    cal_index_++;
                    if (cal_index_ >= (int)spots_.size()) {
                        cal_index_ = (int)spots_.size() - 1;
                        cal_phase_ = CAL_DONE;
                        finish_calibration();
                    } else {
                        cal_phase_ = CAL_MOVE;
                        phase_start_sec_ = now_sec;
                    }
                }
            }
            break;
        }

        case HW_TEST_SERVOS:
            if (servo_mode_ == SERVO_SWEEP) {
                const float a = 0.8f * limit_deg();
                const double t = now_sec - sweep_start_sec_;
                out_pan_ = a * (float)sin(2.0 * M_PI * t / 4.0);
                out_tilt_ = a * (float)sin(2.0 * M_PI * t / 6.0);
            } else {
                out_pan_ = jog_pan_;
                out_tilt_ = jog_tilt_;
            }
            out.pan_deg = out_pan_;
            out.tilt_deg = out_tilt_;
            break;

        case HW_TEST_LASER:
            out.pan_deg = laser_pan_;
            if (laser_on_ && now_sec - laser_on_since_sec_ > kLaserAutoOffSec) {
                laser_on_ = false;
                laser_settle_until_sec_ = now_sec + kLaserLatencySec;
            }
            if (laser_on_ && someone_in_view) {
                blocked_ = true;
                laser_settle_until_sec_ = now_sec + kLaserLatencySec;
            }
            out.laser = laser_on_ && !blocked_;
            if (now_sec >= laser_settle_until_sec_) {
                push_capped(laser_on_ ? &seen_on_ : &seen_off_, dot.detected != 0);
            }
            break;

        default:
            break;   // touch and knob: centred, laser off
    }
    return out;
}
