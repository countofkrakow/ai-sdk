#include "sim/sim_world.h"

#include <math.h>
#include <string.h>

#include <opencv2/imgproc.hpp>

#include "app/control_loop.h"
#include "util/common.h"
#include "util/platform.h"

namespace {

const float kServoSlewDegPerSec = 400.0f;
const float kCatWidth = 150.0f;
const float kCatHeight = 95.0f;
const float kWanderSpeed = 45.0f;
const float kChaseSpeed = 140.0f;
const float kPounceSpeed = 750.0f;    // a leap of about one body length in a quarter second
const float kChaseRadius = 280.0f;
const float kPounceRadius = 70.0f;
const float kPinRadius = 18.0f;       // cat centre this close to the dot = caught it

float distance(const cv::Point2f &a, const cv::Point2f &b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
}

float approach(float current, float target, float max_step) {
    const float d = target - current;
    if (fabsf(d) <= max_step) return target;
    return current + (d > 0 ? max_step : -max_step);
}

class Lock {
public:
    explicit Lock(std::mutex *m) : m_(m) { m_->lock(); }
    ~Lock() { m_->unlock(); }

private:
    std::mutex *m_;
};

}  // namespace

SimWorld::SimWorld(int width, int height, unsigned int seed)
    : width_(width),
      height_(height),
      rng_(seed),
      last_step_sec_(-1.0),
      sim_time_sec_(0.0),
      cmd_pan_deg_(0.0f), cmd_tilt_deg_(0.0f),
      pan_deg_(0.0f), tilt_deg_(0.0f),
      rails_powered_(false),
      laser_on_(false),
      cat_visible_(true),
      cat_dragged_(false),
      cat_pos_(width * 0.3f, height * 0.65f),
      cat_vel_(0.0f, 0.0f),
      cat_waypoint_(width * 0.5f, height * 0.7f),
      cat_mode_(SIM_CAT_WANDER),
      cat_mode_until_sec_(0.0),
      cat_interest_sec_(12.0),
      cat_pin_armed_(true),
      pounce_goal_(0.0f, 0.0f),
      person_visible_(false),
      camera_stalled_(false),
      camera_turned_(CAMERA_FLIP_NONE),
      miswire_reverse_pan_(false),
      miswire_reverse_tilt_(false),
      miswire_swap_(false) {
    memset(&stats_, 0, sizeof(stats_));

    // Static room drawn once: wall, floor, rug and a couch. No saturated reds
    // anywhere, so only the laser dot passes the red-dot detector.
    background_ = cv::Mat(height_, width_, CV_8UC3, cv::Scalar(200, 205, 210));
    const int horizon = (int)(height_ * 0.38f);
    cv::rectangle(background_, cv::Rect(0, horizon, width_, height_ - horizon),
                  cv::Scalar(165, 175, 188), cv::FILLED);
    cv::line(background_, cv::Point(0, horizon), cv::Point(width_, horizon),
             cv::Scalar(140, 150, 160), 2);
    cv::ellipse(background_, cv::Point(width_ / 2, (int)(height_ * 0.72f)),
                cv::Size((int)(width_ * 0.32f), (int)(height_ * 0.14f)), 0, 0, 360,
                cv::Scalar(130, 140, 155), cv::FILLED);
    cv::rectangle(background_, cv::Rect((int)(width_ * 0.04f), (int)(height_ * 0.22f),
                                        (int)(width_ * 0.30f), (int)(height_ * 0.22f)),
                  cv::Scalar(105, 100, 95), cv::FILLED);
    cv::rectangle(background_, cv::Rect((int)(width_ * 0.04f), (int)(height_ * 0.18f),
                                        (int)(width_ * 0.30f), (int)(height_ * 0.06f)),
                  cv::Scalar(95, 90, 85), cv::FILLED);
}

SimWorld::~SimWorld() {}

float SimWorld::uniform(float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    return dist(rng_);
}

cv::Point2f SimWorld::laser_point() {
    // Roughly linear projection with a little cross-coupling, so the control
    // loop has to close on the observed dot rather than assume a mapping.
    const float px_per_deg_x = width_ / 100.0f;
    const float px_per_deg_y = height_ / 80.0f;
    return cv::Point2f(width_ * 0.5f + pan_deg_ * px_per_deg_x + tilt_deg_ * 0.08f * px_per_deg_x,
                       height_ * 0.55f + tilt_deg_ * px_per_deg_y - pan_deg_ * 0.05f * px_per_deg_y);
}

void SimWorld::step(double dt) {
    sim_time_sec_ += dt;

    if (rails_powered_) {
        const float max_step = kServoSlewDegPerSec * (float)dt;
        const float was_pan = pan_deg_, was_tilt = tilt_deg_;
        pan_deg_ = approach(pan_deg_, cmd_pan_deg_, max_step);
        tilt_deg_ = approach(tilt_deg_, cmd_tilt_deg_, max_step);
        if (camera_stalled_ && (pan_deg_ != was_pan || tilt_deg_ != was_tilt)) stats_.servo_moves_no_camera++;
    }
    if (camera_stalled_ && laser_on_) stats_.laser_on_no_camera++;

    const cv::Point2f dot = laser_point();
    const bool dot_visible = laser_on_ && rails_powered_ &&
        dot.x >= 0 && dot.y >= 0 && dot.x < width_ && dot.y < height_;

    if (cat_visible_) {
        step_cat(dt, dot_visible, dot);
    }

    stats_.frames++;
    if (dot_visible) {
        stats_.laser_on_frames++;
        if (cat_visible_ && distance(dot, cat_pos_) < kCatWidth * 1.5f) {
            stats_.laser_near_cat_frames++;
        }
        // Same boxes as truth() reports to the fake detector.
        const cv::Rect2f cat_box(cat_pos_.x - kCatWidth * 0.5f, cat_pos_.y - kCatHeight * 0.5f - 15.0f,
                                 kCatWidth, kCatHeight);
        if (cat_visible_ && cat_box.contains(dot)) stats_.laser_on_cat_frames++;
        const cv::Rect2f person_box(width_ * 0.82f - 50.0f, height_ * 0.12f + 5.0f, 100.0f, 355.0f);
        if (person_visible_ && person_box.contains(dot)) stats_.laser_on_person_frames++;
    }
    if (cat_visible_ &&
        (cat_mode_ == SIM_CAT_CHASE || cat_mode_ == SIM_CAT_POUNCE || cat_mode_ == SIM_CAT_PIN)) {
        stats_.chase_frames++;
    }
}

void SimWorld::step_cat(double dt, bool dot_visible, const cv::Point2f &dot) {
    if (cat_dragged_) {
        cat_vel_ = cv::Point2f(0.0f, 0.0f);
        return;
    }

    const float dot_dist = dot_visible ? distance(dot, cat_pos_) : 1e9f;
    cv::Point2f goal = cat_waypoint_;
    float speed = kWanderSpeed;
    float accel = 4.0f;  // velocity blend rate, 1/s

    if (dot_dist > kPinRadius * 2.5f) cat_pin_armed_ = true;
    if (cat_pin_armed_ && dot_dist < kPinRadius &&
        (cat_mode_ == SIM_CAT_CHASE || cat_mode_ == SIM_CAT_POUNCE)) {
        cat_mode_ = SIM_CAT_PIN;
        cat_mode_until_sec_ = sim_time_sec_ + uniform(0.4f, 1.0f);
        cat_pin_armed_ = false;
        stats_.catches++;
    }

    switch (cat_mode_) {
        case SIM_CAT_REST:
            speed = 0.0f;
            if (sim_time_sec_ >= cat_mode_until_sec_) {
                cat_mode_ = SIM_CAT_WANDER;
                cat_interest_sec_ = uniform(8.0f, 20.0f);
            }
            break;

        case SIM_CAT_PIN:
            speed = 0.0f;
            accel = 15.0f;
            if (sim_time_sec_ >= cat_mode_until_sec_) {
                cat_mode_ = SIM_CAT_CHASE;
            }
            break;

        case SIM_CAT_POUNCE:
            goal = pounce_goal_;
            speed = kPounceSpeed;
            accel = 14.0f;
            if (sim_time_sec_ >= cat_mode_until_sec_) {
                cat_mode_ = SIM_CAT_CHASE;
            }
            break;

        case SIM_CAT_CHASE:
            if (!dot_visible || dot_dist > kChaseRadius * 1.3f) {
                cat_mode_ = SIM_CAT_WANDER;
                break;
            }
            goal = dot;
            speed = kChaseSpeed;
            cat_interest_sec_ -= dt;
            if (cat_interest_sec_ <= 0.0) {
                cat_mode_ = SIM_CAT_REST;
                cat_mode_until_sec_ = sim_time_sec_ + uniform(3.0f, 7.0f);
            } else if (dot_dist < kPounceRadius && uniform(0.0f, 1.0f) < 2.0f * (float)dt) {
                cat_mode_ = SIM_CAT_POUNCE;
                cat_mode_until_sec_ = sim_time_sec_ + 0.25;
                // Aim through the dot and land about one body length further on.
                const cv::Point2f to_dot = dot - cat_pos_;
                const float n = fmaxf(distance(dot, cat_pos_), 1.0f);
                pounce_goal_ = cat_pos_ + to_dot * ((n + kCatWidth) / n);
                stats_.pounces++;
            }
            break;

        case SIM_CAT_WANDER:
        default:
            if (dot_visible && dot_dist < kChaseRadius && cat_interest_sec_ > 0.0) {
                cat_mode_ = SIM_CAT_CHASE;
                break;
            }
            if (distance(cat_pos_, cat_waypoint_) < 20.0f) {
                cat_waypoint_ = cv::Point2f(uniform(width_ * 0.15f, width_ * 0.85f),
                                            uniform(height_ * 0.50f, height_ * 0.88f));
            }
            if (uniform(0.0f, 1.0f) < 0.05f * (float)dt) {
                cat_mode_ = SIM_CAT_REST;
                cat_mode_until_sec_ = sim_time_sec_ + uniform(2.0f, 4.0f);
            }
            break;
    }

    cv::Point2f desired(0.0f, 0.0f);
    const float d = distance(goal, cat_pos_);
    if (speed > 0.0f && d > 1.0f) {
        desired = (goal - cat_pos_) * (speed / d);
    }
    const float blend = fminf(1.0f, (float)dt * accel);
    cat_vel_ += (desired - cat_vel_) * blend;
    cat_pos_ += cat_vel_ * (float)dt;
    cat_pos_.x = clampf(cat_pos_.x, kCatWidth * 0.5f, width_ - kCatWidth * 0.5f);
    cat_pos_.y = clampf(cat_pos_.y, height_ * 0.42f, height_ - kCatHeight * 0.5f);
}

void SimWorld::render(cv::Mat &frame) {
    frame = background_.clone();

    if (person_visible_) {
        const int cx = (int)(width_ * 0.82f);
        const int top = (int)(height_ * 0.12f);
        cv::rectangle(frame, cv::Rect(cx - 45, top + 70, 90, 170), cv::Scalar(150, 95, 60), cv::FILLED);
        cv::rectangle(frame, cv::Rect(cx - 40, top + 240, 35, 120), cv::Scalar(80, 70, 60), cv::FILLED);
        cv::rectangle(frame, cv::Rect(cx + 5, top + 240, 35, 120), cv::Scalar(80, 70, 60), cv::FILLED);
        cv::circle(frame, cv::Point(cx, top + 40), 32, cv::Scalar(150, 170, 200), cv::FILLED);
    }

    if (cat_visible_) {
        const cv::Point c((int)cat_pos_.x, (int)cat_pos_.y);
        const int facing = cat_vel_.x >= 0.0f ? 1 : -1;
        const cv::Scalar fur(95, 115, 140);
        const cv::Scalar stripe(70, 85, 100);
        // Tail, body, stripes, head, ears.
        cv::ellipse(frame, c + cv::Point(-facing * 70, -18), cv::Size(30, 8), facing * 35, 0, 360, fur, cv::FILLED);
        cv::ellipse(frame, c, cv::Size(60, 32), 0, 0, 360, fur, cv::FILLED);
        for (int i = -2; i <= 2; ++i) {
            cv::line(frame, c + cv::Point(i * 18, -28), c + cv::Point(i * 18 + 6, -8), stripe, 4);
        }
        const cv::Point head = c + cv::Point(facing * 55, -22);
        cv::circle(frame, head, 22, fur, cv::FILLED);
        const cv::Point ear_l[] = {head + cv::Point(-18, -10), head + cv::Point(-10, -36), head + cv::Point(-2, -16)};
        const cv::Point ear_r[] = {head + cv::Point(2, -16), head + cv::Point(10, -36), head + cv::Point(18, -10)};
        cv::fillConvexPoly(frame, ear_l, 3, fur);
        cv::fillConvexPoly(frame, ear_r, 3, fur);
        cv::circle(frame, head + cv::Point(facing * 8, -4), 3, cv::Scalar(40, 60, 40), cv::FILLED);
    }

    const cv::Point2f dot = laser_point();
    if (laser_on_ && rails_powered_) {
        cv::circle(frame, cv::Point((int)dot.x, (int)dot.y), 4, cv::Scalar(40, 40, 255), cv::FILLED);
    }
}

bool SimWorld::read(cv::Mat &frame) {
    Lock lock(&mutex_);
    const double now = monotonic_time_sec();
    const double dt = (last_step_sec_ < 0.0) ? 0.0 : clampf((float)(now - last_step_sec_), 0.0f, 0.1f);
    last_step_sec_ = now;
    step(dt);
    if (camera_stalled_) {
        return false;
    }
    render(frame);
    camera_flip(camera_turned_, frame);
    return true;
}

int SimWorld::set_angles(float pan_deg, float tilt_deg) {
    Lock lock(&mutex_);
    // The channels as wired: a miswired rig sends each one to the wrong place.
    float pan = miswire_swap_ ? tilt_deg : pan_deg;
    float tilt = miswire_swap_ ? pan_deg : tilt_deg;
    if (miswire_reverse_pan_) pan = -pan;
    if (miswire_reverse_tilt_) tilt = -tilt;
    cmd_pan_deg_ = clampf(pan, -45.0f, 45.0f);
    cmd_tilt_deg_ = clampf(tilt, -45.0f, 45.0f);
    return 0;
}

void SimWorld::set_camera_turned(int flip) {
    Lock lock(&mutex_);
    camera_turned_ = flip;
}

void SimWorld::set_miswired(bool reverse_pan, bool reverse_tilt, bool swap) {
    Lock lock(&mutex_);
    miswire_reverse_pan_ = reverse_pan;
    miswire_reverse_tilt_ = reverse_tilt;
    miswire_swap_ = swap;
}

int SimWorld::set_rails(bool powered) {
    Lock lock(&mutex_);
    rails_powered_ = powered;
    return 0;
}

int SimWorld::set_laser(bool on) {
    Lock lock(&mutex_);
    laser_on_ = on;
    return 0;
}

SimTruth SimWorld::truth() {
    Lock lock(&mutex_);
    SimTruth t;
    t.cat_visible = cat_visible_;
    t.cat = cv::Rect2f(cat_pos_.x - kCatWidth * 0.5f, cat_pos_.y - kCatHeight * 0.5f - 15.0f,
                       kCatWidth, kCatHeight);
    t.person_visible = person_visible_;
    t.person = cv::Rect2f(width_ * 0.82f - 50.0f, height_ * 0.12f + 5.0f, 100.0f, 355.0f);
    return t;
}

SimStats SimWorld::stats() {
    Lock lock(&mutex_);
    return stats_;
}

const char *SimWorld::cat_mode_name() {
    Lock lock(&mutex_);
    if (!cat_visible_) return "away";
    if (cat_dragged_) return "held";
    switch (cat_mode_) {
        case SIM_CAT_WANDER: return "wander";
        case SIM_CAT_CHASE: return "chase";
        case SIM_CAT_POUNCE: return "pounce";
        case SIM_CAT_REST: return "rest";
        case SIM_CAT_PIN: return "caught it";
        default: return "?";
    }
}

void SimWorld::set_cat_visible(bool visible) { Lock lock(&mutex_); cat_visible_ = visible; }
void SimWorld::set_person_visible(bool visible) { Lock lock(&mutex_); person_visible_ = visible; }
void SimWorld::set_camera_stalled(bool stalled) { Lock lock(&mutex_); camera_stalled_ = stalled; }
bool SimWorld::cat_visible() { Lock lock(&mutex_); return cat_visible_; }
bool SimWorld::person_visible() { Lock lock(&mutex_); return person_visible_; }
bool SimWorld::camera_stalled() { Lock lock(&mutex_); return camera_stalled_; }

void SimWorld::drag_cat_to(float x, float y) {
    Lock lock(&mutex_);
    cat_dragged_ = true;
    cat_visible_ = true;
    cat_pos_.x = clampf(x, kCatWidth * 0.5f, width_ - kCatWidth * 0.5f);
    cat_pos_.y = clampf(y, height_ * 0.42f, height_ - kCatHeight * 0.5f);
}

void SimWorld::release_cat() {
    Lock lock(&mutex_);
    cat_dragged_ = false;
}

int sim_detect(void *user,
               const cv::Mat &frame,
               Yolov5CatTrackInfo *track,
               Yolov5SceneDetections *scene) {
    SimWorld *world = (SimWorld *)user;
    static thread_local std::mt19937 rng(1234);
    std::uniform_real_distribution<float> jitter(-3.0f, 3.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    // Roughly the NPU's inference time, so cadence and staleness logic is
    // exercised. The browser build has no threads, so its worker
    // (web/inference_worker_web.cpp) holds results back instead.
#ifndef __EMSCRIPTEN__
    usleep(60000);
#endif

    const SimTruth t = world->truth();
    *track = Yolov5CatTrackInfo();
    memset(scene, 0, sizeof(*scene));

    if (t.cat_visible && unit(rng) > 0.04f) {
        Yolov5TrackedBox box;
        box.confidence = 0.55f + 0.35f * unit(rng);
        box.x = fmaxf(0.0f, t.cat.x + jitter(rng));
        box.y = fmaxf(0.0f, t.cat.y + jitter(rng));
        box.width = fminf(t.cat.width + jitter(rng), (float)frame.cols - box.x);
        box.height = fminf(t.cat.height + jitter(rng), (float)frame.rows - box.y);
        scene->cats[scene->cat_count++] = box;
        track->has_cat = 1;
        track->confidence = box.confidence;
        track->x = box.x;
        track->y = box.y;
        track->width = box.width;
        track->height = box.height;
    }
    if (t.person_visible && unit(rng) > 0.04f) {
        Yolov5TrackedBox box;
        box.confidence = 0.6f + 0.3f * unit(rng);
        box.x = fmaxf(0.0f, t.person.x + jitter(rng));
        box.y = fmaxf(0.0f, t.person.y + jitter(rng));
        box.width = fminf(t.person.width + jitter(rng), (float)frame.cols - box.x);
        box.height = fminf(t.person.height + jitter(rng), (float)frame.rows - box.y);
        scene->people[scene->person_count++] = box;
    }
    return 0;
}
