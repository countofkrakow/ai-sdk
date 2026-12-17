#include "stats/game_stats.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "util/common.h"
#include "util/platform.h"

namespace {

// Cat speed is measured in body lengths per second (the tracked box's longer
// side), so it does not depend on the camera resolution or how far the cat
// is from the camera. A walking cat covers roughly 1-2 body lengths a second,
// a pounce or dash several. First guesses: tune them on real footage.
const float kActiveSpeed = 0.5f;        // moving, not just shifting in place
const float kPounceSpeed = 2.5f;        // a burst counts as one pounce...
const float kPounceRearmSpeed = 1.5f;   // ...and the next one needs a slow-down first
const float kSpeedSmoothingSec = 0.12f;
// A jump of more than this many body lengths in one tick is a track switch.
const float kMaxStepBodies = 1.5f;

// A catch re-arms once the cat has been off the dot this long.
const double kCatchRearmSec = 0.5;

// Ticks longer than this (a stall) are not counted as play time.
const double kMaxTickSec = 0.25;

cv::Point2f cat_center(const Yolov5CatTrackInfo &cat) {
    return cv::Point2f(cat.x + cat.width * 0.5f, cat.y + cat.height * 0.5f);
}

float distance(const cv::Point2f &a, const cv::Point2f &b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
}

}  // namespace

GameTracker::GameTracker()
    : active_(false),
      game_(),
      start_sec_(0.0),
      last_tick_sec_(0.0),
      chase_sec_(0.0),
      engagement_sum_(0.0),
      mode_engagement_sum_(),
      mode_sec_(),
      wave_since_idle_(false),
      catch_armed_(true),
      last_catch_sec_(0.0),
      have_prev_cat_(false),
      prev_cat_center_(0.0f, 0.0f),
      cat_speed_(0.0f),
      pounce_armed_(true) {}

void GameTracker::start(const GameTick &tick) {
    active_ = true;
    game_ = GameSummary();
    game_.started_at = time(NULL);
    game_.started_by_wave = wave_since_idle_ && tick.cats == 0;
    game_.end_reason = GAME_END_CAT_LEFT;
    start_sec_ = tick.now_sec;
    chase_sec_ = 0.0;
    engagement_sum_ = 0.0;
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
        mode_engagement_sum_[m] = 0.0;
        mode_sec_[m] = 0.0;
        game_.mode_engagement[m] = -1.0f;
        game_.mode_sec[m] = 0.0;
    }
    catch_armed_ = true;
    last_catch_sec_ = 0.0;
    pounce_armed_ = true;
}

void GameTracker::track_cat_motion(const GameTick &tick, double dt) {
    const float body = fmaxf(tick.cat.width, tick.cat.height);
    if (!tick.cat.has_cat || body < 1.0f) {
        have_prev_cat_ = false;
        cat_speed_ = 0.0f;
        return;
    }
    const cv::Point2f center = cat_center(tick.cat);
    if (have_prev_cat_ && dt > 0.0) {
        const float step = distance(center, prev_cat_center_) / body;
        if (step <= kMaxStepBodies) {
            const float instant = step / (float)dt;
            const float k = clampf((float)dt / kSpeedSmoothingSec, 0.0f, 1.0f);
            cat_speed_ += (instant - cat_speed_) * k;
        }
    }
    prev_cat_center_ = center;
    have_prev_cat_ = true;
}

void GameTracker::accumulate(const GameTick &tick, double dt) {
    if (tick.state != SUPERVISOR_PLAY) return;  // cool-down gaps are not play time

    game_.play_sec += dt;
    game_.duration_sec = tick.now_sec - start_sec_;
    if (tick.laser_on) game_.laser_sec += dt;

    const GameActivity activity = game_activity_for(tick.algo, tick.state);
    game_.activity_sec[activity] += dt;
    if (game_activity_is_chase(activity)) {
        chase_sec_ += dt;
        engagement_sum_ += tick.engagement * dt;
        game_.engagement_avg = (float)(engagement_sum_ / chase_sec_);
        if (tick.engagement > game_.engagement_peak) game_.engagement_peak = tick.engagement;
    }
    // Per chase mode, with the mode's dodges counted toward it: a lunge is
    // the cat answering that mode.
    if (tick.chase_mode >= 0 && tick.chase_mode < GAME_CHASE_MODE_COUNT) {
        const int m = tick.chase_mode;
        mode_sec_[m] += dt;
        mode_engagement_sum_[m] += tick.engagement * dt;
        game_.mode_engagement[m] = (float)(mode_engagement_sum_[m] / mode_sec_[m]);
        game_.mode_sec[m] = mode_sec_[m];
    }

    if (tick.cats > game_.max_cats) game_.max_cats = tick.cats;
    if (tick.people > game_.max_people) game_.max_people = tick.people;

    if (!tick.cat.has_cat) return;
    game_.cat_seen_sec += dt;
    if (cat_speed_ >= kActiveSpeed) game_.cat_active_sec += dt;

    if (pounce_armed_ && cat_speed_ >= kPounceSpeed) {
        game_.pounces++;
        pounce_armed_ = false;
    } else if (!pounce_armed_ && cat_speed_ < kPounceRearmSpeed) {
        pounce_armed_ = true;
    }

    // A catch: the cat got onto the dot. The dot keeps off the cat, so this
    // only happens when the cat outruns it; the laser blanks and the dot
    // escapes. Re-arms once the dot has been clear for a moment.
    if (tick.cat_on_dot) {
        if (catch_armed_) {
            game_.catches++;
            catch_armed_ = false;
        }
        last_catch_sec_ = tick.now_sec;
    } else if (!catch_armed_ && tick.now_sec - last_catch_sec_ >= kCatchRearmSec) {
        catch_armed_ = true;
    }
}

bool GameTracker::finish(GameEndReason reason, GameSummary *finished) {
    if (!active_) return false;
    active_ = false;
    wave_since_idle_ = false;
    game_.end_reason = reason;
    if (game_.play_sec < kMinGamePlaySec) return false;
    if (finished != NULL) *finished = game_;
    return true;
}

bool GameTracker::update(const GameTick &tick, GameSummary *finished) {
    double dt = tick.now_sec - last_tick_sec_;
    if (last_tick_sec_ <= 0.0 || dt < 0.0 || dt > kMaxTickSec) dt = 0.0;
    last_tick_sec_ = tick.now_sec;

    track_cat_motion(tick, dt);

    if (tick.state == SUPERVISOR_IDLE) wave_since_idle_ = false;
    if (tick.wave) wave_since_idle_ = true;

    if (!active_) {
        if (tick.state == SUPERVISOR_PLAY && tick.play_enabled && !tick.deadman) {
            start(tick);
            accumulate(tick, dt);
        }
        return false;
    }

    if (tick.deadman) return finish(GAME_END_CAMERA_LOST, finished);
    if (!tick.play_enabled) return finish(GAME_END_PLAY_OFF, finished);
    if (tick.state == SUPERVISOR_SLEEP || tick.state == SUPERVISOR_IDLE ||
        tick.state == SUPERVISOR_DETECT) {
        return finish(GAME_END_CAT_LEFT, finished);
    }
    accumulate(tick, dt);
    return false;
}

GameActivity game_activity_for(const char *algo, enum SupervisorState state) {
    const char *a = algo ? algo : "";
    if (strcmp(a, "oval") == 0) return GAME_ACTIVITY_CIRCLING;
    if (strcmp(a, "stare_dart") == 0) return GAME_ACTIVITY_STARE_DART;
    if (strcmp(a, "zigzag_retreat") == 0) return GAME_ACTIVITY_ZIGZAG;
    if (strcmp(a, "calm_pause") == 0) return GAME_ACTIVITY_PAUSE;
    if (strcmp(a, "dodge") == 0) return GAME_ACTIVITY_DODGE;
    if (strcmp(a, "bait") == 0) return GAME_ACTIVITY_BAIT;
    if (strncmp(a, "manual", 6) == 0) return GAME_ACTIVITY_MANUAL;
    (void)state;
    return GAME_ACTIVITY_WAITING;
}

bool game_activity_is_chase(GameActivity a) {
    return a == GAME_ACTIVITY_CIRCLING || a == GAME_ACTIVITY_STARE_DART ||
           a == GAME_ACTIVITY_ZIGZAG || a == GAME_ACTIVITY_PAUSE || a == GAME_ACTIVITY_DODGE;
}

const char *game_activity_label(GameActivity activity) {
    switch (activity) {
        case GAME_ACTIVITY_CIRCLING: return "Circling";
        case GAME_ACTIVITY_STARE_DART: return "Stare & dart";
        case GAME_ACTIVITY_ZIGZAG: return "Zig-zag";
        case GAME_ACTIVITY_PAUSE: return "Pause";
        case GAME_ACTIVITY_BAIT: return "Bait";
        case GAME_ACTIVITY_WAITING: return "Waiting";
        case GAME_ACTIVITY_MANUAL: return "By hand";
        case GAME_ACTIVITY_DODGE: return "Dodge";
        default: return "?";
    }
}

const char *game_end_reason_label(GameEndReason reason) {
    switch (reason) {
        case GAME_END_CAT_LEFT: return "Cat left";
        case GAME_END_PLAY_OFF: return "Play turned off";
        case GAME_END_CAMERA_LOST: return "Camera lost";
        case GAME_END_STOPPED: return "Stopped";
        default: return "?";
    }
}

void format_game_duration(double sec, char *buf, size_t len) {
    const long total = sec > 0.0 ? (long)(sec + 0.5) : 0;
    const long h = total / 3600;
    const long m = (total / 60) % 60;
    const long s = total % 60;
    if (h > 0) snprintf(buf, len, "%ld:%02ld:%02ld", h, m, s);
    else snprintf(buf, len, "%ld:%02ld", m, s);
}

void format_game_time(time_t when, time_t now, char *buf, size_t len) {
    struct tm w, n;
    localtime_r(&when, &w);
    localtime_r(&now, &n);
    char hm[16];
    strftime(hm, sizeof(hm), "%H:%M", &w);

    // Calendar-day difference, robust to DST: compare local midnights.
    struct tm wm = w, nm = n;
    wm.tm_hour = nm.tm_hour = 12;
    wm.tm_min = nm.tm_min = wm.tm_sec = nm.tm_sec = 0;
    wm.tm_isdst = nm.tm_isdst = -1;
    const long days = lround(difftime(mktime(&nm), mktime(&wm)) / 86400.0);

    if (days == 0) snprintf(buf, len, "Today %s", hm);
    else if (days == 1) snprintf(buf, len, "Yesterday %s", hm);
    else strftime(buf, len, "%a %d %b %H:%M", &w);
}
