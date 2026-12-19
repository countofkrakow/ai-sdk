#include "app/play_clock.h"

#include <stdio.h>

#include "util/platform.h"

namespace {

int local_day(time_t t) {
    struct tm tm;
    localtime_r(&t, &tm);
    return (tm.tm_year + 1900) * 10000 + (tm.tm_mon + 1) * 100 + tm.tm_mday;
}

int local_hour(time_t t) {
    struct tm tm;
    localtime_r(&t, &tm);
    return tm.tm_hour;
}

bool ends_with_rest(GameEndReason r) {
    return r == GAME_END_CAUGHT || r == GAME_END_TIME_UP;
}

}  // namespace

PlayClock::PlayClock(const GatoinoConfig *config)
    : config_(config), last_finish_(0), day_(0), today_sec_(0.0) {}

void PlayClock::load(const GameHistory &history, time_t now) {
    int games = 0, catches = 0;
    double play = 0.0;
    history.day_totals(now, &games, &play, &catches);
    day_ = local_day(now);
    today_sec_ = play;
    last_finish_ = 0;
    if (history.size() > 0) {
        const GameSummary &g = history.recent(0);
        if (ends_with_rest(g.end_reason)) last_finish_ = g.started_at + (time_t)(g.duration_sec + 0.5);
    }
}

void PlayClock::game_ended(const GameSummary &game, time_t now) {
    const int day = local_day(now);
    if (day != day_) {
        day_ = day;
        today_sec_ = 0.0;
    }
    // A game counts toward the day it started, the same rule as
    // GameHistory::day_totals, which load() uses after a restart.
    if (local_day(game.started_at) == day_) today_sec_ += game.play_sec;
    if (ends_with_rest(game.end_reason)) last_finish_ = now;
}

double PlayClock::today_sec(time_t now, double game_play_sec) const {
    return (local_day(now) == day_ ? today_sec_ : 0.0) + game_play_sec;
}

bool PlayClock::in_hours(time_t now) const {
    const PlayConfig &p = config_->play;
    if (p.hours != PLAY_HOURS_SET || p.start_hour == p.end_hour) return true;
    const int h = local_hour(now);
    if (p.start_hour < p.end_hour) return h >= p.start_hour && h < p.end_hour;
    return h >= p.start_hour || h < p.end_hour;   // e.g. 20:00 to 2:00
}

double PlayClock::rest_left_sec(time_t now) const {
    if (last_finish_ == 0 || config_->play.rest_minutes <= 0.0) return 0.0;
    const double left = config_->play.rest_minutes * 60.0 - difftime(now, last_finish_);
    return left > 0.0 ? left : 0.0;
}

PlayGate PlayClock::gate(time_t now, double game_play_sec) const {
    const PlayConfig &p = config_->play;
    if (p.daily_minutes > 0.0 && today_sec(now, game_play_sec) >= p.daily_minutes * 60.0) return PLAY_GATE_DAY_DONE;
    if (!in_hours(now)) return PLAY_GATE_OFF_HOURS;
    if (rest_left_sec(now) > 0.0) return PLAY_GATE_RESTING;
    return PLAY_GATE_OPEN;
}

bool PlayClock::game_over(time_t now, double game_play_sec) const {
    const PlayConfig &p = config_->play;
    if (p.game_minutes > 0.0 && game_play_sec >= p.game_minutes * 60.0) return true;
    const PlayGate g = gate(now, game_play_sec);
    return g == PLAY_GATE_DAY_DONE || g == PLAY_GATE_OFF_HOURS;
}

std::string PlayClock::gate_text(time_t now) const {
    char buf[64];
    switch (gate(now, 0.0)) {
        case PLAY_GATE_DAY_DONE:
            return "Done for today";
        case PLAY_GATE_OFF_HOURS:
            snprintf(buf, sizeof(buf), "Plays from %d:00", config_->play.start_hour);
            return buf;
        case PLAY_GATE_RESTING: {
            const time_t until = now + (time_t)(rest_left_sec(now) + 59.0);   // round up to the minute
            struct tm tm;
            localtime_r(&until, &tm);
            snprintf(buf, sizeof(buf), "Resting until %d:%02d", tm.tm_hour, tm.tm_min);
            return buf;
        }
        default:
            return "";
    }
}
