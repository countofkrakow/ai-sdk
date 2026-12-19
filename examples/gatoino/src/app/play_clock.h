#ifndef GATOINO_APP_PLAY_CLOCK_H_
#define GATOINO_APP_PLAY_CLOCK_H_

#include <time.h>

#include <string>

#include "config.h"
#include "stats/game_history.h"
#include "stats/game_stats.h"

/*
 * Settings > Play time: whether the toy may play right now, and when a game
 * should end. A few short games a day, each ending with a catch, rather than
 * one long one whenever the cat walks past:
 *
 *   - a game ends with a catch after Game length;
 *   - after that, no new game for Rest between games;
 *   - no more than Daily limit of play per calendar day;
 *   - only within Play hours, if set.
 *
 * Everything is in wall-clock time and rebuilt from the saved games at start,
 * so a restart neither resets today's play nor cuts a rest short.
 */
enum PlayGate {
    PLAY_GATE_OPEN = 0,
    PLAY_GATE_RESTING = 1,     // after a game that ended with a catch
    PLAY_GATE_DAY_DONE = 2,    // daily limit used up
    PLAY_GATE_OFF_HOURS = 3,   // outside play hours
};

class PlayClock {
public:
    explicit PlayClock(const GatoinoConfig *config);

    // Today's play and a rest still running, from the saved games.
    void load(const GameHistory &history, time_t now);
    // A game ended: its play counts toward today; one that ended with a catch
    // (or time's up) starts a rest.
    void game_ended(const GameSummary &game, time_t now);

    // Whether play may go on. game_play_sec is the play of a running game
    // (0 when none), which counts toward the daily limit.
    PlayGate gate(time_t now, double game_play_sec) const;
    // A running game with this much play should end now: Game length reached,
    // or the gate closed (daily limit, end of play hours).
    bool game_over(time_t now, double game_play_sec) const;

    // Play so far today, a running game included.
    double today_sec(time_t now, double game_play_sec) const;
    // Why the toy isn't playing, for the status screen: "Resting until 14:20",
    // "Done for today", "Plays from 8:00". "" while the gate is open.
    std::string gate_text(time_t now) const;

private:
    bool in_hours(time_t now) const;
    double rest_left_sec(time_t now) const;

    const GatoinoConfig *config_;
    time_t last_finish_;     // end of the last game that ended with a catch / time's up; 0 = none
    int day_;                // local date of today_sec_, yyyymmdd
    double today_sec_;       // play of games that ended on day_
};

#endif
