#ifndef GATOINO_STATS_GAME_HISTORY_H_
#define GATOINO_STATS_GAME_HISTORY_H_

#include <stddef.h>
#include <time.h>

#include <deque>

#include "stats/game_stats.h"

/*
 * The last kMaxGames games (plus the rest of the newest game's day, if it had
 * more), kept as a CSV file (one row per game, header on
 * the first line) so the history survives restarts and opens in a
 * spreadsheet. The file is rewritten atomically after every game.
 */
class GameHistory {
public:
    static const size_t kMaxGames = 100;

    GameHistory();

    // Returns the number of games loaded, 0 if the file does not exist, -1 on
    // a read error. Bad rows are reported and skipped. path may be NULL.
    int load(const char *path);
    // Returns 0 on success. path may be NULL (nothing to do, returns -1).
    int save(const char *path) const;

    void add(const GameSummary &game);
    void clear();

    size_t size() const { return games_.size(); }
    // 0 is the most recent game.
    const GameSummary &recent(size_t index) const;

    // Totals for games started on the same calendar day as now (local time).
    void day_totals(time_t now, int *games, double *play_sec, int *catches) const;

private:
    std::deque<GameSummary> games_;  // oldest first
};

#endif
