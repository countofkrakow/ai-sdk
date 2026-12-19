#include "stats/game_history.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/platform.h"

namespace {

const char *const kActivityKeys[GAME_ACTIVITY_COUNT] = {
    "circling_sec", "stare_dart_sec", "zigzag_sec", "pause_sec", "bait_sec", "waiting_sec", "manual_sec",
    "dodge_sec",
};
const char *const kEndKeys[GAME_END_REASON_COUNT] = {
    "cat_left", "play_off", "camera_lost", "stopped", "caught", "time_up",
};
const char *const kModeEngagementKeys[GAME_CHASE_MODE_COUNT] = {
    "circling_engagement", "stare_dart_engagement", "zigzag_engagement",
};
const char *const kModeSecKeys[GAME_CHASE_MODE_COUNT] = {
    "circling_mode_sec", "stare_dart_mode_sec", "zigzag_mode_sec",
};
// started_at, 3 times, activities, 8 counters, started_by, end_reason, then
// the per-mode engagement and the per-mode time, each added later: older rows
// stop at end_reason or after the engagement.
const int kBaseColumns = 4 + GAME_ACTIVITY_COUNT + 8 + 2;
const int kEngagementColumns = kBaseColumns + GAME_CHASE_MODE_COUNT;
const int kColumns = kEngagementColumns + GAME_CHASE_MODE_COUNT;

void write_header(FILE *f) {
    fprintf(f, "started_at,duration_sec,play_sec,laser_sec");
    for (int i = 0; i < GAME_ACTIVITY_COUNT; ++i) fprintf(f, ",%s", kActivityKeys[i]);
    fprintf(f, ",catches,pounces,cat_seen_sec,cat_active_sec,engagement_avg,engagement_peak,"
               "max_cats,max_people,started_by,end_reason");
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) fprintf(f, ",%s", kModeEngagementKeys[m]);
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) fprintf(f, ",%s", kModeSecKeys[m]);
    fprintf(f, "\n");
}

void write_row(FILE *f, const GameSummary &g) {
    struct tm t;
    localtime_r(&g.started_at, &t);
    char when[32];
    strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%S", &t);
    fprintf(f, "%s,%.1f,%.1f,%.1f", when, g.duration_sec, g.play_sec, g.laser_sec);
    for (int i = 0; i < GAME_ACTIVITY_COUNT; ++i) fprintf(f, ",%.1f", g.activity_sec[i]);
    fprintf(f, ",%d,%d,%.1f,%.1f,%.3f,%.3f,%d,%d,%s,%s",
            g.catches, g.pounces, g.cat_seen_sec, g.cat_active_sec,
            g.engagement_avg, g.engagement_peak, g.max_cats, g.max_people,
            "cat", kEndKeys[g.end_reason]);
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) fprintf(f, ",%.3f", g.mode_engagement[m]);
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) fprintf(f, ",%.1f", g.mode_sec[m]);
    fprintf(f, "\n");
}

// Strict number parsing: the whole field must be a finite number.
bool parse_double(const char *text, double *out) {
    char *end = NULL;
    const double v = strtod(text, &end);
    if (end == text || *end != '\0' || !isfinite(v)) return false;
    *out = v;
    return true;
}

bool parse_int(const char *text, int *out) {
    char *end = NULL;
    const long v = strtol(text, &end, 10);
    if (end == text || *end != '\0' || v < 0 || v > 1000000000L) return false;
    *out = (int)v;
    return true;
}

bool parse_float(const char *text, float *out) {
    double v = 0.0;
    if (!parse_double(text, &v)) return false;
    *out = (float)v;
    return true;
}

bool parse_row(char *line, GameSummary *g) {
    char *fields[kColumns + 1];
    int n = 0;
    for (char *save = NULL, *tok = strtok_r(line, ",\r\n", &save); tok != NULL;
         tok = strtok_r(NULL, ",\r\n", &save)) {
        if (n > kColumns) return false;
        fields[n++] = tok;
    }
    // A full row ends with the per-mode engagement and then the per-mode
    // time. Rows from older builds stop after the engagement or at
    // end_reason, and the oldest also have fewer activity columns
    // (manual_sec and dodge_sec were appended); the rest stay 0.
    const bool has_mode_sec = (n == kColumns);
    const bool has_mode_engagement = has_mode_sec || n == kEngagementColumns;
    const int base = has_mode_engagement ? kBaseColumns : n;
    const int missing = kBaseColumns - base;
    if (missing < 0 || missing > GAME_ACTIVITY_COUNT - GAME_ACTIVITY_MANUAL) return false;
    const int activities = GAME_ACTIVITY_COUNT - missing;

    *g = GameSummary();
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
        g->mode_engagement[m] = -1.0f;
        g->mode_sec[m] = -1.0;
    }
    struct tm t;
    memset(&t, 0, sizeof(t));
    if (sscanf(fields[0], "%d-%d-%dT%d:%d:%d", &t.tm_year, &t.tm_mon, &t.tm_mday,
               &t.tm_hour, &t.tm_min, &t.tm_sec) != 6) {
        return false;
    }
    t.tm_year -= 1900;
    t.tm_mon -= 1;
    t.tm_isdst = -1;
    g->started_at = mktime(&t);

    int i = 1;
    bool ok = parse_double(fields[i++], &g->duration_sec) &&
              parse_double(fields[i++], &g->play_sec) &&
              parse_double(fields[i++], &g->laser_sec);
    for (int a = 0; ok && a < activities; ++a) ok = parse_double(fields[i++], &g->activity_sec[a]);
    ok = ok &&
         parse_int(fields[i++], &g->catches) &&
         parse_int(fields[i++], &g->pounces) &&
         parse_double(fields[i++], &g->cat_seen_sec) &&
         parse_double(fields[i++], &g->cat_active_sec) &&
         parse_float(fields[i++], &g->engagement_avg) &&
         parse_float(fields[i++], &g->engagement_peak) &&
         parse_int(fields[i++], &g->max_cats) &&
         parse_int(fields[i++], &g->max_people);
    if (!ok) return false;
    i++;  // started_by: always "cat" now; older rows may say "wave"
    const char *end = fields[i++];
    g->end_reason = GAME_END_CAT_LEFT;
    for (int r = 0; r < GAME_END_REASON_COUNT; ++r) {
        if (strcmp(end, kEndKeys[r]) == 0) g->end_reason = (GameEndReason)r;
    }
    if (has_mode_engagement) {
        for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
            if (!parse_float(fields[i++], &g->mode_engagement[m])) return false;
            if (g->mode_engagement[m] > 1.0f) return false;
            if (g->mode_engagement[m] < 0.0f) g->mode_engagement[m] = -1.0f;
        }
    }
    if (has_mode_sec) {
        for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
            if (!parse_double(fields[i++], &g->mode_sec[m]) || g->mode_sec[m] < 0.0) return false;
        }
    }
    return true;
}

}  // namespace

GameHistory::GameHistory() {}

int GameHistory::load(const char *path) {
    games_.clear();
    if (path == NULL) return 0;
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        if (errno == ENOENT) return 0;
        fprintf(stderr, "History: cannot read %s: %s\n", path, strerror(errno));
        return -1;
    }
    char line[1024];
    int line_no = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        line_no++;
        if (line[0] == '\n' || line[0] == '#' || strncmp(line, "started_at", 10) == 0) continue;
        GameSummary g;
        if (!parse_row(line, &g)) {
            fprintf(stderr, "History: %s:%d: skipping malformed row\n", path, line_no);
            continue;
        }
        add(g);
    }
    fclose(f);
    fprintf(stderr, "History: loaded %zu games from %s\n", games_.size(), path);
    return (int)games_.size();
}

int GameHistory::save(const char *path) const {
    if (path == NULL) return -1;

    // Create the parent directory if it is missing (one level, e.g. /var/lib/gatoino).
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash != NULL && slash != dir) {
        *slash = '\0';
        mkdir(dir, 0755);
    }

    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (f == NULL) {
        fprintf(stderr, "History: cannot write %s: %s\n", tmp, strerror(errno));
        return -1;
    }
    write_header(f);
    for (size_t i = 0; i < games_.size(); ++i) write_row(f, games_[i]);
    const bool ok = (fflush(f) == 0) && (ferror(f) == 0);
    fclose(f);
    if (!ok || replace_file(tmp, path) != 0) {
        fprintf(stderr, "History: cannot save %s: %s\n", path, strerror(errno));
        remove(tmp);
        return -1;
    }
    return 0;
}

static bool same_local_day(time_t a, time_t b) {
    struct tm ta, tb;
    localtime_r(&a, &ta);
    localtime_r(&b, &tb);
    return ta.tm_year == tb.tm_year && ta.tm_yday == tb.tm_yday;
}

void GameHistory::add(const GameSummary &game) {
    games_.push_back(game);
    // The last kMaxGames games, plus any older ones from the newest game's
    // day, so that day's total (the Play time daily limit) still adds up
    // after a restart however many games it had.
    while (games_.size() > kMaxGames && !same_local_day(games_.front().started_at, games_.back().started_at)) {
        games_.pop_front();
    }
}

void GameHistory::clear() {
    games_.clear();
}

const GameSummary &GameHistory::recent(size_t index) const {
    return games_[games_.size() - 1 - index];
}

void GameHistory::day_totals(time_t now, int *games, double *play_sec, int *catches) const {
    struct tm n;
    localtime_r(&now, &n);
    *games = 0;
    *play_sec = 0.0;
    *catches = 0;
    for (size_t i = 0; i < games_.size(); ++i) {
        struct tm t;
        localtime_r(&games_[i].started_at, &t);
        if (t.tm_year != n.tm_year || t.tm_yday != n.tm_yday) continue;
        (*games)++;
        *play_sec += games_[i].play_sec;
        *catches += games_[i].catches;
    }
}
