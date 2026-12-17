#ifndef GATOINO_STATS_GAME_STATS_H_
#define GATOINO_STATS_GAME_STATS_H_

#include <stddef.h>
#include <time.h>

#include <opencv2/core.hpp>

#include "behavior/supervisor.h"
#include "vision/yolov5_post_process.h"

/*
 * Play statistics. A game starts on the first tick the supervisor is in PLAY
 * with play enabled, survives short cool-downs (DISENGAGE_TIMEOUT -> WAKE ->
 * PLAY), and ends when the toy goes back to sleep, play is turned off, the
 * camera is lost or the app stops. Games with less than kMinGamePlaySec of
 * play are dropped.
 */

// What the laser was doing, for the per-mode time breakdown.
enum GameActivity {
    GAME_ACTIVITY_CIRCLING = 0,    // chase: "oval"
    GAME_ACTIVITY_STARE_DART = 1,  // chase: "stare_dart"
    GAME_ACTIVITY_ZIGZAG = 2,      // chase: "zigzag_retreat"
    GAME_ACTIVITY_PAUSE = 3,       // chase: "calm_pause"
    GAME_ACTIVITY_BAIT = 4,        // bait: luring a cat that left
    GAME_ACTIVITY_WAITING = 5,     // in play, but no cat to chase this tick
    GAME_ACTIVITY_MANUAL = 6,      // someone aiming the laser by touch
    GAME_ACTIVITY_DODGE = 7,       // chase: the dot jumping away from a lunge
    GAME_ACTIVITY_COUNT = 8,
};

// The three chase game modes, in GameActivity / CatPlayAlgorithm order
// (circling, stare & dart, zig-zag).
#define GAME_CHASE_MODE_COUNT 3

enum GameEndReason {
    GAME_END_CAT_LEFT = 0,         // normal end: nobody to play with, toy went to sleep
    GAME_END_PLAY_OFF = 1,         // play mode switched off from the menu
    GAME_END_CAMERA_LOST = 2,      // camera deadman
    GAME_END_STOPPED = 3,          // app shut down mid-game
    GAME_END_CAUGHT = 4,           // Play time: the game ended with the cat catching the dot
    GAME_END_TIME_UP = 5,          // Play time: the game ended, no catch (no pounce, or no cat to catch it)
    GAME_END_REASON_COUNT = 6,
};

struct GameSummary {
    time_t started_at;             // wall clock
    double duration_sec;           // first to last tick in PLAY
    double play_sec;               // time in PLAY (cool-down gaps excluded)
    double laser_sec;              // time with the laser enabled
    double activity_sec[GAME_ACTIVITY_COUNT];
    int catches;                   // laser dot reached the cat's centre
    int pounces;                   // bursts of fast cat movement
    double cat_seen_sec;           // time in PLAY with a cat tracked
    double cat_active_sec;         // ...of which the cat was moving faster than a stroll
    float engagement_avg;          // 0..1, chase engagement averaged over chase time
    float engagement_peak;         // 0..1
    // 0..1, engagement averaged over the time each chase mode ran (its dodges
    // included); -1 when the mode did not run.
    float mode_engagement[GAME_CHASE_MODE_COUNT];
    // Seconds each chase mode ran, its dodges included (the weight behind
    // mode_engagement); -1 when unknown (history rows from older builds).
    double mode_sec[GAME_CHASE_MODE_COUNT];
    int max_cats;
    int max_people;
    GameEndReason end_reason;
};

// Everything the tracker needs from one control-loop tick.
struct GameTick {
    double now_sec;                // monotonic
    enum SupervisorState state;
    bool play_enabled;
    bool deadman;
    const char *algo;              // behaviour name from the control loop
    bool laser_on;                 // laser enabled this tick (before brightness PWM)
    Yolov5CatTrackInfo cat;        // smoothed cat track
    int cats;
    int people;
    bool laser_detected;
    cv::Point2f laser;             // detected dot, frame pixels
    bool cat_on_dot;               // the cat's box reached the dot (the laser blanks)
    float engagement;              // CatPlayState::engagement_score
    int chase_mode;                // chase mode running (0..2, dodges included), -1 = none
};

const double kMinGamePlaySec = 5.0;

class GameTracker {
public:
    GameTracker();

    // Returns true when a game ended this tick and was long enough to keep;
    // it is then copied to *finished.
    bool update(const GameTick &tick, GameSummary *finished);
    // Ends a running game early (camera lost, shutdown). Same return as update().
    bool finish(GameEndReason reason, GameSummary *finished);

    bool active() const { return active_; }
    // The game so far; valid while active().
    const GameSummary &current() const { return game_; }

private:
    void start(const GameTick &tick);
    void accumulate(const GameTick &tick, double dt);
    void track_cat_motion(const GameTick &tick, double dt);

    bool active_;
    GameSummary game_;
    double start_sec_;
    double last_tick_sec_;
    double chase_sec_;
    double engagement_sum_;
    double mode_engagement_sum_[GAME_CHASE_MODE_COUNT];
    double mode_sec_[GAME_CHASE_MODE_COUNT];

    // Catch detection with hysteresis.
    bool catch_armed_;
    double last_catch_sec_;

    // Cat speed in body lengths per second, smoothed.
    bool have_prev_cat_;
    cv::Point2f prev_cat_center_;
    float cat_speed_;
    bool pounce_armed_;
};

GameActivity game_activity_for(const char *algo, enum SupervisorState state);
// The chase modes (circling, stare & dart, zig-zag, pause, dodge).
bool game_activity_is_chase(GameActivity activity);
const char *game_activity_label(GameActivity activity);   // "Circling"
const char *game_end_reason_label(GameEndReason reason);  // "Cat left"

// "4:12", "1:02:03".
void format_game_duration(double sec, char *buf, size_t len);
// "Today 14:02", "Yesterday 09:15", "Mon 12 Dec 18:40".
void format_game_time(time_t when, time_t now, char *buf, size_t len);

#endif
