#include "behavior/play_algorithms.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <opencv2/imgproc.hpp>

#include "util/common.h"

static float point_distance(const cv::Point2f &a, const cv::Point2f &b) {
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
}

static cv::Point2f clamp_point_to_frame(const cv::Point2f &p, int frame_w, int frame_h) {
    return cv::Point2f(
        clampf(p.x, 0.0f, (float)frame_w - 1.0f),
        clampf(p.y, 0.0f, (float)frame_h - 1.0f));
}

static int point_in_cat_bbox(const cv::Point2f &p, const Yolov5CatTrackInfo &cat, float margin) {
    return (p.x >= cat.x - margin && p.x <= (cat.x + cat.width + margin) &&
            p.y >= cat.y - margin && p.y <= (cat.y + cat.height + margin));
}

static float body_length(const Yolov5CatTrackInfo &cat) {
    return fmaxf(fmaxf(cat.width, cat.height), 20.0f);
}

static cv::Point2f furthest_frame_corner_from_point(const cv::Point2f &p, int frame_w, int frame_h) {
    cv::Point2f corners[4] = {
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f((float)frame_w - 1.0f, 0.0f),
        cv::Point2f(0.0f, (float)frame_h - 1.0f),
        cv::Point2f((float)frame_w - 1.0f, (float)frame_h - 1.0f),
    };

    int best = 0;
    float best_dist = -1.0f;
    for (int i = 0; i < 4; ++i) {
        float d = point_distance(corners[i], p);
        if (d > best_dist) {
            best = i;
            best_dist = d;
        }
    }

    return corners[best];
}

static bool algorithm_enabled(const GameConfig *game, enum CatPlayAlgorithm a) {
    switch (a) {
        case CAT_PLAY_OVAL: return game->circling_enabled;
        case CAT_PLAY_STARE_DART: return game->stare_dart_enabled;
        case CAT_PLAY_ZIGZAG_RETREAT: return game->zigzag_enabled;
    }
    return false;
}

// The mode the menu pins, if it pins one.
static bool forced_algorithm(const GameConfig *game, enum CatPlayAlgorithm *out) {
    switch (game->mode) {
        case GAME_MODE_CIRCLING: *out = CAT_PLAY_OVAL; return true;
        case GAME_MODE_STARE_DART: *out = CAT_PLAY_STARE_DART; return true;
        case GAME_MODE_ZIGZAG: *out = CAT_PLAY_ZIGZAG_RETREAT; return true;
        default: return false;
    }
}

// Play time a mode needs before its engagement counts toward the bias.
static const float kPreferenceMinSec = 5.0f;
// Engagement history per mode is a running average over about this much play.
static const float kPreferenceWindowSec = 300.0f;

void init_mode_preference(struct ModePreference *pref) {
    for (int m = 0; m < CAT_PLAY_MODE_COUNT; ++m) {
        pref->engagement[m] = 0.0f;
        pref->weight_sec[m] = 0.0f;
    }
}

void add_mode_engagement(struct ModePreference *pref, int mode, float engagement, float sec) {
    if (mode < 0 || mode >= CAT_PLAY_MODE_COUNT || sec <= 0.0f || engagement < 0.0f) return;
    const float w = pref->weight_sec[mode];
    pref->engagement[mode] = (pref->engagement[mode] * w + engagement * sec) / (w + sec);
    pref->weight_sec[mode] = fminf(w + sec, kPreferenceWindowSec);
}

// Weight for drawing each candidate: 1, nudged by how the mode's engagement
// compares with the other candidates' (bias 0 = none, 1 = in proportion).
// Modes with too little play behind them stay at 1, so they still get tried.
static void preference_weights(const struct ModePreference *pref, const enum CatPlayAlgorithm *options,
                               int n, float bias, float *weights) {
    float sum = 0.0f;
    int known = 0;
    for (int i = 0; i < n; ++i) {
        weights[i] = 1.0f;
        if (pref != NULL && pref->weight_sec[options[i]] >= kPreferenceMinSec) {
            sum += pref->engagement[options[i]];
            known++;
        }
    }
    if (pref == NULL || bias <= 0.0f || known < 2) return;
    const float mean = sum / (float)known;
    if (mean < 0.01f) return;
    for (int i = 0; i < n; ++i) {
        if (pref->weight_sec[options[i]] < kPreferenceMinSec) continue;
        weights[i] = clampf(1.0f + bias * (pref->engagement[options[i]] / mean - 1.0f), 0.2f, 3.0f);
    }
}

// A mode from the ones switched on, other than current when there is a
// choice, drawn at random with a lean toward modes the cat engages with
// more. With every mode off, circling.
static enum CatPlayAlgorithm pick_other_algorithm(enum CatPlayAlgorithm current, const GameConfig *game,
                                                  const struct ModePreference *pref) {
    enum CatPlayAlgorithm options[3];
    int n = 0;
    const enum CatPlayAlgorithm all[3] = {CAT_PLAY_OVAL, CAT_PLAY_STARE_DART, CAT_PLAY_ZIGZAG_RETREAT};
    for (int i = 0; i < 3; ++i) {
        if (all[i] != current && algorithm_enabled(game, all[i])) options[n++] = all[i];
    }
    if (n == 0) return algorithm_enabled(game, current) ? current : CAT_PLAY_OVAL;

    float weights[3];
    preference_weights(pref, options, n, game->engagement_bias_percent / 100.0f, weights);
    float total = 0.0f;
    for (int i = 0; i < n; ++i) total += weights[i];
    float r = random_float_range(0.0f, total);
    for (int i = 0; i < n; ++i) {
        if (r < weights[i]) return options[i];
        r -= weights[i];
    }
    return options[n - 1];
}

int cat_play_current_mode(const struct CatPlayState *state) {
    return state->calm_time_sec > 0.0f ? -1 : (int)state->algorithm;
}

const char *cat_play_algorithm_name(enum CatPlayAlgorithm algorithm) {
    switch (algorithm) {
        case CAT_PLAY_OVAL: return "oval";
        case CAT_PLAY_STARE_DART: return "stare_dart";
        case CAT_PLAY_ZIGZAG_RETREAT: return "zigzag_retreat";
    }
    return "oval";
}

// An orbit around the cat that stays clear of its keep-out zone: an ellipse
// through the corners of the padded box is sqrt(2) times its half-size.
static cv::Point2f build_oval_target(const Yolov5CatTrackInfo &cat, float phase, float margin, float size,
                                     int frame_w, int frame_h) {
    const float center_x = cat.x + cat.width * 0.5f;
    const float center_y = cat.y + cat.height * 0.5f;
    const float scale = 1.4143f * fmaxf(size, 1.0f);
    const float rx = (cat.width * 0.5f + margin) * scale;
    const float ry = (cat.height * 0.5f + margin) * scale;
    return clamp_point_to_frame(cv::Point2f(center_x + rx * cosf(phase), center_y + ry * sinf(phase)), frame_w, frame_h);
}

static float draw_switch_time(const GameConfig *game) {
    const float lo = fminf(game->switch_min_sec, game->switch_max_sec);
    const float hi = fmaxf(game->switch_min_sec, game->switch_max_sec);
    return random_float_range(lo, hi);
}

// Switches mode and restarts the mode timer.
static void set_algorithm(struct CatPlayState *state, enum CatPlayAlgorithm algorithm, const GameConfig *game) {
    if (state->algorithm == algorithm) return;
    state->algorithm = algorithm;
    state->mode_time_sec = 0.0f;
    state->mode_switch_after_sec = draw_switch_time(game);
}

static void maybe_transition_with_probability(struct CatPlayState *state, int percent, const GameConfig *game,
                                              const struct ModePreference *pref) {
    if (game->mode == GAME_MODE_AUTO && (rand() % 100) < percent) {
        set_algorithm(state, pick_other_algorithm(state->algorithm, game, pref), game);
    }
}

// A point between just clear of the cat's keep-out zone and max_bodies body
// lengths from its centre: darts stay where the cat is looking instead of
// anywhere in the frame.
static cv::Point2f random_point_near_cat(const Yolov5CatTrackInfo &cat, float max_bodies, float margin,
                                         int frame_w, int frame_h) {
    const cv::Point2f center(cat.x + cat.width * 0.5f, cat.y + cat.height * 0.5f);
    const float body = body_length(cat);
    const float half_diag = 0.5f * sqrtf(cat.width * cat.width + cat.height * cat.height);
    const float min_d = fmaxf(body, half_diag + margin * 1.5f);
    const float max_d = fmaxf(min_d + 0.5f * body, max_bodies * body);
    for (int i = 0; i < 24; ++i) {
        const float angle = random_float_range(0.0f, 6.2831853f);
        const float d = random_float_range(min_d, max_d);
        const cv::Point2f p = clamp_point_to_frame(
            cv::Point2f(center.x + cosf(angle) * d, center.y + sinf(angle) * d), frame_w, frame_h);
        if (!point_in_cat_bbox(p, cat, margin)) return p;
    }
    // Pinned in a corner: the far side of the frame.
    return furthest_frame_corner_from_point(center, frame_w, frame_h);
}

// Smoothed cat velocity in px/s (tau 0.15 s), ignoring jumps between cats.
static void update_cat_velocity(struct CatPlayState *state, const Yolov5CatTrackInfo &cat,
                                const cv::Point2f &cat_center, float dt_sec) {
    const float body = body_length(cat);
    if (state->have_prev_cat_center && dt_sec > 0.0f) {
        const cv::Point2f step = cat_center - state->prev_cat_center;
        if (point_distance(cat_center, state->prev_cat_center) < 1.5f * body) {
            const float k = clampf(dt_sec / 0.15f, 0.0f, 1.0f);
            state->cat_velocity += (step * (1.0f / dt_sec) - state->cat_velocity) * k;
        }
    }
    state->prev_cat_center = cat_center;
    state->have_prev_cat_center = true;
}

// Cat speed toward the dot, in body lengths per second.
static float cat_closing_speed(const struct CatPlayState *state, const Yolov5CatTrackInfo &cat,
                               const cv::Point2f &cat_center, const cv::Point2f &laser) {
    const float d = point_distance(laser, cat_center);
    if (d < 1.0f) return 0.0f;
    const cv::Point2f dir = (laser - cat_center) * (1.0f / d);
    return (state->cat_velocity.x * dir.x + state->cat_velocity.y * dir.y) / body_length(cat);
}

// Dodge reflex: when the cat heads for the dot fast, or gets onto it, the dot
// jumps about dodge_distance body lengths further away, swung up to +-50
// degrees so the escape is not predictable. The jump lasts 0.35-0.7 s.
static bool update_dodge(struct CatPlayState *state, const Yolov5CatTrackInfo &cat,
                         const cv::Point2f &cat_center, const cv::Point2f &laser,
                         const GameConfig *game, float margin,
                         int frame_w, int frame_h, float dt_sec, cv::Point2f *target) {
    const float body = body_length(cat);
    state->dodge_cooldown_sec -= dt_sec;

    if (state->dodge_time_sec > 0.0f) {
        state->dodge_time_sec -= dt_sec;
        *target = state->dodge_target;
        return true;
    }
    if (!game->dodge_enabled || state->dodge_cooldown_sec > 0.0f) return false;

    const float d = point_distance(laser, cat_center);
    const bool lunging = d < 1.5f * body + margin &&
                         cat_closing_speed(state, cat, cat_center, laser) > game->dodge_trigger_bodies_per_sec;
    const bool caught = point_in_cat_bbox(laser, cat, 0.5f * margin);
    if (!lunging && !caught) return false;

    const cv::Point2f dir = d > 1.0f ? (laser - cat_center) * (1.0f / d) : cv::Point2f(1.0f, 0.0f);
    const float swing = random_float_range(-0.87f, 0.87f);
    const cv::Point2f away(dir.x * cosf(swing) - dir.y * sinf(swing), dir.x * sinf(swing) + dir.y * cosf(swing));
    const float jump = game->dodge_distance_bodies * random_float_range(0.75f, 1.25f) * body;
    cv::Point2f p = clamp_point_to_frame(laser + away * jump, frame_w, frame_h);
    if (point_in_cat_bbox(p, cat, margin) || point_distance(p, cat_center) < body) {
        // Pinned against an edge: go somewhere else near the cat.
        p = random_point_near_cat(cat, game->dodge_distance_bodies + 1.0f, margin, frame_w, frame_h);
    }
    state->dodge_target = p;
    state->dodge_time_sec = random_float_range(0.35f, 0.7f);
    state->dodge_cooldown_sec = state->dodge_time_sec + random_float_range(0.3f, 0.8f);
    *target = p;
    return true;
}

// Engagement: how much the cat itself moves, with movement toward the dot
// counted double. Only the cat's motion counts, so a mode whose dot jumps
// around a lot does not score higher by itself. 1.0 is a cat closing on the
// dot at 1.5 body lengths a second; smoothed over about half a second.
static void update_engagement_score(struct CatPlayState *state, const Yolov5CatTrackInfo &cat,
                                    const cv::Point2f &cat_center, const cv::Point2f &laser, float dt_sec) {
    const float body = body_length(cat);
    const float speed = sqrtf(state->cat_velocity.x * state->cat_velocity.x +
                              state->cat_velocity.y * state->cat_velocity.y) / body;
    const float toward = fmaxf(0.0f, cat_closing_speed(state, cat, cat_center, laser));
    const float signal = clampf((speed + toward) / 3.0f, 0.0f, 1.0f);
    state->prev_cat_laser_dist = point_distance(cat_center, laser);
    state->engagement_score += (signal - state->engagement_score) * clampf(dt_sec / 0.5f, 0.0f, 1.0f);
}

static void apply_confidence_mode_bias(struct CatPlayState *state, float confidence, const GameConfig *game,
                                       const struct ModePreference *pref) {
    // Confidence-aware mode selection: lower confidence tends to stabilize on oval;
    // stronger confidence can allow more novelty when engagement is weak.
    if (confidence < 0.35f) {
        if (game->circling_enabled) set_algorithm(state, CAT_PLAY_OVAL, game);
        return;
    }

    // If confidence is strong but engagement is low, escalate novelty: leave
    // the oval for a livelier mode once it has had a few seconds. Only from
    // the oval, so this runs once per switch instead of re-picking a mode
    // every tick (which made the laser flip between stare & dart and zig-zag
    // each frame and dither in place).
    if (confidence > 0.7f && state->engagement_score < 0.15f && state->algorithm == CAT_PLAY_OVAL &&
        state->mode_time_sec > 4.0f) {
        set_algorithm(state, pick_other_algorithm(CAT_PLAY_OVAL, game, pref), game);
    }
}

// Circling: when the cat moves toward the dot, the orbit usually reverses.
static void maybe_flip_oval_direction(struct CatPlayState *state, const Yolov5CatTrackInfo &cat,
                                      const cv::Point2f &cat_center, const cv::Point2f &laser, float dt_sec) {
    state->oval_direction_cooldown_sec = clampf(state->oval_direction_cooldown_sec - dt_sec, 0.0f, 2.0f);
    if (state->oval_direction_cooldown_sec > 0.0f) return;
    if (point_distance(cat_center, laser) > 2.5f * body_length(cat) ||
        cat_closing_speed(state, cat, cat_center, laser) < 0.5f) {
        return;
    }

    // Randomized reaction: usually reverse direction, sometimes keep direction.
    if ((rand() % 100) < 70) {
        state->oval_direction = -state->oval_direction;
    }

    // Debounce to avoid flipping every frame while the cat hovers near the laser.
    state->oval_direction_cooldown_sec = random_float_range(0.8f, 2.0f);
}

void init_cat_play_state(struct CatPlayState *state) {
    state->algorithm = CAT_PLAY_OVAL;
    state->mode_time_sec = 0.0f;
    state->mode_switch_after_sec = 0.0f;   // drawn from the settings on the first tick
    state->have_prev_cat_center = false;
    state->prev_cat_center = cv::Point2f(0.0f, 0.0f);
    state->cat_velocity = cv::Point2f(0.0f, 0.0f);
    state->dodge_time_sec = 0.0f;
    state->dodge_cooldown_sec = 0.0f;
    state->dodge_target = cv::Point2f(0.0f, 0.0f);
    state->last_cat_center = cv::Point2f(0.0f, 0.0f);
    state->cat_still_time_sec = 0.0f;
    state->engagement_score = 0.0f;
    state->prev_cat_laser_dist = 0.0f;
    state->session_time_sec = 0.0f;
    state->calm_time_sec = 0.0f;
    state->oval_phase = 0.0f;
    state->oval_direction = 1;
    state->oval_direction_cooldown_sec = 0.0f;
    state->stare_dart_phase = STARE_DART_HOLD;
    state->stare_dart_hold_time_sec = 0.0f;
    state->stare_dart_dart_time_sec = 0.0f;
    state->stare_dart_hold_point = cv::Point2f(0.0f, 0.0f);
    state->stare_dart_dart_target = cv::Point2f(0.0f, 0.0f);
    state->zigzag_phase = ZIGZAG_APPROACH;
    state->zigzag_phase_time_sec = 0.0f;
    state->zigzag_shake_clock = 0.0f;
    state->zigzag_front_point = cv::Point2f(0.0f, 0.0f);
    state->zigzag_retreat_point = cv::Point2f(0.0f, 0.0f);
}

cv::Point2f build_cat_play_target(
    struct CatPlayState *state,
    const Yolov5CatTrackInfo &cat,
    const cv::Point2f &laser,
    int frame_w,
    int frame_h,
    float dt_sec,
    float speed_factor,
    const GameConfig *game,
    float keep_out_margin,
    struct ModePreference *pref,
    const char **algo_name_out) {
    const cv::Point2f cat_center(cat.x + cat.width * 0.5f, cat.y + cat.height * 0.5f);
    const float margin = fmaxf(keep_out_margin, 0.0f);
    const float body = body_length(cat);

    update_cat_velocity(state, cat, cat_center, dt_sec);
    update_engagement_score(state, cat, cat_center, laser, dt_sec);

    // Which mode runs: the one the menu pins, or in Auto a rotation through
    // the modes that are switched on.
    enum CatPlayAlgorithm forced;
    const bool is_forced = forced_algorithm(game, &forced);
    if (is_forced) {
        set_algorithm(state, forced, game);
    } else {
        if (!algorithm_enabled(game, state->algorithm)) {
            set_algorithm(state, pick_other_algorithm(state->algorithm, game, pref), game);
        }
        apply_confidence_mode_bias(state, cat.confidence, game, pref);
    }

    // Anti-fatigue: every ~120s of active play, insert a short calm interval.
    state->session_time_sec += dt_sec;
    if (state->session_time_sec >= 120.0f && state->calm_time_sec <= 0.0f) {
        state->session_time_sec = 0.0f;
        if (game->rest_enabled) state->calm_time_sec = random_float_range(5.0f, 12.0f);
    }
    if (state->calm_time_sec > 0.0f) {
        *algo_name_out = "calm_pause";
        state->calm_time_sec -= dt_sec;
        if (!game->rest_enabled) state->calm_time_sec = 0.0f;
        return laser;
    }

    if (point_distance(cat_center, state->last_cat_center) < 10.0f) state->cat_still_time_sec += dt_sec;
    else {
        state->cat_still_time_sec = 0.0f;
        state->last_cat_center = cat_center;
    }

    // Rotate modes so one pattern does not run for minutes (Auto only).
    if (state->mode_switch_after_sec <= 0.0f) state->mode_switch_after_sec = draw_switch_time(game);
    state->mode_time_sec += dt_sec;
    if (!is_forced) {
        if (state->cat_still_time_sec >= 60.0f) {
            set_algorithm(state, pick_other_algorithm(state->algorithm, game, pref), game);
            state->cat_still_time_sec = 0.0f;
        }
        if (state->mode_time_sec >= state->mode_switch_after_sec) {
            const enum CatPlayAlgorithm next = pick_other_algorithm(state->algorithm, game, pref);
            if (next == state->algorithm) state->mode_time_sec = 0.0f;   // only one mode is on
            else set_algorithm(state, next, game);
        }
    }

    // Learn which modes this cat moves for (Auto leans toward them).
    if (pref != NULL) add_mode_engagement(pref, (int)state->algorithm, state->engagement_score, dt_sec);

    cv::Point2f dodge;
    if (update_dodge(state, cat, cat_center, laser, game, margin, frame_w, frame_h, dt_sec, &dodge)) {
        *algo_name_out = "dodge";
        // After a dodge, the hold in stare & dart restarts where the dot landed.
        if (state->algorithm == CAT_PLAY_STARE_DART) {
            state->stare_dart_phase = STARE_DART_HOLD;
            state->stare_dart_hold_time_sec = 0.0f;
        }
        return dodge;
    }

    *algo_name_out = cat_play_algorithm_name(state->algorithm);

    if (state->algorithm == CAT_PLAY_OVAL) {
        maybe_flip_oval_direction(state, cat, cat_center, laser, dt_sec);
        const float direction = (state->oval_direction >= 0) ? 1.0f : -1.0f;
        state->oval_phase += direction * 6.2831853f * game->circling_laps_per_sec * speed_factor * dt_sec;
        return build_oval_target(cat, state->oval_phase, margin, game->circling_size, frame_w, frame_h);
    }

    if (state->algorithm == CAT_PLAY_STARE_DART) {
        const float hold_lo = fminf(game->stare_min_sec, game->stare_max_sec);
        const float hold_hi = fmaxf(game->stare_min_sec, game->stare_max_sec);
        // Hold still (a stalk target; the dodge reflex breaks it if the cat
        // goes for it), then dart to a spot near the cat.
        if (state->stare_dart_phase == STARE_DART_HOLD) {
            if (state->stare_dart_hold_time_sec <= 0.0f) {
                state->stare_dart_hold_time_sec = random_float_range(hold_lo, hold_hi);
                state->stare_dart_hold_point = laser;
            }
            state->stare_dart_hold_time_sec -= dt_sec;
            if (state->stare_dart_hold_time_sec <= 0.0f) {
                state->stare_dart_phase = STARE_DART_DART;
                state->stare_dart_dart_target = random_point_near_cat(cat, game->dart_distance_bodies, margin,
                                                                      frame_w, frame_h);
                state->stare_dart_dart_time_sec = 0.0f;
                maybe_transition_with_probability(state, 10, game, pref);
            }
            return clamp_point_to_frame(state->stare_dart_hold_point, frame_w, frame_h);
        }

        if (point_in_cat_bbox(state->stare_dart_dart_target, cat, margin)) {
            state->stare_dart_dart_target = random_point_near_cat(cat, game->dart_distance_bodies, margin,
                                                                  frame_w, frame_h);
        }
        // Arrived, or gave up after 1.5 s (target out of reach): hold again.
        state->stare_dart_dart_time_sec += dt_sec;
        if (point_distance(laser, state->stare_dart_dart_target) < 20.0f ||
            state->stare_dart_dart_time_sec > 1.5f) {
            state->stare_dart_phase = STARE_DART_HOLD;
            state->stare_dart_hold_time_sec = random_float_range(hold_lo, hold_hi);
            state->stare_dart_hold_point = laser;
        }
        return clamp_point_to_frame(state->stare_dart_dart_target, frame_w, frame_h);
    }

    // Zig-zag: shake just outside the cat's keep-out zone, on the far side
    // (top of the frame), then run off to the corner furthest from the cat.
    const cv::Point2f front = clamp_point_to_frame(
        cv::Point2f(cat_center.x, cat.y - margin - 0.3f * cat.height), frame_w, frame_h);
    // Every phase gives up after a while, so an unreachable point cannot stall it.
    const float phase_limit = fmaxf(game->zigzag_shake_sec, 2.5f);
    if (state->zigzag_phase != ZIGZAG_SHAKE) state->zigzag_phase_time_sec += dt_sec;
    if (state->zigzag_phase == ZIGZAG_APPROACH) {
        state->zigzag_front_point = front;
        if (point_distance(laser, state->zigzag_front_point) < 18.0f || state->zigzag_phase_time_sec > phase_limit) {
            state->zigzag_phase = ZIGZAG_SHAKE;
            state->zigzag_phase_time_sec = 0.0f;
        }
        return state->zigzag_front_point;
    }

    if (state->zigzag_phase == ZIGZAG_SHAKE) {
        state->zigzag_phase_time_sec += dt_sec;
        state->zigzag_shake_clock += dt_sec * speed_factor;
        const float amp_x = clampf(cat.width * game->zigzag_width_bodies, 8.0f, 2.0f * body);
        const float amp_y = clampf(cat.height * 0.18f, 6.0f, 35.0f);
        const float t = state->zigzag_shake_clock * 8.0f;
        const float saw = (fmodf(t, 2.0f) < 1.0f) ? 1.0f : -1.0f;
        cv::Point2f p(state->zigzag_front_point.x + saw * amp_x,
                      state->zigzag_front_point.y + sinf(t * 1.7f) * amp_y);
        if (state->zigzag_phase_time_sec >= game->zigzag_shake_sec) {
            state->zigzag_phase = ZIGZAG_RETREAT;
            state->zigzag_phase_time_sec = 0.0f;
            state->zigzag_retreat_point = furthest_frame_corner_from_point(cat_center, frame_w, frame_h);
        }
        return clamp_point_to_frame(p, frame_w, frame_h);
    }

    if (state->zigzag_phase == ZIGZAG_RETREAT) {
        // The keep-out planner routes the run around the cat.
        state->zigzag_retreat_point = furthest_frame_corner_from_point(cat_center, frame_w, frame_h);
        if (point_distance(laser, state->zigzag_retreat_point) < 20.0f || state->zigzag_phase_time_sec > phase_limit) {
            state->zigzag_phase = ZIGZAG_RETURN;
            state->zigzag_phase_time_sec = 0.0f;
            maybe_transition_with_probability(state, 10, game, pref);
        }
        return state->zigzag_retreat_point;
    }

    state->zigzag_front_point = front;
    if (point_distance(laser, state->zigzag_front_point) < 18.0f || state->zigzag_phase_time_sec > phase_limit) {
        state->zigzag_phase = ZIGZAG_SHAKE;
        state->zigzag_phase_time_sec = 0.0f;
    }
    return state->zigzag_front_point;
}
