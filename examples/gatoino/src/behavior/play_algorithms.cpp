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

static int point_in_cat_bbox(const cv::Point2f &p, const Yolov5CatTrackInfo &cat) {
    return (p.x >= cat.x && p.x <= (cat.x + cat.width) &&
            p.y >= cat.y && p.y <= (cat.y + cat.height));
}

static cv::Point2f random_point_outside_cat(const Yolov5CatTrackInfo &cat, int frame_w, int frame_h) {
    for (int i = 0; i < 24; ++i) {
        cv::Point2f p(random_float_range(0.0f, (float)frame_w - 1.0f),
                      random_float_range(0.0f, (float)frame_h - 1.0f));
        if (!point_in_cat_bbox(p, cat)) {
            return p;
        }
    }

    return cv::Point2f(0.0f, 0.0f);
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

static int segment_intersects_cat_bbox(const cv::Point2f &a, const cv::Point2f &b, const Yolov5CatTrackInfo &cat) {
    cv::Rect2f rect(cat.x, cat.y, cat.width, cat.height);
    if (rect.contains(a) || rect.contains(b)) {
        return 1;
    }

    cv::Point p1((int)a.x, (int)a.y);
    cv::Point p2((int)b.x, (int)b.y);
    cv::Rect ir((int)cat.x, (int)cat.y, (int)cat.width, (int)cat.height);
    return cv::clipLine(ir, p1, p2);
}

static cv::Point2f build_retreat_target_avoiding_cat(
    const cv::Point2f &laser,
    const Yolov5CatTrackInfo &cat,
    int frame_w,
    int frame_h) {
    cv::Point2f furthest = furthest_frame_corner_from_point(laser, frame_w, frame_h);
    if (!segment_intersects_cat_bbox(laser, furthest, cat)) {
        return furthest;
    }

    const float clearance = 24.0f;
    cv::Point2f waypoints[4] = {
        cv::Point2f(cat.x - clearance, cat.y - clearance),
        cv::Point2f(cat.x + cat.width + clearance, cat.y - clearance),
        cv::Point2f(cat.x - clearance, cat.y + cat.height + clearance),
        cv::Point2f(cat.x + cat.width + clearance, cat.y + cat.height + clearance),
    };

    int best = 0;
    float best_cost = FLT_MAX;
    for (int i = 0; i < 4; ++i) {
        cv::Point2f w = clamp_point_to_frame(waypoints[i], frame_w, frame_h);
        if (point_in_cat_bbox(w, cat)) {
            continue;
        }

        float cost = point_distance(laser, w) + point_distance(w, furthest);
        if (cost < best_cost) {
            best_cost = cost;
            best = i;
        }
    }

    return clamp_point_to_frame(waypoints[best], frame_w, frame_h);
}

static enum CatPlayAlgorithm pick_other_algorithm(enum CatPlayAlgorithm current) {
    int r = rand() % 2;
    if (current == CAT_PLAY_OVAL) return r == 0 ? CAT_PLAY_STARE_DART : CAT_PLAY_ZIGZAG_RETREAT;
    if (current == CAT_PLAY_STARE_DART) return r == 0 ? CAT_PLAY_OVAL : CAT_PLAY_ZIGZAG_RETREAT;
    return r == 0 ? CAT_PLAY_OVAL : CAT_PLAY_STARE_DART;
}

static cv::Point2f build_oval_target(const Yolov5CatTrackInfo &cat, float phase, int frame_w, int frame_h) {
    const float center_x = cat.x + cat.width * 0.5f;
    const float center_y = cat.y + cat.height * 0.5f;
    const float margin_scale = 1.15f;
    const float rx = clampf(cat.width * 0.5f * margin_scale, 12.0f, 140.0f);
    const float ry = clampf(cat.height * 0.5f * margin_scale, 12.0f, 140.0f);
    return clamp_point_to_frame(cv::Point2f(center_x + rx * cosf(phase), center_y + ry * sinf(phase)), frame_w, frame_h);
}

// Switches mode and restarts the mode timer (10-25 s until the next switch).
static void set_algorithm(struct CatPlayState *state, enum CatPlayAlgorithm algorithm) {
    if (state->algorithm == algorithm) return;
    state->algorithm = algorithm;
    state->mode_time_sec = 0.0f;
    state->mode_switch_after_sec = random_float_range(10.0f, 25.0f);
}

static void maybe_transition_with_probability(struct CatPlayState *state, int percent) {
    if ((rand() % 100) < percent) {
        set_algorithm(state, pick_other_algorithm(state->algorithm));
    }
}

// A point 1-3 body lengths from the cat, outside its box: darts stay where the
// cat is looking instead of anywhere in the frame.
static cv::Point2f random_point_near_cat(const Yolov5CatTrackInfo &cat, int frame_w, int frame_h) {
    const cv::Point2f center(cat.x + cat.width * 0.5f, cat.y + cat.height * 0.5f);
    const float body = fmaxf(fmaxf(cat.width, cat.height), 20.0f);
    for (int i = 0; i < 24; ++i) {
        const float angle = random_float_range(0.0f, 6.2831853f);
        const float dist = random_float_range(1.0f, 3.0f) * body;
        const cv::Point2f p = clamp_point_to_frame(
            cv::Point2f(center.x + cosf(angle) * dist, center.y + sinf(angle) * dist), frame_w, frame_h);
        if (!point_in_cat_bbox(p, cat) && point_distance(p, center) >= 0.8f * body) return p;
    }
    return random_point_outside_cat(cat, frame_w, frame_h);
}

// Dodge reflex. Tracks the cat's own velocity (not the dot's) and, when the
// cat heads for the dot fast or lands on it, returns true with a target 1.2-
// 2 body lengths further away from the cat. The jump lasts 0.35-0.7 s.
static bool update_dodge(struct CatPlayState *state, const Yolov5CatTrackInfo &cat,
                         const cv::Point2f &cat_center, const cv::Point2f &laser,
                         int frame_w, int frame_h, float dt_sec, cv::Point2f *target) {
    const float body = fmaxf(fmaxf(cat.width, cat.height), 20.0f);
    if (state->have_prev_cat_center && dt_sec > 0.0f) {
        const cv::Point2f step = cat_center - state->prev_cat_center;
        if (point_distance(cat_center, state->prev_cat_center) < 1.5f * body) {
            const float k = clampf(dt_sec / 0.15f, 0.0f, 1.0f);
            state->cat_velocity += (step * (1.0f / dt_sec) - state->cat_velocity) * k;
        }
    }
    state->prev_cat_center = cat_center;
    state->have_prev_cat_center = true;
    state->dodge_cooldown_sec -= dt_sec;

    if (state->dodge_time_sec > 0.0f) {
        state->dodge_time_sec -= dt_sec;
        *target = state->dodge_target;
        return true;
    }
    if (state->dodge_cooldown_sec > 0.0f) return false;

    const cv::Point2f to_dot = laser - cat_center;
    const float d = point_distance(laser, cat_center);
    const cv::Point2f dir = d > 1.0f ? to_dot * (1.0f / d) : cv::Point2f(1.0f, 0.0f);
    // Cat speed toward the dot, in body lengths per second.
    const float closing = (state->cat_velocity.x * dir.x + state->cat_velocity.y * dir.y) / body;
    const bool lunging = d < 1.5f * body && closing > 1.0f;
    const bool caught = d < 0.25f * body;
    if (!lunging && !caught) return false;

    // Away from the cat, swung up to +-50 degrees so the escape is not predictable.
    const float swing = random_float_range(-0.87f, 0.87f);
    const cv::Point2f away(dir.x * cosf(swing) - dir.y * sinf(swing), dir.x * sinf(swing) + dir.y * cosf(swing));
    cv::Point2f p = clamp_point_to_frame(laser + away * (random_float_range(1.2f, 2.0f) * body), frame_w, frame_h);
    if (point_in_cat_bbox(p, cat) || point_distance(p, cat_center) < body) {
        p = random_point_near_cat(cat, frame_w, frame_h);  // pinned against an edge: go elsewhere
    }
    state->dodge_target = p;
    state->dodge_time_sec = random_float_range(0.35f, 0.7f);
    state->dodge_cooldown_sec = state->dodge_time_sec + random_float_range(0.3f, 0.8f);
    *target = p;
    return true;
}

static void update_engagement_score(struct CatPlayState *state, const cv::Point2f &cat_center, const cv::Point2f &laser) {
    // Heuristic: engagement increases when cat-laser distance changes (cat reacts).
    float d = point_distance(cat_center, laser);
    float reaction = fabsf(d - state->prev_cat_laser_dist);
    state->prev_cat_laser_dist = d;
    float signal = clampf(reaction / 25.0f, 0.0f, 1.0f);
    state->engagement_score = 0.9f * state->engagement_score + 0.1f * signal;
}

static void apply_confidence_mode_bias(struct CatPlayState *state, float confidence) {
    // Confidence-aware mode selection: lower confidence tends to stabilize on oval;
    // stronger confidence can allow more novelty when engagement is weak.
    if (confidence < 0.35f) {
        set_algorithm(state, CAT_PLAY_OVAL);
        return;
    }

    // If confidence is strong but engagement is low, escalate novelty: leave
    // the oval for a livelier mode once it has had a few seconds. Only from
    // the oval, so this runs once per switch instead of re-picking a mode
    // every tick (which made the laser flip between stare & dart and zig-zag
    // each frame and dither in place).
    if (confidence > 0.7f && state->engagement_score < 0.15f && state->algorithm == CAT_PLAY_OVAL &&
        state->mode_time_sec > 4.0f) {
        set_algorithm(state, (rand() % 2 == 0) ? CAT_PLAY_STARE_DART : CAT_PLAY_ZIGZAG_RETREAT);
    }
}

static void maybe_flip_oval_direction_on_catch(struct CatPlayState *state,
                                               const Yolov5CatTrackInfo &cat,
                                               const cv::Point2f &cat_center,
                                               const cv::Point2f &laser,
                                               float dt_sec) {
    state->oval_direction_cooldown_sec = clampf(state->oval_direction_cooldown_sec - dt_sec, 0.0f, 2.0f);

    // "Trying to catch" heuristic: laser gets very close to cat center.
    const float catch_radius = clampf(0.18f * (cat.width + cat.height), 10.0f, 42.0f);
    if (point_distance(cat_center, laser) > catch_radius || state->oval_direction_cooldown_sec > 0.0f) {
        return;
    }

    // Randomized reaction: usually reverse direction, sometimes keep direction.
    if ((rand() % 100) < 70) {
        state->oval_direction = -state->oval_direction;
    }

    // Debounce to avoid flipping every frame while the cat hovers near the laser.
    state->oval_direction_cooldown_sec = random_float_range(0.4f, 1.2f);
}

void init_cat_play_state(struct CatPlayState *state) {
    state->algorithm = CAT_PLAY_OVAL;
    state->mode_time_sec = 0.0f;
    state->mode_switch_after_sec = random_float_range(10.0f, 25.0f);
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
    state->zigzag_front_point = cv::Point2f(0.0f, 0.0f);
    state->zigzag_retreat_point = cv::Point2f(0.0f, 0.0f);
}

cv::Point2f build_cat_play_target(
    struct CatPlayState *state,
    const Yolov5CatTrackInfo &cat,
    const cv::Point2f &laser,
    int frame_index,
    int frame_w,
    int frame_h,
    float dt_sec,
    const char **algo_name_out) {
    (void)frame_index;
    const cv::Point2f cat_center(cat.x + cat.width * 0.5f, cat.y + cat.height * 0.5f);

    update_engagement_score(state, cat_center, laser);
    apply_confidence_mode_bias(state, cat.confidence);

    // Anti-fatigue: every ~120s of active play, insert a short calm interval.
    state->session_time_sec += dt_sec;
    if (state->session_time_sec >= 120.0f && state->calm_time_sec <= 0.0f) {
        state->calm_time_sec = random_float_range(5.0f, 12.0f);
        state->session_time_sec = 0.0f;
    }
    if (state->calm_time_sec > 0.0f) {
        *algo_name_out = "calm_pause";
        state->calm_time_sec -= dt_sec;
        return laser;
    }

    if (point_distance(cat_center, state->last_cat_center) < 10.0f) state->cat_still_time_sec += dt_sec;
    else {
        state->cat_still_time_sec = 0.0f;
        state->last_cat_center = cat_center;
    }
    if (state->cat_still_time_sec >= 60.0f) {
        set_algorithm(state, pick_other_algorithm(state->algorithm));
        state->cat_still_time_sec = 0.0f;
    }

    // Rotate modes so one pattern does not run for minutes.
    state->mode_time_sec += dt_sec;
    if (state->mode_time_sec >= state->mode_switch_after_sec) {
        set_algorithm(state, pick_other_algorithm(state->algorithm));
    }

    cv::Point2f dodge;
    if (update_dodge(state, cat, cat_center, laser, frame_w, frame_h, dt_sec, &dodge)) {
        *algo_name_out = "dodge";
        // After a dodge, the hold in stare & dart restarts where the dot landed.
        if (state->algorithm == CAT_PLAY_STARE_DART) {
            state->stare_dart_phase = STARE_DART_HOLD;
            state->stare_dart_hold_time_sec = 0.0f;
        }
        return dodge;
    }

    if (state->algorithm == CAT_PLAY_OVAL) {
        *algo_name_out = "oval";
        maybe_flip_oval_direction_on_catch(state, cat, cat_center, laser, dt_sec);
        const float direction = (state->oval_direction >= 0) ? 1.0f : -1.0f;
        state->oval_phase += direction * 4.0f * dt_sec;  // about 0.6 turns a second
        return build_oval_target(cat, state->oval_phase, frame_w, frame_h);
    }

    if (state->algorithm == CAT_PLAY_STARE_DART) {
        *algo_name_out = "stare_dart";
        // Hold still 1.5-6 s (a stalk target; the dodge reflex breaks it if
        // the cat goes for it), then dart to a spot near the cat.
        if (state->stare_dart_phase == STARE_DART_HOLD) {
            if (state->stare_dart_hold_time_sec <= 0.0f) {
                state->stare_dart_hold_time_sec = random_float_range(1.5f, 6.0f);
                state->stare_dart_hold_point = laser;
            }
            state->stare_dart_hold_time_sec -= dt_sec;
            if (state->stare_dart_hold_time_sec <= 0.0f) {
                state->stare_dart_phase = STARE_DART_DART;
                state->stare_dart_dart_target = random_point_near_cat(cat, frame_w, frame_h);
                state->stare_dart_dart_time_sec = 0.0f;
                maybe_transition_with_probability(state, 10);
            }
            return clamp_point_to_frame(state->stare_dart_hold_point, frame_w, frame_h);
        }

        if (point_in_cat_bbox(state->stare_dart_dart_target, cat)) {
            state->stare_dart_dart_target = random_point_near_cat(cat, frame_w, frame_h);
        }
        // Arrived, or gave up after 1.5 s (target out of reach): hold again.
        state->stare_dart_dart_time_sec += dt_sec;
        if (point_distance(laser, state->stare_dart_dart_target) < 20.0f ||
            state->stare_dart_dart_time_sec > 1.5f) {
            state->stare_dart_phase = STARE_DART_HOLD;
            state->stare_dart_hold_time_sec = random_float_range(1.5f, 6.0f);
            state->stare_dart_hold_point = laser;
        }
        return clamp_point_to_frame(state->stare_dart_dart_target, frame_w, frame_h);
    }

    *algo_name_out = "zigzag_retreat";
    // Every phase gives up after 2.5 s, so an unreachable point cannot stall it.
    if (state->zigzag_phase != ZIGZAG_SHAKE) state->zigzag_phase_time_sec += dt_sec;
    if (state->zigzag_phase == ZIGZAG_APPROACH) {
        state->zigzag_front_point = clamp_point_to_frame(cv::Point2f(cat_center.x, cat.y - cat.height * 0.25f), frame_w, frame_h);
        if (point_distance(laser, state->zigzag_front_point) < 18.0f || state->zigzag_phase_time_sec > 2.5f) {
            state->zigzag_phase = ZIGZAG_SHAKE;
            state->zigzag_phase_time_sec = 0.0f;
        }
        return state->zigzag_front_point;
    }

    if (state->zigzag_phase == ZIGZAG_SHAKE) {
        state->zigzag_phase_time_sec += dt_sec;
        const float amp_x = clampf(cat.width * 0.45f, 12.0f, 80.0f);
        const float amp_y = clampf(cat.height * 0.18f, 6.0f, 35.0f);
        const float t = state->zigzag_phase_time_sec * 8.0f;
        const float saw = (fmodf(t, 2.0f) < 1.0f) ? 1.0f : -1.0f;
        cv::Point2f p(state->zigzag_front_point.x + saw * amp_x,
                      state->zigzag_front_point.y + sinf(t * 1.7f) * amp_y);
        if (state->zigzag_phase_time_sec >= 2.5f) {
            state->zigzag_phase = ZIGZAG_RETREAT;
            state->zigzag_phase_time_sec = 0.0f;
            state->zigzag_retreat_point = furthest_frame_corner_from_point(laser, frame_w, frame_h);
        }
        return clamp_point_to_frame(p, frame_w, frame_h);
    }

    if (state->zigzag_phase == ZIGZAG_RETREAT) {
        state->zigzag_retreat_point = build_retreat_target_avoiding_cat(laser, cat, frame_w, frame_h);
        if (point_distance(laser, state->zigzag_retreat_point) < 20.0f || state->zigzag_phase_time_sec > 2.5f) {
            state->zigzag_phase = ZIGZAG_RETURN;
            state->zigzag_phase_time_sec = 0.0f;
            maybe_transition_with_probability(state, 10);
        }
        return state->zigzag_retreat_point;
    }

    state->zigzag_front_point = clamp_point_to_frame(cv::Point2f(cat_center.x, cat.y - cat.height * 0.25f), frame_w, frame_h);
    if (point_distance(laser, state->zigzag_front_point) < 18.0f || state->zigzag_phase_time_sec > 2.5f) {
        state->zigzag_phase = ZIGZAG_SHAKE;
        state->zigzag_phase_time_sec = 0.0f;
    }
    return state->zigzag_front_point;
}
