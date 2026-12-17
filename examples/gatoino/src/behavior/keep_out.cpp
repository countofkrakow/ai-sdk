#include "behavior/keep_out.h"

#include <float.h>
#include <math.h>

#include "util/common.h"

// A point pushed out of a zone lands this far past its edge.
static const float kPushOutPx = 3.0f;
// Detour corners sit this far outside the padded box.
static const float kCornerPx = 6.0f;
// The laser is off while the dot is within this share of the margin of a box.
static const float kBlankMarginShare = 0.5f;

static cv::Rect2f grow(const cv::Rect2f &r, float by) {
    return cv::Rect2f(r.x - by, r.y - by, r.width + 2.0f * by, r.height + 2.0f * by);
}

static bool strictly_inside(const cv::Rect2f &r, const cv::Point2f &p, float inset) {
    return p.x > r.x + inset && p.x < r.x + r.width - inset &&
           p.y > r.y + inset && p.y < r.y + r.height - inset;
}

static bool in_reach(const cv::Point2f &p, const cv::Rect2f &reach) {
    return p.x >= reach.x && p.y >= reach.y && p.x <= reach.x + reach.width && p.y <= reach.y + reach.height;
}

static float dist(const cv::Point2f &a, const cv::Point2f &b) {
    const float dx = a.x - b.x, dy = a.y - b.y;
    return sqrtf(dx * dx + dy * dy);
}

static void add_zone(KeepOutZones *out, float x, float y, float w, float h, KeepOutKind kind) {
    if (out->count >= KEEP_OUT_MAX_ZONES || w <= 0.0f || h <= 0.0f) return;
    KeepOutZone &z = out->zones[out->count++];
    z.box = cv::Rect2f(x, y, w, h);
    z.padded = grow(z.box, out->margin);
    z.kind = kind;
}

// How long a person box stays a keep-out zone after it was seen, and the
// width of a history slot.
static const double kPeopleMemorySec = 1.0;
static const double kPeopleSlotSec = 0.1;

void init_people_history(PeopleHistory *history) {
    history->count = 0;
}

static float box_area(const Yolov5TrackedBox &b) {
    return b.width * b.height;
}

static Yolov5TrackedBox box_union(const Yolov5TrackedBox &a, const Yolov5TrackedBox &b) {
    Yolov5TrackedBox u = a;
    u.x = fminf(a.x, b.x);
    u.y = fminf(a.y, b.y);
    u.width = fmaxf(a.x + a.width, b.x + b.width) - u.x;
    u.height = fmaxf(a.y + a.height, b.y + b.height) - u.y;
    u.confidence = fmaxf(a.confidence, b.confidence);
    return u;
}

static bool boxes_overlap(const Yolov5TrackedBox &a, const Yolov5TrackedBox &b) {
    return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

// Adds a box to a slot: merged into an overlapping box, else appended, else
// (slot full) merged into the box whose union grows least. The slot's
// covered area only ever grows.
static void slot_add(PeopleHistory *history, int slot, const Yolov5TrackedBox &box) {
    Yolov5TrackedBox *boxes = history->people[slot];
    int &n = history->person_count[slot];
    for (int j = 0; j < n; ++j) {
        if (boxes_overlap(boxes[j], box)) {
            boxes[j] = box_union(boxes[j], box);
            return;
        }
    }
    if (n < YOLOV5_MAX_SCENE_PEOPLE) {
        boxes[n++] = box;
        return;
    }
    int best = 0;
    float best_growth = FLT_MAX;
    for (int j = 0; j < n; ++j) {
        const float growth = box_area(box_union(boxes[j], box)) - box_area(boxes[j]);
        if (growth < best_growth) {
            best_growth = growth;
            best = j;
        }
    }
    boxes[best] = box_union(boxes[best], box);
}

void remember_people(PeopleHistory *history, const Yolov5SceneDetections *scene, double scene_sec) {
    if (scene == NULL) return;
    if (history->count > 0 && history->scene_sec[0] >= scene_sec) return;   // already have it

    // A new slot every 0.1 s; detections in between merge into the newest.
    if (history->count == 0 || scene_sec - history->slot_start_sec[0] >= kPeopleSlotSec) {
        const int keep = history->count < KEEP_OUT_PEOPLE_HISTORY ? history->count : KEEP_OUT_PEOPLE_HISTORY - 1;
        for (int i = keep; i > 0; --i) {
            history->slot_start_sec[i] = history->slot_start_sec[i - 1];
            history->scene_sec[i] = history->scene_sec[i - 1];
            history->person_count[i] = history->person_count[i - 1];
            for (int j = 0; j < history->person_count[i]; ++j) history->people[i][j] = history->people[i - 1][j];
        }
        history->count = keep + 1;
        history->slot_start_sec[0] = scene_sec;
        history->person_count[0] = 0;
    }
    history->scene_sec[0] = scene_sec;
    for (int j = 0; j < scene->person_count && j < YOLOV5_MAX_SCENE_PEOPLE; ++j) {
        slot_add(history, 0, scene->people[j]);
    }
}

void build_keep_out_zones(KeepOutZones *out, const Yolov5SceneDetections *scene,
                          const Yolov5CatTrackInfo *cat, const PeopleHistory *history,
                          double now_sec, float margin_px) {
    out->count = 0;
    out->margin = fmaxf(margin_px, 0.0f);
    if (scene != NULL) {
        for (int i = 0; i < scene->cat_count; ++i) {
            const Yolov5TrackedBox &b = scene->cats[i];
            add_zone(out, b.x, b.y, b.width, b.height, KEEP_OUT_CAT);
        }
        for (int i = 0; i < scene->person_count; ++i) {
            const Yolov5TrackedBox &b = scene->people[i];
            add_zone(out, b.x, b.y, b.width, b.height, KEEP_OUT_PERSON);
        }
    }
    // The smoothed track can lag or lead the raw boxes; keep both clear.
    if (cat != NULL && cat->has_cat) {
        add_zone(out, cat->x, cat->y, cat->width, cat->height, KEEP_OUT_CAT);
    }
    if (history != NULL) {
        for (int i = 0; i < history->count; ++i) {
            if (now_sec - history->scene_sec[i] > kPeopleMemorySec) break;
            for (int j = 0; j < history->person_count[i]; ++j) {
                const Yolov5TrackedBox &b = history->people[i][j];
                add_zone(out, b.x, b.y, b.width, b.height, KEEP_OUT_PERSON);
            }
        }
    }
}

bool keep_out_contains(const KeepOutZones *zones, const cv::Point2f &p) {
    for (int i = 0; i < zones->count; ++i) {
        if (strictly_inside(zones->zones[i].padded, p, 0.0f)) return true;
    }
    return false;
}

static int zone_containing(const KeepOutZones *zones, const cv::Point2f &p, float inset) {
    for (int i = 0; i < zones->count; ++i) {
        if (strictly_inside(zones->zones[i].padded, p, inset)) return i;
    }
    return -1;
}

// Moves p straight in one direction (0 left, 1 right, 2 up, 3 down) past
// every padded zone in its way, to the first point clear of all of them.
// False if that point is out of the dot's reach.
static bool push_along(const KeepOutZones *zones, const cv::Point2f &p, int dir, const cv::Rect2f &reach,
                       cv::Point2f *out) {
    cv::Point2f q = p;
    // Each step clears one zone for good, so this ends.
    for (int step = 0; step <= zones->count; ++step) {
        const int zi = zone_containing(zones, q, 0.0f);
        if (zi < 0) {
            if (!in_reach(q, reach)) return false;
            *out = q;
            return true;
        }
        const cv::Rect2f &r = zones->zones[zi].padded;
        switch (dir) {
            case 0: q.x = r.x - kPushOutPx; break;
            case 1: q.x = r.x + r.width + kPushOutPx; break;
            case 2: q.y = r.y - kPushOutPx; break;
            default: q.y = r.y + r.height + kPushOutPx; break;
        }
        if (!in_reach(q, reach)) return false;
    }
    return false;
}

// Moves p to the nearest point outside every padded zone that the dot can
// reach, going straight left, right, up or down (overlapping zones are
// crossed in the same direction, so a cluster of boxes is left by its near
// side). Returns false if no direction gets clear within reach.
static bool push_out(const KeepOutZones *zones, const cv::Point2f &p, const cv::Rect2f &reach,
                     cv::Point2f *out) {
    if (zone_containing(zones, p, 0.0f) < 0) {
        *out = p;
        return true;
    }
    float best = FLT_MAX;
    for (int dir = 0; dir < 4; ++dir) {
        cv::Point2f q;
        if (!push_along(zones, p, dir, reach, &q)) continue;
        const float d = dist(p, q);
        if (d < best) {
            best = d;
            *out = q;
        }
    }
    return best < FLT_MAX;
}

// Where a segment first enters the open rectangle r, as a fraction of a->b.
// Touching the edge or a corner does not count.
static bool segment_enters(const cv::Point2f &a, const cv::Point2f &b, const cv::Rect2f &r, float *t_enter) {
    float t0 = 0.0f, t1 = 1.0f;
    const float d[2] = {b.x - a.x, b.y - a.y};
    const float start[2] = {a.x, a.y};
    const float lo[2] = {r.x, r.y};
    const float hi[2] = {r.x + r.width, r.y + r.height};
    for (int axis = 0; axis < 2; ++axis) {
        if (fabsf(d[axis]) < 1e-6f) {
            if (start[axis] <= lo[axis] || start[axis] >= hi[axis]) return false;
            continue;
        }
        float ta = (lo[axis] - start[axis]) / d[axis];
        float tb = (hi[axis] - start[axis]) / d[axis];
        if (ta > tb) { const float tmp = ta; ta = tb; tb = tmp; }
        if (ta > t0) t0 = ta;
        if (tb < t1) t1 = tb;
        if (t0 >= t1) return false;
    }
    *t_enter = t0;
    return true;
}

// True when a->b crosses no padded zone.
static bool path_clear(const KeepOutZones *zones, const cv::Point2f &a, const cv::Point2f &b) {
    float t;
    for (int i = 0; i < zones->count; ++i) {
        if (segment_enters(a, b, zones->zones[i].padded, &t)) return false;
    }
    return true;
}

// Detours. The corners of every zone, grown by kCornerPx, that the dot can
// reach and that lie outside all zones are waypoints; two points are linked
// when the straight line between them crosses no zone. The dot heads for the
// waypoint that starts the shortest way round to the goal, however many
// zones are in the way, and moves on to the next one once it gets there.
static const int kMaxWaypoints = KEEP_OUT_MAX_ZONES * 4;   // every corner of every zone
// A dot this close to a waypoint has reached it.
static const float kArrivedPx = 4.0f;

struct Waypoints {
    int count;
    cv::Point2f p[kMaxWaypoints];
    float to_goal[kMaxWaypoints];   // length of the shortest clear way on to the goal; FLT_MAX: none
    int next[kMaxWaypoints];        // the waypoint after this one on that way; -1: the goal itself
};

static void build_waypoints(const KeepOutZones *zones, const cv::Point2f &goal, const cv::Rect2f &reach,
                            Waypoints *w) {
    w->count = 0;
    for (int i = 0; i < zones->count && w->count < kMaxWaypoints; ++i) {
        const cv::Rect2f r = grow(zones->zones[i].padded, kCornerPx);
        const cv::Point2f corners[4] = {
            cv::Point2f(r.x, r.y),
            cv::Point2f(r.x + r.width, r.y),
            cv::Point2f(r.x, r.y + r.height),
            cv::Point2f(r.x + r.width, r.y + r.height),
        };
        for (int k = 0; k < 4 && w->count < kMaxWaypoints; ++k) {
            const cv::Point2f &c = corners[k];
            if (!in_reach(c, reach) || keep_out_contains(zones, c)) continue;
            bool duplicate = false;
            for (int j = 0; j < w->count && !duplicate; ++j) duplicate = dist(w->p[j], c) < 1.0f;
            if (!duplicate) w->p[w->count++] = c;
        }
    }

    // Shortest ways to the goal (Dijkstra; few points, so a plain scan).
    bool settled[kMaxWaypoints];
    for (int i = 0; i < w->count; ++i) {
        settled[i] = false;
        w->next[i] = -1;
        w->to_goal[i] = path_clear(zones, w->p[i], goal) ? dist(w->p[i], goal) : FLT_MAX;
    }
    for (;;) {
        int u = -1;
        float u_len = FLT_MAX;
        for (int i = 0; i < w->count; ++i) {
            if (!settled[i] && w->to_goal[i] < u_len) {
                u_len = w->to_goal[i];
                u = i;
            }
        }
        if (u < 0) break;
        settled[u] = true;
        for (int v = 0; v < w->count; ++v) {
            if (settled[v]) continue;
            const float len = u_len + dist(w->p[u], w->p[v]);
            if (len < w->to_goal[v] && path_clear(zones, w->p[v], w->p[u])) {
                w->to_goal[v] = len;
                w->next[v] = u;
            }
        }
    }
}

// The shortest clear way from p (outside every zone) to the goal: *step is
// where to head now and *length the whole way. False when there is none.
static bool route_from(const KeepOutZones *zones, const Waypoints *w, const cv::Point2f &p,
                       const cv::Point2f &goal, cv::Point2f *step, float *length) {
    if (path_clear(zones, p, goal)) {
        *step = goal;
        *length = dist(p, goal);
        return true;
    }
    int best = -1;
    float best_len = FLT_MAX;
    for (int i = 0; i < w->count; ++i) {
        if (w->to_goal[i] == FLT_MAX) continue;
        const float len = dist(p, w->p[i]) + w->to_goal[i];
        if (len < best_len && path_clear(zones, p, w->p[i])) {
            best_len = len;
            best = i;
        }
    }
    if (best < 0) return false;
    *length = best_len;
    if (dist(p, w->p[best]) > kArrivedPx) *step = w->p[best];
    else *step = w->next[best] >= 0 ? w->p[w->next[best]] : goal;   // there: on to the next
    return true;
}

// Added to the length of a way that crosses a box or leads nowhere: more
// than any real detour.
static const float kNoWayPenalty = 100000.0f;

// A dot leaving a zone aims this far past the edge.
static const float kExitLeadPx = 40.0f;

// Travel inside a zone counts this much more than travel outside, so a much
// shorter way out still wins over a slightly better-aimed one.
static const float kInsideCost = 1.5f;

// The way out of zone zi for a dot inside it: of the four straight exits
// (left, right, up, down; an exit inside a neighbouring zone moves on out of
// that one too) the one that makes the whole trip to goal shortest,
// avoiding lines that cross a cat or person box. Returns false when no exit
// lands within reach.
static bool exit_toward(const KeepOutZones *zones, const Waypoints *w, int zi, const cv::Point2f &dot,
                        const cv::Point2f &goal, const cv::Rect2f &reach, cv::Point2f *out) {
    const cv::Rect2f &r = zones->zones[zi].padded;
    const cv::Point2f candidates[4] = {
        cv::Point2f(r.x - kPushOutPx, dot.y),
        cv::Point2f(r.x + r.width + kPushOutPx, dot.y),
        cv::Point2f(dot.x, r.y - kPushOutPx),
        cv::Point2f(dot.x, r.y + r.height + kPushOutPx),
    };
    bool found = false;
    float best_cost = FLT_MAX;
    for (int i = 0; i < 4; ++i) {
        cv::Point2f exit;
        if (!in_reach(candidates[i], reach) || !push_out(zones, candidates[i], reach, &exit)) continue;
        cv::Point2f step;
        float onward;
        if (!route_from(zones, w, exit, goal, &step, &onward)) onward = dist(exit, goal) + kNoWayPenalty;
        float cost = kInsideCost * (dist(dot, candidates[i]) + dist(candidates[i], exit)) + onward;
        for (int j = 0; j < zones->count; ++j) {
            const cv::Rect2f &box = zones->zones[j].box;
            float t;
            if (!strictly_inside(box, dot, 0.0f) && segment_enters(dot, exit, box, &t)) {
                cost += kNoWayPenalty;
                break;
            }
        }
        if (cost < best_cost) {
            best_cost = cost;
            *out = exit;
            found = true;
        }
    }
    if (!found) return false;

    // Aim a little past the exit: the servos slow down as they near their
    // target, and a cat that follows the dot could keep it inside the zone.
    const float d = dist(dot, *out);
    if (d > 0.0f) {
        const cv::Point2f dir((out->x - dot.x) / d, (out->y - dot.y) / d);
        for (float lead = kExitLeadPx; lead >= kExitLeadPx * 0.25f; lead *= 0.5f) {
            const cv::Point2f past(out->x + dir.x * lead, out->y + dir.y * lead);
            if (in_reach(past, reach) && path_clear(zones, *out, past)) {
                *out = past;
                break;
            }
        }
    }
    return true;
}

void init_dot_estimate(DotEstimate *e, int frame_w, int frame_h, const CalibrationConfig *cal) {
    const bool calibrated = cal != NULL && cal->x_per_deg > 0.0f && cal->y_per_deg > 0.0f;
    e->pos = calibrated ? cv::Point2f(cal->center_x * (float)frame_w, cal->center_y * (float)frame_h)
                        : cv::Point2f((float)frame_w * 0.5f, (float)frame_h * 0.5f);
    e->observed = false;
    e->last_seen_sec = 0.0;
    e->anchor_pos = e->pos;
    e->anchor_pan_deg = 0.0f;
    e->anchor_tilt_deg = 0.0f;
    // Calibrate aim's measurement, or about a 60 degree field of view;
    // sightings refine it either way.
    e->px_per_deg_x = calibrated ? cal->x_per_deg * (float)frame_w : (float)frame_w / 60.0f;
    e->px_per_deg_y = calibrated ? cal->y_per_deg * (float)frame_h : (float)frame_h / 45.0f;
    e->learn_pos = e->pos;
    e->learn_pan_deg = 0.0f;
    e->learn_tilt_deg = 0.0f;
    e->learn_sec = 0.0;
}

void update_dot_estimate(DotEstimate *e, bool observed, const cv::Point2f &observed_pos,
                         float pan_deg, float tilt_deg, double now_sec) {
    e->observed = observed;
    if (!observed) {
        e->pos = cv::Point2f(e->anchor_pos.x + (pan_deg - e->anchor_pan_deg) * e->px_per_deg_x,
                             e->anchor_pos.y + (tilt_deg - e->anchor_tilt_deg) * e->px_per_deg_y);
        return;
    }

    // Learn pixels per degree from two sightings a few degrees apart. The
    // servos lag their commands a little, so the ratio is smoothed and clamped.
    if (e->learn_sec > 0.0 && now_sec - e->learn_sec <= 0.6) {
        const float dpan = pan_deg - e->learn_pan_deg;
        const float dtilt = tilt_deg - e->learn_tilt_deg;
        bool used = false;
        if (fabsf(dpan) >= 2.0f) {
            const float r = (observed_pos.x - e->learn_pos.x) / dpan;
            if (r >= 1.0f && r <= 60.0f) e->px_per_deg_x += 0.15f * (r - e->px_per_deg_x);
            used = true;
        }
        if (fabsf(dtilt) >= 2.0f) {
            const float r = (observed_pos.y - e->learn_pos.y) / dtilt;
            if (r >= 1.0f && r <= 60.0f) e->px_per_deg_y += 0.15f * (r - e->px_per_deg_y);
            used = true;
        }
        if (used) {
            e->learn_pos = observed_pos;
            e->learn_pan_deg = pan_deg;
            e->learn_tilt_deg = tilt_deg;
            e->learn_sec = now_sec;
        }
    } else {
        e->learn_pos = observed_pos;
        e->learn_pan_deg = pan_deg;
        e->learn_tilt_deg = tilt_deg;
        e->learn_sec = now_sec;
    }

    e->pos = observed_pos;
    e->anchor_pos = observed_pos;
    e->anchor_pan_deg = pan_deg;
    e->anchor_tilt_deg = tilt_deg;
    e->last_seen_sec = now_sec;
}

cv::Rect2f dot_reach(const DotEstimate *e, float pan_deg, float tilt_deg, float limit_deg, int frame_w,
                     int frame_h) {
    const cv::Rect2f frame(0.0f, 0.0f, (float)frame_w - 1.0f, (float)frame_h - 1.0f);
    const float x0 = e->pos.x - (pan_deg + limit_deg) * e->px_per_deg_x;
    const float x1 = e->pos.x + (limit_deg - pan_deg) * e->px_per_deg_x;
    const float y0 = e->pos.y - (tilt_deg + limit_deg) * e->px_per_deg_y;
    const float y1 = e->pos.y + (limit_deg - tilt_deg) * e->px_per_deg_y;
    const cv::Rect2f reach = cv::Rect2f(x0, y0, x1 - x0, y1 - y0) & frame;
    // A reach that misses the frame (a bad estimate) would rule everything
    // out: fall back to the whole frame.
    return reach.width > 1.0f && reach.height > 1.0f ? reach : frame;
}

KeepOutPlan plan_keep_out(const KeepOutZones *zones, const cv::Point2f &dot, const cv::Point2f &desired,
                          const cv::Rect2f &reach) {
    KeepOutPlan plan;
    plan.target = desired;
    plan.blank = false;
    plan.on_cat = false;
    plan.on_person = false;
    plan.near_box = false;
    plan.adjusted = false;
    plan.rerouted = false;
    if (zones->count == 0) return plan;

    // On a box, or within the buffer around it: laser off until the dot is
    // clear. Only the box itself counts as being on the cat (a catch).
    for (int i = 0; i < zones->count; ++i) {
        const KeepOutZone &z = zones->zones[i];
        if (strictly_inside(grow(z.box, kBlankMarginShare * zones->margin), dot, 0.0f)) {
            plan.blank = true;
            plan.near_box = true;
        }
        if (strictly_inside(z.box, dot, 0.0f)) {
            if (z.kind == KEEP_OUT_CAT) plan.on_cat = true;
            else plan.on_person = true;
        }
    }

    // A target inside a zone moves to the nearest safe point.
    cv::Point2f goal;
    const bool have_goal = push_out(zones, desired, reach, &goal);
    const int inside = zone_containing(zones, dot, 0.0f);
    if (!have_goal) {
        plan.adjusted = true;
        if (inside >= 0) {
            // Nowhere safe near the target: just get out, the shortest way.
            if (!push_out(zones, dot, reach, &plan.target)) {
                plan.target = dot;
                plan.blank = true;
            }
        } else {
            plan.target = dot;   // stay put
        }
        return plan;
    }
    if (goal != desired) plan.adjusted = true;
    if (inside < 0 && path_clear(zones, dot, goal)) {
        plan.target = goal;
        return plan;
    }

    Waypoints w;
    build_waypoints(zones, goal, reach, &w);
    plan.adjusted = true;

    // Inside a zone: get out first, through the side that leads to the target.
    if (inside >= 0) {
        if (!exit_toward(zones, &w, inside, dot, goal, reach, &plan.target)) {
            plan.target = dot;
            plan.blank = true;
        }
        return plan;
    }

    // Around the zones in the way.
    float length;
    if (!route_from(zones, &w, dot, goal, &plan.target, &length)) {
        plan.target = dot;   // boxed in for now: hold until the way clears
        return plan;
    }
    plan.rerouted = true;
    return plan;
}
