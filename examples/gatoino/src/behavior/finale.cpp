#include "behavior/finale.h"

#include <math.h>

#include <algorithm>

namespace {

const double kMaxSettleSec = 5.0;      // then wait wherever the dot got to
const float kSettledPx = 14.0f;        // close enough to the spot
const float kSettleSpeed = 0.35f;      // speed factors: a slow creep...
const float kWaitSpeed = 0.4f;         // ...and small twitches
const float kSpotGapPx = 8.0f;         // beyond the keep-out margin
const double kTwitchEverySec = 1.6;
const double kTwitchSec = 0.2;
const float kTwitchPx = 5.0f;

float dist(const cv::Point2f &a, const cv::Point2f &b) {
    const cv::Point2f d = a - b;
    return sqrtf(d.x * d.x + d.y * d.y);
}

// The floor next to the cat: beside its lower half or in front of it, just
// outside the keep-out margin, on the side nearest the dot. Never above it.
bool choose_spot(const Yolov5CatTrackInfo &cat, const cv::Point2f &dot, const cv::Rect2f &reach, float margin,
                 cv::Point2f *spot) {
    const float m = margin + kSpotGapPx;
    const cv::Rect2f box(cat.x, cat.y, cat.width, cat.height);
    const cv::Rect2f padded(box.x - m, box.y - m, box.width + 2.0f * m, box.height + 2.0f * m);
    const cv::Point2f candidates[] = {
        cv::Point2f(box.x - m, box.y + 0.75f * box.height),               // left, by the paws
        cv::Point2f(box.x + box.width + m, box.y + 0.75f * box.height),   // right, by the paws
        cv::Point2f(box.x + 0.5f * box.width, box.y + box.height + m),    // in front
    };
    const float inset = 4.0f;
    bool found = false;
    float best = 0.0f;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        cv::Point2f p = candidates[i];
        p.x = std::min(std::max(p.x, reach.x + inset), reach.x + reach.width - inset);
        p.y = std::min(std::max(p.y, reach.y + inset), reach.y + reach.height - inset);
        if (padded.contains(p)) continue;   // squeezed against the edge of reach: no room there
        const float d = dist(p, dot);
        if (!found || d < best) {
            found = true;
            best = d;
            *spot = p;
        }
    }
    return found;
}

}  // namespace

void init_finale(FinaleState *finale) {
    finale->phase = FINALE_OFF;
    finale->started_sec = 0.0;
    finale->wait_since_sec = 0.0;
    finale->spot = cv::Point2f(0.0f, 0.0f);
}

void start_finale(FinaleState *finale, double now_sec) {
    init_finale(finale);
    finale->phase = FINALE_SETTLE;
    finale->started_sec = now_sec;
}

bool finale_running(const FinaleState *finale) {
    return finale->phase == FINALE_SETTLE || finale->phase == FINALE_WAIT;
}

bool finale_done(const FinaleState *finale) {
    return finale->phase == FINALE_CAUGHT || finale->phase == FINALE_TIMED_OUT;
}

const char *finale_name(const FinaleState *finale) {
    switch (finale->phase) {
        case FINALE_SETTLE: return "catch_settle";
        case FINALE_WAIT: return "catch_wait";
        case FINALE_CAUGHT: return "caught";
        case FINALE_TIMED_OUT: return "catch_timeout";
        default: return "idle";
    }
}

cv::Point2f update_finale(FinaleState *finale, const Yolov5CatTrackInfo &cat, const cv::Point2f &dot,
                          const cv::Rect2f &reach, float margin_px, double now_sec, double wait_sec,
                          float *speed_factor) {
    (void)wait_sec;
    if (finale->phase == FINALE_SETTLE) {
        cv::Point2f spot;
        if (cat.has_cat && choose_spot(cat, dot, reach, margin_px, &spot)) {
            finale->spot = spot;
        } else if (finale->spot == cv::Point2f(0.0f, 0.0f)) {
            finale->spot = dot;   // no cat this tick and no spot yet: stay put
        }
        *speed_factor = kSettleSpeed;
        if (dist(dot, finale->spot) <= kSettledPx || now_sec - finale->started_sec >= kMaxSettleSec) {
            finale->phase = FINALE_WAIT;
            finale->wait_since_sec = now_sec;
        }
        return finale->spot;
    }
    if (finale->phase == FINALE_WAIT) {
        *speed_factor = kWaitSpeed;
        // Still, but for a small twitch now and then: prey that is not quite dead.
        const double t = fmod(now_sec - finale->wait_since_sec, kTwitchEverySec);
        if (t > kTwitchEverySec - kTwitchSec) {
            const int n = (int)((now_sec - finale->wait_since_sec) / kTwitchEverySec);
            return finale->spot + cv::Point2f((n % 2) ? kTwitchPx : -kTwitchPx, 0.0f);
        }
        return finale->spot;
    }
    return dot;
}

bool finale_check_catch(FinaleState *finale, const KeepOutZones *zones, const KeepOutPlan &plan,
                        const cv::Point2f &dot, double now_sec, double wait_sec) {
    if (!finale_running(finale)) return false;
    // The cat came onto the dot, or within half the margin of it (it has
    // the dot under its paws by the time the camera sees the box move).
    bool caught = plan.on_cat;
    for (int i = 0; !caught && i < zones->count; ++i) {
        const KeepOutZone &z = zones->zones[i];
        if (z.kind != KEEP_OUT_CAT) continue;
        const float h = 0.5f * zones->margin;
        const cv::Rect2f near(z.box.x - h, z.box.y - h, z.box.width + 2.0f * h, z.box.height + 2.0f * h);
        if (near.contains(dot)) caught = true;
    }
    if (caught && !plan.on_person) {
        finale->phase = FINALE_CAUGHT;
        return true;
    }
    if (finale->phase == FINALE_WAIT && now_sec - finale->wait_since_sec >= wait_sec) {
        finale->phase = FINALE_TIMED_OUT;
    }
    return false;
}
