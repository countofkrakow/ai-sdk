#ifndef GATOINO_BEHAVIOR_KEEP_OUT_H_
#define GATOINO_BEHAVIOR_KEEP_OUT_H_

/*
 * Keeps the laser dot off cats and people.
 *
 * Every detected cat and person box, grown by a margin, is a keep-out zone.
 * Each tick the behaviour's target is checked against the zones before the
 * servos move:
 *   - a target inside a zone is moved to the nearest point outside it;
 *   - if the straight path from the dot to the target crosses zones, the dot
 *     takes the shortest way around them, corner to corner, not across;
 *   - if the dot is inside a zone (the cat or person moved onto it) it heads
 *     straight out, on the side that leads to the target (the nearest side
 *     unless another is clearly quicker), without crossing a box; while it
 *     is on or right next to the box itself the laser is off.
 *
 * Where the dot is comes from the camera when it can see it and is
 * dead-reckoned from the servo angles otherwise (laser off, dot hidden), using
 * a pixels-per-degree mapping learned from earlier sightings.
 */

#include <opencv2/core.hpp>

#include "config.h"
#include "vision/yolov5_post_process.h"

// Person boxes kept for the last second: one slot per 0.1 s, so at any
// detection rate the slots cover more than the whole second.
#define KEEP_OUT_PEOPLE_HISTORY 12
#define KEEP_OUT_MAX_ZONES (1 + YOLOV5_MAX_SCENE_CATS + YOLOV5_MAX_SCENE_PEOPLE * (1 + KEEP_OUT_PEOPLE_HISTORY))

enum KeepOutKind {
    KEEP_OUT_CAT = 0,
    KEEP_OUT_PERSON = 1,
};

struct KeepOutZone {
    cv::Rect2f box;      // detected box
    cv::Rect2f padded;   // box grown by the margin: the dot and its path stay outside
    KeepOutKind kind;
};

struct KeepOutZones {
    int count;
    KeepOutZone zones[KEEP_OUT_MAX_ZONES];
    float margin;
};

// People move arms and sway, and the camera sees it a frame or two late, so
// every person box from the last second stays a keep-out zone, not only the
// newest one. Detections are grouped into 0.1 s slots; boxes that overlap
// within a slot are merged into their union, so no covered area is lost
// however fast detections arrive.
struct PeopleHistory {
    int count;                                  // slots held, newest first
    double slot_start_sec[KEEP_OUT_PEOPLE_HISTORY];
    double scene_sec[KEEP_OUT_PEOPLE_HISTORY];  // newest detection in the slot
    int person_count[KEEP_OUT_PEOPLE_HISTORY];
    Yolov5TrackedBox people[KEEP_OUT_PEOPLE_HISTORY][YOLOV5_MAX_SCENE_PEOPLE];
};

void init_people_history(PeopleHistory *history);
// Adds the people of a new detection result (once per scene_sec).
void remember_people(PeopleHistory *history, const Yolov5SceneDetections *scene, double scene_sec);

// Zones for every cat and person in scene (may be NULL), the tracked cat (may
// be NULL or has_cat == 0) and people seen within the last second (history
// may be NULL), each grown by margin_px.
void build_keep_out_zones(KeepOutZones *out, const Yolov5SceneDetections *scene,
                          const Yolov5CatTrackInfo *cat, const PeopleHistory *history,
                          double now_sec, float margin_px);

struct DotEstimate {
    cv::Point2f pos;            // best guess of where the dot is, frame pixels
    bool observed;              // seen by the camera this tick
    double last_seen_sec;       // 0 = never seen
    // Last sighting and the servo angles at the time: dead reckoning starts here.
    cv::Point2f anchor_pos;
    float anchor_pan_deg;
    float anchor_tilt_deg;
    // Learned mapping from servo angle to dot movement.
    float px_per_deg_x;
    float px_per_deg_y;
    cv::Point2f learn_pos;
    float learn_pan_deg;
    float learn_tilt_deg;
    double learn_sec;
};

// Starts with the dot where Calibrate aim measured it at centred servos (or
// mid-frame when cal is NULL or not calibrated).
void init_dot_estimate(DotEstimate *estimate, int frame_w, int frame_h, const CalibrationConfig *cal);

// observed: the camera saw the dot this tick, at observed_pos. pan/tilt are
// the angles the servos were last commanded to (the frame shows them).
void update_dot_estimate(DotEstimate *estimate, bool observed, const cv::Point2f &observed_pos,
                         float pan_deg, float tilt_deg, double now_sec);

struct KeepOutPlan {
    cv::Point2f target;   // where to steer the dot this tick
    bool blank;           // laser must be off: the dot is on a cat or person, or no safe spot exists
    bool on_cat;          // the dot is on a cat's detected box (the cat got it)
    bool on_person;       // the dot is on a person's detected box
    bool near_box;        // the dot is within the blanking buffer around a box
    bool adjusted;        // the target was moved out of a zone or routed around one
    bool rerouted;        // heading for a corner to get around zones
};

// The part of the frame the servos can put the dot on: from where the dot is,
// the angle left before each limit at the learned pixels per degree. Rough
// far from the dot but close near it, where it matters. pan/tilt as for
// update_dot_estimate.
cv::Rect2f dot_reach(const DotEstimate *estimate, float pan_deg, float tilt_deg, float limit_deg, int frame_w,
                     int frame_h);

// reach: where the dot can go (dot_reach); targets moved out of zones and
// detour corners stay inside it.
KeepOutPlan plan_keep_out(const KeepOutZones *zones, const cv::Point2f &dot, const cv::Point2f &desired,
                          const cv::Rect2f &reach);

// True when p is inside any zone's padded box.
bool keep_out_contains(const KeepOutZones *zones, const cv::Point2f &p);

#endif
