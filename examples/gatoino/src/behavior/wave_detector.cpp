#include "behavior/wave_detector.h"

#include <math.h>
#include <string.h>

#include "util/common.h"

static cv::Point2f tracked_box_center(const Yolov5TrackedBox *box) {
    return cv::Point2f(box->x + box->width * 0.5f,
                       box->y + box->height * 0.5f);
}

static float tracked_box_iou(const Yolov5TrackedBox *a, const Yolov5TrackedBox *b) {
    const float left = fmaxf(a->x, b->x);
    const float top = fmaxf(a->y, b->y);
    const float right = fminf(a->x + a->width, b->x + b->width);
    const float bottom = fminf(a->y + a->height, b->y + b->height);
    const float intersection_w = fmaxf(0.0f, right - left);
    const float intersection_h = fmaxf(0.0f, bottom - top);
    const float intersection_area = intersection_w * intersection_h;
    const float area_a = fmaxf(0.0f, a->width) * fmaxf(0.0f, a->height);
    const float area_b = fmaxf(0.0f, b->width) * fmaxf(0.0f, b->height);
    const float union_area = area_a + area_b - intersection_area;
    if (union_area <= 1e-5f) {
        return 0.0f;
    }
    return intersection_area / union_area;
}

static int wave_person_matches_prior_track(const PersonWaveState *wave_state,
                                           const Yolov5TrackedBox *candidate,
                                           float *distance_out,
                                           float *iou_out) {
    if (distance_out != NULL) {
        *distance_out = 0.0f;
    }
    if (iou_out != NULL) {
        *iou_out = 0.0f;
    }
    if (wave_state == NULL || !wave_state->has_tracked_person || candidate == NULL) {
        return 0;
    }

    const cv::Point2f previous_center = tracked_box_center(&wave_state->tracked_person);
    const cv::Point2f candidate_center = tracked_box_center(candidate);
    const float dx = candidate_center.x - previous_center.x;
    const float dy = candidate_center.y - previous_center.y;
    const float distance = sqrtf(dx * dx + dy * dy);
    const float iou = tracked_box_iou(&wave_state->tracked_person, candidate);
    const float distance_gate =
        fmaxf(wave_state->tracked_person.width, wave_state->tracked_person.height) * 0.75f + 90.0f;

    if (distance_out != NULL) {
        *distance_out = distance;
    }
    if (iou_out != NULL) {
        *iou_out = iou;
    }
    if (iou <= 0.0f) {
        return 0;
    }
    return (iou > 0.08f || distance <= distance_gate);
}

static int select_wave_person_index(const PersonWaveState *wave_state,
                                    const Yolov5SceneDetections *scene,
                                    int *matched_prior_track) {
    if (matched_prior_track != NULL) {
        *matched_prior_track = 0;
    }
    if (scene == NULL || scene->person_count <= 0) {
        return -1;
    }
    if (wave_state == NULL || !wave_state->has_tracked_person) {
        return 0;
    }

    const float distance_gate =
        fmaxf(wave_state->tracked_person.width, wave_state->tracked_person.height) * 0.75f + 90.0f;

    int best_index = 0;
    float best_score = -1.0f;
    float best_iou = 0.0f;
    float best_distance = 1e9f;
    for (int i = 0; i < scene->person_count; ++i) {
        const Yolov5TrackedBox *candidate = &scene->people[i];
        float distance = 0.0f;
        float iou = 0.0f;
        (void)wave_person_matches_prior_track(wave_state, candidate, &distance, &iou);
        const float score =
            candidate->confidence * 1.5f +
            iou * 3.0f +
            clampf(distance_gate - distance, 0.0f, distance_gate) * 0.01f;
        if (score > best_score) {
            best_score = score;
            best_index = i;
            best_iou = iou;
            best_distance = distance;
        }
    }

    if (wave_person_matches_prior_track(
            wave_state,
            &scene->people[best_index],
            &best_distance,
            &best_iou)) {
        if (matched_prior_track != NULL) {
            *matched_prior_track = 1;
        }
    }
    return best_index;
}

void reset_wave_state(PersonWaveState *wave_state) {
    if (wave_state == NULL) {
        return;
    }
    *wave_state = PersonWaveState();
}

static void drop_tracked_person(PersonWaveState *wave_state) {
    wave_state->initialized = 0;
    wave_state->has_tracked_person = 0;
    wave_state->last_direction = 0;
    wave_state->direction_flips = 0;
}

void update_wave_state(PersonWaveState *wave_state,
                       const Yolov5SceneDetections *scene,
                       double now_sec,
                       int frame_w,
                       const WaveConfig *config) {
    if (scene == NULL || scene->person_count <= 0) {
        drop_tracked_person(wave_state);
        return;
    }

    int matched_prior_track = 0;
    const int person_index = select_wave_person_index(wave_state, scene, &matched_prior_track);
    if (person_index < 0) {
        drop_tracked_person(wave_state);
        return;
    }

    const Yolov5TrackedBox *person = &scene->people[person_index];
    const cv::Point2f center = tracked_box_center(person);
    const int need_rebaseline =
        !wave_state->initialized || !wave_state->has_tracked_person || !matched_prior_track;
    if (need_rebaseline) {
        wave_state->initialized = 1;
        wave_state->has_tracked_person = 1;
        wave_state->tracked_person = *person;
        wave_state->last_center = center;
        wave_state->last_direction = 0;
        wave_state->direction_flips = 0;
        wave_state->last_motion_time_sec = now_sec;
        return;
    }

    const float delta_x = center.x - wave_state->last_center.x;
    const float normalized_motion = fabsf(delta_x) / fmaxf((float)frame_w, 1.0f);
    int direction = 0;
    if (normalized_motion > config->min_motion_fraction) {
        direction = (delta_x > 0.0f) ? 1 : -1;
    }

    if (direction != 0) {
        if (wave_state->last_direction != 0 &&
            direction != wave_state->last_direction &&
            (now_sec - wave_state->last_motion_time_sec) < config->flip_window_sec) {
            wave_state->direction_flips++;
        } else if ((now_sec - wave_state->last_motion_time_sec) > config->flip_window_sec) {
            wave_state->direction_flips = 0;
        }
        wave_state->last_direction = direction;
        wave_state->last_motion_time_sec = now_sec;
    }

    if (wave_state->direction_flips >= config->flips_to_trigger) {
        wave_state->wave_latched_until_sec = now_sec + config->latch_sec;
        wave_state->direction_flips = 0;
    }

    wave_state->tracked_person = *person;
    wave_state->last_center = center;
}

int wave_is_active(const PersonWaveState *wave_state, double now_sec) {
    return (wave_state != NULL && wave_state->wave_latched_until_sec > now_sec);
}
