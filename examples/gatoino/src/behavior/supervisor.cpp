#include "behavior/supervisor.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

void init_supervisor_context(SupervisorContext *supervisor, double now_sec) {
    if (supervisor == NULL) {
        return;
    }
    *supervisor = SupervisorContext();
    supervisor->state = SUPERVISOR_IDLE;
    supervisor->state_since_sec = now_sec;
    supervisor->play_mode = PLAY_LOOP_NONE;
    supervisor->cat_last_seen_sec = -1000.0;
    supervisor->human_last_seen_sec = -1000.0;
}

const char *supervisor_state_name(enum SupervisorState state) {
    switch (state) {
        case SUPERVISOR_IDLE: return "IDLE";
        case SUPERVISOR_DETECT: return "DETECT";
        case SUPERVISOR_WAKE: return "WAKE";
        case SUPERVISOR_PLAY: return "PLAY";
        case SUPERVISOR_DISENGAGE_TIMEOUT: return "DISENGAGE_TIMEOUT";
        case SUPERVISOR_SLEEP: return "SLEEP";
        default: return "UNKNOWN";
    }
}

static void set_supervisor_state(SupervisorContext *ctx,
                                 enum SupervisorState next_state,
                                 double now_sec) {
    if (ctx->state == next_state) {
        return;
    }
    fprintf(stderr, "Supervisor transition: %s -> %s\n",
            supervisor_state_name(ctx->state),
            supervisor_state_name(next_state));
    ctx->state = next_state;
    ctx->state_since_sec = now_sec;
    if (next_state != SUPERVISOR_PLAY) {
        ctx->play_mode = PLAY_LOOP_NONE;
    }
    if (next_state == SUPERVISOR_DETECT || next_state == SUPERVISOR_WAKE) {
        ctx->wake_signal_since_sec = now_sec;
    }
}

static void update_presence_counter(int present,
                                    int *present_frames,
                                    int *absent_frames,
                                    int *confirmed,
                                    const PresenceConfig *config) {
    // Counters saturate at the original caps (8 present / 32 absent).
    if (present) {
        *present_frames = (*present_frames < 8) ? *present_frames + 1 : 8;
        *absent_frames = 0;
        *confirmed = (*present_frames >= config->confirm_frames);
    } else {
        *present_frames = 0;
        *absent_frames = (*absent_frames < 32) ? *absent_frames + 1 : 32;
        if (*absent_frames >= config->absent_frames) {
            *confirmed = 0;
        }
    }
}

void update_supervisor_presence(SupervisorContext *ctx,
                                const Yolov5SceneDetections *scene,
                                const Yolov5CatTrackInfo *tracked_cat,
                                int wave_active,
                                double now_sec,
                                const PresenceConfig *config) {
    const int cat_present = (tracked_cat != NULL && tracked_cat->has_cat);
    const int human_present = (scene != NULL && scene->person_count > 0);

    update_presence_counter(cat_present, &ctx->cat_present_frames, &ctx->cat_absent_frames,
                            &ctx->cat_present_confirmed, config);
    if (cat_present) {
        ctx->cat_last_seen_sec = now_sec;
        ctx->last_cat_track = *tracked_cat;
        ctx->last_cat_center = cv::Point2f(tracked_cat->x + tracked_cat->width * 0.5f,
                                           tracked_cat->y + tracked_cat->height * 0.5f);
    }

    update_presence_counter(human_present, &ctx->human_present_frames, &ctx->human_absent_frames,
                            &ctx->human_present_confirmed, config);
    if (human_present) {
        ctx->human_last_seen_sec = now_sec;
    }

    ctx->wave_detected = wave_active;
    ctx->room_empty_confirmed = !ctx->cat_present_confirmed && !ctx->human_present_confirmed;
    if (!ctx->room_empty_confirmed) {
        ctx->room_empty_since_sec = 0.0;
    } else if (ctx->room_empty_since_sec <= 0.0) {
        ctx->room_empty_since_sec = now_sec;
    }
}

int supervisor_step(SupervisorContext *ctx,
                    double now_sec,
                    double state_elapsed_sec,
                    const SupervisorConfig *config) {
    int actions = SUPERVISOR_ACTION_NONE;
    const int wake_event_active = ctx->cat_present_confirmed || ctx->wave_detected;
    const double since_cat_sec = now_sec - ctx->cat_last_seen_sec;
    const int bait_allowed = since_cat_sec <= config->bait_window_sec && ctx->human_present_confirmed;

    switch (ctx->state) {
        case SUPERVISOR_IDLE:
            if (wake_event_active) {
                set_supervisor_state(ctx, SUPERVISOR_DETECT, now_sec);
            }
            break;

        case SUPERVISOR_DETECT:
            if (wake_event_active) {
                if ((now_sec - ctx->wake_signal_since_sec) >= config->detect_confirm_sec) {
                    set_supervisor_state(ctx, SUPERVISOR_WAKE, now_sec);
                }
            } else if (state_elapsed_sec > config->detect_timeout_sec) {
                set_supervisor_state(ctx, SUPERVISOR_IDLE, now_sec);
            }
            break;

        case SUPERVISOR_WAKE:
            if (ctx->cat_present_confirmed) {
                actions |= SUPERVISOR_ACTION_RESET_CHASE;
                ctx->play_mode = PLAY_LOOP_CHASE;
                set_supervisor_state(ctx, SUPERVISOR_PLAY, now_sec);
            } else if (bait_allowed) {
                actions |= SUPERVISOR_ACTION_RESET_BAIT;
                ctx->play_mode = PLAY_LOOP_BAIT;
                set_supervisor_state(ctx, SUPERVISOR_PLAY, now_sec);
            } else if (state_elapsed_sec > config->wake_timeout_sec) {
                set_supervisor_state(ctx, SUPERVISOR_DISENGAGE_TIMEOUT, now_sec);
            }
            break;

        case SUPERVISOR_PLAY:
            if (ctx->cat_present_confirmed) {
                if (ctx->play_mode != PLAY_LOOP_CHASE) {
                    actions |= SUPERVISOR_ACTION_RESET_CHASE;
                }
                ctx->play_mode = PLAY_LOOP_CHASE;
            } else if (bait_allowed) {
                if (ctx->play_mode != PLAY_LOOP_BAIT) {
                    actions |= SUPERVISOR_ACTION_RESET_BAIT;
                }
                ctx->play_mode = PLAY_LOOP_BAIT;
            } else if (ctx->human_present_confirmed && since_cat_sec > config->bait_window_sec) {
                // A human is around but the cat has been gone too long.
                set_supervisor_state(ctx, SUPERVISOR_DISENGAGE_TIMEOUT, now_sec);
            } else if (!ctx->human_present_confirmed &&
                       (now_sec - fmax(ctx->cat_last_seen_sec, ctx->human_last_seen_sec)) >=
                           config->empty_room_timeout_sec) {
                set_supervisor_state(ctx, SUPERVISOR_DISENGAGE_TIMEOUT, now_sec);
            }
            break;

        case SUPERVISOR_DISENGAGE_TIMEOUT:
            if (wake_event_active) {
                set_supervisor_state(ctx, SUPERVISOR_WAKE, now_sec);
            } else if (state_elapsed_sec > config->disengage_timeout_sec) {
                set_supervisor_state(ctx, SUPERVISOR_SLEEP, now_sec);
            }
            break;

        case SUPERVISOR_SLEEP:
            if (state_elapsed_sec > config->sleep_to_idle_sec) {
                set_supervisor_state(ctx, SUPERVISOR_IDLE, now_sec);
            }
            break;
    }

    return actions;
}
