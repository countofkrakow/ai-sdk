#ifndef GATOINO_HW_ENCODER_H_
#define GATOINO_HW_ENCODER_H_

#include <pthread.h>

#include "config.h"
#include "hw/periphery_compat.h"

/*
 * EC11 rotary encoder with push switch, read on its own thread from GPIO
 * edge events. Produces Prusa-style input events: rotate to scroll, short
 * press to select, long press to go back. A long press fires while the knob
 * is still held, and the release after it is swallowed.
 */
enum EncoderEventType {
    ENCODER_EVENT_ROTATE = 0,   // delta = +1 clockwise / -1 counter-clockwise per detent
    ENCODER_EVENT_CLICK = 1,
    ENCODER_EVENT_LONG_PRESS = 2,
};

struct EncoderEvent {
    EncoderEventType type;
    int delta;
};

#define ENCODER_QUEUE_SIZE 64

struct Encoder {
    gpio_t *a;
    gpio_t *b;
    gpio_t *sw;
    EncoderConfig config;

    pthread_t thread;
    int thread_started;
    volatile int stop;

    pthread_mutex_t mutex;
    EncoderEvent queue[ENCODER_QUEUE_SIZE];
    int queue_head;
    int queue_count;

    // Reader-thread state.
    int quad_state;
    int quad_accum;
    int sw_pressed;
    double sw_changed_sec;
    double sw_pressed_sec;
    int long_press_fired;
};

// Opens the three lines (pull-ups, both edges) and starts the reader thread.
int encoder_open(Encoder *encoder, const HardwareConfig *hw, const EncoderConfig *config);
void encoder_close(Encoder *encoder);

// Pops the oldest pending event. Returns 1 if one was returned, 0 if empty.
int encoder_poll_event(Encoder *encoder, EncoderEvent *out);

const char *encoder_event_name(EncoderEventType type);

#endif
