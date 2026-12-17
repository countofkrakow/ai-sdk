#include "hw/encoder.h"

#include <stdio.h>
#include <string.h>

#include "util/common.h"

// Quadrature transition table indexed by (previous AB << 2) | current AB.
// +1 / -1 for a valid step, 0 for no change or an invalid (bounced) jump.
static const int kQuadTable[16] = {
    0, -1, +1, 0,
    +1, 0, 0, -1,
    -1, 0, 0, +1,
    0, +1, -1, 0,
};

static gpio_t *open_input(const char *chip_path, unsigned int line, const char *label) {
    gpio_t *gpio = gpio_new();
    if (gpio == NULL) {
        return NULL;
    }

    gpio_config_t config;
    memset(&config, 0, sizeof(config));
    config.direction = GPIO_DIR_IN;
    config.edge = GPIO_EDGE_BOTH;
    config.bias = GPIO_BIAS_PULL_UP;
    config.label = label;
    if (gpio_open_advanced(gpio, chip_path, line, &config) == 0) {
        return gpio;
    }

    // Older kernels (GPIO cdev v1) cannot set bias; the hat has no external
    // pull-ups on the encoder, so warn loudly but still try.
    fprintf(stderr, "Encoder: %s line %u with pull-up failed (%s); retrying without bias.\n",
            chip_path, line, gpio_errmsg(gpio));
    config.bias = GPIO_BIAS_DEFAULT;
    if (gpio_open_advanced(gpio, chip_path, line, &config) == 0) {
        return gpio;
    }

    fprintf(stderr, "Encoder: cannot open %s line %u: %s\n", chip_path, line, gpio_errmsg(gpio));
    gpio_free(gpio);
    return NULL;
}

static void close_input(gpio_t **gpio) {
    if (*gpio != NULL) {
        gpio_close(*gpio);
        gpio_free(*gpio);
        *gpio = NULL;
    }
}

static int read_level(gpio_t *gpio) {
    bool value = true;
    gpio_read(gpio, &value);
    return value ? 1 : 0;
}

static void push_event(Encoder *encoder, EncoderEventType type, int delta) {
    pthread_mutex_lock(&encoder->mutex);
    if (type == ENCODER_EVENT_ROTATE && encoder->queue_count > 0) {
        // Merge consecutive rotations so a fast spin cannot overflow the queue.
        const int tail = (encoder->queue_head + encoder->queue_count - 1) % ENCODER_QUEUE_SIZE;
        if (encoder->queue[tail].type == ENCODER_EVENT_ROTATE) {
            encoder->queue[tail].delta += delta;
            pthread_mutex_unlock(&encoder->mutex);
            return;
        }
    }
    if (encoder->queue_count == ENCODER_QUEUE_SIZE) {
        // Drop the oldest event rather than the newest.
        encoder->queue_head = (encoder->queue_head + 1) % ENCODER_QUEUE_SIZE;
        encoder->queue_count--;
    }
    const int slot = (encoder->queue_head + encoder->queue_count) % ENCODER_QUEUE_SIZE;
    encoder->queue[slot].type = type;
    encoder->queue[slot].delta = delta;
    encoder->queue_count++;
    pthread_mutex_unlock(&encoder->mutex);
}

static void drain_edge_events(gpio_t *gpio) {
    // Consume queued edge events; levels are re-read directly afterwards.
    gpio_edge_t edge;
    uint64_t timestamp;
    while (gpio_poll(gpio, 0) > 0) {
        if (gpio_read_event(gpio, &edge, &timestamp) < 0) {
            break;
        }
    }
}

static void update_rotation(Encoder *encoder) {
    const int ab = (read_level(encoder->a) << 1) | read_level(encoder->b);
    const int step = kQuadTable[(encoder->quad_state << 2) | ab];
    encoder->quad_state = ab;
    if (step == 0) {
        return;
    }

    encoder->quad_accum += step;
    int delta = 0;
    if (encoder->config.transitions_per_detent == 4) {
        // Full-cycle EC11: both contacts open (AB = 11 with pull-ups) at every
        // detent. Count a click when the knob comes back to rest having moved
        // at least half a cycle, which also re-syncs after missed edges.
        if (ab == 3) {
            if (encoder->quad_accum >= 2) delta = 1;
            else if (encoder->quad_accum <= -2) delta = -1;
            encoder->quad_accum = 0;
        }
    } else {
        const int per_detent = encoder->config.transitions_per_detent > 0
            ? encoder->config.transitions_per_detent : 4;
        if (encoder->quad_accum >= per_detent) delta = 1;
        else if (encoder->quad_accum <= -per_detent) delta = -1;
        if (delta != 0) encoder->quad_accum = 0;
    }

    if (delta != 0) {
        push_event(encoder, ENCODER_EVENT_ROTATE, encoder->config.reverse ? -delta : delta);
    }
}

static void update_switch(Encoder *encoder, double now_sec) {
    const int pressed = read_level(encoder->sw) == 0;  // active low
    const double debounce_sec = encoder->config.switch_debounce_ms / 1000.0;

    if (pressed != encoder->sw_pressed && (now_sec - encoder->sw_changed_sec) >= debounce_sec) {
        encoder->sw_pressed = pressed;
        encoder->sw_changed_sec = now_sec;
        if (pressed) {
            encoder->sw_pressed_sec = now_sec;
            encoder->long_press_fired = 0;
        } else if (!encoder->long_press_fired) {
            push_event(encoder, ENCODER_EVENT_CLICK, 0);
        }
    }

    if (encoder->sw_pressed && !encoder->long_press_fired &&
        (now_sec - encoder->sw_pressed_sec) * 1000.0 >= encoder->config.long_press_ms) {
        encoder->long_press_fired = 1;
        push_event(encoder, ENCODER_EVENT_LONG_PRESS, 0);
    }
}

static void *encoder_thread_main(void *arg) {
    Encoder *encoder = (Encoder *)arg;
    gpio_t *lines[3] = {encoder->a, encoder->b, encoder->sw};
    bool ready[3];

    while (!encoder->stop) {
        // Short timeout so long presses fire while held and stop is noticed.
        const int rc = gpio_poll_multiple(lines, 3, 10, ready);
        if (rc < 0) {
            fprintf(stderr, "Encoder: poll failed, stopping reader.\n");
            break;
        }
        if (rc > 0) {
            for (int i = 0; i < 3; ++i) {
                if (ready[i]) {
                    drain_edge_events(lines[i]);
                }
            }
            if (ready[0] || ready[1]) {
                update_rotation(encoder);
            }
        }
        update_switch(encoder, monotonic_time_sec());
    }
    return NULL;
}

int encoder_open(Encoder *encoder, const HardwareConfig *hw, const EncoderConfig *config) {
    memset(encoder, 0, sizeof(*encoder));
    encoder->config = *config;

    encoder->a = open_input(hw->gpiochip_path, hw->encoder_a_gpio_line, "gatoino-enc-a");
    encoder->b = open_input(hw->gpiochip_path, hw->encoder_b_gpio_line, "gatoino-enc-b");
    encoder->sw = open_input(hw->gpiochip_path, hw->encoder_switch_gpio_line, "gatoino-enc-sw");
    if (encoder->a == NULL || encoder->b == NULL || encoder->sw == NULL) {
        encoder_close(encoder);
        return -1;
    }

    encoder->quad_state = (read_level(encoder->a) << 1) | read_level(encoder->b);
    encoder->sw_pressed = read_level(encoder->sw) == 0;
    encoder->long_press_fired = encoder->sw_pressed;  // ignore a press held at startup
    encoder->sw_changed_sec = monotonic_time_sec();

    pthread_mutex_init(&encoder->mutex, NULL);
    if (pthread_create(&encoder->thread, NULL, encoder_thread_main, encoder) != 0) {
        pthread_mutex_destroy(&encoder->mutex);
        encoder_close(encoder);
        return -1;
    }
    encoder->thread_started = 1;
    fprintf(stderr, "Encoder: A=line %u B=line %u SW=line %u\n",
            hw->encoder_a_gpio_line, hw->encoder_b_gpio_line, hw->encoder_switch_gpio_line);
    return 0;
}

void encoder_close(Encoder *encoder) {
    if (encoder->thread_started) {
        encoder->stop = 1;
        pthread_join(encoder->thread, NULL);
        pthread_mutex_destroy(&encoder->mutex);
        encoder->thread_started = 0;
    }
    close_input(&encoder->a);
    close_input(&encoder->b);
    close_input(&encoder->sw);
}

int encoder_poll_event(Encoder *encoder, EncoderEvent *out) {
    if (!encoder->thread_started) {
        return 0;
    }
    int got = 0;
    pthread_mutex_lock(&encoder->mutex);
    if (encoder->queue_count > 0) {
        *out = encoder->queue[encoder->queue_head];
        encoder->queue_head = (encoder->queue_head + 1) % ENCODER_QUEUE_SIZE;
        encoder->queue_count--;
        got = 1;
    }
    pthread_mutex_unlock(&encoder->mutex);
    return got;
}

const char *encoder_event_name(EncoderEventType type) {
    switch (type) {
        case ENCODER_EVENT_ROTATE: return "rotate";
        case ENCODER_EVENT_CLICK: return "click";
        case ENCODER_EVENT_LONG_PRESS: return "long_press";
        default: return "unknown";
    }
}
