#include "config.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void config_set_defaults(GatoinoConfig *config) {
    memset(config, 0, sizeof(*config));

    config->model_path = NULL;
    config->servo_test_mode = false;
    config->screen_test_mode = false;
    config->camera_test_mode = false;
    config->settings_path = "/etc/gatoino/settings.conf";
    config->history_path = "/var/lib/gatoino/history.csv";
    config->clips_dir = "/var/lib/gatoino/clips";

    HardwareConfig *hw = &config->hardware;
    hw->camera_device = "/dev/video0";
    hw->camera_type = CAMERA_AUTO;
    hw->camera_flip = CAMERA_FLIP_NONE;
    hw->i2c_device = "/dev/i2c-7";
    hw->pca9685_address = 0x40;     // A0..A5 tied to GND
    hw->pca9685_osc_hz = 25000000;  // nominal internal oscillator
    hw->pan_servo_channel = 1;      // LED1 -> SIG_PAN (J3)
    hw->tilt_servo_channel = 0;     // LED0 -> SIG_TILT (J4)
    hw->gpiochip_path = "/dev/gpiochip0";
    hw->pan_power_gpio_line = 32;   // header pin 7  / PB0
    hw->tilt_power_gpio_line = 33;  // header pin 11 / PB1
    hw->laser_gpio_line = 35;       // header pin 31 / PB3
    hw->encoder_a_gpio_line = 36;       // header pin 36 / PB4
    hw->encoder_b_gpio_line = 40;       // header pin 38 / PB8
    hw->encoder_switch_gpio_line = 39;  // header pin 40 / PB7
    hw->lcd_spi_device = "/dev/spidev1.0";
    hw->lcd_spi_hz = 40000000;
    hw->touch_spi_hz = 1000000;
    hw->lcd_dc_pin = "PL5";
    hw->lcd_reset_pin = "PB2";
    hw->lcd_backlight_pin = "PM5";
    hw->touch_cs_pin = "PD14";
    hw->touch_irq_pin = "PD16";
    hw->touch_x_min = 250;
    hw->touch_x_max = 3850;
    hw->touch_y_min = 250;
    hw->touch_y_max = 3850;

    ServoConfig *servo = &config->servo;
    servo->analog_mode = false;
    servo->digital_frequency_hz = 333;
    servo->analog_frequency_hz = 50;
    servo->digital_speed_deg_per_sec = 200.0f;
    servo->analog_speed_deg_per_sec = 150.0f;
    servo->speed_variation_percent = 40.0f;
    servo->tracking_gain = 16.0f;
    servo->limit_deg = 45.0f;
    servo->reverse_pan = false;
    servo->reverse_tilt = false;
    servo->swap_axes = false;

    config->calibration.x_per_deg = 0.0f;   // not calibrated
    config->calibration.y_per_deg = 0.0f;
    config->calibration.center_x = 0.5f;
    config->calibration.center_y = 0.5f;

    config->laser.brightness_percent = 100;
    config->laser.pwm_cycle_ticks = 10;
    config->laser.touch_hold_sec = 3.0;
    config->laser.keep_out_margin_px = 24.0f;

    DotFinderConfig *dot = &config->dot;
    dot->min_saturation = 120;
    dot->min_brightness = 170;
    dot->hue_width = 12;
    dot->min_area = 2.0f;
    dot->max_area = 250.0f;
    dot->min_roundness = 0.35f;
    dot->min_redness = 25.0f;

    config->clip.seconds = 60.0;
    config->clip.keep = 5;

    LoopConfig *loop = &config->loop;
    loop->control_dt_sec = 0.03f;
    loop->loop_sleep_us = 30000;
    loop->camera_deadman_sec = 2.0;
    loop->inference_divider_idle = 6;
    loop->inference_divider_detect = 3;
    loop->inference_divider_active = 1;
    loop->scene_fresh_idle_sec = 1.0;
    loop->scene_fresh_active_sec = 0.5;

    config->presence.confirm_frames = 2;
    config->presence.absent_frames = 8;

    SupervisorConfig *sup = &config->supervisor;
    sup->detect_confirm_sec = 0.25;
    sup->detect_timeout_sec = 1.5;
    sup->wake_timeout_sec = 3.0;
    sup->bait_window_sec = 60.0;
    sup->empty_room_timeout_sec = 30.0;
    sup->disengage_timeout_sec = 10.0;
    sup->sleep_to_idle_sec = 0.1;

    config->bait.default_radius_x = 48.0f;
    config->bait.default_radius_y = 24.0f;
    config->bait.orbit_speed = 2.8f;

    config->scan.min_speed_deg_per_sec = 8.0f;
    config->scan.max_speed_deg_per_sec = 30.0f;
    config->scan.pan_range_deg = 45.0f;
    config->scan.tilt_range_deg = 30.0f;

    config->encoder.transitions_per_detent = 4;
    config->encoder.reverse = false;
    config->encoder.switch_debounce_ms = 20;
    config->encoder.long_press_ms = 800;

    config->play.mode = PLAY_MODE_AUTO;
    config->play.game_minutes = 10.0;
    config->play.catch_wait_sec = 8.0;
    config->play.rest_minutes = 20.0;
    config->play.daily_minutes = 0.0;
    config->play.hours = PLAY_HOURS_ANY;
    config->play.start_hour = 8;
    config->play.end_hour = 22;

    GameConfig *game = &config->game;
    game->mode = GAME_MODE_AUTO;
    game->circling_enabled = true;
    game->stare_dart_enabled = true;
    game->zigzag_enabled = true;
    game->dodge_enabled = true;
    game->rest_enabled = true;
    game->switch_min_sec = 10.0f;
    game->switch_max_sec = 25.0f;
    game->engagement_bias_percent = 50.0f;
    game->circling_laps_per_sec = 0.65f;
    game->circling_size = 1.15f;
    game->stare_min_sec = 1.5f;
    game->stare_max_sec = 6.0f;
    game->dart_distance_bodies = 3.0f;
    game->zigzag_shake_sec = 2.5f;
    game->zigzag_width_bodies = 0.45f;
    game->dodge_trigger_bodies_per_sec = 1.0f;
    game->dodge_distance_bodies = 1.6f;
    config->ui.menu_timeout_sec = 30.0;
    config->ui.summary_sec = 120.0;
    config->ui.touch_orientation = 0;
    config->ui.touch_scale_x = 1.0f;
    config->ui.touch_offset_x = 0.0f;
    config->ui.touch_scale_y = 1.0f;
    config->ui.touch_offset_y = 0.0f;
    config->ui.screen_fix = 0;
}

static int parse_brightness_percent(const char *arg, unsigned int *brightness_percent) {
    if (arg == NULL || brightness_percent == NULL) {
        return -1;
    }

    errno = 0;
    char *end = NULL;
    unsigned long parsed = strtoul(arg, &end, 10);
    if (errno != 0 || end == arg || *end != '\0' || parsed > 100UL) {
        return -1;
    }

    *brightness_percent = (unsigned int)parsed;
    return 0;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s <nbg> [camera_device] [laser_brightness_percent] [--analog] [--test] [--screen-test]\n"
            "       [--camera-test] [--camera auto|usb|csi] [--config FILE] [--history FILE] [--clips DIR]\n"
            "  nbg: path to YOLOv5 .nb model\n"
            "  camera_device: optional V4L2 node (default: /dev/video0), or a GStreamer pipeline ending in appsink\n"
            "  --camera: a USB camera (V4L2) or the Radxa Camera 4K on the CSI port (GStreamer with the ISP);\n"
            "            auto (default) tells them apart by the node's driver\n"
            "  laser_brightness_percent: optional integer 0..100 (default: 100)\n"
            "  --analog: use 50 Hz PWM timing for analog servos (default: 333 Hz for digital servos)\n"
            "  --test: run a 3-cycle smooth circular servo test and exit\n"
            "  --screen-test: show colour bars on the hat's screen and print touches until Ctrl+C\n"
            "  --camera-test: read the camera alone for 5 s, print its frame rate and save a picture to\n"
            "                 /tmp/gatoino-camera.jpg\n"
            "  --config FILE: settings file (default /etc/gatoino/settings.conf; 'none' disables)\n"
            "  --history FILE: game history CSV (default /var/lib/gatoino/history.csv; 'none' disables)\n"
            "  --clips DIR: where Record a clip saves (default /var/lib/gatoino/clips; 'none' disables)\n"
            "  GATOINO_CAMERA_PIPELINE (environment): a GStreamer pipeline ending in appsink, used instead\n"
            "                 of camera_device\n",
            argv0);
}

int config_parse_args(GatoinoConfig *config, int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return -1;
    }

    config->model_path = argv[1];

    int positional_seen = 0;
    for (int i = 2; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--test") == 0) {
            config->servo_test_mode = true;
            continue;
        }
        if (strcmp(arg, "--screen-test") == 0) {
            config->screen_test_mode = true;
            continue;
        }
        if (strcmp(arg, "--camera-test") == 0) {
            config->camera_test_mode = true;
            continue;
        }
        if (strcmp(arg, "--analog") == 0) {
            config->servo.analog_mode = true;
            continue;
        }
        if (strcmp(arg, "--camera") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return -1;
            }
            const char *kind = argv[++i];
            if (strcmp(kind, "auto") == 0) config->hardware.camera_type = CAMERA_AUTO;
            else if (strcmp(kind, "usb") == 0 || strcmp(kind, "v4l2") == 0) config->hardware.camera_type = CAMERA_V4L2;
            else if (strcmp(kind, "csi") == 0) config->hardware.camera_type = CAMERA_CSI;
            else {
                fprintf(stderr, "Unknown camera type '%s': use auto, usb or csi.\n", kind);
                return -1;
            }
            continue;
        }
        if (strcmp(arg, "--config") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return -1;
            }
            const char *path = argv[++i];
            config->settings_path = (strcmp(path, "none") == 0) ? NULL : path;
            continue;
        }
        if (strcmp(arg, "--history") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return -1;
            }
            const char *path = argv[++i];
            config->history_path = (strcmp(path, "none") == 0) ? NULL : path;
            continue;
        }
        if (strcmp(arg, "--clips") == 0) {
            if (i + 1 >= argc) {
                print_usage(argv[0]);
                return -1;
            }
            const char *path = argv[++i];
            config->clips_dir = (strcmp(path, "none") == 0) ? NULL : path;
            continue;
        }

        if (positional_seen == 0) {
            // Backward compatible: allow <nbg> <brightness> or <nbg> <camera>.
            if (parse_brightness_percent(arg, &config->laser.brightness_percent) == 0) {
                positional_seen = 2;
                continue;
            }
            config->hardware.camera_device = arg;
            positional_seen = 1;
            continue;
        }

        if (positional_seen == 1) {
            if (parse_brightness_percent(arg, &config->laser.brightness_percent) == 0) {
                positional_seen = 2;
                continue;
            }

            fprintf(stderr,
                    "Invalid laser_brightness_percent '%s'. Expected integer 0..100.\n",
                    arg);
            return -1;
        }

        fprintf(stderr, "Unexpected argument '%s'.\n", arg);
        return -1;
    }

    return 0;
}

unsigned int config_servo_frequency_hz(const GatoinoConfig *config) {
    return config->servo.analog_mode ? config->servo.analog_frequency_hz
                                     : config->servo.digital_frequency_hz;
}

float config_servo_speed_deg_per_sec(const GatoinoConfig *config) {
    return config->servo.analog_mode ? config->servo.analog_speed_deg_per_sec
                                     : config->servo.digital_speed_deg_per_sec;
}
