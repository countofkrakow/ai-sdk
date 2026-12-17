#include "hw/rig.h"

#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static void print_pwm_sysfs_overview(void) {
    DIR *dir = opendir("/sys/class/pwm");
    if (dir == NULL) {
        fprintf(stderr, "PWM debug: /sys/class/pwm is unavailable on this system.\n");
        return;
    }

    fprintf(stderr, "PWM debug: discovered pwmchips in /sys/class/pwm:\n");
    struct dirent *entry = NULL;
    while ((entry = readdir(dir)) != NULL) {
        if (strncmp(entry->d_name, "pwmchip", 7) != 0) {
            continue;
        }

        char npwm_path[300];
        snprintf(npwm_path, sizeof(npwm_path), "/sys/class/pwm/%s/npwm", entry->d_name);
        FILE *f = fopen(npwm_path, "r");
        int npwm = -1;
        if (f != NULL) {
            if (fscanf(f, "%d", &npwm) != 1) {
                npwm = -1;
            }
            fclose(f);
        }

        fprintf(stderr, "  - %s (npwm=%d)\n", entry->d_name, npwm);
    }
    closedir(dir);

    fprintf(stderr,
            "PWM debug: verify overlays are loaded and map PAN/TILT to valid channel indices.\n"
            "           example overlays: sun60iw2p1-pwm1-1 and sun60iw2p1-pwm1-2.\n");
}

int rig_open(Rig *rig, const HardwareConfig *hw, unsigned long long servo_period_ns) {
    memset(rig, 0, sizeof(*rig));

    if (mosfet_gpio_open(&rig->pan_power, hw->gpiochip_path, hw->pan_power_gpio_line, false) < 0 ||
        mosfet_gpio_open(&rig->tilt_power, hw->gpiochip_path, hw->tilt_power_gpio_line, false) < 0 ||
        mosfet_gpio_open(&rig->laser, hw->gpiochip_path, hw->laser_gpio_line, false) < 0) {
        rig_close(rig);
        return -1;
    }
    fprintf(stderr,
            "GPIO mapping: pan_power=%s line %u, tilt_power=%s line %u, laser=%s line %u.\n",
            hw->gpiochip_path, hw->pan_power_gpio_line,
            hw->gpiochip_path, hw->tilt_power_gpio_line,
            hw->gpiochip_path, hw->laser_gpio_line);

    if (rig_set_rails(rig, true) < 0 || rig_set_laser(rig, false) < 0) {
        rig_close(rig);
        return -1;
    }

    if (servo_pwm_open(&rig->pan_pwm, hw->pan_pwm_chip, hw->pan_pwm_channel, servo_period_ns) < 0 ||
        servo_pwm_open(&rig->tilt_pwm, hw->tilt_pwm_chip, hw->tilt_pwm_channel, servo_period_ns) < 0 ||
        rig_set_angles(rig, 0.0f, 0.0f) < 0 ||
        servo_pwm_enable(&rig->pan_pwm) < 0 ||
        servo_pwm_enable(&rig->tilt_pwm) < 0) {
        fprintf(stderr,
                "Servo init failed for configured PAN(chip=%u,channel=%u) TILT(chip=%u,channel=%u).\n",
                hw->pan_pwm_chip, hw->pan_pwm_channel, hw->tilt_pwm_chip, hw->tilt_pwm_channel);
        print_pwm_sysfs_overview();
        rig_close(rig);
        return -1;
    }

    // Centre while the laser stays safely off until the supervisor arms it.
    if (rig_set_angles(rig, 0.0f, 0.0f) < 0) {
        rig_close(rig);
        return -1;
    }
    return 0;
}

void rig_close(Rig *rig) {
    // Laser off first, then PWM off before the rails are cut.
    mosfet_gpio_set(&rig->laser, false);
    servo_pwm_close(&rig->pan_pwm);
    servo_pwm_close(&rig->tilt_pwm);
    mosfet_gpio_close(&rig->pan_power);
    mosfet_gpio_close(&rig->tilt_power);
    mosfet_gpio_close(&rig->laser);
}

int rig_set_angles(Rig *rig, float pan_deg, float tilt_deg) {
    const int pan_rc = servo_pwm_set_angle(&rig->pan_pwm, pan_deg);
    const int tilt_rc = servo_pwm_set_angle(&rig->tilt_pwm, tilt_deg);
    return (pan_rc < 0 || tilt_rc < 0) ? -1 : 0;
}

int rig_set_rails(Rig *rig, bool powered) {
    if (mosfet_gpio_set(&rig->pan_power, powered) < 0 ||
        mosfet_gpio_set(&rig->tilt_power, powered) < 0) {
        return -1;
    }
    return 0;
}

int rig_set_laser(Rig *rig, bool on) {
    return mosfet_gpio_set(&rig->laser, on);
}

void rig_probe_signs_of_life(Rig *rig) {
    fprintf(stderr,
            "Servo probe: testing original mappings with visible pan/tilt motion...\n");

    // Pan sweep around center while tilt is held neutral.
    const float pan_probe_points[] = {-20.0f, 20.0f, 0.0f};
    for (unsigned int i = 0; i < sizeof(pan_probe_points) / sizeof(pan_probe_points[0]); ++i) {
        rig_set_angles(rig, pan_probe_points[i], 0.0f);
        usleep(220000);
    }

    // Tilt sweep around center while pan is held neutral.
    const float tilt_probe_points[] = {-15.0f, 15.0f, 0.0f};
    for (unsigned int i = 0; i < sizeof(tilt_probe_points) / sizeof(tilt_probe_points[0]); ++i) {
        rig_set_angles(rig, 0.0f, tilt_probe_points[i]);
        usleep(220000);
    }

    fprintf(stderr,
            "Servo probe complete. If movement looked swapped, swap the pan/tilt channels in config.cpp.\n");
}

void rig_run_servo_test(Rig *rig) {
    fprintf(stderr, "Servo test mode: drawing 3 smooth circles...\n");

    const float pan_radius_deg = 25.0f;
    const float tilt_radius_deg = 15.0f;
    const int steps_per_circle = 72;

    for (int cycle = 0; cycle < 3; ++cycle) {
        fprintf(stderr, "Servo test: circle %d/3\n", cycle + 1);
        for (int step = 0; step < steps_per_circle; ++step) {
            float t = (2.0f * (float)M_PI * (float)step) / (float)steps_per_circle;
            rig_set_angles(rig, pan_radius_deg * cosf(t), tilt_radius_deg * sinf(t));
            usleep(25000);
        }

        // Pause briefly between circles so each pass is visually distinct.
        sleep(1);
    }

    rig_set_angles(rig, 0.0f, 0.0f);
    // Let both axes settle at center before PWM is disabled/power rails are cut.
    usleep(400000);
    fprintf(stderr, "Servo test mode complete.\n");
}

void rig_run_laser_alignment(Rig *rig) {
    // 1) Draw horizontal center line with laser ON.
    // 2) Turn laser OFF while repositioning to vertical start.
    // 3) Draw vertical center line with laser ON.
    const int steps = 26;

    rig_set_laser(rig, true);
    for (int i = 0; i <= steps; ++i) {
        float t = (float)i / (float)steps;
        rig_set_angles(rig, -35.0f + 70.0f * t, 0.0f);
        usleep(35000);
    }

    rig_set_laser(rig, false);
    rig_set_angles(rig, 0.0f, -30.0f);
    usleep(180000);

    rig_set_laser(rig, true);
    for (int i = 0; i <= steps; ++i) {
        float t = (float)i / (float)steps;
        rig_set_angles(rig, 0.0f, -30.0f + 60.0f * t);
        usleep(35000);
    }
    rig_set_laser(rig, false);
}
