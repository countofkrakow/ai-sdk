#include "hw/rig.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int rig_open(Rig *rig, const HardwareConfig *hw, unsigned int servo_frequency_hz) {
    memset(rig, 0, sizeof(*rig));
    rig->pan_channel = hw->pan_servo_channel;
    rig->tilt_channel = hw->tilt_servo_channel;

    // Servo signals first, centred, so the servos see a valid pulse the
    // moment their rails come up.
    if (pca9685_open(&rig->pca, hw->i2c_device, (uint8_t)hw->pca9685_address,
                     servo_frequency_hz, hw->pca9685_osc_hz) < 0 ||
        rig_set_angles(rig, 0.0f, 0.0f) < 0) {
        fprintf(stderr,
                "Servo init failed: PCA9685 at %s address 0x%02x. Enable the TWI7 overlay "
                "(header pins 3/5) in rsetup and check with: i2cdetect -y %s\n",
                hw->i2c_device, hw->pca9685_address,
                strrchr(hw->i2c_device, '-') ? strrchr(hw->i2c_device, '-') + 1 : hw->i2c_device);
        rig_close(rig);
        return -1;
    }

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

    if (rig_set_laser(rig, false) < 0 || rig_set_rails(rig, true) < 0) {
        rig_close(rig);
        return -1;
    }
    return 0;
}

void rig_close(Rig *rig) {
    // Laser off first, then stop servo pulses before the rails are cut.
    mosfet_gpio_set(&rig->laser, false);
    pca9685_close(&rig->pca);
    mosfet_gpio_close(&rig->pan_power);
    mosfet_gpio_close(&rig->tilt_power);
    mosfet_gpio_close(&rig->laser);
}

int rig_set_angles(Rig *rig, float pan_deg, float tilt_deg) {
    const int pan_rc = pca9685_set_pulse_ns(&rig->pca, rig->pan_channel, servo_angle_to_pulse_ns(pan_deg));
    const int tilt_rc = pca9685_set_pulse_ns(&rig->pca, rig->tilt_channel, servo_angle_to_pulse_ns(tilt_deg));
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
            "Servo probe complete. Main menu > Hardware check > Calibrate aim fixes reversed or swapped servos.\n");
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
