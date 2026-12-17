#include "hw/servo_control.h"

#include <stdio.h>

#include "util/common.h"

unsigned long long servo_angle_to_pulse_ns(float angle_deg) {
    const float clamped = clampf(angle_deg, -45.0f, 45.0f);
    const float ratio = (clamped + 45.0f) / 90.0f;
    return (unsigned long long)(1000000.0f + ratio * 1000000.0f);
}

int mosfet_gpio_open(struct MosfetPowerGpio *mosfet_gpio, const char *chip_path, unsigned int line, bool active_low) {
    mosfet_gpio->handle = gpio_new();
    if (mosfet_gpio->handle == NULL) {
        fprintf(stderr, "gpio_new failed for %s line=%u\n", chip_path, line);
        return -1;
    }

    mosfet_gpio->chip_path = chip_path;
    mosfet_gpio->line = line;
    mosfet_gpio->active_low = active_low;

    if (gpio_open(mosfet_gpio->handle, chip_path, line, GPIO_DIR_OUT_LOW) < 0) {
        fprintf(stderr, "gpio_open failed for %s line=%u\n", chip_path, line);
        gpio_free(mosfet_gpio->handle);
        mosfet_gpio->handle = NULL;
        return -1;
    }

    return 0;
}

int mosfet_gpio_set(struct MosfetPowerGpio *mosfet_gpio, bool enabled) {
    if (mosfet_gpio->handle == NULL) {
        return -1;
    }

    const bool level = mosfet_gpio->active_low ? !enabled : enabled;
    if (gpio_write(mosfet_gpio->handle, level) < 0) {
        fprintf(stderr, "gpio_write failed for %s line=%u\n", mosfet_gpio->chip_path, mosfet_gpio->line);
        return -1;
    }

    return 0;
}

void mosfet_gpio_close(struct MosfetPowerGpio *mosfet_gpio) {
    if (mosfet_gpio->handle == NULL) {
        return;
    }

    mosfet_gpio_set(mosfet_gpio, false);
    gpio_close(mosfet_gpio->handle);
    gpio_free(mosfet_gpio->handle);
    mosfet_gpio->handle = NULL;
}
