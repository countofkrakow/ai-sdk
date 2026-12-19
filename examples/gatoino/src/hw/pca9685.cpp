#include "hw/pca9685.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

namespace {

const uint8_t REG_MODE1 = 0x00;
const uint8_t REG_MODE2 = 0x01;
const uint8_t REG_LED0_ON_L = 0x06;
const uint8_t REG_ALL_LED_ON_L = 0xFA;
const uint8_t REG_PRESCALE = 0xFE;

const uint8_t MODE1_RESTART = 0x80;
const uint8_t MODE1_AI = 0x20;      // register auto-increment
const uint8_t MODE1_SLEEP = 0x10;
const uint8_t MODE2_OUTDRV = 0x04;  // totem-pole outputs

const uint8_t LED_FULL_BIT = 0x10;  // bit 4 of *_ON_H / *_OFF_H

int write_bytes(Pca9685 *pca, uint8_t reg, const uint8_t *data, size_t len) {
    uint8_t buf[5];
    if (len > sizeof(buf) - 1) {
        return -1;
    }
    buf[0] = reg;
    memcpy(&buf[1], data, len);
    struct i2c_msg msg;
    msg.addr = pca->address;
    msg.flags = 0;
    msg.len = (uint16_t)(len + 1);
    msg.buf = buf;
    if (i2c_transfer(pca->i2c, &msg, 1) < 0) {
        fprintf(stderr, "PCA9685: write to reg 0x%02x failed: %s\n", reg, i2c_errmsg(pca->i2c));
        return -1;
    }
    return 0;
}

int write_reg(Pca9685 *pca, uint8_t reg, uint8_t value) {
    return write_bytes(pca, reg, &value, 1);
}

int write_led(Pca9685 *pca, uint8_t base_reg, uint16_t on, uint16_t off) {
    const uint8_t data[4] = {
        (uint8_t)(on & 0xFF), (uint8_t)(on >> 8),
        (uint8_t)(off & 0xFF), (uint8_t)(off >> 8),
    };
    return write_bytes(pca, base_reg, data, sizeof(data));
}

}  // namespace

int pca9685_open(Pca9685 *pca, const char *i2c_device, uint8_t address,
                 unsigned int frequency_hz, unsigned int osc_hz) {
    memset(pca, 0, sizeof(*pca));
    pca->address = address;

    if (frequency_hz == 0 || osc_hz == 0) {
        fprintf(stderr, "PCA9685: invalid frequency %u Hz / oscillator %u Hz\n", frequency_hz, osc_hz);
        return -1;
    }

    pca->i2c = i2c_new();
    if (pca->i2c == NULL) {
        return -1;
    }
    if (i2c_open(pca->i2c, i2c_device) < 0) {
        fprintf(stderr, "PCA9685: cannot open %s: %s\n", i2c_device, i2c_errmsg(pca->i2c));
        i2c_free(pca->i2c);
        pca->i2c = NULL;
        return -1;
    }

    // prescale = round(osc / (4096 * f)) - 1, limited to the chip's 3..255.
    long prescale = lround((double)osc_hz / (4096.0 * (double)frequency_hz)) - 1;
    if (prescale < 3) prescale = 3;
    if (prescale > 255) prescale = 255;
    pca->period_ns = (unsigned long long)((double)(prescale + 1) * 4096.0 * 1e9 / (double)osc_hz);

    // Outputs off, then sleep (required to change the prescaler), set it,
    // wake, wait for the oscillator, restart with auto-increment.
    if (write_led(pca, REG_ALL_LED_ON_L, 0, (uint16_t)LED_FULL_BIT << 8) < 0 ||
        write_reg(pca, REG_MODE2, MODE2_OUTDRV) < 0 ||
        write_reg(pca, REG_MODE1, MODE1_SLEEP | MODE1_AI) < 0 ||
        write_reg(pca, REG_PRESCALE, (uint8_t)prescale) < 0 ||
        write_reg(pca, REG_MODE1, MODE1_AI) < 0) {
        fprintf(stderr, "PCA9685: no response at %s address 0x%02x. Is the TWI7 overlay enabled?\n",
                i2c_device, address);
        pca9685_close(pca);
        return -1;
    }
    usleep(1000);
    if (write_reg(pca, REG_MODE1, MODE1_RESTART | MODE1_AI) < 0) {
        pca9685_close(pca);
        return -1;
    }

    fprintf(stderr, "PCA9685: %s @0x%02x, requested %u Hz, prescale %ld, period %.3f ms\n",
            i2c_device, address, frequency_hz, prescale, (double)pca->period_ns / 1e6);
    return 0;
}

int pca9685_set_pulse_ns(Pca9685 *pca, unsigned int channel, unsigned long long pulse_ns) {
    if (pca->i2c == NULL || channel > 15 || pca->period_ns == 0) {
        return -1;
    }
    unsigned long long counts = (pulse_ns * 4096ULL + pca->period_ns / 2) / pca->period_ns;
    if (counts > 4095) counts = 4095;
    return write_led(pca, (uint8_t)(REG_LED0_ON_L + 4 * channel), 0, (uint16_t)counts);
}

int pca9685_channel_off(Pca9685 *pca, unsigned int channel) {
    if (pca->i2c == NULL || channel > 15) {
        return -1;
    }
    return write_led(pca, (uint8_t)(REG_LED0_ON_L + 4 * channel), 0, (uint16_t)LED_FULL_BIT << 8);
}

int pca9685_all_off(Pca9685 *pca) {
    if (pca->i2c == NULL) {
        return -1;
    }
    return write_led(pca, REG_ALL_LED_ON_L, 0, (uint16_t)LED_FULL_BIT << 8);
}

void pca9685_close(Pca9685 *pca) {
    if (pca->i2c == NULL) {
        return;
    }
    // Best effort: stop pulses and put the oscillator to sleep.
    write_led(pca, REG_ALL_LED_ON_L, 0, (uint16_t)LED_FULL_BIT << 8);
    write_reg(pca, REG_MODE1, MODE1_SLEEP | MODE1_AI);
    i2c_close(pca->i2c);
    i2c_free(pca->i2c);
    pca->i2c = NULL;
}
