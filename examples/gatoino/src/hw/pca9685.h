#ifndef GATOINO_HW_PCA9685_H_
#define GATOINO_HW_PCA9685_H_

#include <stdint.h>

#include "hw/periphery_compat.h"

/*
 * Minimal PCA9685 16-channel PWM driver over Linux i2c-dev (libperiphery).
 * The v4 hat drives both servos from it; /OE is tied low and A0..A5 to GND
 * (address 0x40).
 */
struct Pca9685 {
    i2c_t *i2c;
    uint8_t address;
    unsigned long long period_ns;  // actual output period after prescaling
};

// Opens the bus, sets the output frequency and leaves every channel off.
// osc_hz is the PCA9685 oscillator (25 MHz nominal; trim to calibrate).
int pca9685_open(Pca9685 *pca, const char *i2c_device, uint8_t address,
                 unsigned int frequency_hz, unsigned int osc_hz);

// High time for one channel, in nanoseconds (clamped to the period).
int pca9685_set_pulse_ns(Pca9685 *pca, unsigned int channel, unsigned long long pulse_ns);

// Drives one channel / all channels constantly low (no pulses).
int pca9685_channel_off(Pca9685 *pca, unsigned int channel);
int pca9685_all_off(Pca9685 *pca);

// All outputs off, oscillator asleep, bus closed. Safe on a closed handle.
void pca9685_close(Pca9685 *pca);

#endif
