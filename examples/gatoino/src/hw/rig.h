#ifndef GATOINO_HW_RIG_H_
#define GATOINO_HW_RIG_H_

#include "config.h"
#include "hw/pca9685.h"
#include "hw/servo_control.h"

/*
 * The physical laser rig on the v4 hat: pan/tilt servos on the PCA9685,
 * their MOSFET-switched power rails, and the laser MOSFET.
 * The main control thread is the only caller, so none of this is locked.
 */
struct Rig {
    Pca9685 pca;
    unsigned int pan_channel;
    unsigned int tilt_channel;
    MosfetPowerGpio pan_power;
    MosfetPowerGpio tilt_power;
    MosfetPowerGpio laser;
};

// Opens the PCA9685 (servos centred) and GPIO lines (rails on, laser off).
// On failure everything already opened is closed again and -1 is returned.
int rig_open(Rig *rig, const HardwareConfig *hw, unsigned int servo_frequency_hz);

// Stops servo pulses before cutting the rails to avoid shutdown jerks; laser ends off.
void rig_close(Rig *rig);

int rig_set_angles(Rig *rig, float pan_deg, float tilt_deg);
int rig_set_rails(Rig *rig, bool powered);
int rig_set_laser(Rig *rig, bool on);

// Small visible pan then tilt wiggle so a person can see the servos respond.
void rig_probe_signs_of_life(Rig *rig);

// --test mode: three smooth circles, then centre and settle.
void rig_run_servo_test(Rig *rig);

// Draws a horizontal then vertical centre line with the laser. Not used by the
// main loop yet; kept for the setup menu in a later phase.
void rig_run_laser_alignment(Rig *rig);

#endif
