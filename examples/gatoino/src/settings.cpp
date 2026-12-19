#include "settings.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/platform.h"

namespace {

const char *const kPlayModes[] = {"Auto", "Off", NULL};
const char *const kOnOff[] = {"Off", "On", NULL};
const char *const kPlayHours[] = {"Any time", "Set hours", NULL};
const char *const kClockHours[] = {
    "0:00", "1:00", "2:00", "3:00", "4:00", "5:00", "6:00", "7:00", "8:00", "9:00", "10:00", "11:00",
    "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00", "19:00", "20:00", "21:00", "22:00", "23:00",
    NULL,
};
const char *const kGameModes[] = {"Auto (rotate)", "Circling", "Stare & dart", "Zig-zag", NULL};
// Indexed by TouchOrientation bits.
const char *const kTouchOrientations[] = {
    "Normal", "Mirror L-R", "Mirror U-D", "Turned 180", "Swap X/Y", "Swap, mirror L-R", "Swap, mirror U-D",
    "Swap, turned 180", NULL,
};

// Indexed by CameraFlip.
const char *const kCameraFlips[] = {"Normal", "Turned 180", "Mirror L-R", "Mirror U-D", NULL};

// Indexed by ScreenFix bits.
const char *const kScreenFixes[] = {
    "Normal", "Turned 180", "Inverted", "Turned, inverted", "Red/blue swapped", "Turned, R/B swapped",
    "Inverted, R/B swapped", "Turned, inv., R/B swap", NULL,
};

#define CFG(field) offsetof(GatoinoConfig, field)

// key, group, label, type, offset, min, max, step, decimals, unit, choices, needs_restart, help
const SettingDef kSettings[] = {
    {"play.mode", "Play", "Play", SETTING_CHOICE, CFG(play.mode), 0, 1, 1, 0, "", kPlayModes, false,
     "Auto plays when a cat shows up. Off keeps the laser off and the servos centred, but still watches."},

    {"play.game_minutes", "Play time", "Game length", SETTING_DOUBLE, CFG(play.game_minutes),
     0, 60, 0.5, 1, "min", NULL, false,
     "After this much play the game ends with a catch: the dot slows and settles by the cat to be pounced on. "
     "0 = no limit."},
    {"play.catch_wait_sec", "Play time", "Catch wait", SETTING_DOUBLE, CFG(play.catch_wait_sec),
     2, 30, 1, 0, "s", NULL, false,
     "How long the dot holds still by the cat for the pounce before the laser goes off anyway."},
    {"play.rest_minutes", "Play time", "Rest between games", SETTING_DOUBLE, CFG(play.rest_minutes),
     0, 240, 1, 0, "min", NULL, false,
     "After a game ends with a catch, no new game starts for this long, even with the cat in view."},
    {"play.daily_minutes", "Play time", "Daily limit", SETTING_DOUBLE, CFG(play.daily_minutes),
     0, 480, 5, 0, "min", NULL, false,
     "Most play in a day. When it's used up, the game ends with a catch and the toy rests until midnight. "
     "0 = no limit."},
    {"play.hours", "Play time", "Play hours", SETTING_CHOICE, CFG(play.hours), 0, 1, 1, 0, "", kPlayHours, false,
     "Any time, or only between Start at and Stop at (local time). A game running at Stop at ends with a catch."},
    {"play.start_hour", "Play time", "Start at", SETTING_CHOICE, CFG(play.start_hour), 0, 23, 1, 0, "", kClockHours,
     false, "With Set hours: the toy may start playing from this hour."},
    {"play.end_hour", "Play time", "Stop at", SETTING_CHOICE, CFG(play.end_hour), 0, 23, 1, 0, "", kClockHours,
     false, "With Set hours: no play from this hour on. Earlier than Start at means past midnight."},

    {"laser.brightness_percent", "Laser", "Brightness", SETTING_UINT, CFG(laser.brightness_percent),
     0, 100, 10, 0, "%", NULL, false,
     "How bright the dot is. Lower is gentler; higher is easier to see on light floors."},
    {"laser.touch_hold_sec", "Laser", "Touch hold", SETTING_DOUBLE, CFG(laser.touch_hold_sec),
     0, 30, 1, 0, "s", NULL, false,
     "After you lift your finger on the live view, the dot stays put this long before the toy takes over."},
    {"laser.keep_out_margin_px", "Laser", "Keep-out margin", SETTING_FLOAT, CFG(laser.keep_out_margin_px),
     8, 80, 2, 0, "px", NULL, false,
     "The dot and its path stay at least this far outside every cat and person box."},

    {"servo.tracking_gain", "Motion", "Tracking gain", SETTING_FLOAT, CFG(servo.tracking_gain),
     2, 40, 1, 0, "", NULL, false,
     "How hard the laser corrects toward its target. Higher is snappier; too high makes it wobble."},
    {"servo.digital_speed_deg_per_sec", "Motion", "Avg speed (digital)", SETTING_FLOAT, CFG(servo.digital_speed_deg_per_sec),
     20, 600, 10, 0, "deg/s", NULL, false,
     "Average laser speed while playing, digital servos. The speed varies around it (Speed variation)."},
    {"servo.analog_speed_deg_per_sec", "Motion", "Avg speed (analog)", SETTING_FLOAT, CFG(servo.analog_speed_deg_per_sec),
     20, 600, 10, 0, "deg/s", NULL, false,
     "Average laser speed while playing, analog servos. The speed varies around it (Speed variation)."},
    {"servo.speed_variation_percent", "Motion", "Speed variation", SETTING_FLOAT, CFG(servo.speed_variation_percent),
     0, 100, 5, 0, "%", NULL, false,
     "How much the play speed wanders around the average, from slow creeps to fast bursts. 0 = steady."},
    {"servo.limit_deg", "Motion", "Travel limit", SETTING_FLOAT, CFG(servo.limit_deg),
     10, 45, 1, 0, "deg", NULL, false,
     "How far the servos may turn from centre, each way. Lower keeps the dot in a smaller area."},
    {"scan.min_speed_deg_per_sec", "Motion", "Scan speed min", SETTING_FLOAT, CFG(scan.min_speed_deg_per_sec),
     1, 90, 1, 0, "deg/s", NULL, false,
     "Slowest sweep while the toy looks around for a cat after waking."},
    {"scan.max_speed_deg_per_sec", "Motion", "Scan speed max", SETTING_FLOAT, CFG(scan.max_speed_deg_per_sec),
     1, 90, 1, 0, "deg/s", NULL, false,
     "Fastest sweep while the toy looks around for a cat after waking."},
    {"servo.analog_mode", "Motion", "Analog servos", SETTING_BOOL, CFG(servo.analog_mode),
     0, 1, 1, 0, "", kOnOff, true,
     "Drive 50 Hz analog servos (like the kit's MG90S) instead of 333 Hz digital ones. Takes effect after a restart. The package turns it on with --analog in /etc/default/gatoino, which wins over this."},

    {"supervisor.bait_window_sec", "Timing", "Bait window", SETTING_DOUBLE, CFG(supervisor.bait_window_sec),
     0, 600, 5, 0, "s", NULL, false,
     "After the cat leaves, keep luring it back this long while a person is around. 0 = no bait."},
    {"supervisor.empty_room_timeout_sec", "Timing", "Empty room stop", SETTING_DOUBLE, CFG(supervisor.empty_room_timeout_sec),
     5, 600, 5, 0, "s", NULL, false,
     "Stop playing when no cat or person has been seen for this long."},
    {"supervisor.disengage_timeout_sec", "Timing", "Cool-down", SETTING_DOUBLE, CFG(supervisor.disengage_timeout_sec),
     0, 300, 1, 0, "s", NULL, false,
     "Cool-down before sleeping. A cat seen during it starts play again."},
    {"supervisor.wake_timeout_sec", "Timing", "Wake timeout", SETTING_DOUBLE, CFG(supervisor.wake_timeout_sec),
     0.5, 60, 0.5, 1, "s", NULL, false,
     "After waking, give up and cool down if no cat turns up within this time."},
    {"supervisor.detect_confirm_sec", "Timing", "Wake confirm", SETTING_DOUBLE, CFG(supervisor.detect_confirm_sec),
     0, 5, 0.05, 2, "s", NULL, false,
     "How long a cat must be seen before the toy wakes. Higher ignores brief false alarms."},
    {"loop.camera_deadman_sec", "Timing", "Camera deadman", SETTING_DOUBLE, CFG(loop.camera_deadman_sec),
     0.5, 10, 0.5, 1, "s", NULL, false,
     "If the camera stops for this long, the laser and servo power are cut until it comes back."},

    {"presence.confirm_frames", "Detection", "Confirm frames", SETTING_INT, CFG(presence.confirm_frames),
     1, 8, 1, 0, "", NULL, false,
     "Detections in a row before a cat or person counts as there. Higher ignores flickers."},
    {"presence.absent_frames", "Detection", "Absent frames", SETTING_INT, CFG(presence.absent_frames),
     1, 32, 1, 0, "", NULL, false,
     "Missed detections in a row before a cat or person counts as gone."},
    {"loop.inference_divider_idle", "Detection", "Idle detect every", SETTING_INT, CFG(loop.inference_divider_idle),
     1, 30, 1, 0, "frames", NULL, false,
     "While asleep, look for a cat only every Nth camera frame. Higher saves power, wakes slower."},
    {"loop.inference_divider_detect", "Detection", "Wake detect every", SETTING_INT, CFG(loop.inference_divider_detect),
     1, 30, 1, 0, "frames", NULL, false,
     "While waking or cooling down, look every Nth frame."},

    {"dot.min_saturation", "Dot finder", "Min colour depth", SETTING_INT, CFG(dot.min_saturation),
     0, 255, 5, 0, "", NULL, false,
     "How deep a red counts as the dot. Lower finds a pale dot; higher ignores washed-out reds."},
    {"dot.min_brightness", "Dot finder", "Min brightness", SETTING_INT, CFG(dot.min_brightness),
     0, 255, 5, 0, "", NULL, false,
     "How bright a red counts as the dot. Higher ignores red things that aren't lit by the laser."},
    {"dot.hue_width", "Dot finder", "Hue range", SETTING_INT, CFG(dot.hue_width),
     1, 40, 1, 0, "", NULL, false,
     "How far from pure red the colour may drift. Wider finds orange or pink dots, and more false ones."},
    {"dot.min_area", "Dot finder", "Min size", SETTING_FLOAT, CFG(dot.min_area),
     1, 100, 1, 0, "px", NULL, false,
     "Smallest blob that counts as the dot, in square pixels."},
    {"dot.max_area", "Dot finder", "Max size", SETTING_FLOAT, CFG(dot.max_area),
     10, 3000, 10, 0, "px", NULL, false,
     "Largest blob that counts as the dot, in square pixels. Lower ignores big red things."},
    {"dot.min_roundness", "Dot finder", "Min roundness", SETTING_FLOAT, CFG(dot.min_roundness),
     0, 0.95, 0.05, 2, "", NULL, false,
     "How round the blob must be, 1 = a perfect circle. A dot smeared by fast moves is less round."},
    {"dot.min_redness", "Dot finder", "Min redness", SETTING_FLOAT, CFG(dot.min_redness),
     0, 200, 5, 0, "", NULL, false,
     "How much red must beat green and blue at the blob's centre. Higher ignores white glare."},

    {"clip.seconds", "Clips", "Clip length", SETTING_DOUBLE, CFG(clip.seconds),
     10, 300, 10, 0, "s", NULL, false,
     "How long Record a clip records before it stops by itself."},
    {"clip.keep", "Clips", "Clips kept", SETTING_INT, CFG(clip.keep),
     1, 50, 1, 0, "", NULL, false,
     "How many clips stay on the toy. Recording one more deletes the oldest."},

    {"bait.orbit_speed", "Bait", "Orbit speed", SETTING_FLOAT, CFG(bait.orbit_speed),
     0.2, 10, 0.1, 1, "rad/s", NULL, false,
     "How fast the lure circles where the cat was last seen, in radians a second."},
    {"bait.default_radius_x", "Bait", "Orbit width", SETTING_FLOAT, CFG(bait.default_radius_x),
     10, 200, 2, 0, "px", NULL, false,
     "Width of the lure circle when the cat's size is unknown."},
    {"bait.default_radius_y", "Bait", "Orbit height", SETTING_FLOAT, CFG(bait.default_radius_y),
     10, 200, 2, 0, "px", NULL, false,
     "Height of the lure circle when the cat's size is unknown."},

    {"encoder.reverse", "Knob", "Reverse direction", SETTING_BOOL, CFG(encoder.reverse),
     0, 1, 1, 0, "", kOnOff, true,
     "Swap which way the knob scrolls. Takes effect after a restart."},
    {"encoder.long_press_ms", "Knob", "Long press", SETTING_UINT, CFG(encoder.long_press_ms),
     300, 3000, 100, 0, "ms", NULL, true,
     "How long to hold the knob for 'back'. Takes effect after a restart."},

    // Main menu > Hardware check. Kept by Restore defaults: they describe how
    // this toy is built, not how it plays.
    {"servo.reverse_pan", "Hardware check", "Reverse pan", SETTING_BOOL, CFG(servo.reverse_pan),
     0, 1, 1, 0, "", kOnOff, false,
     "Flips left and right for the laser. Calibrate aim sets this; change it by hand only if the dot runs the wrong way."},
    {"servo.reverse_tilt", "Hardware check", "Reverse tilt", SETTING_BOOL, CFG(servo.reverse_tilt),
     0, 1, 1, 0, "", kOnOff, false,
     "Flips up and down for the laser. Calibrate aim sets this."},
    {"servo.swap_axes", "Hardware check", "Swap pan & tilt", SETTING_BOOL, CFG(servo.swap_axes),
     0, 1, 1, 0, "", kOnOff, false,
     "For servos plugged into each other's sockets. Calibrate aim sets this."},
    {"ui.screen_fix", "Hardware check", "Screen fix", SETTING_CHOICE, CFG(ui.screen_fix),
     0, SCREEN_FIX_COUNT - 1, 1, 0, "", kScreenFixes, false,
     "For a screen that shows the picture upside down or in the wrong colours. The Screen test finds the right one."},
    {"ui.touch_orientation", "Hardware check", "Touch orientation", SETTING_CHOICE, CFG(ui.touch_orientation),
     0, TOUCH_ORIENTATION_COUNT - 1, 1, 0, "", kTouchOrientations, false,
     "How touches are turned to line up with the screen. The Touch test finds the right one."},
    {"camera.flip", "Hardware check", "Camera picture", SETTING_CHOICE, CFG(hardware.camera_flip),
     0, CAMERA_FLIP_COUNT - 1, 1, 0, "", kCameraFlips, false,
     "For a camera mounted upside down or seen in a mirror: Laser & camera shows the picture. Calibrate aim again after a change."},

    // Written by Calibrate aim; not in any menu.
    {"calibration.x_per_deg", "Calibration", "Pan scale", SETTING_FLOAT, CFG(calibration.x_per_deg),
     0, 0.2, 0.00001, 5, "", NULL, false, "Frame widths the dot moves per degree of pan. 0 = not calibrated."},
    {"calibration.y_per_deg", "Calibration", "Tilt scale", SETTING_FLOAT, CFG(calibration.y_per_deg),
     0, 0.2, 0.00001, 5, "", NULL, false, "Frame heights the dot moves per degree of tilt."},
    {"calibration.center_x", "Calibration", "Centre x", SETTING_FLOAT, CFG(calibration.center_x),
     -1, 2, 0.001, 3, "", NULL, false, "Where the dot lands with the servos centred, in frame widths."},
    {"calibration.center_y", "Calibration", "Centre y", SETTING_FLOAT, CFG(calibration.center_y),
     -1, 2, 0.001, 3, "", NULL, false, "Where the dot lands with the servos centred, in frame heights."},
    // Written by the Touch test (after the touch orientation): screen = raw * scale + offset.
    {"ui.touch_scale_x", "Calibration", "Touch x scale", SETTING_FLOAT, CFG(ui.touch_scale_x),
     0.5, 2, 0.0001, 4, "", NULL, false, "Fine touch correction across the screen."},
    {"ui.touch_offset_x", "Calibration", "Touch x offset", SETTING_FLOAT, CFG(ui.touch_offset_x),
     -480, 480, 0.1, 1, "px", NULL, false, "Fine touch correction across the screen."},
    {"ui.touch_scale_y", "Calibration", "Touch y scale", SETTING_FLOAT, CFG(ui.touch_scale_y),
     0.5, 2, 0.0001, 4, "", NULL, false, "Fine touch correction down the screen."},
    {"ui.touch_offset_y", "Calibration", "Touch y offset", SETTING_FLOAT, CFG(ui.touch_offset_y),
     -320, 320, 0.1, 1, "px", NULL, false, "Fine touch correction down the screen."},

    // Main menu > Game modes.
    {"game.mode", "Game modes", "Mode", SETTING_CHOICE, CFG(game.mode), 0, 3, 1, 0, "", kGameModes, false,
     "Auto rotates through the modes that are on. Pick one mode to run only that one."},
    {"game.switch_min_sec", "Game modes", "Switch after (min)", SETTING_FLOAT, CFG(game.switch_min_sec),
     3, 120, 1, 0, "s", NULL, false,
     "Auto: the shortest time a mode runs before the next one takes over."},
    {"game.switch_max_sec", "Game modes", "Switch after (max)", SETTING_FLOAT, CFG(game.switch_max_sec),
     3, 120, 1, 0, "s", NULL, false,
     "Auto: the longest time a mode runs before the next one takes over."},
    {"game.engagement_bias_percent", "Game modes", "Favour engaging", SETTING_FLOAT, CFG(game.engagement_bias_percent),
     0, 100, 10, 0, "%", NULL, false,
     "Auto: how much the next mode leans toward the modes your cat moves most for. 0 = purely random."},
    {"game.rest_enabled", "Game modes", "Rest breaks", SETTING_BOOL, CFG(game.rest_enabled),
     0, 1, 1, 0, "", kOnOff, false,
     "A still break of 5-12 s about every 2 minutes, so the cat does not get overtired."},

    {"game.circling_enabled", "Circling", "In rotation", SETTING_BOOL, CFG(game.circling_enabled),
     0, 1, 1, 0, "", kOnOff, false,
     "Use circling when the mode is Auto. The dot orbits the cat."},
    {"game.circling_laps_per_sec", "Circling", "Speed", SETTING_FLOAT, CFG(game.circling_laps_per_sec),
     0.1, 2, 0.05, 2, "laps/s", NULL, false,
     "Average laps a second around the cat. It varies with Settings > Motion > Speed variation."},
    {"game.circling_size", "Circling", "Size", SETTING_FLOAT, CFG(game.circling_size),
     1, 2.5, 0.05, 2, "x", NULL, false,
     "Orbit size. 1.00 is the tightest orbit that still keeps clear of the cat."},

    {"game.stare_dart_enabled", "Stare & dart", "In rotation", SETTING_BOOL, CFG(game.stare_dart_enabled),
     0, 1, 1, 0, "", kOnOff, false,
     "Use stare & dart when the mode is Auto. The dot holds still, then darts somewhere new."},
    {"game.stare_min_sec", "Stare & dart", "Hold min", SETTING_FLOAT, CFG(game.stare_min_sec),
     0.5, 30, 0.5, 1, "s", NULL, false,
     "Shortest time the dot holds still before it darts."},
    {"game.stare_max_sec", "Stare & dart", "Hold max", SETTING_FLOAT, CFG(game.stare_max_sec),
     0.5, 30, 0.5, 1, "s", NULL, false,
     "Longest time the dot holds still before it darts."},
    {"game.dart_distance_bodies", "Stare & dart", "Dart distance", SETTING_FLOAT, CFG(game.dart_distance_bodies),
     1.5, 6, 0.5, 1, "bodies", NULL, false,
     "Furthest a dart lands from the cat, in cat body lengths."},

    {"game.zigzag_enabled", "Zig-zag", "In rotation", SETTING_BOOL, CFG(game.zigzag_enabled),
     0, 1, 1, 0, "", kOnOff, false,
     "Use zig-zag when the mode is Auto. The dot shakes in front of the cat, then runs off."},
    {"game.zigzag_shake_sec", "Zig-zag", "Shake time", SETTING_FLOAT, CFG(game.zigzag_shake_sec),
     0.5, 10, 0.5, 1, "s", NULL, false,
     "How long the dot shakes in front of the cat before it runs off."},
    {"game.zigzag_width_bodies", "Zig-zag", "Shake width", SETTING_FLOAT, CFG(game.zigzag_width_bodies),
     0.1, 1.5, 0.05, 2, "bodies", NULL, false,
     "How far the shake swings each way, in cat body widths."},

    {"game.dodge_enabled", "Dodge", "Dodge", SETTING_BOOL, CFG(game.dodge_enabled),
     0, 1, 1, 0, "", kOnOff, false,
     "The dot jumps away when the cat goes for it. Works on top of every mode."},
    {"game.dodge_trigger_bodies_per_sec", "Dodge", "Trigger speed", SETTING_FLOAT, CFG(game.dodge_trigger_bodies_per_sec),
     0.3, 4, 0.1, 1, "bodies/s", NULL, false,
     "How fast the cat must move toward the dot to set off a dodge. Lower dodges more often."},
    {"game.dodge_distance_bodies", "Dodge", "Jump distance", SETTING_FLOAT, CFG(game.dodge_distance_bodies),
     0.8, 4, 0.1, 1, "bodies", NULL, false,
     "Average length of a dodge jump, in cat body lengths."},

    {"ui.menu_timeout_sec", "Screen", "Menu timeout", SETTING_DOUBLE, CFG(ui.menu_timeout_sec),
     5, 600, 5, 0, "s", NULL, false,
     "Menus go back to the status screen after this long without input."},
    {"ui.summary_sec", "Screen", "Game summary", SETTING_DOUBLE, CFG(ui.summary_sec),
     0, 600, 10, 0, "s", NULL, false,
     "How long the game summary stays up after a game. 0 = don't show it."},
};

#undef CFG

const char *const kGroups[] = {
    "Laser", "Motion", "Play time", "Timing", "Detection", "Dot finder", "Bait", "Knob", "Screen", "Clips",
};

// Submenus of Main menu > Game modes (whose own rows are group "Game modes").
const char *const kGameGroups[] = {
    "Circling", "Stare & dart", "Zig-zag", "Dodge",
};

void *field_ptr(GatoinoConfig *config, const SettingDef *def) {
    return (char *)config + def->offset;
}

const void *field_ptr(const GatoinoConfig *config, const SettingDef *def) {
    return (const char *)config + def->offset;
}

char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    char *end = s + strlen(s);
    while (end > s && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\n' || end[-1] == '\r')) end--;
    *end = '\0';
    return s;
}

}  // namespace

const SettingDef *settings_table(int *count) {
    *count = (int)(sizeof(kSettings) / sizeof(kSettings[0]));
    return kSettings;
}

const SettingDef *settings_find(const char *key) {
    int count = 0;
    const SettingDef *table = settings_table(&count);
    for (int i = 0; i < count; ++i) {
        if (strcmp(table[i].key, key) == 0) return &table[i];
    }
    return NULL;
}

int settings_groups(const char *const **groups) {
    *groups = kGroups;
    return (int)(sizeof(kGroups) / sizeof(kGroups[0]));
}

int settings_game_groups(const char *const **groups) {
    *groups = kGameGroups;
    return (int)(sizeof(kGameGroups) / sizeof(kGameGroups[0]));
}

const char *settings_group_help(const char *group) {
    static const struct {
        const char *group;
        const char *help;
    } kGroupHelp[] = {
        {"Play time", "How long a game lasts, the catch at the end, rests, a daily limit and play hours."},
        {"Laser", "Brightness, touch aiming and how far the dot keeps off cats and people."},
        {"Motion", "How fast and how far the laser moves."},
        {"Timing", "When play starts, stops and cools down."},
        {"Detection", "How sure the camera must be before reacting."},
        {"Dot finder", "How the camera tells the laser dot from other red things. Tune on a recorded clip."},
        {"Bait", "The lure used when the cat wanders off."},
        {"Clips", "How long Record a clip records, and how many clips stay on the toy."},
        {"Knob", "Scroll direction and long-press time."},
        {"Screen", "Menu timeout and the game summary."},
        {"Circling", "The dot orbits the cat. On/off, speed and size."},
        {"Stare & dart", "The dot holds still, then darts. On/off, hold time, dart distance."},
        {"Zig-zag", "The dot shakes in front of the cat, then runs. On/off, shake time and width."},
        {"Dodge", "The dot jumps away when the cat goes for it. On/off, trigger and jump."},
    };
    for (size_t i = 0; i < sizeof(kGroupHelp) / sizeof(kGroupHelp[0]); ++i) {
        if (strcmp(kGroupHelp[i].group, group) == 0) return kGroupHelp[i].help;
    }
    return "";
}

double setting_get(const GatoinoConfig *config, const SettingDef *def) {
    const void *p = field_ptr(config, def);
    switch (def->type) {
        case SETTING_BOOL: return *(const bool *)p ? 1.0 : 0.0;
        case SETTING_INT:
        case SETTING_CHOICE: return (double)*(const int *)p;
        case SETTING_UINT: return (double)*(const unsigned int *)p;
        case SETTING_FLOAT: return (double)*(const float *)p;
        case SETTING_DOUBLE: return *(const double *)p;
    }
    return 0.0;
}

void setting_set(GatoinoConfig *config, const SettingDef *def, double value) {
    if (!isfinite(value)) return;  // NaN would slip past the range checks below
    if (value < def->min) value = def->min;
    if (value > def->max) value = def->max;
    if (def->step > 0.0) {
        value = def->min + round((value - def->min) / def->step) * def->step;
        if (value > def->max) value = def->max;
    }
    // Trim float noise from the step arithmetic (0.30000000004 -> 0.3).
    const double scale = pow(10.0, def->decimals + 3);
    value = round(value * scale) / scale;

    void *p = field_ptr(config, def);
    switch (def->type) {
        case SETTING_BOOL: *(bool *)p = value >= 0.5; break;
        case SETTING_INT:
        case SETTING_CHOICE: *(int *)p = (int)lround(value); break;
        case SETTING_UINT: *(unsigned int *)p = (unsigned int)lround(value); break;
        case SETTING_FLOAT: *(float *)p = (float)value; break;
        case SETTING_DOUBLE: *(double *)p = value; break;
    }
}

double setting_step(const GatoinoConfig *config, const SettingDef *def, int delta) {
    const double v = setting_get(config, def);
    if (def->type == SETTING_BOOL || def->type == SETTING_CHOICE) {
        const int n = (int)lround(def->max - def->min) + 1;
        int i = (int)lround(v - def->min) + delta;
        i = ((i % n) + n) % n;
        return def->min + i;
    }
    double next = v + delta * def->step;
    if (next < def->min) next = def->min;
    if (next > def->max) next = def->max;
    return next;
}

void setting_format(const GatoinoConfig *config, const SettingDef *def, char *buf, size_t len) {
    const double v = setting_get(config, def);
    if ((def->type == SETTING_BOOL || def->type == SETTING_CHOICE) && def->choices != NULL) {
        const int i = (int)lround(v);
        snprintf(buf, len, "%s", def->choices[i]);
        return;
    }
    // Limits where 0 means none.
    if (v == 0.0 && (strcmp(def->key, "play.game_minutes") == 0 || strcmp(def->key, "play.daily_minutes") == 0)) {
        snprintf(buf, len, "No limit");
        return;
    }
    snprintf(buf, len, "%.*f%s%s", def->decimals, v, def->unit[0] ? " " : "", def->unit);
}

int settings_load(GatoinoConfig *config, const char *path) {
    if (path == NULL) return 0;
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        if (errno == ENOENT) return 0;
        fprintf(stderr, "Settings: cannot read %s: %s\n", path, strerror(errno));
        return -1;
    }

    int applied = 0;
    int line_no = 0;
    char line[256];
    while (fgets(line, sizeof(line), f) != NULL) {
        line_no++;
        char *hash = strchr(line, '#');
        if (hash != NULL) *hash = '\0';
        char *s = trim(line);
        if (*s == '\0') continue;

        char *eq = strchr(s, '=');
        if (eq == NULL) {
            fprintf(stderr, "Settings: %s:%d: expected 'key = value'\n", path, line_no);
            continue;
        }
        *eq = '\0';
        const char *key = trim(s);
        const char *value_text = trim(eq + 1);

        const SettingDef *def = settings_find(key);
        if (def == NULL) {
            fprintf(stderr, "Settings: %s:%d: unknown key '%s' ignored\n", path, line_no, key);
            continue;
        }

        double value = 0.0;
        bool parsed = false;
        if (def->choices != NULL) {
            for (int i = 0; def->choices[i] != NULL; ++i) {
                if (strcasecmp(def->choices[i], value_text) == 0) {
                    value = def->min + i;
                    parsed = true;
                }
            }
        }
        if (!parsed) {
            char *end = NULL;
            value = strtod(value_text, &end);
            // strtod accepts "nan" and "inf"; a NaN timeout would disable the deadman.
            parsed = (end != value_text && *end == '\0' && isfinite(value));
        }
        if (!parsed) {
            fprintf(stderr, "Settings: %s:%d: bad value '%s' for %s\n", path, line_no, value_text, key);
            continue;
        }
        setting_set(config, def, value);
        applied++;
    }
    fclose(f);
    fprintf(stderr, "Settings: loaded %d values from %s\n", applied, path);
    return applied;
}

int settings_save(const GatoinoConfig *config, const char *path) {
    if (path == NULL) return -1;

    // Create the parent directory if it is missing (one level, e.g. /etc/gatoino).
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash != NULL && slash != dir) {
        *slash = '\0';
        mkdir(dir, 0755);
    }

    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (f == NULL) {
        fprintf(stderr, "Settings: cannot write %s: %s\n", tmp, strerror(errno));
        return -1;
    }

    fprintf(f, "# Gatoino settings. Edited from the on-device menus; safe to edit by hand.\n");
    int count = 0;
    const SettingDef *table = settings_table(&count);
    const char *group = NULL;
    for (int i = 0; i < count; ++i) {
        const SettingDef *def = &table[i];
        if (group == NULL || strcmp(group, def->group) != 0) {
            group = def->group;
            fprintf(f, "\n# %s\n", group);
        }
        const double v = setting_get(config, def);
        if (def->choices != NULL) {
            fprintf(f, "%s = %s\n", def->key, def->choices[(int)lround(v - def->min)]);
        } else {
            fprintf(f, "%s = %.*f\n", def->key, def->decimals, v);
        }
    }

    const bool ok = (fflush(f) == 0) && (ferror(f) == 0);
    fclose(f);
    if (!ok || replace_file(tmp, path) != 0) {
        fprintf(stderr, "Settings: cannot save %s: %s\n", path, strerror(errno));
        remove(tmp);
        return -1;
    }
    return 0;
}

bool setting_is_hardware(const SettingDef *def) {
    return strcmp(def->group, "Hardware check") == 0 || strcmp(def->group, "Calibration") == 0;
}

void settings_reset(GatoinoConfig *config) {
    GatoinoConfig defaults;
    config_set_defaults(&defaults);
    int count = 0;
    const SettingDef *table = settings_table(&count);
    for (int i = 0; i < count; ++i) {
        if (setting_is_hardware(&table[i])) continue;
        setting_set(config, &table[i], setting_get(&defaults, &table[i]));
    }
}
