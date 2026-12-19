#ifndef GATOINO_SETTINGS_H_
#define GATOINO_SETTINGS_H_

#include <stddef.h>

#include "config.h"

/*
 * The user-facing subset of GatoinoConfig: one table drives both the
 * settings menus and the settings file, so a new tunable only needs a row in
 * settings.cpp.
 *
 * File format: one "key = value" per line, '#' comments. Unknown keys are
 * ignored and missing keys keep their defaults, so files survive upgrades.
 */
enum SettingType {
    SETTING_BOOL = 0,
    SETTING_INT = 1,
    SETTING_UINT = 2,
    SETTING_FLOAT = 3,
    SETTING_DOUBLE = 4,
    SETTING_CHOICE = 5,   // stored as int, shown as choices[value]
};

struct SettingDef {
    const char *key;      // file key, e.g. "laser.brightness_percent"
    const char *group;    // settings submenu, e.g. "Laser"
    const char *label;    // menu label
    SettingType type;
    size_t offset;        // into GatoinoConfig
    double min;
    double max;
    double step;
    int decimals;
    const char *unit;     // "" for none
    const char *const *choices;
    bool needs_restart;   // read only at startup (shown with a note in the menu)
    const char *help;     // one or two sentences, shown under menus and in the editor
};

const SettingDef *settings_table(int *count);
const SettingDef *settings_find(const char *key);

// Settings groups in menu order; returns the number of groups.
int settings_groups(const char *const **groups);
// Groups shown as submenus of Main menu > Game modes, in menu order. Rows
// whose group is "Game modes" sit in that menu itself.
int settings_game_groups(const char *const **groups);

// One line describing a settings group, "" if unknown.
const char *settings_group_help(const char *group);

double setting_get(const GatoinoConfig *config, const SettingDef *def);
// Clamps to [min, max] and snaps to the step grid before storing.
void setting_set(GatoinoConfig *config, const SettingDef *def, double value);
// Value as shown in the menu, with unit ("80 %", "On", "Auto").
void setting_format(const GatoinoConfig *config, const SettingDef *def, char *buf, size_t len);
// Next value one knob detent away (wraps for bool/choice).
double setting_step(const GatoinoConfig *config, const SettingDef *def, int delta);

// Returns the number of keys applied, 0 if the file does not exist, -1 on a
// read error. Bad lines are reported and skipped.
int settings_load(GatoinoConfig *config, const char *path);
// Writes every setting atomically (temp file + rename). Returns 0 on success.
int settings_save(const GatoinoConfig *config, const char *path);
// Restores every setting in the table to its default value, except the
// hardware ones (setting_is_hardware).
void settings_reset(GatoinoConfig *config);
// Wiring fixes and the aim calibration (Hardware check): they describe this
// particular toy, so Restore defaults keeps them.
bool setting_is_hardware(const SettingDef *def);

#endif
