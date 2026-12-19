#include "ui/ui.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include <opencv2/imgproc.hpp>

namespace {

// Dark theme, orange accent (BGR).
const cv::Scalar kBg(28, 24, 22);
const cv::Scalar kPanel(48, 42, 38);
const cv::Scalar kText(235, 235, 235);
const cv::Scalar kDim(150, 150, 150);
const cv::Scalar kAccent(0, 150, 255);
const cv::Scalar kAccentText(20, 20, 20);
const cv::Scalar kGood(90, 200, 90);
const cv::Scalar kWarn(40, 180, 255);
const cv::Scalar kBad(60, 60, 230);

// One colour per GameActivity, for the summary's mode-mix bar.
const cv::Scalar kActivityColors[GAME_ACTIVITY_COUNT] = {
    cv::Scalar(0, 150, 255),    // circling
    cv::Scalar(255, 170, 60),   // stare & dart
    cv::Scalar(90, 200, 90),    // zig-zag
    cv::Scalar(200, 120, 180),  // pause
    cv::Scalar(60, 210, 230),   // bait
    cv::Scalar(110, 110, 110),  // waiting
    cv::Scalar(180, 105, 255),  // by hand
    cv::Scalar(40, 40, 220),    // dodge
};

const int kTitleH = 34;
const int kRowH = 34;
const int kListTop = kTitleH + 2;
const int kFooterH = 40;  // help text for the selected row
const int kVisibleRows = (Ui::kHeight - kListTop - kFooterH) / kRowH;

// Editor / confirm touch buttons.
const cv::Rect kBtnMinus(20, 236, 120, 64);
const cv::Rect kBtnOk(180, 236, 120, 64);
const cv::Rect kBtnPlus(340, 236, 120, 64);
const cv::Rect kBtnCancel(40, 236, 180, 64);
const cv::Rect kBtnConfirm(260, 236, 180, 64);
// Live view: top-left corner returns to the status screen.
const cv::Rect kLiveBack(0, 0, 56, 44);
// Hardware check > Servos: the square that points both servos, and the
// button that steps through pan / tilt / sweep.
const cv::Rect kServoPad(16, 46, 260, 192);
const cv::Rect kServoMode(296, 236, 168, 64);

const int kFont = cv::FONT_HERSHEY_SIMPLEX;

cv::Size text_size(const std::string &text, double scale, int thickness) {
    int baseline = 0;
    return cv::getTextSize(text, kFont, scale, thickness, &baseline);
}

void text(cv::Mat &img, const std::string &s, cv::Point org, double scale, const cv::Scalar &color,
          int thickness = 1) {
    cv::putText(img, s, org, kFont, scale, color, thickness, cv::LINE_AA);
}

void text_right(cv::Mat &img, const std::string &s, int right_x, int baseline_y, double scale,
                const cv::Scalar &color, int thickness = 1) {
    const cv::Size sz = text_size(s, scale, thickness);
    text(img, s, cv::Point(right_x - sz.width, baseline_y), scale, color, thickness);
}

void text_center(cv::Mat &img, const std::string &s, int center_x, int baseline_y, double scale,
                 const cv::Scalar &color, int thickness = 1) {
    const cv::Size sz = text_size(s, scale, thickness);
    text(img, s, cv::Point(center_x - sz.width / 2, baseline_y), scale, color, thickness);
}

void button(cv::Mat &img, const cv::Rect &r, const std::string &label, bool primary) {
    cv::rectangle(img, r, primary ? kAccent : kPanel, cv::FILLED);
    cv::rectangle(img, r, primary ? kAccent : kDim, 1);
    text_center(img, label, r.x + r.width / 2, r.y + r.height / 2 + 9, 0.8,
                primary ? kAccentText : kText, 2);
}

cv::Scalar state_color(const char *state) {
    if (state == NULL) return kDim;
    if (strcmp(state, "PLAY") == 0) return kGood;
    if (strcmp(state, "WAKE") == 0 || strcmp(state, "DETECT") == 0) return kWarn;
    return kDim;
}

// Splits text into lines that fit max_width at the given scale.
std::vector<std::string> wrap_text(const std::string &s, int max_width, double scale) {
    std::vector<std::string> lines;
    std::string line;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find(' ', pos);
        if (end == std::string::npos) end = s.size();
        const std::string word = s.substr(pos, end - pos);
        const std::string candidate = line.empty() ? word : line + " " + word;
        if (!line.empty() && text_size(candidate, scale, 1).width > max_width) {
            lines.push_back(line);
            line = word;
        } else {
            line = candidate;
        }
        pos = end + 1;
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

// Big number with a caption underneath, on a panel.
void tile(cv::Mat &img, const cv::Rect &r, const std::string &value, const std::string &caption) {
    cv::rectangle(img, r, kPanel, cv::FILLED);
    text_center(img, value, r.x + r.width / 2, r.y + 42, 1.2, kText, 2);
    text_center(img, caption, r.x + r.width / 2, r.y + r.height - 10, 0.5, kDim, 1);
}

// Fits the image inside w x h keeping its aspect ratio; returns the placed rect.
cv::Rect blit_fit(cv::Mat &dst, const cv::Mat &src, const cv::Rect &area) {
    if (src.empty()) return cv::Rect();
    const double scale = std::min((double)area.width / src.cols, (double)area.height / src.rows);
    const int w = (int)(src.cols * scale);
    const int h = (int)(src.rows * scale);
    const cv::Rect placed(area.x + (area.width - w) / 2, area.y + (area.height - h) / 2, w, h);
    cv::Mat resized;
    cv::resize(src, resized, placed.size(), 0, 0, cv::INTER_AREA);
    resized.copyTo(dst(placed));
    return placed;
}

}  // namespace

Ui::Ui(GatoinoConfig *config, GameHistory *history, double now_sec)
    : config_(config),
      history_(history),
      screen_(SCREEN_STATUS),
      history_menu_(-1),
      hw_menu_(-1),
      hw_(NULL),
      clips_(NULL),
      play_clock_(NULL),
      was_recording_(false),
      settings_menu_(-1),
      last_input_sec_(now_sec),
      now_sec_(now_sec),
      screen_fix_saved_(0),
      edit_def_(NULL),
      edit_original_(0.0),
      edit_value_(0.0),
      touch_row_(-1),
      touch_active_(false),
      aim_active_(false),
      aim_touching_(false),
      aim_external_(false),
      status_live_picture_(true),
      aim_release_sec_(0.0),
      aim_point_(0.0f, 0.0f),
      live_back_pressed_(false),
      toast_until_sec_(0.0),
      confirm_action_(ACTION_NONE),
      summary_(),
      summary_index_(-1),
      summary_until_sec_(0.0),
      summary_pending_(false),
      pending_game_() {
    build_menus();
}

int Ui::add_menu(const std::string &title) {
    Menu m;
    m.title = title;
    menus_.push_back(m);
    return (int)menus_.size() - 1;
}

void Ui::build_menus() {
    const int root = add_menu("Main menu");
    const int settings = add_menu("Settings");
    settings_menu_ = settings;
    const int info = add_menu("Info");
    history_menu_ = add_menu("Game history");  // filled in each time it opens
    hw_menu_ = add_menu("Hardware check");      // likewise
    const int game_modes = build_game_modes_menu();

    Item item;

    // Root: like Prusa, the first row returns to the status ("info") screen.
    item.kind = ITEM_ACTION; item.label = "Status screen"; item.action = ACTION_STATUS;
    item.help = "What the toy is doing right now, and the current or last game.";
    menus_[root].items.push_back(item);
    item.label = "Live view"; item.action = ACTION_LIVE;
    item.help = "The camera with cat and person boxes. Touch the picture to aim the laser.";
    menus_[root].items.push_back(item);
    item.action = ACTION_NONE;

    // Game modes up top, showing the mode that runs.
    item.kind = ITEM_SUBMENU; item.label = "Game modes"; item.submenu = game_modes;
    item.setting = settings_find("game.mode");
    item.help = "Which chase games run: rotate through them or pick one, and tune each.";
    menus_[root].items.push_back(item);
    item.submenu = -1;
    item.setting = NULL;
    item.help.clear();

    item.kind = ITEM_SETTING; item.setting = settings_find("play.mode"); item.label = item.setting->label;
    menus_[root].items.push_back(item);
    item.setting = settings_find("laser.brightness_percent"); item.label = "Laser brightness";
    menus_[root].items.push_back(item);
    item.setting = NULL;

    item.kind = ITEM_SUBMENU; item.label = "Game history"; item.submenu = history_menu_;
    item.help = "Past games: play time, catches, pounces and the mix of play modes.";
    menus_[root].items.push_back(item);
    item.submenu = -1;
    item.help.clear();

    item.kind = ITEM_SUBMENU; item.label = "Settings"; item.submenu = settings;
    item.help = "Laser, motion, timing, detection, bait, knob and screen settings.";
    menus_[root].items.push_back(item);
    item.label = "Hardware check"; item.submenu = hw_menu_;
    item.help = "Tests for a new toy: calibrate the aim, servos, laser and camera, touch, knob.";
    menus_[root].items.push_back(item);
    item.label = "Info"; item.submenu = info;
    item.help = "Where settings and games are saved, servo timing and the camera.";
    menus_[root].items.push_back(item);
    item.submenu = -1;
    item.help.clear();

    // Settings: one submenu per group, then restore defaults.
    item.kind = ITEM_BACK; item.label = "< Back";
    menus_[settings].items.push_back(item);

    const char *const *groups = NULL;
    const int group_count = settings_groups(&groups);
    int setting_count = 0;
    const SettingDef *table = settings_table(&setting_count);
    for (int g = 0; g < group_count; ++g) {
        if (strcmp(groups[g], "Clips") == 0) continue;   // added by set_clips()
        const int sub = add_menu(std::string("Settings > ") + groups[g]);
        Item back;
        back.kind = ITEM_BACK; back.label = "< Back";
        menus_[sub].items.push_back(back);
        for (int i = 0; i < setting_count; ++i) {
            if (strcmp(table[i].group, groups[g]) != 0) continue;
            Item s = back;
            s.kind = ITEM_SETTING;
            s.label = table[i].label;
            s.setting = &table[i];
            menus_[sub].items.push_back(s);
        }
        Item open = back;
        open.kind = ITEM_SUBMENU;
        open.label = groups[g];
        open.submenu = sub;
        open.help = settings_group_help(groups[g]);
        menus_[settings].items.push_back(open);
    }
    item.kind = ITEM_ACTION; item.label = "Restore defaults"; item.action = ACTION_RESET_DEFAULTS;
    item.help = "Put every setting back to its default value (asks first). Hardware check results stay.";
    menus_[settings].items.push_back(item);
    item.action = ACTION_NONE;
    item.help.clear();

    // Info: read-only facts.
    item.kind = ITEM_BACK; item.label = "< Back";
    menus_[info].items.push_back(item);
    item.kind = ITEM_INFO;
    item.label = "Settings file";
    item.info = config_->settings_path ? config_->settings_path : "(not saved)";
    menus_[info].items.push_back(item);
    item.label = "History file";
    item.info = config_->history_path ? config_->history_path : "(not saved)";
    menus_[info].items.push_back(item);
    char buf[64];
    snprintf(buf, sizeof(buf), "%u Hz %s", config_->servo.analog_mode ? config_->servo.analog_frequency_hz
                                                                     : config_->servo.digital_frequency_hz,
             config_->servo.analog_mode ? "analog" : "digital");
    item.label = "Servo PWM"; item.info = buf;
    menus_[info].items.push_back(item);
    item.label = "Camera"; item.info = config_->hardware.camera_device ? config_->hardware.camera_device : "";
    menus_[info].items.push_back(item);
}

// Main menu > Game modes: its own rows (mode, switch times, rest breaks), then
// one submenu per mode with its on/off switch and tunables. Each submenu row
// shows that switch, so the menu reads as a list of what is on.
int Ui::build_game_modes_menu() {
    const int menu = add_menu("Game modes");
    int setting_count = 0;
    const SettingDef *table = settings_table(&setting_count);

    Item back;
    back.kind = ITEM_BACK; back.label = "< Back";
    menus_[menu].items.push_back(back);
    for (int i = 0; i < setting_count; ++i) {
        if (strcmp(table[i].group, "Game modes") != 0) continue;
        Item s;
        s.kind = ITEM_SETTING;
        s.label = table[i].label;
        s.setting = &table[i];
        menus_[menu].items.push_back(s);
    }

    const char *const *groups = NULL;
    const int group_count = settings_game_groups(&groups);
    for (int g = 0; g < group_count; ++g) {
        const int sub = add_menu(std::string("Game modes > ") + groups[g]);
        menus_[sub].items.push_back(back);
        const SettingDef *toggle = NULL;
        for (int i = 0; i < setting_count; ++i) {
            if (strcmp(table[i].group, groups[g]) != 0) continue;
            if (toggle == NULL && table[i].type == SETTING_BOOL) toggle = &table[i];
            Item s;
            s.kind = ITEM_SETTING;
            s.label = table[i].label;
            s.setting = &table[i];
            menus_[sub].items.push_back(s);
        }
        Item open;
        open.kind = ITEM_SUBMENU;
        open.label = groups[g];
        open.submenu = sub;
        open.setting = toggle;
        open.help = settings_group_help(groups[g]);
        menus_[menu].items.push_back(open);
    }
    return menu;
}

void Ui::rebuild_history_menu() {
    Menu &m = menus_[history_menu_];
    m.items.clear();
    Item back;
    back.kind = ITEM_BACK; back.label = "< Back";
    m.items.push_back(back);

    if (history_ == NULL || history_->size() == 0) {
        Item none;
        none.kind = ITEM_INFO; none.label = "No games yet";
        m.items.push_back(none);
        return;
    }

    const time_t now = time(NULL);
    char dur[16];
    char buf[64];
    int games = 0, catches = 0;
    double play_sec = 0.0;
    history_->day_totals(now, &games, &play_sec, &catches);
    format_game_duration(play_sec, dur, sizeof(dur));
    Item today;
    today.kind = ITEM_INFO; today.label = "Today";
    snprintf(buf, sizeof(buf), "%d game%s, %s", games, games == 1 ? "" : "s", dur);
    today.info = buf;
    snprintf(buf, sizeof(buf), "Since midnight: %d game%s, %d catch%s.", games, games == 1 ? "" : "s",
             catches, catches == 1 ? "" : "es");
    today.help = buf;
    m.items.push_back(today);

    for (size_t i = 0; i < history_->size(); ++i) {
        const GameSummary &g = history_->recent(i);
        Item row;
        row.kind = ITEM_GAME;
        row.game = (int)i;
        format_game_time(g.started_at, now, buf, sizeof(buf));
        row.label = buf;
        format_game_duration(g.play_sec, dur, sizeof(dur));
        snprintf(buf, sizeof(buf), "%s  %d catch%s", dur, g.catches, g.catches == 1 ? "" : "es");
        row.info = buf;
        row.help = "Click for this game's summary; turn there to step through older games.";
        m.items.push_back(row);
    }

    Item clear;
    clear.kind = ITEM_ACTION; clear.label = "Clear history"; clear.action = ACTION_CLEAR_HISTORY;
    clear.help = "Delete every saved game (asks first).";
    m.items.push_back(clear);
}

// Main menu > Hardware check: the tests, then the wiring fixes they set
// (which can also be changed by hand).
void Ui::rebuild_hw_menu() {
    Menu &m = menus_[hw_menu_];
    m.items.clear();
    Item back;
    back.kind = ITEM_BACK; back.label = "< Back";
    m.items.push_back(back);

    struct Test { HwTest test; const char *label; const char *help; };
    static const Test kTests[] = {
        {HW_TEST_SCREEN, "Screen", "Colour bars: fix a screen that shows upside down or in the wrong colours."},
        {HW_TEST_CALIBRATE, "Calibrate aim",
         "Lights the laser at 9 spots and finds the dot with the camera. Fixes servo directions and learns the aim."},
        {HW_TEST_SERVOS, "Servos", "Move each servo with the knob or by touch, or sweep both. The laser stays off."},
        {HW_TEST_LASER, "Laser & camera",
         "Laser on and off, and how often the camera finds the dot. If the picture is upside down, set Camera picture below."},
        {HW_TEST_TOUCH, "Touch", "Tap 5 crosses to line the touchscreen up with the picture."},
        {HW_TEST_KNOB, "Knob", "Turn both ways and click to check the knob."},
    };
    for (size_t i = 0; i < sizeof(kTests) / sizeof(kTests[0]); ++i) {
        Item t;
        t.kind = ITEM_ACTION;
        t.action = ACTION_HW_TEST;
        t.test = kTests[i].test;
        t.label = kTests[i].label;
        t.help = kTests[i].help;
        if (t.test == HW_TEST_CALIBRATE) {
            t.info = config_->calibration.x_per_deg > 0.0f ? "Done" : "Not done";
        }
        m.items.push_back(t);
    }

    int setting_count = 0;
    const SettingDef *table = settings_table(&setting_count);
    for (int i = 0; i < setting_count; ++i) {
        if (strcmp(table[i].group, "Hardware check") != 0) continue;
        Item s;
        s.kind = ITEM_SETTING;
        s.label = table[i].label;
        s.setting = &table[i];
        m.items.push_back(s);
    }
    Item knob;
    knob.kind = ITEM_SETTING;
    knob.setting = settings_find("encoder.reverse");
    knob.label = "Reverse knob";
    m.items.push_back(knob);
}

// Row of a history game in the Game history menu ("< Back", "Today", games...).
static int history_row_for_game(int index) {
    return index + 2;
}

void Ui::open_menu(int menu) {
    if (menu == history_menu_) rebuild_history_menu();
    if (menu == hw_menu_) rebuild_hw_menu();
    Frame f;
    f.menu = menu;
    f.cursor = 0;
    f.scroll = 0;
    stack_.push_back(f);
    screen_ = SCREEN_MENU;
}

void Ui::go_back() {
    if (!stack_.empty()) stack_.pop_back();
    screen_ = stack_.empty() ? SCREEN_STATUS : SCREEN_MENU;
}

void Ui::show_toast(const std::string &text, double now_sec) {
    toast_ = text;
    toast_until_sec_ = now_sec + 1.8;
}

void Ui::ask_confirm(Action action) {
    confirm_action_ = action;
    screen_ = SCREEN_CONFIRM;
}

void Ui::answer_confirm(bool accept) {
    if (accept && confirm_action_ == ACTION_RESET_DEFAULTS) {
        settings_reset(config_);
        if (config_->settings_path) settings_save(config_, config_->settings_path);
        show_toast("Defaults restored", now_sec_);
    } else if (accept && confirm_action_ == ACTION_CLEAR_HISTORY && history_ != NULL) {
        history_->clear();
        if (config_->history_path) history_->save(config_->history_path);
        rebuild_history_menu();
        stack_.back().cursor = 0;
        stack_.back().scroll = 0;
        show_toast("History cleared", now_sec_);
    }
    confirm_action_ = ACTION_NONE;
    screen_ = SCREEN_MENU;
}

void Ui::enter_live() {
    stack_.clear();
    screen_ = SCREEN_LIVE;
    aim_active_ = false;
    aim_touching_ = false;
    live_back_pressed_ = false;
}

bool Ui::screen_to_frame(const cv::Point &p, cv::Point2f *out) const {
    if (live_rect_.width <= 0 || live_rect_.height <= 0 || live_size_.width <= 0) return false;
    // Touches on the letterbox bars aim at the nearest edge of the picture.
    const float fx = (float)(p.x - live_rect_.x) / (float)live_rect_.width;
    const float fy = (float)(p.y - live_rect_.y) / (float)live_rect_.height;
    out->x = std::max(0.0f, std::min(1.0f, fx)) * (float)(live_size_.width - 1);
    out->y = std::max(0.0f, std::min(1.0f, fy)) * (float)(live_size_.height - 1);
    return true;
}

cv::Point Ui::frame_to_screen(const cv::Point2f &p) const {
    if (live_size_.width <= 0 || live_size_.height <= 0) return cv::Point(0, 0);
    return cv::Point(live_rect_.x + (int)lround(p.x * live_rect_.width / live_size_.width),
                     live_rect_.y + (int)lround(p.y * live_rect_.height / live_size_.height));
}

bool Ui::manual_target(double now_sec, cv::Point2f *target) const {
    if (!aim_active_ || (screen_ != SCREEN_LIVE && !aim_external_)) return false;
    if (!aim_touching_ && now_sec - aim_release_sec_ > config_->laser.touch_hold_sec) return false;
    *target = aim_point_;
    return true;
}

void Ui::show_game_over(const GameSummary &game, double now_sec) {
    // The game was just added to the history, so every history index moved by one.
    if (!stack_.empty() && stack_.back().menu == history_menu_) {
        rebuild_history_menu();
        if (screen_ == SCREEN_MENU && stack_.back().cursor >= history_row_for_game(0)) move_cursor(+1);
    }
    if (screen_ == SCREEN_SUMMARY && summary_index_ >= 0) summary_index_++;

    if (config_->ui.summary_sec <= 0.0) return;
    summary_until_sec_ = now_sec + config_->ui.summary_sec;
    cv::Point2f aim;
    const bool aiming = manual_target(now_sec, &aim);
    if ((screen_ == SCREEN_STATUS || screen_ == SCREEN_LIVE) && !aiming) {
        summary_ = game;
        summary_index_ = -1;
        stack_.clear();
        screen_ = SCREEN_SUMMARY;
        summary_pending_ = false;
    } else {
        // Do not yank the person out of a menu; show it when they are done.
        pending_game_ = game;
        summary_pending_ = true;
    }
}

void Ui::open_history_game(int index) {
    if (history_ == NULL || index < 0 || index >= (int)history_->size()) return;
    summary_ = history_->recent((size_t)index);
    summary_index_ = index;
    screen_ = SCREEN_SUMMARY;
}

void Ui::close_summary() {
    if (summary_index_ >= 0 && !stack_.empty()) {
        // Back to the history list, on the game that was shown last.
        rebuild_history_menu();
        Frame &f = stack_.back();
        f.cursor = 0;
        f.scroll = 0;
        move_cursor(history_row_for_game(summary_index_));
        screen_ = SCREEN_MENU;
    } else {
        stack_.clear();
        screen_ = SCREEN_STATUS;
    }
}

void Ui::apply_and_save(const SettingDef *def, double value) {
    setting_set(config_, def, value);
    if (config_->settings_path == NULL) {
        show_toast("Applied (no settings file)", now_sec_);
    } else if (settings_save(config_, config_->settings_path) == 0) {
        show_toast(def->needs_restart ? "Saved - restart to apply" : "Saved", now_sec_);
    } else {
        show_toast("Save failed", now_sec_);
    }
}

void Ui::begin_edit(const SettingDef *def) {
    edit_def_ = def;
    edit_original_ = setting_get(config_, def);
    edit_value_ = edit_original_;
    screen_ = SCREEN_EDIT;
}

void Ui::finish_edit(bool save) {
    if (edit_def_ != NULL) {
        if (save) {
            if (edit_value_ != edit_original_) {
                apply_and_save(edit_def_, edit_value_);
            }
        } else {
            setting_set(config_, edit_def_, edit_original_);  // undo the live preview
        }
    }
    edit_def_ = NULL;
    screen_ = SCREEN_MENU;
}

void Ui::activate(const Item &item) {
    switch (item.kind) {
        case ITEM_BACK:
            go_back();
            break;
        case ITEM_SUBMENU:
            open_menu(item.submenu);
            break;
        case ITEM_SETTING:
            if (item.setting->type == SETTING_BOOL || item.setting->type == SETTING_CHOICE) {
                apply_and_save(item.setting, setting_step(config_, item.setting, +1));
            } else {
                begin_edit(item.setting);
            }
            break;
        case ITEM_ACTION:
            if (item.action == ACTION_STATUS) {
                stack_.clear();
                screen_ = SCREEN_STATUS;
            } else if (item.action == ACTION_LIVE) {
                enter_live();
            } else if (item.action == ACTION_RESET_DEFAULTS || item.action == ACTION_CLEAR_HISTORY) {
                ask_confirm(item.action);
            } else if (item.action == ACTION_HW_TEST) {
                open_check(item.test);
            } else if (item.action == ACTION_RECORD) {
                toggle_recording();
            }
            break;
        case ITEM_GAME:
            open_history_game(item.game);
            break;
        case ITEM_INFO:
            break;
    }
}

void Ui::move_cursor(int delta) {
    if (stack_.empty()) return;
    Frame &f = stack_.back();
    const int n = (int)menus_[f.menu].items.size();
    f.cursor = std::max(0, std::min(n - 1, f.cursor + delta));
    if (f.cursor < f.scroll) f.scroll = f.cursor;
    if (f.cursor >= f.scroll + kVisibleRows) f.scroll = f.cursor - kVisibleRows + 1;
}

int Ui::menu_row_at(int y) const {
    if (stack_.empty() || y < kListTop || y >= kHeight - kFooterH) return -1;
    const Frame &f = stack_.back();
    const int row = f.scroll + (y - kListTop) / kRowH;
    return row < (int)menus_[f.menu].items.size() ? row : -1;
}

void Ui::handle_touch(const InputEvent &event) {
    const cv::Point p(event.x, event.y);
    switch (screen_) {
        case SCREEN_STATUS:
            if (event.type == INPUT_TOUCH_UP) open_menu(0);
            break;
        case SCREEN_LIVE: {
            // The "<" corner goes back; anywhere else aims the laser.
            if (event.type == INPUT_TOUCH_DOWN && kLiveBack.contains(p)) {
                live_back_pressed_ = true;
                break;
            }
            if (live_back_pressed_) {
                if (event.type == INPUT_TOUCH_UP) {
                    live_back_pressed_ = false;
                    if (kLiveBack.contains(p)) {
                        aim_active_ = false;
                        screen_ = SCREEN_STATUS;
                    }
                }
                break;
            }
            cv::Point2f frame_point;
            if (event.type == INPUT_TOUCH_UP) {
                if (aim_touching_) {
                    aim_touching_ = false;
                    aim_release_sec_ = now_sec_;
                }
            } else if (screen_to_frame(p, &frame_point)) {
                aim_point_ = frame_point;
                aim_touching_ = true;
                aim_active_ = true;
                aim_external_ = false;
            }
            break;
        }
        case SCREEN_MENU: {
            if (event.type == INPUT_TOUCH_DOWN) {
                // The title bar acts as a back button.
                if (event.y < kTitleH) {
                    touch_row_ = -2;
                } else {
                    touch_row_ = menu_row_at(event.y);
                    if (touch_row_ >= 0) stack_.back().cursor = touch_row_;
                }
                touch_active_ = true;
            } else if (event.type == INPUT_TOUCH_UP && touch_active_) {
                touch_active_ = false;
                if (touch_row_ == -2 && event.y < kTitleH) {
                    go_back();
                } else if (touch_row_ >= 0 && menu_row_at(event.y) == touch_row_) {
                    const Frame &f = stack_.back();
                    activate(menus_[f.menu].items[touch_row_]);
                }
                touch_row_ = -1;
            }
            break;
        }
        case SCREEN_EDIT:
            if (event.type != INPUT_TOUCH_UP) break;
            if (kBtnMinus.contains(p) || kBtnPlus.contains(p)) {
                GatoinoConfig preview = *config_;
                setting_set(&preview, edit_def_, edit_value_);
                edit_value_ = setting_step(&preview, edit_def_, kBtnPlus.contains(p) ? +1 : -1);
                setting_set(config_, edit_def_, edit_value_);
            } else if (kBtnOk.contains(p)) {
                finish_edit(true);
            } else if (p.y < kTitleH) {
                finish_edit(false);
            }
            break;
        case SCREEN_CONFIRM:
            if (event.type != INPUT_TOUCH_UP) break;
            if (kBtnConfirm.contains(p)) answer_confirm(true);
            else if (kBtnCancel.contains(p)) answer_confirm(false);
            break;
        case SCREEN_SUMMARY:
            if (event.type == INPUT_TOUCH_UP) close_summary();
            break;
        case SCREEN_CHECK:
            break;   // handle_input sends these to check_touch()
    }
}

// Aiming from a simulator's camera view: like a finger on the live view,
// but it leaves the toy's screen as it is (a menu stays open), since the
// camera view is already showing the live feed.
void Ui::handle_aim(const InputEvent &event) {
    if (event.type == INPUT_AIM_UP) {
        if (aim_external_ && aim_touching_) {
            aim_touching_ = false;
            aim_release_sec_ = now_sec_;
        }
        return;
    }
    if (event.type == INPUT_AIM_MOVE && !(aim_external_ && aim_touching_)) return;   // not this drag
    // A drag past the edge of the picture aims at the nearest edge.
    float x = (float)event.x, y = (float)event.y;
    if (live_size_.width > 0 && live_size_.height > 0) {
        x = std::max(0.0f, std::min(x, (float)(live_size_.width - 1)));
        y = std::max(0.0f, std::min(y, (float)(live_size_.height - 1)));
    }
    aim_point_ = cv::Point2f(x, y);
    aim_touching_ = true;
    aim_active_ = true;
    aim_external_ = true;
}

void Ui::handle_input(const InputEvent &event, double now_sec) {
    now_sec_ = now_sec;
    last_input_sec_ = now_sec;

    if (event.type == INPUT_TOUCH_DOWN || event.type == INPUT_TOUCH_MOVE || event.type == INPUT_TOUCH_UP) {
        // Lined up with the picture (Hardware check > Touch and Screen).
        InputEvent turned = event;
        const cv::Point p = touch_map(&config_->ui, kWidth, kHeight, cv::Point(event.x, event.y));
        turned.x = p.x;
        turned.y = p.y;
        if (screen_ == SCREEN_CHECK) check_touch(event, turned);
        else handle_touch(turned);
        return;
    }
    if (event.type == INPUT_AIM_DOWN || event.type == INPUT_AIM_MOVE || event.type == INPUT_AIM_UP) {
        handle_aim(event);
        return;
    }

    switch (screen_) {
        case SCREEN_STATUS:
            if (event.type == INPUT_CLICK) open_menu(0);
            else if (event.type == INPUT_ROTATE) enter_live();
            break;

        case SCREEN_LIVE:
            if (event.type == INPUT_CLICK) open_menu(0);
            else screen_ = SCREEN_STATUS;  // turn or long press
            break;

        case SCREEN_MENU:
            if (event.type == INPUT_ROTATE) {
                move_cursor(event.delta);
            } else if (event.type == INPUT_CLICK) {
                const Frame &f = stack_.back();
                activate(menus_[f.menu].items[f.cursor]);
            } else if (event.type == INPUT_BACK) {
                go_back();
            }
            break;

        case SCREEN_EDIT:
            if (event.type == INPUT_ROTATE) {
                // Step from the previewed value; applied live so the effect is visible.
                GatoinoConfig preview = *config_;
                setting_set(&preview, edit_def_, edit_value_);
                edit_value_ = setting_step(&preview, edit_def_, event.delta);
                setting_set(config_, edit_def_, edit_value_);
            } else if (event.type == INPUT_CLICK) {
                finish_edit(true);
            } else if (event.type == INPUT_BACK) {
                finish_edit(false);
            }
            break;

        case SCREEN_CONFIRM:
            if (event.type == INPUT_CLICK) answer_confirm(true);
            else if (event.type == INPUT_BACK) answer_confirm(false);
            break;

        case SCREEN_CHECK:
            if (hw_->test() == HW_TEST_SCREEN) {
                if (event.type == INPUT_ROTATE) screen_fix_step(event.delta);
                else if (event.type == INPUT_CLICK) screen_fix_close(true);
                else if (event.type == INPUT_BACK) screen_fix_close(false);
            } else if (event.type == INPUT_ROTATE) {
                hw_->rotate(event.delta);
            } else if (event.type == INPUT_CLICK) {
                check_click();
            } else if (event.type == INPUT_BACK) {
                close_check();
            }
            break;

        case SCREEN_SUMMARY:
            if (summary_index_ >= 0 && event.type == INPUT_ROTATE) {
                // Browsing history: clockwise = older.
                const int last = history_ ? (int)history_->size() - 1 : 0;
                open_history_game(std::max(0, std::min(last, summary_index_ + event.delta)));
            } else {
                close_summary();
            }
            break;
    }
}

const char *Ui::activity_label(const UiStatus &s) {
    if (s.deadman) return "Camera lost";
    if (!s.play_enabled) return "Play is off";
    const char *a = s.activity ? s.activity : "";
    if (strcmp(a, "oval") == 0) return "Chase: circling";
    if (strcmp(a, "stare_dart") == 0) return "Chase: stare & dart";
    if (strcmp(a, "zigzag_retreat") == 0) return "Chase: zig-zag";
    if (strcmp(a, "calm_pause") == 0) return "Chase: pause";
    if (strcmp(a, "dodge") == 0) return "Chase: dodge!";
    if (strcmp(a, "bait") == 0) return "Bait: luring the cat";
    if (strcmp(a, "wake_scan") == 0) return "Looking around";
    if (strcmp(a, "manual") == 0) return "Aiming by hand";
    if (strcmp(a, "manual_avoid") == 0) return "Keeping off cat/person";
    if (strcmp(a, "manual_blind") == 0) return "Laser off: can't see who's there";
    if (strcmp(a, "catch_settle") == 0 || strcmp(a, "catch_wait") == 0) return "Ending with a catch";
    if (strcmp(a, "caught") == 0) return "Caught it!";
    if (strcmp(a, "resting") == 0) return "Resting";
    if (strcmp(a, "day_done") == 0) return "Done for today";
    if (strcmp(a, "off_hours") == 0) return "Outside play hours";
    const char *st = s.state ? s.state : "";
    if (strcmp(st, "IDLE") == 0) return "Waiting for a cat";
    if (strcmp(st, "DETECT") == 0) return "Something moved...";
    if (strcmp(st, "WAKE") == 0) return "Waking up";
    if (strcmp(st, "DISENGAGE_TIMEOUT") == 0) return "Cooling down";
    if (strcmp(st, "SLEEP") == 0) return "Going to sleep";
    if (strcmp(st, "PLAY") == 0) return "Waiting for the cat";
    return st;
}

void Ui::draw_title_bar(cv::Mat &screen, const std::string &title, const UiStatus *status) {
    cv::rectangle(screen, cv::Rect(0, 0, kWidth, kTitleH), kPanel, cv::FILLED);
    text(screen, title, cv::Point(10, 23), 0.6, kText, 1);
    int right = kWidth - 8;
    if (status != NULL && status->state != NULL) {
        const std::string chip = status->state;
        const cv::Size sz = text_size(chip, 0.5, 1);
        const cv::Rect r(kWidth - sz.width - 22, 6, sz.width + 14, 22);
        cv::rectangle(screen, r, state_color(status->state), cv::FILLED);
        text(screen, chip, cv::Point(r.x + 7, r.y + 16), 0.5, kAccentText, 1);
        right = r.x - 6;
    }
    draw_rec_chip(screen, right, 6);
}

// A red "REC 0:12" chip, right-aligned at right_x, while a clip records.
void Ui::draw_rec_chip(cv::Mat &screen, int right_x, int y) {
    if (clips_ == NULL || !clips_->recording()) return;
    const int sec = (int)clips_->recorded_sec(now_sec_);
    char chip[24];
    snprintf(chip, sizeof(chip), "REC %d:%02d", sec / 60, sec % 60);
    const cv::Size sz = text_size(chip, 0.5, 1);
    const cv::Rect r(right_x - sz.width - 30, y, sz.width + 30, 22);
    cv::rectangle(screen, r, cv::Scalar(40, 40, 200), cv::FILLED);
    cv::circle(screen, cv::Point(r.x + 10, r.y + 11), 4, cv::Scalar(255, 255, 255), cv::FILLED, cv::LINE_AA);
    text(screen, chip, cv::Point(r.x + 20, r.y + 16), 0.5, cv::Scalar(255, 255, 255), 1);
}

// ---- Record a clip

void Ui::set_clips(ClipSink *clips) {
    if (clips == NULL || clips_ != NULL) {
        clips_ = clips;
        return;
    }
    clips_ = clips;
    Item item;
    item.kind = ITEM_ACTION;
    item.label = "Record a clip";
    item.action = ACTION_RECORD;
    item.help = "Saves the camera picture and what the toy did while it plays, for tuning in the simulator. "
                "Stays on the toy.";
    menus_[0].items.push_back(item);

    // Settings > Clips, before Restore defaults.
    const int sub = add_menu("Settings > Clips");
    Item back;
    back.kind = ITEM_BACK;
    back.label = "< Back";
    menus_[sub].items.push_back(back);
    int count = 0;
    const SettingDef *table = settings_table(&count);
    for (int i = 0; i < count; ++i) {
        if (strcmp(table[i].group, "Clips") != 0) continue;
        Item row = back;
        row.kind = ITEM_SETTING;
        row.label = table[i].label;
        row.setting = &table[i];
        menus_[sub].items.push_back(row);
    }
    Item open = back;
    open.kind = ITEM_SUBMENU;
    open.label = "Clips";
    open.submenu = sub;
    open.help = settings_group_help("Clips");
    std::vector<Item> &rows = menus_[settings_menu_].items;
    rows.insert(rows.end() - 1, open);
}

void Ui::update_record_row() {
    if (clips_ == NULL) return;
    std::vector<Item> &rows = menus_[0].items;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].action != ACTION_RECORD) continue;
        if (clips_->recording()) {
            const int sec = (int)clips_->recorded_sec(now_sec_);
            char info[24];
            snprintf(info, sizeof(info), "REC %d:%02d", sec / 60, sec % 60);
            rows[i].label = "Stop recording";
            rows[i].info = info;
        } else {
            char info[24];
            snprintf(info, sizeof(info), "%.0f s", config_->clip.seconds);
            rows[i].label = "Record a clip";
            rows[i].info = info;
        }
    }
}

void Ui::toggle_recording() {
    if (clips_ == NULL) return;
    if (clips_->recording()) {
        clips_->stop();   // render() shows how it went
        return;
    }
    if (!clips_->start(now_sec_)) {
        show_toast(clips_->last_result(), now_sec_);
        return;
    }
    was_recording_ = true;
    // Back to the status screen so the toy plays while it records.
    stack_.clear();
    screen_ = SCREEN_STATUS;
    char msg[48];
    snprintf(msg, sizeof(msg), "Recording for %.0f s", config_->clip.seconds);
    show_toast(msg, now_sec_);
}

void Ui::draw_status(cv::Mat &screen, const UiStatus &s, const cv::Mat &live_view) {
    draw_title_bar(screen, "Gatoino", &s);

    const cv::Scalar activity_color = s.deadman ? kBad : (!s.play_enabled ? kWarn : kAccent);
    // Resting, done for today or outside play hours: say until when.
    std::string label = activity_label(s);
    const char *a = s.activity ? s.activity : "";
    if (play_clock_ != NULL && !s.deadman && s.play_enabled &&
        (strcmp(a, "resting") == 0 || strcmp(a, "day_done") == 0 || strcmp(a, "off_hours") == 0)) {
        const std::string why = play_clock_->gate_text(time(NULL));
        if (!why.empty()) label = why;
    }
    text(screen, label, cv::Point(14, 76), 0.95, activity_color, 2);

    // Which game mode setting is in force (Main menu > Game modes).
    char line[96];
    const SettingDef *mode_def = settings_find("game.mode");
    char mode[48];
    setting_format(config_, mode_def, mode, sizeof(mode));
    snprintf(line, sizeof(line), "Game mode: %s%s", mode,
             config_->game.mode == GAME_MODE_AUTO ? "" : " (fixed)");
    text(screen, line, cv::Point(14, 104), 0.55, kText, 1);

    snprintf(line, sizeof(line), "Cats %d    People %d", s.cats, s.people);
    text(screen, line, cv::Point(14, 134), 0.6, kText, 1);
    text(screen, "Laser", cv::Point(14, 164), 0.6, kText, 1);
    text(screen, s.laser_on ? "ON" : "off", cv::Point(80, 164), 0.6, s.laser_on ? kBad : kDim, s.laser_on ? 2 : 1);
    draw_game_lines(screen, s, 196);

    // Live thumbnail, bottom right (left out when the camera is on show
    // next to the screen).
    if (status_live_picture_) {
        const cv::Rect thumb_area(264, 128, 208, 156);
        cv::rectangle(screen, thumb_area, kPanel, cv::FILLED);
        blit_fit(screen, live_view, thumb_area);
    }

    text(screen, "Click: menu", cv::Point(14, 270), 0.5, kDim, 1);
    text(screen, "Turn: live view", cv::Point(14, 294), 0.5, kDim, 1);
}

// Status screen: the running game, or else the last one.
void Ui::draw_game_lines(cv::Mat &screen, const UiStatus &s, int y) {
    char dur[16];
    char line[96];
    if (s.game != NULL) {
        format_game_duration(s.game->play_sec, dur, sizeof(dur));
        if (config_->play.game_minutes > 0.0) {
            char len[16];
            format_game_duration(config_->play.game_minutes * 60.0, len, sizeof(len));
            snprintf(line, sizeof(line), "Game %s of %s", dur, len);
        } else {
            snprintf(line, sizeof(line), "Game %s", dur);
        }
        text(screen, line, cv::Point(14, y), 0.6, kAccent, 2);
        snprintf(line, sizeof(line), "Catches %d  Pounces %d", s.game->catches, s.game->pounces);
        text(screen, line, cv::Point(14, y + 28), 0.55, kText, 1);
    } else if (history_ != NULL && history_->size() > 0) {
        const GameSummary &g = history_->recent(0);
        char when[48];
        format_game_time(g.started_at, time(NULL), when, sizeof(when));
        snprintf(line, sizeof(line), "Last game  %s", when);
        text(screen, line, cv::Point(14, y), 0.5, kDim, 1);
        format_game_duration(g.play_sec, dur, sizeof(dur));
        snprintf(line, sizeof(line), "%s, %d catch%s", dur, g.catches, g.catches == 1 ? "" : "es");
        text(screen, line, cv::Point(14, y + 26), 0.55, kText, 1);
    }
}

void Ui::draw_live(cv::Mat &screen, const UiStatus &s, const cv::Mat &live_view) {
    live_rect_ = blit_fit(screen, live_view, cv::Rect(0, 0, kWidth, kHeight));
    live_size_ = live_view.size();
    draw_rec_chip(screen, kWidth - 6, 6);

    // Back corner.
    cv::rectangle(screen, kLiveBack, kPanel, cv::FILLED);
    text_center(screen, "<", kLiveBack.x + kLiveBack.width / 2, kLiveBack.y + 31, 0.9, kText, 2);

    // Where the finger is aiming, with a ring that shrinks as the hold runs out.
    cv::Point2f aim;
    if (manual_target(now_sec_, &aim)) {
        // Yellow while the dot is held off a cat or person short of the aim point.
        const bool held_off = s.activity != NULL &&
            (strcmp(s.activity, "manual_avoid") == 0 || strcmp(s.activity, "manual_blind") == 0);
        const cv::Scalar color = held_off ? kWarn : kAccent;
        const cv::Point c = frame_to_screen(aim);
        cv::circle(screen, c, 14, color, 2, cv::LINE_AA);
        cv::line(screen, c - cv::Point(22, 0), c - cv::Point(8, 0), color, 2, cv::LINE_AA);
        cv::line(screen, c + cv::Point(8, 0), c + cv::Point(22, 0), color, 2, cv::LINE_AA);
        cv::line(screen, c - cv::Point(0, 22), c - cv::Point(0, 8), color, 2, cv::LINE_AA);
        cv::line(screen, c + cv::Point(0, 8), c + cv::Point(0, 22), color, 2, cv::LINE_AA);
        if (!aim_touching_ && config_->laser.touch_hold_sec > 0.0) {
            const double left = 1.0 - (now_sec_ - aim_release_sec_) / config_->laser.touch_hold_sec;
            cv::ellipse(screen, c, cv::Size(19, 19), -90.0, 0.0, 360.0 * std::max(0.0, left), kText, 2, cv::LINE_AA);
        }
    } else {
        const std::string hint = "Touch to aim the laser";
        const cv::Size hs = text_size(hint, 0.5, 1);
        cv::rectangle(screen, cv::Rect(kLiveBack.width + 6, 6, hs.width + 12, 22), kPanel, cv::FILLED);
        text(screen, hint, cv::Point(kLiveBack.width + 12, 22), 0.5, kDim, 1);
    }

    // Small state chip so the screen still says what is going on.
    std::string label = activity_label(s);
    if (s.game != NULL) {
        char dur[16];
        format_game_duration(s.game->play_sec, dur, sizeof(dur));
        label += std::string("  ") + dur;
    }
    const cv::Size sz = text_size(label, 0.5, 1);
    cv::rectangle(screen, cv::Rect(kWidth - sz.width - 16, kHeight - 26, sz.width + 12, 22), kPanel, cv::FILLED);
    text(screen, label, cv::Point(kWidth - sz.width - 10, kHeight - 10), 0.5, kText, 1);
}

void Ui::draw_menu(cv::Mat &screen) {
    const Frame &f = stack_.back();
    const Menu &m = menus_[f.menu];
    draw_title_bar(screen, m.title, NULL);

    const int n = (int)m.items.size();
    for (int row = 0; row < kVisibleRows && f.scroll + row < n; ++row) {
        const int index = f.scroll + row;
        const Item &item = m.items[index];
        const int y = kListTop + row * kRowH;
        const bool selected = (index == f.cursor);
        if (selected) {
            cv::rectangle(screen, cv::Rect(0, y, kWidth - 10, kRowH - 2), kAccent, cv::FILLED);
        }
        const cv::Scalar fg = selected ? kAccentText : kText;
        const cv::Scalar dim = selected ? kAccentText : kDim;
        const int baseline = y + 23;
        text(screen, item.label, cv::Point(14, baseline), 0.6, fg, selected ? 2 : 1);

        std::string right;
        if (item.kind == ITEM_SUBMENU) {
            right = ">";
            if (item.setting != NULL) {
                char buf[48];
                setting_format(config_, item.setting, buf, sizeof(buf));
                right = std::string(buf) + "  >";
            }
        } else if (item.kind == ITEM_SETTING) {
            char buf[48];
            setting_format(config_, item.setting, buf, sizeof(buf));
            right = buf;
            if (item.setting->needs_restart) right += " *";
        } else if (item.kind == ITEM_INFO || item.kind == ITEM_GAME || item.kind == ITEM_ACTION) {
            right = item.info;
        }
        if (!right.empty()) {
            text_right(screen, right, kWidth - 22, baseline, 0.55, item.kind == ITEM_SUBMENU ? fg : dim, 1);
        }
    }

    // Scrollbar.
    if (n > kVisibleRows) {
        const int track_h = kHeight - kListTop - kFooterH;
        const int thumb_h = std::max(20, track_h * kVisibleRows / n);
        const int thumb_y = kListTop + (track_h - thumb_h) * f.scroll / (n - kVisibleRows);
        cv::rectangle(screen, cv::Rect(kWidth - 6, kListTop, 4, track_h), kPanel, cv::FILLED);
        cv::rectangle(screen, cv::Rect(kWidth - 6, thumb_y, 4, thumb_h), kDim, cv::FILLED);
    }

    // What the selected row does.
    std::string help;
    if (f.cursor >= 0 && f.cursor < n) {
        const Item &item = m.items[f.cursor];
        if (item.kind == ITEM_SETTING && item.setting->help != NULL) {
            help = item.setting->help;   // restart-only rows already say so
        } else {
            help = item.help;
        }
    }
    draw_footer(screen, help);
}

void Ui::draw_footer(cv::Mat &screen, const std::string &help) {
    const int top = kHeight - kFooterH;
    cv::rectangle(screen, cv::Rect(0, top, kWidth, kFooterH), kPanel, cv::FILLED);
    const std::string body = help.empty() ? "Turn: move    Click: open    Hold: back" : help;
    const std::vector<std::string> lines = wrap_text(body, kWidth - 20, 0.42);
    const int first_y = lines.size() >= 2 ? top + 16 : top + 25;
    for (size_t i = 0; i < lines.size() && i < 2; ++i) {
        text(screen, lines[i], cv::Point(10, first_y + (int)i * 17), 0.42, help.empty() ? kDim : kText, 1);
    }
}

void Ui::draw_edit(cv::Mat &screen) {
    draw_title_bar(screen, std::string("< ") + edit_def_->label, NULL);
    if (edit_def_->help != NULL) {
        const std::vector<std::string> lines = wrap_text(edit_def_->help, kWidth - 40, 0.45);
        for (size_t i = 0; i < lines.size() && i < 2; ++i) {
            text_center(screen, lines[i], kWidth / 2, 54 + (int)i * 19, 0.45, kDim, 1);
        }
    }

    GatoinoConfig preview = *config_;
    setting_set(&preview, edit_def_, edit_value_);
    char buf[48];
    setting_format(&preview, edit_def_, buf, sizeof(buf));
    text_center(screen, buf, kWidth / 2, 120, 1.5, kAccent, 3);

    // Position within the range.
    const double span = edit_def_->max - edit_def_->min;
    const double frac = span > 0 ? (setting_get(&preview, edit_def_) - edit_def_->min) / span : 0.0;
    const cv::Rect bar(40, 152, kWidth - 80, 8);
    cv::rectangle(screen, bar, kPanel, cv::FILLED);
    cv::rectangle(screen, cv::Rect(bar.x, bar.y, (int)(bar.width * frac), bar.height), kAccent, cv::FILLED);
    char lo[32], hi[32];
    snprintf(lo, sizeof(lo), "%.*f", edit_def_->decimals, edit_def_->min);
    snprintf(hi, sizeof(hi), "%.*f", edit_def_->decimals, edit_def_->max);
    text(screen, lo, cv::Point(bar.x, bar.y + 28), 0.45, kDim, 1);
    text_right(screen, hi, bar.x + bar.width, bar.y + 28, 0.45, kDim, 1);

    const char *hint = edit_def_->needs_restart ? "Takes effect after restart" : "Turn to change, click to save, hold to cancel";
    text_center(screen, hint, kWidth / 2, 220, 0.45, kDim, 1);

    button(screen, kBtnMinus, "-", false);
    button(screen, kBtnOk, "OK", true);
    button(screen, kBtnPlus, "+", false);
}

void Ui::draw_confirm(cv::Mat &screen) {
    const bool clear = confirm_action_ == ACTION_CLEAR_HISTORY;
    draw_title_bar(screen, clear ? "Clear history" : "Restore defaults", NULL);
    text_center(screen, clear ? "Delete every saved game?" : "Reset every setting to its default?",
                kWidth / 2, 120, 0.6, kText, 1);
    text_center(screen, clear ? "Click to clear, hold to cancel" : "Click to restore, hold to cancel",
                kWidth / 2, 160, 0.5, kDim, 1);
    button(screen, kBtnCancel, "Cancel", false);
    button(screen, kBtnConfirm, clear ? "Clear" : "Restore", true);
}

void Ui::draw_summary(cv::Mat &screen) {
    const GameSummary &g = summary_;
    char buf[64];
    char dur[16];

    if (summary_index_ < 0) {
        draw_title_bar(screen, "Game over", NULL);
    } else {
        snprintf(buf, sizeof(buf), "Game history  %d/%zu", summary_index_ + 1,
                 history_ ? history_->size() : (size_t)0);
        draw_title_bar(screen, buf, NULL);
    }
    format_game_time(g.started_at, time(NULL), buf, sizeof(buf));
    text_right(screen, buf, kWidth - 12, 23, 0.55, kDim, 1);

    // Headline numbers.
    format_game_duration(g.play_sec, dur, sizeof(dur));
    tile(screen, cv::Rect(8, 42, 150, 74), dur, "play time");
    tile(screen, cv::Rect(165, 42, 150, 74), std::to_string(g.catches), "catches");
    tile(screen, cv::Rect(322, 42, 150, 74), std::to_string(g.pounces), "pounces");

    // Second row: how lively the cat was, how much the laser ran.
    if (g.cat_seen_sec > 0.0) snprintf(buf, sizeof(buf), "Cat active %.0f%%", 100.0 * g.cat_active_sec / g.cat_seen_sec);
    else snprintf(buf, sizeof(buf), "Cat active -");
    text(screen, buf, cv::Point(14, 138), 0.5, kText, 1);
    format_game_duration(g.laser_sec, dur, sizeof(dur));
    snprintf(buf, sizeof(buf), "Laser on %s", dur);
    text_right(screen, buf, kWidth - 14, 138, 0.5, kText, 1);

    // Third row: engagement overall and per chase mode, so it shows which
    // games this cat answers.
    double chase_sec = 0.0;
    for (int a = 0; a < GAME_ACTIVITY_COUNT; ++a) {
        if (game_activity_is_chase((GameActivity)a)) chase_sec += g.activity_sec[a];
    }
    if (chase_sec > 0.0) snprintf(buf, sizeof(buf), "Engagement %.0f%%", 100.0 * g.engagement_avg);
    else snprintf(buf, sizeof(buf), "Engagement -");
    text(screen, buf, cv::Point(14, 162), 0.5, kText, 1);
    static const char *const kModeShort[GAME_CHASE_MODE_COUNT] = {"Circling", "Stare", "Zig-zag"};
    std::string per_mode;
    for (int m = 0; m < GAME_CHASE_MODE_COUNT; ++m) {
        char part[32];
        if (g.mode_engagement[m] >= 0.0f) snprintf(part, sizeof(part), "%s %.0f%%", kModeShort[m], 100.0 * g.mode_engagement[m]);
        else snprintf(part, sizeof(part), "%s -", kModeShort[m]);
        if (!per_mode.empty()) per_mode += "   ";
        per_mode += part;
    }
    text_right(screen, per_mode, kWidth - 14, 162, 0.45, kText, 1);

    // Mode mix: one bar, then a two-column legend with times.
    const cv::Rect bar(14, 172, kWidth - 28, 12);
    cv::rectangle(screen, bar, kPanel, cv::FILLED);
    double total = 0.0;
    for (int a = 0; a < GAME_ACTIVITY_COUNT; ++a) total += g.activity_sec[a];
    if (total > 0.0) {
        double acc = 0.0;
        for (int a = 0; a < GAME_ACTIVITY_COUNT; ++a) {
            const int x0 = bar.x + (int)lround(bar.width * acc / total);
            acc += g.activity_sec[a];
            const int x1 = bar.x + (int)lround(bar.width * acc / total);
            if (x1 > x0) cv::rectangle(screen, cv::Rect(x0, bar.y, x1 - x0, bar.height), kActivityColors[a], cv::FILLED);
        }
    }
    for (int a = 0; a < GAME_ACTIVITY_COUNT; ++a) {
        const int col = a % 2;
        const int row = a / 2;
        const int x = 14 + col * 236;
        const int y = 208 + row * 20;
        const bool used = g.activity_sec[a] > 0.5;
        cv::rectangle(screen, cv::Rect(x, y - 11, 12, 12), kActivityColors[a], cv::FILLED);
        text(screen, game_activity_label((GameActivity)a), cv::Point(x + 20, y), 0.5, used ? kText : kDim, 1);
        format_game_duration(g.activity_sec[a], dur, sizeof(dur));
        if (total > 0.0) snprintf(buf, sizeof(buf), "%s  %2.0f%%", dur, 100.0 * g.activity_sec[a] / total);
        else snprintf(buf, sizeof(buf), "%s", dur);
        text_right(screen, buf, x + 222, y, 0.5, used ? kText : kDim, 1);
    }

    // How it ended.
    snprintf(buf, sizeof(buf), "Ended: %s", game_end_reason_label(g.end_reason));
    if (g.max_cats > 1) {
        char cats[24];
        snprintf(cats, sizeof(cats), "  -  %d cats", g.max_cats);
        strncat(buf, cats, sizeof(buf) - strlen(buf) - 1);
    }
    text(screen, buf, cv::Point(14, 291), 0.45, kDim, 1);
    text(screen, summary_index_ < 0 ? "Click: close" : "Turn: older / newer    Click: back",
         cv::Point(14, 312), 0.45, kDim, 1);
}

void Ui::render(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view, double now_sec) {
    now_sec_ = now_sec;
    if (screen_ == SCREEN_SUMMARY && summary_index_ < 0) {
        // A just-ended game stays up for ui.summary_sec, input or not.
        if (now_sec >= summary_until_sec_) screen_ = SCREEN_STATUS;
    } else if (screen_ != SCREEN_STATUS && screen_ != SCREEN_LIVE && screen_ != SCREEN_CHECK &&
               now_sec - last_input_sec_ > config_->ui.menu_timeout_sec) {
        if (screen_ == SCREEN_EDIT) finish_edit(false);
        stack_.clear();
        screen_ = SCREEN_STATUS;
    }
    // A summary held back for a menu or for touch aiming shows once the
    // status screen, or a live view nobody is aiming on, is back.
    cv::Point2f aim;
    if (summary_pending_ && (screen_ == SCREEN_STATUS || screen_ == SCREEN_LIVE) &&
        !manual_target(now_sec, &aim)) {
        summary_pending_ = false;
        summary_ = pending_game_;
        summary_index_ = -1;
        summary_until_sec_ = now_sec + config_->ui.summary_sec;  // full display time from now
        screen_ = SCREEN_SUMMARY;
    }

    // A clip that stopped by itself (time up, disk full) says how it went.
    const bool recording = clips_ != NULL && clips_->recording();
    if (was_recording_ && !recording) show_toast(clips_->last_result(), now_sec);
    was_recording_ = recording;
    update_record_row();

    screen.create(kHeight, kWidth, CV_8UC3);
    screen.setTo(kBg);
    switch (screen_) {
        case SCREEN_STATUS: draw_status(screen, status, live_view); break;
        case SCREEN_LIVE: draw_live(screen, status, live_view); break;
        case SCREEN_MENU: draw_menu(screen); break;
        case SCREEN_EDIT: draw_edit(screen); break;
        case SCREEN_CONFIRM: draw_confirm(screen); break;
        case SCREEN_SUMMARY: draw_summary(screen); break;
        case SCREEN_CHECK: draw_check(screen, live_view); break;
    }

    if (!toast_.empty() && now_sec < toast_until_sec_) {
        if (screen_ == SCREEN_MENU) {
            // Menus have a help footer: the toast takes it over for a moment.
            const cv::Rect r(0, kHeight - kFooterH, kWidth, kFooterH);
            cv::rectangle(screen, r, kPanel, cv::FILLED);
            cv::rectangle(screen, r, kAccent, 1);
            text_center(screen, toast_, kWidth / 2, r.y + 27, 0.55, kText, 1);
        } else {
            const cv::Size sz = text_size(toast_, 0.55, 1);
            const cv::Rect r((kWidth - sz.width) / 2 - 12, kHeight - 44, sz.width + 24, 30);
            cv::rectangle(screen, r, kPanel, cv::FILLED);
            cv::rectangle(screen, r, kAccent, 1);
            text(screen, toast_, cv::Point(r.x + 12, r.y + 21), 0.55, kText, 1);
        }
    }

    // As the panel needs it (Hardware check > Screen).
    screen_apply_fix(config_->ui.screen_fix, screen);
}

// ---- Hardware check

bool Ui::in_hardware_check() const {
    if (screen_ == SCREEN_CHECK) return true;
    if (screen_ != SCREEN_MENU && screen_ != SCREEN_EDIT && screen_ != SCREEN_CONFIRM) return false;
    for (size_t i = 0; i < stack_.size(); ++i) {
        if (stack_[i].menu == hw_menu_) return true;
    }
    return false;
}

void Ui::open_check(HwTest test) {
    if (hw_ == NULL) {
        show_toast("Not available here", now_sec_);
        return;
    }
    hw_->start(test, now_sec_);
    screen_fix_saved_ = config_->ui.screen_fix;
    screen_ = SCREEN_CHECK;
}

void Ui::close_check() {
    if (hw_ != NULL) hw_->stop();
    screen_ = stack_.empty() ? SCREEN_STATUS : SCREEN_MENU;
    if (!stack_.empty() && stack_.back().menu == hw_menu_) {
        const int cursor = stack_.back().cursor;
        rebuild_hw_menu();
        stack_.back().cursor = 0;
        stack_.back().scroll = 0;
        move_cursor(cursor);
    }
}

// Touch misses this small (screen pixels) count as lined up; a fix has to
// do clearly better than the current one to be offered.
static const float kTouchGoodPx = 12.0f;
static const float kTouchGainPx = 4.0f;

bool Ui::touch_fix(TouchFit *fit, float *current_err) const {
    if (!hw_->touch_fit(&config_->ui, kWidth, kHeight, current_err, fit)) return false;
    return *current_err > kTouchGoodPx && fit->err < *current_err - kTouchGainPx;
}

void Ui::save_touch_fit(const TouchFit &fit) {
    setting_set(config_, settings_find("ui.touch_orientation"), fit.orientation);
    setting_set(config_, settings_find("ui.touch_scale_x"), fit.scale_x);
    setting_set(config_, settings_find("ui.touch_offset_x"), fit.offset_x);
    setting_set(config_, settings_find("ui.touch_scale_y"), fit.scale_y);
    setting_set(config_, settings_find("ui.touch_offset_y"), fit.offset_y);
    if (config_->settings_path == NULL) show_toast("Applied (no settings file)", now_sec_);
    else if (settings_save(config_, config_->settings_path) == 0) show_toast("Touch fix saved", now_sec_);
    else show_toast("Save failed", now_sec_);
    fprintf(stderr, "Hardware check: touch fix orientation=%d x*%.3f%+.1f y*%.3f%+.1f (taps off by %.1f px with it)\n",
            fit.orientation, fit.scale_x, fit.offset_x, fit.scale_y, fit.offset_y, fit.err);
}

void Ui::screen_fix_step(int delta) {
    const int n = SCREEN_FIX_COUNT;
    const int fix = ((config_->ui.screen_fix + delta) % n + n) % n;
    setting_set(config_, settings_find("ui.screen_fix"), fix);   // shows at once; saved on click
}

void Ui::screen_fix_close(bool save) {
    if (save && config_->ui.screen_fix != screen_fix_saved_) {
        apply_and_save(settings_find("ui.screen_fix"), config_->ui.screen_fix);
        fprintf(stderr, "Hardware check: screen fix %d\n", config_->ui.screen_fix);
    } else if (!save) {
        setting_set(config_, settings_find("ui.screen_fix"), screen_fix_saved_);
    }
    close_check();
}

void Ui::save_calibration() {
    const HwCalibration &r = hw_->calibration();
    if (!r.ok || r.frame.width <= 0 || r.frame.height <= 0) return;
    setting_set(config_, settings_find("servo.reverse_pan"), r.reverse_pan ? 1.0 : 0.0);
    setting_set(config_, settings_find("servo.reverse_tilt"), r.reverse_tilt ? 1.0 : 0.0);
    setting_set(config_, settings_find("servo.swap_axes"), r.swap_axes ? 1.0 : 0.0);
    setting_set(config_, settings_find("calibration.x_per_deg"), r.px_per_deg_x / r.frame.width);
    setting_set(config_, settings_find("calibration.y_per_deg"), r.px_per_deg_y / r.frame.height);
    setting_set(config_, settings_find("calibration.center_x"), r.center.x / r.frame.width);
    setting_set(config_, settings_find("calibration.center_y"), r.center.y / r.frame.height);
    // A failed save stays unsaved, so the next click tries again.
    if (config_->settings_path == NULL) {
        hw_->set_calibration_saved();
        show_toast("Applied (no settings file)", now_sec_);
    } else if (settings_save(config_, config_->settings_path) == 0) {
        hw_->set_calibration_saved();
        show_toast("Calibration saved", now_sec_);
    } else {
        show_toast("Save failed, click to try again", now_sec_);
    }
    fprintf(stderr, "Hardware check: calibration applied, %s (reverse_pan=%d reverse_tilt=%d swap=%d)\n",
            hw_->calibration_saved() ? "saved" : "NOT saved", config_->servo.reverse_pan,
            config_->servo.reverse_tilt, config_->servo.swap_axes);
}

void Ui::check_click() {
    switch (hw_->test()) {
        case HW_TEST_CALIBRATE:
            if (hw_->cal_phase() == HwCheck::CAL_DONE && hw_->calibration().ok) {
                if (!hw_->calibration_saved()) save_calibration();
                else close_check();
            } else {
                hw_->click(now_sec_);   // start, or try again
            }
            break;
        case HW_TEST_TOUCH: {
            TouchFit fit;
            float err = -1.0f;
            if (touch_fix(&fit, &err)) save_touch_fit(fit);
            hw_->click(now_sec_);   // tap the crosses again
            break;
        }
        default:
            hw_->click(now_sec_);
            break;
    }
}

void Ui::check_touch(const InputEvent &raw, const InputEvent &event) {
    const cv::Point p(event.x, event.y);
    const bool up = event.type == INPUT_TOUCH_UP;
    const bool title = p.y < kTitleH;
    switch (hw_->test()) {
        case HW_TEST_TOUCH:
            if (hw_->touch_taps() < HwCheck::kTouchTargets) {
                // Every tap counts for the cross on show, wherever it lands.
                if (up) {
                    hw_->tap(cv::Point(raw.x, raw.y));
                    TouchFit fit;
                    float err = -1.0f;
                    if (hw_->touch_fit(&config_->ui, kWidth, kHeight, &err, &fit)) {
                        fprintf(stderr, "Hardware check: touch taps off by %.1f px; best fix %.1f px\n", err,
                                fit.err);
                    }
                }
                break;
            }
            if (!up) break;
            if (title) {
                close_check();
            } else if (kBtnCancel.contains(p)) {
                hw_->click(now_sec_);
            } else if (kBtnConfirm.contains(p)) {
                TouchFit fit;
                float err = -1.0f;
                if (touch_fix(&fit, &err)) check_click();
                else close_check();
            }
            break;
        case HW_TEST_SCREEN:
            if (!up) break;
            if (title) screen_fix_close(false);
            else if (kBtnCancel.contains(p)) screen_fix_step(+1);
            else if (kBtnConfirm.contains(p)) screen_fix_close(true);
            break;
        case HW_TEST_SERVOS:
            if (title) {
                if (up) close_check();
            } else if (kServoPad.contains(p) && !up) {
                const float limit = hw_->limit_deg();
                const float fx = (float)(p.x - kServoPad.x) / (float)kServoPad.width;
                const float fy = (float)(p.y - kServoPad.y) / (float)kServoPad.height;
                hw_->point_servos((fx * 2.0f - 1.0f) * limit, (fy * 2.0f - 1.0f) * limit);
            } else if (kServoMode.contains(p) && up) {
                hw_->click(now_sec_);
            }
            break;
        case HW_TEST_KNOB:
            if (title && up) close_check();
            break;
        default:   // calibrate, laser: a tap anywhere is a click
            if (!up) break;
            if (title) close_check();
            else check_click();
            break;
    }
}

void Ui::draw_check(cv::Mat &screen, const cv::Mat &live_view) {
    if (hw_ == NULL) return;
    switch (hw_->test()) {
        case HW_TEST_CALIBRATE: draw_check_calibrate(screen); break;
        case HW_TEST_SERVOS: draw_check_servos(screen); break;
        case HW_TEST_LASER: draw_check_laser(screen, live_view); break;
        case HW_TEST_TOUCH: draw_check_touch(screen); break;
        case HW_TEST_SCREEN: draw_check_screen(screen); break;
        case HW_TEST_KNOB: draw_check_knob(screen); break;
        default: break;
    }
    if (hw_->laser_blocked()) {
        const cv::Rect r(0, kTitleH, kWidth, 26);
        cv::rectangle(screen, r, kBad, cv::FILLED);
        text_center(screen, hw_->camera_ok() ? "Laser off: a cat or person may be in view"
                                             : "No camera: the laser stays off",
                    kWidth / 2, r.y + 18, 0.5, kText, 1);
    }
}

void Ui::draw_check_calibrate(cv::Mat &screen) {
    draw_title_bar(screen, "< Calibrate aim", NULL);
    const HwCheck::CalPhase phase = hw_->cal_phase();
    char line[128];

    if (phase == HwCheck::CAL_READY) {
        const std::vector<std::string> lines = wrap_text(
            "The laser lights up 9 spots in front of the toy while the camera looks for the dot. "
            "Point the toy at the floor where it plays, and keep people out of view: the laser "
            "waits while anyone is.", kWidth - 28, 0.5);
        for (size_t i = 0; i < lines.size() && i < 5; ++i) {
            text(screen, lines[i], cv::Point(14, 66 + (int)i * 22), 0.5, kText, 1);
        }
        if (config_->calibration.x_per_deg > 0.0f) {
            snprintf(line, sizeof(line), "Calibrated before. Running it again replaces that.");
        } else {
            snprintf(line, sizeof(line), "Not calibrated yet.");
        }
        text(screen, line, cv::Point(14, 194), 0.5, kDim, 1);
        text(screen, "Click: start    Hold: back", cv::Point(14, 300), 0.5, kDim, 1);
        button(screen, kBtnConfirm, "Start", true);
        return;
    }

    if (phase != HwCheck::CAL_DONE) {
        // The 3 x 3 grid as the camera sees it: seen, missed, now, to do.
        const std::vector<HwSpot> &spots = hw_->cal_spots();
        int found = 0;
        for (size_t i = 0; i < spots.size(); ++i) {
            const HwSpot &s = spots[i];
            if (s.found) found++;
            const int col = s.pan_deg < 0.0f ? 0 : (s.pan_deg > 0.0f ? 2 : 1);
            const int row = s.tilt_deg < 0.0f ? 0 : (s.tilt_deg > 0.0f ? 2 : 1);
            const cv::Point c(60 + col * 70, 100 + row * 70);
            const bool now = (int)i == hw_->cal_spot() && phase != HwCheck::CAL_DARK;
            if (s.done && s.found) {
                cv::circle(screen, c, 16, kGood, cv::FILLED, cv::LINE_AA);
            } else if (s.done) {
                cv::circle(screen, c, 16, kBad, 2, cv::LINE_AA);
                cv::line(screen, c - cv::Point(8, 8), c + cv::Point(8, 8), kBad, 2, cv::LINE_AA);
                cv::line(screen, c - cv::Point(8, -8), c + cv::Point(8, -8), kBad, 2, cv::LINE_AA);
            } else if (now) {
                const int r = 12 + (int)(4.0 * (0.5 + 0.5 * sin(now_sec_ * 8.0)));
                cv::circle(screen, c, r, kAccent, cv::FILLED, cv::LINE_AA);
            } else {
                cv::circle(screen, c, 16, kDim, 1, cv::LINE_AA);
            }
        }
        if (phase == HwCheck::CAL_DARK) {
            text(screen, "Looking for", cv::Point(270, 96), 0.6, kText, 1);
            text(screen, "stray red dots", cv::Point(270, 122), 0.6, kText, 1);
        } else {
            snprintf(line, sizeof(line), "Spot %d of %d", hw_->cal_spot() + 1, (int)spots.size());
            text(screen, line, cv::Point(270, 96), 0.75, kAccent, 2);
            text(screen, phase == HwCheck::CAL_MOVE ? "Moving" : "Finding the dot", cv::Point(270, 126), 0.55,
                 kText, 1);
            snprintf(line, sizeof(line), "Found so far: %d", found);
            text(screen, line, cv::Point(270, 156), 0.55, kDim, 1);
        }
        text(screen, "Hold: stop", cv::Point(14, 300), 0.5, kDim, 1);
        return;
    }

    const HwCalibration &r = hw_->calibration();
    const bool saved = hw_->calibration_saved();
    if (!r.ok) {
        text(screen, "Calibration failed", cv::Point(14, 68), 0.75, kBad, 2);
        snprintf(line, sizeof(line), "Dot found at %d of %d spots", r.found, r.total);
        text(screen, line, cv::Point(14, 100), 0.55, kText, 1);
        const std::vector<std::string> lines = wrap_text(r.problem ? r.problem : "", kWidth - 28, 0.5);
        for (size_t i = 0; i < lines.size() && i < 4; ++i) {
            text(screen, lines[i], cv::Point(14, 132 + (int)i * 22), 0.5, kText, 1);
        }
        text(screen, "Click: try again    Hold: back", cv::Point(14, 300), 0.5, kDim, 1);
        return;
    }

    text(screen, saved ? "Aim calibrated and saved" : "Aim calibrated", cv::Point(14, 68), 0.75, kGood, 2);
    const char *fix = saved ? "fixed" : "fixed on save";
    int y = 98;
    snprintf(line, sizeof(line), "Dot found at %d of %d spots", r.found, r.total);
    text(screen, line, cv::Point(14, y), 0.5, kText, 1);
    y += 24;
    snprintf(line, sizeof(line), "Servo plugs: %s", r.swap_axes ? "swapped" : "as expected");
    text(screen, line, cv::Point(14, y), 0.5, r.swap_axes ? kWarn : kText, 1);
    if (r.swap_axes) text_right(screen, fix, kWidth - 14, y, 0.5, kWarn, 1);
    y += 24;
    snprintf(line, sizeof(line), "Pan: %s, %.1f px per deg", r.reverse_pan ? "runs backwards" : "right way round",
             r.px_per_deg_x);
    text(screen, line, cv::Point(14, y), 0.5, r.reverse_pan ? kWarn : kText, 1);
    if (r.reverse_pan) text_right(screen, fix, kWidth - 14, y, 0.5, kWarn, 1);
    y += 24;
    snprintf(line, sizeof(line), "Tilt: %s, %.1f px per deg", r.reverse_tilt ? "runs backwards" : "right way round",
             r.px_per_deg_y);
    text(screen, line, cv::Point(14, y), 0.5, r.reverse_tilt ? kWarn : kText, 1);
    if (r.reverse_tilt) text_right(screen, fix, kWidth - 14, y, 0.5, kWarn, 1);
    y += 24;
    if (r.frame.width > 0 && r.frame.height > 0) {
        snprintf(line, sizeof(line), "Dot at centre: %.0f%% across, %.0f%% down", 100.0f * r.center.x / r.frame.width,
                 100.0f * r.center.y / r.frame.height);
        text(screen, line, cv::Point(14, y), 0.5, kText, 1);
        y += 24;
    }
    if (r.false_dot) {
        text(screen, "Something red showed up with the laser off.", cv::Point(14, y), 0.5, kWarn, 1);
    }
    if (saved) {
        text(screen, "Click or hold: back", cv::Point(14, 300), 0.5, kDim, 1);
    } else {
        text(screen, "Click: save    Hold: discard", cv::Point(14, 300), 0.5, kDim, 1);
        button(screen, kBtnConfirm, "Save", true);
    }
}

void Ui::draw_check_servos(cv::Mat &screen) {
    draw_title_bar(screen, "< Servos", NULL);
    const float limit = hw_->limit_deg();
    const float pan = hw_->servo_pan();
    const float tilt = hw_->servo_tilt();

    // The square spans the travel limit each way, as the camera sees it.
    cv::rectangle(screen, kServoPad, kPanel, cv::FILLED);
    const cv::Point mid(kServoPad.x + kServoPad.width / 2, kServoPad.y + kServoPad.height / 2);
    cv::line(screen, cv::Point(kServoPad.x, mid.y), cv::Point(kServoPad.br().x, mid.y), kDim, 1);
    cv::line(screen, cv::Point(mid.x, kServoPad.y), cv::Point(mid.x, kServoPad.br().y), kDim, 1);
    const cv::Point at(mid.x + (int)lround(pan / limit * kServoPad.width * 0.5f),
                       mid.y + (int)lround(tilt / limit * kServoPad.height * 0.5f));
    cv::circle(screen, at, 9, kAccent, cv::FILLED, cv::LINE_AA);
    text(screen, "Touch to point the servos", cv::Point(kServoPad.x, kServoPad.br().y + 20), 0.42, kDim, 1);

    char line[64];
    const HwCheck::ServoMode mode = hw_->servo_mode();
    snprintf(line, sizeof(line), "Pan  %+.0f deg", pan);
    text(screen, line, cv::Point(296, 80), 0.65, mode == HwCheck::SERVO_PAN ? kAccent : kText,
         mode == HwCheck::SERVO_PAN ? 2 : 1);
    snprintf(line, sizeof(line), "Tilt %+.0f deg", tilt);
    text(screen, line, cv::Point(296, 112), 0.65, mode == HwCheck::SERVO_TILT ? kAccent : kText,
         mode == HwCheck::SERVO_TILT ? 2 : 1);
    text(screen, mode == HwCheck::SERVO_SWEEP ? "Sweeping both" : (mode == HwCheck::SERVO_PAN ? "Turn: pan" : "Turn: tilt"),
         cv::Point(296, 146), 0.55, mode == HwCheck::SERVO_SWEEP ? kAccent : kText, 1);
    text(screen, "+pan: dot right", cv::Point(296, 176), 0.45, kDim, 1);
    text(screen, "+tilt: dot down", cv::Point(296, 196), 0.45, kDim, 1);
    text(screen, "Laser off", cv::Point(296, 220), 0.45, kDim, 1);
    button(screen, kServoMode,
           mode == HwCheck::SERVO_PAN ? "Tilt" : (mode == HwCheck::SERVO_TILT ? "Sweep" : "Stop"), false);
    text(screen, "Click: next    Hold: back", cv::Point(14, 300), 0.5, kDim, 1);
}

void Ui::draw_check_laser(cv::Mat &screen, const cv::Mat &live_view) {
    draw_title_bar(screen, "< Laser & camera", NULL);
    const bool on = hw_->laser_on();
    text(screen, "Laser", cv::Point(14, 84), 0.8, kText, 2);
    text(screen, on ? "ON" : "off", cv::Point(110, 84), 0.8, on ? kBad : kDim, on ? 2 : 1);

    char line[96];
    const float seen_on = hw_->seen_while_on();
    const float seen_off = hw_->seen_while_off();
    if (seen_on >= 0.0f) snprintf(line, sizeof(line), "Dot seen, laser on: %.0f%%", 100.0f * seen_on);
    else snprintf(line, sizeof(line), "Dot seen, laser on: -");
    text(screen, line, cv::Point(14, 118), 0.5, kText, 1);
    if (seen_off >= 0.0f) snprintf(line, sizeof(line), "Dot seen, laser off: %.0f%%", 100.0f * seen_off);
    else snprintf(line, sizeof(line), "Dot seen, laser off: -");
    text(screen, line, cv::Point(14, 142), 0.5, kText, 1);

    std::string verdict;
    cv::Scalar color = kDim;
    // The laser flickers at the brightness setting, so expect the dot in
    // about that share of frames.
    const float duty = config_->laser.brightness_percent / 100.0f;
    if (on && config_->laser.brightness_percent == 0) {
        verdict = "Laser brightness is 0%, so the laser never lights. Raise it in Settings > Laser.";
        color = kBad;
    } else if (on && seen_on >= 0.0f) {
        if (seen_on >= 0.8f * duty) { verdict = "The camera sees the dot."; color = kGood; }
        else if (seen_on >= 0.3f * duty) { verdict = "The camera loses the dot now and then. Try dimmer light or another spot."; color = kWarn; }
        else { verdict = "The camera can't find the dot. Is the laser on, and pointing where the camera looks?"; color = kBad; }
    } else if (!on && seen_off > 0.05f) {
        verdict = "Something red looks like the dot. Move it out of view.";
        color = kBad;
    } else if (!on) {
        verdict = "Click to switch the laser on.";
    }
    const int text_w = status_live_picture_ ? 236 : kWidth - 28;
    const std::vector<std::string> lines = wrap_text(verdict, text_w, 0.5);
    for (size_t i = 0; i < lines.size() && i < 4; ++i) {
        text(screen, lines[i], cv::Point(14, 176 + (int)i * 22), 0.5, color, 1);
    }

    // The camera with the dot it found (left out when the camera is on show
    // next to the screen).
    if (status_live_picture_) {
        const cv::Rect area(264, 46, 208, 156);
        cv::rectangle(screen, area, kPanel, cv::FILLED);
        const cv::Rect placed = blit_fit(screen, live_view, area);
        if (hw_->dot_seen() && placed.width > 0 && !live_view.empty()) {
            const cv::Point2f d = hw_->dot();
            const cv::Point c(placed.x + (int)lround(d.x * placed.width / live_view.cols),
                              placed.y + (int)lround(d.y * placed.height / live_view.rows));
            cv::circle(screen, c, 10, kGood, 2, cv::LINE_AA);
        }
    }
    snprintf(line, sizeof(line), "Turn: move  (pan %+.0f deg)", hw_->laser_pan());
    text(screen, line, cv::Point(14, 276), 0.5, kDim, 1);
    text(screen, "Click: laser on/off    Hold: back", cv::Point(14, 300), 0.5, kDim, 1);
}

void Ui::draw_check_touch(cv::Mat &screen) {
    const int taps = hw_->touch_taps();
    char title[64];
    if (taps < HwCheck::kTouchTargets) snprintf(title, sizeof(title), "Touch: tap the cross (%d of %d)", taps + 1,
                                               HwCheck::kTouchTargets);
    else snprintf(title, sizeof(title), "< Touch");
    draw_title_bar(screen, title, NULL);

    // Taps so far, as the current orientation places them, joined to their cross.
    const std::vector<cv::Point> &raw = hw_->touch_raw_taps();
    for (int i = 0; i < HwCheck::kTouchTargets; ++i) {
        const cv::Point t = HwCheck::touch_target(i);
        const bool current = i == taps;
        if (current || taps >= HwCheck::kTouchTargets || i < taps) {
            const cv::Scalar c = current ? kAccent : kDim;
            const int arm = current ? 22 : 12;
            cv::line(screen, t - cv::Point(arm, 0), t + cv::Point(arm, 0), c, current ? 2 : 1, cv::LINE_AA);
            cv::line(screen, t - cv::Point(0, arm), t + cv::Point(0, arm), c, current ? 2 : 1, cv::LINE_AA);
            if (current) cv::circle(screen, t, 12, c, 2, cv::LINE_AA);
        }
        if (i < (int)raw.size()) {
            const cv::Point p = touch_map(&config_->ui, kWidth, kHeight, raw[i]);
            cv::line(screen, t, p, kWarn, 1, cv::LINE_AA);
            cv::circle(screen, p, 5, kWarn, cv::FILLED, cv::LINE_AA);
        }
    }

    if (taps < HwCheck::kTouchTargets) {
        text(screen, "Hold the knob to leave", cv::Point(150, 306), 0.45, kDim, 1);
        return;
    }

    TouchFit fit;
    float current_err = -1.0f;
    const bool fix = touch_fix(&fit, &current_err);
    std::string msg;
    cv::Scalar color = kGood;
    char buf[200];
    if (fix && fit.orientation != config_->ui.touch_orientation) {
        const SettingDef *def = settings_find("ui.touch_orientation");
        snprintf(buf, sizeof(buf), "Touch looks turned ('%s'). Click to fix it: the taps would be off by %.0f px "
                 "at most.", def->choices[fit.orientation], fit.err);
        msg = buf;
        color = kWarn;
    } else if (fix) {
        snprintf(buf, sizeof(buf), "Touch is off by up to %.0f px. Click to line it up: then off by %.0f px at most.",
                 current_err, fit.err);
        msg = buf;
        color = kWarn;
    } else if (current_err <= kTouchGoodPx) {
        snprintf(buf, sizeof(buf), "Touch lines up: off by %.0f px at most.", current_err);
        msg = buf;
    } else {
        snprintf(buf, sizeof(buf), "Touch is off by up to %.0f px and no fix does better. Tap the crosses again, "
                 "dead centre, with a fingernail.", current_err);
        msg = buf;
        color = kWarn;
    }
    const cv::Rect box(20, 104, kWidth - 40, 108);
    cv::rectangle(screen, box, kPanel, cv::FILLED);
    const std::vector<std::string> lines = wrap_text(msg, box.width - 24, 0.5);
    for (size_t i = 0; i < lines.size() && i < 4; ++i) {
        text(screen, lines[i], cv::Point(box.x + 12, box.y + 28 + (int)i * 22), 0.5, color, 1);
    }
    button(screen, kBtnCancel, "Again", false);
    button(screen, kBtnConfirm, fix ? "Apply" : "Done", true);
}

// Colour bars named for what they should look like, and the fix in use:
// turning the knob tries the next one.
void Ui::draw_check_screen(cv::Mat &screen) {
    draw_title_bar(screen, "< Screen", NULL);
    struct Bar { const char *name; cv::Scalar bgr; };
    static const Bar kBars[] = {
        {"Red", cv::Scalar(0, 0, 230)}, {"Green", cv::Scalar(0, 200, 0)}, {"Blue", cv::Scalar(230, 60, 0)},
        {"White", cv::Scalar(255, 255, 255)}, {"Black", cv::Scalar(0, 0, 0)},
    };
    const int n = (int)(sizeof(kBars) / sizeof(kBars[0]));
    const int w = (kWidth - 28) / n;
    for (int i = 0; i < n; ++i) {
        const cv::Rect r(14 + i * w, kTitleH + 12, w - 8, 70);
        cv::rectangle(screen, r, kBars[i].bgr, cv::FILLED);
        cv::rectangle(screen, r, kDim, 1);
        text_center(screen, kBars[i].name, r.x + r.width / 2, r.br().y + 22, 0.5, kText, 1);
    }
    const SettingDef *def = settings_find("ui.screen_fix");
    char line[96];
    snprintf(line, sizeof(line), "Fix: %s", def->choices[config_->ui.screen_fix]);
    text(screen, line, cv::Point(14, 160), 0.55, kAccent, 1);
    const std::vector<std::string> lines = wrap_text(
        "Turn the knob (or tap Next) until each bar matches its name and this reads the right way up.", kWidth - 28,
        0.45);
    for (size_t i = 0; i < lines.size() && i < 3; ++i) {
        text(screen, lines[i], cv::Point(14, 186 + (int)i * 19), 0.45, kDim, 1);
    }
    button(screen, kBtnCancel, "Next", false);
    button(screen, kBtnConfirm, config_->ui.screen_fix != screen_fix_saved_ ? "Save" : "Done", true);
}

void Ui::draw_check_knob(cv::Mat &screen) {
    draw_title_bar(screen, "< Knob", NULL);
    text(screen, "Turn the knob both ways and click it.", cv::Point(14, 70), 0.55, kText, 1);

    // The marker follows the knob: right turns move it right.
    const cv::Rect track(40, 104, kWidth - 80, 8);
    cv::rectangle(screen, track, kPanel, cv::FILLED);
    const int x = track.x + (int)lround((hw_->knob_position() + 10) / 20.0 * track.width);
    cv::circle(screen, cv::Point(x, track.y + 4), 12, kAccent, cv::FILLED, cv::LINE_AA);
    text(screen, "left", cv::Point(track.x, track.y + 34), 0.45, kDim, 1);
    text_right(screen, "right", track.br().x, track.y + 34, 0.45, kDim, 1);

    char line[96];
    snprintf(line, sizeof(line), "Right turns %d    Left turns %d    Clicks %d", hw_->knob_right(), hw_->knob_left(),
             hw_->knob_clicks());
    text(screen, line, cv::Point(14, 176), 0.55, kText, 1);
    const bool all = hw_->knob_right() > 0 && hw_->knob_left() > 0 && hw_->knob_clicks() > 0;
    text(screen, all ? "Knob works. Hold it to leave: that checks the long press." : "Turn right, turn left and click.",
         cv::Point(14, 206), 0.5, all ? kGood : kDim, 1);
    const std::vector<std::string> lines = wrap_text(
        "Marker moves the wrong way? Turn on Reverse knob in Hardware check (needs a restart).", kWidth - 28, 0.45);
    for (size_t i = 0; i < lines.size() && i < 2; ++i) {
        text(screen, lines[i], cv::Point(14, 244 + (int)i * 20), 0.45, kDim, 1);
    }
    text(screen, "Hold: back", cv::Point(14, 300), 0.5, kDim, 1);
}
