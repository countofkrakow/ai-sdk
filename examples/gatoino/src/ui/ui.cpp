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
      last_input_sec_(now_sec),
      now_sec_(now_sec),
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
    const int info = add_menu("Info");
    history_menu_ = add_menu("Game history");  // filled in each time it opens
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
    item.help = "Laser, motion, timing, detection, bait, wave, knob and screen settings.";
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
    item.help = "Put every setting back to its default value (asks first).";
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

// Row of a history game in the Game history menu ("< Back", "Today", games...).
static int history_row_for_game(int index) {
    return index + 2;
}

void Ui::open_menu(int menu) {
    if (menu == history_menu_) rebuild_history_menu();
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
        handle_touch(event);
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
    if (status != NULL && status->state != NULL) {
        const std::string chip = status->state;
        const cv::Size sz = text_size(chip, 0.5, 1);
        const cv::Rect r(kWidth - sz.width - 22, 6, sz.width + 14, 22);
        cv::rectangle(screen, r, state_color(status->state), cv::FILLED);
        text(screen, chip, cv::Point(r.x + 7, r.y + 16), 0.5, kAccentText, 1);
    }
}

void Ui::draw_status(cv::Mat &screen, const UiStatus &s, const cv::Mat &live_view) {
    draw_title_bar(screen, "Gatoino", &s);

    const cv::Scalar activity_color = s.deadman ? kBad : (!s.play_enabled ? kWarn : kAccent);
    text(screen, activity_label(s), cv::Point(14, 76), 0.95, activity_color, 2);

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
    if (s.wave) text(screen, "Wave!", cv::Point(150, 164), 0.6, kWarn, 2);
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
        snprintf(line, sizeof(line), "Game %s", dur);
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

    // Back corner.
    cv::rectangle(screen, kLiveBack, kPanel, cv::FILLED);
    text_center(screen, "<", kLiveBack.x + kLiveBack.width / 2, kLiveBack.y + 31, 0.9, kText, 2);

    // Where the finger is aiming, with a ring that shrinks as the hold runs out.
    cv::Point2f aim;
    if (manual_target(now_sec_, &aim)) {
        // Yellow while the dot is held off a cat or person short of the aim point.
        const bool held_off = s.activity != NULL && strcmp(s.activity, "manual_avoid") == 0;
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
        } else if (item.kind == ITEM_INFO || item.kind == ITEM_GAME) {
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

    // How it started and ended.
    snprintf(buf, sizeof(buf), "Started by %s  -  Ended: %s",
             g.started_by_wave ? "a wave" : "the cat", game_end_reason_label(g.end_reason));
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
    } else if (screen_ != SCREEN_STATUS && screen_ != SCREEN_LIVE &&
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

    screen.create(kHeight, kWidth, CV_8UC3);
    screen.setTo(kBg);
    switch (screen_) {
        case SCREEN_STATUS: draw_status(screen, status, live_view); break;
        case SCREEN_LIVE: draw_live(screen, status, live_view); break;
        case SCREEN_MENU: draw_menu(screen); break;
        case SCREEN_EDIT: draw_edit(screen); break;
        case SCREEN_CONFIRM: draw_confirm(screen); break;
        case SCREEN_SUMMARY: draw_summary(screen); break;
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
}
