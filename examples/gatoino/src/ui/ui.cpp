#include "ui/ui.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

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

const int kTitleH = 34;
const int kRowH = 35;
const int kListTop = kTitleH + 2;
const int kVisibleRows = (Ui::kHeight - kListTop) / kRowH;

// Editor / confirm touch buttons.
const cv::Rect kBtnMinus(20, 236, 120, 64);
const cv::Rect kBtnOk(180, 236, 120, 64);
const cv::Rect kBtnPlus(340, 236, 120, 64);
const cv::Rect kBtnCancel(40, 236, 180, 64);
const cv::Rect kBtnConfirm(260, 236, 180, 64);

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

Ui::Ui(GatoinoConfig *config, double now_sec)
    : config_(config),
      screen_(SCREEN_STATUS),
      last_input_sec_(now_sec),
      now_sec_(now_sec),
      edit_def_(NULL),
      edit_original_(0.0),
      edit_value_(0.0),
      touch_row_(-1),
      touch_active_(false),
      toast_until_sec_(0.0) {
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

    Item item;
    item.submenu = -1;
    item.setting = NULL;
    item.action = ACTION_NONE;

    // Root: like Prusa, the first row returns to the status ("info") screen.
    item.kind = ITEM_ACTION; item.label = "Status screen"; item.action = ACTION_STATUS;
    menus_[root].items.push_back(item);
    item.label = "Live view"; item.action = ACTION_LIVE;
    menus_[root].items.push_back(item);
    item.action = ACTION_NONE;

    item.kind = ITEM_SETTING; item.setting = settings_find("play.mode"); item.label = item.setting->label;
    menus_[root].items.push_back(item);
    item.setting = settings_find("laser.brightness_percent"); item.label = "Laser brightness";
    menus_[root].items.push_back(item);
    item.setting = NULL;

    item.kind = ITEM_SUBMENU; item.label = "Settings"; item.submenu = settings;
    menus_[root].items.push_back(item);
    item.label = "Info"; item.submenu = info;
    menus_[root].items.push_back(item);
    item.submenu = -1;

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
        back.kind = ITEM_BACK; back.label = "< Back"; back.submenu = -1; back.setting = NULL; back.action = ACTION_NONE;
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
        menus_[settings].items.push_back(open);
    }
    item.kind = ITEM_ACTION; item.label = "Restore defaults"; item.action = ACTION_RESET_DEFAULTS;
    menus_[settings].items.push_back(item);
    item.action = ACTION_NONE;

    // Info: read-only facts.
    item.kind = ITEM_BACK; item.label = "< Back";
    menus_[info].items.push_back(item);
    item.kind = ITEM_INFO;
    item.label = "Settings file";
    item.info = config_->settings_path ? config_->settings_path : "(not saved)";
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

void Ui::open_menu(int menu) {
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
                stack_.clear();
                screen_ = SCREEN_LIVE;
            } else if (item.action == ACTION_RESET_DEFAULTS) {
                screen_ = SCREEN_CONFIRM;
            }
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
    if (stack_.empty() || y < kListTop) return -1;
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
        case SCREEN_LIVE:
            // Reserved for steering the laser by touch (next phase).
            break;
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
            if (kBtnConfirm.contains(p)) {
                settings_reset(config_);
                if (config_->settings_path) settings_save(config_, config_->settings_path);
                show_toast("Defaults restored", now_sec_);
                screen_ = SCREEN_MENU;
            } else if (kBtnCancel.contains(p)) {
                screen_ = SCREEN_MENU;
            }
            break;
    }
}

void Ui::handle_input(const InputEvent &event, double now_sec) {
    now_sec_ = now_sec;
    last_input_sec_ = now_sec;

    if (event.type == INPUT_TOUCH_DOWN || event.type == INPUT_TOUCH_MOVE || event.type == INPUT_TOUCH_UP) {
        handle_touch(event);
        return;
    }

    switch (screen_) {
        case SCREEN_STATUS:
            if (event.type == INPUT_CLICK) open_menu(0);
            else if (event.type == INPUT_ROTATE) screen_ = SCREEN_LIVE;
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
            if (event.type == INPUT_CLICK) {
                settings_reset(config_);
                if (config_->settings_path) settings_save(config_, config_->settings_path);
                show_toast("Defaults restored", now_sec);
                screen_ = SCREEN_MENU;
            } else if (event.type == INPUT_BACK) {
                screen_ = SCREEN_MENU;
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
    if (strcmp(a, "bait") == 0) return "Bait: luring the cat";
    if (strcmp(a, "wake_scan") == 0) return "Looking around";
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
    text(screen, activity_label(s), cv::Point(14, 82), 0.95, activity_color, 2);

    char line[96];
    snprintf(line, sizeof(line), "Cats %d    People %d", s.cats, s.people);
    text(screen, line, cv::Point(14, 122), 0.6, kText, 1);
    text(screen, "Laser", cv::Point(14, 156), 0.6, kText, 1);
    text(screen, s.laser_on ? "ON" : "off", cv::Point(80, 156), 0.6, s.laser_on ? kBad : kDim, s.laser_on ? 2 : 1);
    if (s.wave) text(screen, "Wave!", cv::Point(150, 156), 0.6, kWarn, 2);

    // Live thumbnail, bottom right.
    const cv::Rect thumb_area(264, 128, 208, 156);
    cv::rectangle(screen, thumb_area, kPanel, cv::FILLED);
    blit_fit(screen, live_view, thumb_area);

    text(screen, "Click: menu", cv::Point(14, 270), 0.5, kDim, 1);
    text(screen, "Turn: live view", cv::Point(14, 294), 0.5, kDim, 1);
}

void Ui::draw_live(cv::Mat &screen, const UiStatus &s, const cv::Mat &live_view) {
    blit_fit(screen, live_view, cv::Rect(0, 0, kWidth, kHeight));
    // Small state chip so the screen still says what is going on.
    const std::string label = activity_label(s);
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
        } else if (item.kind == ITEM_SETTING) {
            char buf[48];
            setting_format(config_, item.setting, buf, sizeof(buf));
            right = buf;
            if (item.setting->needs_restart) right += " *";
        } else if (item.kind == ITEM_INFO) {
            right = item.info;
        }
        if (!right.empty()) {
            text_right(screen, right, kWidth - 22, baseline, 0.55, item.kind == ITEM_SUBMENU ? fg : dim, 1);
        }
    }

    // Scrollbar.
    if (n > kVisibleRows) {
        const int track_h = kHeight - kListTop;
        const int thumb_h = std::max(20, track_h * kVisibleRows / n);
        const int thumb_y = kListTop + (track_h - thumb_h) * f.scroll / (n - kVisibleRows);
        cv::rectangle(screen, cv::Rect(kWidth - 6, kListTop, 4, track_h), kPanel, cv::FILLED);
        cv::rectangle(screen, cv::Rect(kWidth - 6, thumb_y, 4, thumb_h), kDim, cv::FILLED);
    }
}

void Ui::draw_edit(cv::Mat &screen) {
    draw_title_bar(screen, std::string("< ") + edit_def_->label, NULL);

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
    draw_title_bar(screen, "Restore defaults", NULL);
    text_center(screen, "Reset every setting to its default?", kWidth / 2, 120, 0.6, kText, 1);
    text_center(screen, "Click to restore, hold to cancel", kWidth / 2, 160, 0.5, kDim, 1);
    button(screen, kBtnCancel, "Cancel", false);
    button(screen, kBtnConfirm, "Restore", true);
}

void Ui::render(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view, double now_sec) {
    now_sec_ = now_sec;
    if (screen_ != SCREEN_STATUS && screen_ != SCREEN_LIVE &&
        now_sec - last_input_sec_ > config_->ui.menu_timeout_sec) {
        if (screen_ == SCREEN_EDIT) finish_edit(false);
        stack_.clear();
        screen_ = SCREEN_STATUS;
    }

    screen.create(kHeight, kWidth, CV_8UC3);
    screen.setTo(kBg);
    switch (screen_) {
        case SCREEN_STATUS: draw_status(screen, status, live_view); break;
        case SCREEN_LIVE: draw_live(screen, status, live_view); break;
        case SCREEN_MENU: draw_menu(screen); break;
        case SCREEN_EDIT: draw_edit(screen); break;
        case SCREEN_CONFIRM: draw_confirm(screen); break;
    }

    if (!toast_.empty() && now_sec < toast_until_sec_) {
        const cv::Size sz = text_size(toast_, 0.55, 1);
        const cv::Rect r((kWidth - sz.width) / 2 - 12, kHeight - 44, sz.width + 24, 30);
        cv::rectangle(screen, r, kPanel, cv::FILLED);
        cv::rectangle(screen, r, kAccent, 1);
        text(screen, toast_, cv::Point(r.x + 12, r.y + 21), 0.55, kText, 1);
    }
}
