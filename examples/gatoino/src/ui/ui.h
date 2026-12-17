#ifndef GATOINO_UI_UI_H_
#define GATOINO_UI_UI_H_

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "config.h"
#include "settings.h"
#include "ui/input.h"

/*
 * On-device UI for the 480x320 display, driven by the EC11 knob in the
 * style of Prusa printers, with touch as a second input:
 *
 *   Status screen  click -> main menu, turn -> live view
 *   Live view      click -> main menu, turn or long press -> status
 *   Menus          turn = move, click = open / edit / toggle, long press = back,
 *                  "< Back" row on top of every submenu
 *   Value editor   turn = change, click = save, long press = cancel
 *   Touch          tap a row = select and open; editor has - / + / OK buttons
 *
 * Menus fall back to the status screen after ui.menu_timeout_sec without
 * input. Settings edits apply live and are written to the settings file.
 */

struct UiStatus {
    const char *state;          // supervisor state name, e.g. "PLAY"
    const char *activity;       // behaviour name from the control loop, e.g. "zigzag_retreat"
    int cats;
    int people;
    bool laser_on;
    bool wave;
    bool deadman;
    bool play_enabled;          // false when play mode is Off
};

class Ui {
public:
    static const int kWidth = 480;
    static const int kHeight = 320;

    Ui(GatoinoConfig *config, double now_sec);

    void handle_input(const InputEvent &event, double now_sec);
    // Draws the current screen. live_view is the camera debug view (any size).
    void render(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view, double now_sec);

    // Human-readable name for what the toy is doing (shared with stats later).
    static const char *activity_label(const UiStatus &status);

private:
    enum Screen { SCREEN_STATUS, SCREEN_LIVE, SCREEN_MENU, SCREEN_EDIT, SCREEN_CONFIRM };
    enum ItemKind { ITEM_BACK, ITEM_SUBMENU, ITEM_SETTING, ITEM_ACTION, ITEM_INFO };
    enum Action { ACTION_NONE, ACTION_STATUS, ACTION_LIVE, ACTION_RESET_DEFAULTS };

    struct Item {
        ItemKind kind;
        std::string label;
        int submenu;                // ITEM_SUBMENU
        const SettingDef *setting;  // ITEM_SETTING
        Action action;              // ITEM_ACTION
        std::string info;           // ITEM_INFO right-hand text
    };
    struct Menu {
        std::string title;
        std::vector<Item> items;
    };
    struct Frame {
        int menu;
        int cursor;
        int scroll;
    };

    int add_menu(const std::string &title);
    void build_menus();
    void open_menu(int menu);
    void go_back();
    void activate(const Item &item);
    void move_cursor(int delta);
    void begin_edit(const SettingDef *def);
    void finish_edit(bool save);
    void apply_and_save(const SettingDef *def, double value);
    void show_toast(const std::string &text, double now_sec);
    void handle_touch(const InputEvent &event);
    int menu_row_at(int y) const;

    void draw_status(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view);
    void draw_live(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view);
    void draw_menu(cv::Mat &screen);
    void draw_edit(cv::Mat &screen);
    void draw_confirm(cv::Mat &screen);
    void draw_title_bar(cv::Mat &screen, const std::string &title, const UiStatus *status);

    GatoinoConfig *config_;
    Screen screen_;
    std::vector<Menu> menus_;
    std::vector<Frame> stack_;
    double last_input_sec_;
    double now_sec_;

    // Value editor.
    const SettingDef *edit_def_;
    double edit_original_;
    double edit_value_;

    // Touch tracking.
    int touch_row_;
    bool touch_active_;

    std::string toast_;
    double toast_until_sec_;
};

#endif
