#ifndef GATOINO_UI_UI_H_
#define GATOINO_UI_UI_H_

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "app/hw_check.h"
#include "app/play_clock.h"
#include "app/ports.h"
#include "config.h"
#include "settings.h"
#include "stats/game_history.h"
#include "stats/game_stats.h"
#include "ui/input.h"

/*
 * On-device UI for the 480x320 display, driven by the EC11 knob in the
 * style of Prusa printers, with touch as a second input:
 *
 *   Status screen  click -> main menu, turn -> live view
 *   Live view      click -> main menu, turn or long press -> status;
 *                  touch the picture to aim the laser, "<" corner -> status
 *   Menus          turn = move, click = open / edit / toggle, long press = back,
 *                  "< Back" row on top of every submenu
 *   Value editor   turn = change, click = save, long press = cancel
 *   Game summary   shown when a game ends; any input closes it. Opened from
 *                  Game history, turn = older / newer game, click = back
 *   Touch          tap a row = select and open; editor has - / + / OK buttons
 *   Hardware check a test page per part (app/hw_check.h): turn and click
 *                  run the test, long press = back
 *   Record a clip  last row of the main menu when the toy can save clips:
 *                  records while the toy plays; a red REC chip shows meanwhile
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
    bool deadman;
    bool play_enabled;          // false when play mode is Off
    const GameSummary *game;    // the game in progress, or NULL
};

class Ui {
public:
    static const int kWidth = 480;
    static const int kHeight = 320;

    // history is shown in the Game history menu and may be cleared from it.
    Ui(GatoinoConfig *config, GameHistory *history, double now_sec);

    void handle_input(const InputEvent &event, double now_sec);
    // A game just ended: show its summary now, or once the menus are closed.
    void show_game_over(const GameSummary &game, double now_sec);

    // Touch aiming on the live view, or AIM_* input from a simulator's
    // camera view (which works on any screen). True while a finger or the
    // mouse button is down and for laser.touch_hold_sec after it lifts;
    // *target is in camera-frame pixels. Touch aiming ends as soon as the
    // live view is left.
    bool manual_target(double now_sec, cv::Point2f *target) const;
    // The full-screen live view is showing.
    bool live_view_open() const { return screen_ == SCREEN_LIVE; }
    // Whether the status page shows a small live picture. Off when the
    // frontend already shows the camera next to the screen.
    void set_status_live_picture(bool show) { status_live_picture_ = show; }
    // The tests behind Main menu > Hardware check; without it that menu's
    // tests do nothing.
    void set_hw_check(HwCheck *hw) { hw_ = hw; }
    // Saves clips for Main menu > Record a clip; without it that row and
    // Settings > Clips are left out.
    void set_clips(ClipSink *clips);
    // Settings > Play time: the status screen says when the toy rests and how
    // long the game runs.
    void set_play_clock(const PlayClock *clock) { play_clock_ = clock; }
    // Main menu > Hardware check, or one of its tests, is open: play pauses
    // so the toy holds still while someone works on it.
    bool in_hardware_check() const;
    // Draws the current screen, as the panel needs it (ui.screen_fix). live_view
    // is the camera debug view (any size).
    void render(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view, double now_sec);

    // Human-readable name for what the toy is doing.
    static const char *activity_label(const UiStatus &status);

private:
    enum Screen { SCREEN_STATUS, SCREEN_LIVE, SCREEN_MENU, SCREEN_EDIT, SCREEN_CONFIRM, SCREEN_SUMMARY, SCREEN_CHECK };
    enum ItemKind { ITEM_BACK, ITEM_SUBMENU, ITEM_SETTING, ITEM_ACTION, ITEM_INFO, ITEM_GAME };
    enum Action {
        ACTION_NONE, ACTION_STATUS, ACTION_LIVE, ACTION_RESET_DEFAULTS, ACTION_CLEAR_HISTORY, ACTION_HW_TEST,
        ACTION_RECORD,
    };

    struct Item {
        Item() : kind(ITEM_INFO), submenu(-1), setting(NULL), action(ACTION_NONE), game(-1), test(HW_TEST_NONE) {}
        ItemKind kind;
        std::string label;
        int submenu;                // ITEM_SUBMENU
        const SettingDef *setting;  // ITEM_SETTING
        Action action;              // ITEM_ACTION
        std::string info;           // ITEM_INFO / ITEM_GAME right-hand text
        std::string help;           // footer text; settings use SettingDef::help
        int game;                   // ITEM_GAME: history index, 0 = most recent
        HwTest test;                // ACTION_HW_TEST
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
    void rebuild_history_menu();
    void rebuild_hw_menu();
    void open_menu(int menu);
    void go_back();
    void activate(const Item &item);
    void move_cursor(int delta);
    void begin_edit(const SettingDef *def);
    void finish_edit(bool save);
    void apply_and_save(const SettingDef *def, double value);
    void show_toast(const std::string &text, double now_sec);
    void ask_confirm(Action action);
    void answer_confirm(bool accept);
    void open_history_game(int index);
    void close_summary();
    void enter_live();
    bool screen_to_frame(const cv::Point &p, cv::Point2f *out) const;
    cv::Point frame_to_screen(const cv::Point2f &p) const;
    void handle_touch(const InputEvent &event);
    void handle_aim(const InputEvent &event);
    int menu_row_at(int y) const;
    void open_check(HwTest test);
    void close_check();
    void check_click();
    // raw: as the touch panel reported it; event: through the touch fixes (touch_map).
    void check_touch(const InputEvent &raw, const InputEvent &event);
    // After the Touch test's taps: a fix that lines them up clearly better
    // than the current one.
    bool touch_fix(TouchFit *fit, float *current_err) const;
    void save_touch_fit(const TouchFit &fit);
    void save_calibration();
    // Screen test: try the next screen fix; keep it, or go back to the saved one.
    void screen_fix_step(int delta);
    void screen_fix_close(bool save);

    void draw_status(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view);
    void draw_live(cv::Mat &screen, const UiStatus &status, const cv::Mat &live_view);
    void draw_menu(cv::Mat &screen);
    void draw_footer(cv::Mat &screen, const std::string &help);
    int build_game_modes_menu();
    void draw_edit(cv::Mat &screen);
    void draw_confirm(cv::Mat &screen);
    void draw_summary(cv::Mat &screen);
    void draw_game_lines(cv::Mat &screen, const UiStatus &status, int y);
    void draw_title_bar(cv::Mat &screen, const std::string &title, const UiStatus *status);
    void draw_check(cv::Mat &screen, const cv::Mat &live_view);
    void draw_check_calibrate(cv::Mat &screen);
    void draw_check_servos(cv::Mat &screen);
    void draw_check_laser(cv::Mat &screen, const cv::Mat &live_view);
    void draw_check_touch(cv::Mat &screen);
    void draw_check_screen(cv::Mat &screen);
    void draw_check_knob(cv::Mat &screen);
    void toggle_recording();
    void update_record_row();
    void draw_rec_chip(cv::Mat &screen, int right_x, int y);

    GatoinoConfig *config_;
    GameHistory *history_;
    Screen screen_;
    int history_menu_;
    int hw_menu_;
    HwCheck *hw_;
    ClipSink *clips_;
    const PlayClock *play_clock_;
    bool was_recording_;
    int settings_menu_;
    std::vector<Menu> menus_;
    std::vector<Frame> stack_;
    double last_input_sec_;
    double now_sec_;

    // Screen test: the screen fix when it opened.
    int screen_fix_saved_;

    // Value editor.
    const SettingDef *edit_def_;
    double edit_original_;
    double edit_value_;

    // Touch tracking.
    int touch_row_;
    bool touch_active_;

    // Aiming: touches on the live view, or a simulator's camera view.
    cv::Rect live_rect_;         // where the camera picture was drawn
    cv::Size live_size_;         // camera picture size
    bool aim_active_;
    bool aim_touching_;
    bool aim_external_;          // the aim came from AIM_* input, not the live view
    bool status_live_picture_;
    double aim_release_sec_;
    cv::Point2f aim_point_;      // camera-frame pixels
    bool live_back_pressed_;

    std::string toast_;
    double toast_until_sec_;

    Action confirm_action_;

    // Game summary: the game shown, and where it came from.
    GameSummary summary_;
    int summary_index_;          // history index, or -1 for a game that just ended
    double summary_until_sec_;   // auto-close time for a just-ended game
    bool summary_pending_;       // a game ended while the menus were open
    GameSummary pending_game_;
};

#endif
