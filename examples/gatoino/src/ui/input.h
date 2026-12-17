#ifndef GATOINO_UI_INPUT_H_
#define GATOINO_UI_INPUT_H_

/*
 * Device-independent UI input. The EC11 knob produces ROTATE / CLICK / BACK
 * (long press); the touchscreen produces TOUCH_* in display pixels. On the
 * desktop the keyboard and mouse produce the same events, and clicking the
 * camera view produces AIM_* in camera-frame pixels (the same as touching
 * that spot on the live view).
 */
enum InputEventType {
    INPUT_ROTATE = 0,      // delta: +1 per detent clockwise, -1 counter-clockwise
    INPUT_CLICK = 1,
    INPUT_BACK = 2,        // long press on the knob
    INPUT_TOUCH_DOWN = 3,
    INPUT_TOUCH_MOVE = 4,
    INPUT_TOUCH_UP = 5,
    INPUT_AIM_DOWN = 6,    // x, y: camera-frame pixels
    INPUT_AIM_MOVE = 7,
    INPUT_AIM_UP = 8,
};

struct InputEvent {
    InputEventType type;
    int delta;
    int x;
    int y;
};

static inline const char *input_event_name(InputEventType type) {
    switch (type) {
        case INPUT_ROTATE: return "rotate";
        case INPUT_CLICK: return "click";
        case INPUT_BACK: return "back";
        case INPUT_TOUCH_DOWN: return "touch_down";
        case INPUT_TOUCH_MOVE: return "touch_move";
        case INPUT_TOUCH_UP: return "touch_up";
        case INPUT_AIM_DOWN: return "aim_down";
        case INPUT_AIM_MOVE: return "aim_move";
        case INPUT_AIM_UP: return "aim_up";
        default: return "unknown";
    }
}

#endif
