#ifndef GATOINO_APP_PORTS_H_
#define GATOINO_APP_PORTS_H_

#include <opencv2/core.hpp>

#include "ui/input.h"

/*
 * The control loop talks to the outside world only through these three
 * interfaces. The device build plugs in the camera, the laser rig and the
 * knob; the desktop simulator plugs in a simulated room.
 */

class FrameSource {
public:
    virtual ~FrameSource() {}
    // Returns false when no frame is available right now (camera stall).
    virtual bool read(cv::Mat &frame) = 0;
};

class Actuators {
public:
    virtual ~Actuators() {}
    virtual int set_angles(float pan_deg, float tilt_deg) = 0;
    virtual int set_rails(bool powered) = 0;
    virtual int set_laser(bool on) = 0;
};

class Frontend {
public:
    virtual ~Frontend() {}
    // Shows this tick's output: debug_view is the annotated camera frame,
    // screen is the 480x320 UI for the hat's display. Returns false when the
    // user asked to quit.
    virtual bool present(const cv::Mat &debug_view, const cv::Mat &screen) = 0;
    // Pops the next pending input event; false when there is none.
    virtual bool poll_input(InputEvent &event) = 0;
    // True for a frontend that shows the camera view in a panel of its own
    // (the simulators). The toy's status page then leaves out its live
    // picture, so the live feed shows once: beside the menus, or on its own
    // while the toy's live view is open.
    virtual bool shows_camera() const { return false; }
    // Called each tick before present(): whether the toy's live view is open.
    virtual void set_live_view_open(bool open) { (void)open; }
};

#endif
