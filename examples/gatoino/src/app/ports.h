#ifndef GATOINO_APP_PORTS_H_
#define GATOINO_APP_PORTS_H_

#include <string>

#include <opencv2/core.hpp>

#include "ui/input.h"
#include "vision/tracking_utils.h"
#include "vision/yolov5_post_process.h"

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

// One control-loop tick, saved with its camera frame in a clip.
struct ClipTick {
    double now_sec;
    float pan_deg;                       // aim in camera terms, before the wiring fixes
    float tilt_deg;
    bool laser;                          // laser meant to be on (brightness flicker aside)
    const char *state;                   // supervisor state, e.g. "PLAY"
    const LaserDotObservation *dot;      // what the dot finder saw; NULL: not run
    const Yolov5SceneDetections *scene;  // cats and people the toy knew of; NULL: none recent
};

// Optional: records clips (Main menu > Record a clip). The device and the
// desktop simulator save them to disk; the browser build has none.
class ClipSink {
public:
    virtual ~ClipSink() {}
    // Starts a clip of config->clip.seconds. False if it can't (message in last_result()).
    virtual bool start(double now_sec) = 0;
    virtual void stop() = 0;
    virtual bool recording() const = 0;
    virtual double recorded_sec(double now_sec) const = 0;
    // Called every tick while recording; stops by itself when the time is up.
    virtual void add(const cv::Mat &frame, const ClipTick &tick) = 0;
    // "Clip saved: clip-..." or why recording failed, for a toast.
    virtual std::string last_result() const = 0;
};

#endif
