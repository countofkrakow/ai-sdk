#ifndef GATOINO_HW_CAMERA_H_
#define GATOINO_HW_CAMERA_H_

/*
 * The toy's camera, in either of the two kinds the Cubie A7Z takes:
 *
 * - a USB (UVC) camera, read straight through V4L2;
 * - the Radxa Camera 4K on the MIPI CSI port. Its pictures only come out
 *   right through the A733's image processor (auto exposure, white balance),
 *   which Radxa's GStreamer v4l2src switches on (en-awisp=1), so it is read
 *   through a GStreamer pipeline: 1920 x 1080 NV12 from /dev/video0, cropped
 *   to 4:3 and scaled to 640 x 480 BGR.
 *
 * Auto picks by the V4L2 node's driver in sysfs. GATOINO_CAMERA_PIPELINE in
 * the environment (or a camera argument containing '!') replaces the
 * pipeline with your own.
 *
 * Frames are read on a thread of their own, so a camera that hangs can't
 * hang the control loop: read() gives up after a short wait and the loop's
 * deadman turns the laser and servos off. The camera may also be missing at
 * startup or unplugged later; the thread keeps trying to open it, and the
 * screen, the knob and the Hardware check work meanwhile.
 */

#include <signal.h>

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "app/ports.h"
#include "config.h"

// The kind of camera a V4L2 node is, from sysfs (no ioctls: some CSI
// drivers misbehave on a bare query). CAMERA_V4L2 when it can't tell.
CameraType camera_detect(const char *device);

// The GStreamer pipeline that reads the Radxa Camera 4K on `device` through
// the ISP, as 640 x 480 BGR frames.
std::string camera_csi_pipeline(const char *device);

const char *camera_type_name(CameraType type);

// --camera-test: reads the camera alone (no NPU, no hat) for 5 s, prints
// how it was opened and its frame rate, and saves a picture as the toy sees
// it (after Camera picture) to /tmp/gatoino-camera.jpg. 0 when frames came.
int camera_test(const HardwareConfig *hw, volatile sig_atomic_t *stop);

class CameraSource : public FrameSource {
public:
    explicit CameraSource(const HardwareConfig *hw);
    ~CameraSource();

    void start();     // starts the capture thread

    // A frame newer than the last one returned. Waits a little for one while
    // the camera is open; without a camera it returns false at once.
    bool read(cv::Mat &frame) override;

    // The camera worked, then hung inside a read for so long that only a
    // restart will bring it back. read() then also raises SIGTERM once, so
    // the app shuts down cleanly, and main exits with an error (systemd
    // starts it again).
    bool wedged();

private:
    void run();
    bool open_camera();

    const HardwareConfig *hw_;
    cv::VideoCapture capture_;    // capture thread only
    std::string how_;             // capture thread only
    bool reported_missing_;       // capture thread only

    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable new_frame_;
    cv::Mat latest_;
    unsigned long seq_;
    unsigned long returned_seq_;
    bool opened_;
    bool stop_;
    double busy_since_sec_;       // when the current open or read started, 0 when idle
    bool had_frames_;             // a frame has come since startup
    bool hang_reported_;
    bool wedged_;
};

#endif  // GATOINO_HW_CAMERA_H_
