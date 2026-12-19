#include "hw/camera.h"

#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <chrono>

#include <opencv2/imgcodecs.hpp>

#include "app/control_loop.h"
#include "util/common.h"

namespace {

const double kRetrySec = 3.0;
// Failed reads in a row that mean the camera is gone (unplugged, or its
// pipeline stopped): close it and start trying to open it again.
const int kFailedReadsToReopen = 15;
// How long read() waits for a new frame while the camera is open. The
// camera runs at 30 fps, so this only runs out when it has stalled.
const int kFrameWaitMs = 200;
// A camera call stuck this long has hung for good (seen with the CSI
// camera's GStreamer pipeline).
const double kWedgedSec = 20.0;

// The last part of a path ("/sys/.../uvcvideo" -> "uvcvideo").
std::string basename_of(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string read_line(const std::string &path) {
    FILE *f = fopen(path.c_str(), "r");
    if (f == NULL) return "";
    char buf[256] = {0};
    if (fgets(buf, sizeof(buf), f) == NULL) buf[0] = '\0';
    fclose(f);
    std::string s(buf);
    while (!s.empty() && (s[s.size() - 1] == '\n' || s[s.size() - 1] == ' ')) s.erase(s.size() - 1);
    return s;
}

// Sleeps up to `sec`, waking early when *stop turns true.
void sleep_unless(double sec, std::mutex *mutex, const bool *stop) {
    for (int i = 0; i < (int)(sec * 10); ++i) {
        usleep(100000);
        std::lock_guard<std::mutex> lock(*mutex);
        if (*stop) return;
    }
}

// Whether this OpenCV was built with its GStreamer backend.
bool opencv_has_gstreamer() {
    const std::string info = cv::getBuildInformation();
    const size_t at = info.find("GStreamer:");
    if (at == std::string::npos) return false;
    const size_t value = info.find_first_not_of(" \t", at + 10);
    return value != std::string::npos && info.compare(value, 3, "YES") == 0;
}

}  // namespace

const char *camera_type_name(CameraType type) {
    switch (type) {
        case CAMERA_V4L2: return "USB camera (V4L2)";
        case CAMERA_CSI: return "CSI camera (Radxa Camera 4K)";
        default: return "auto";
    }
}

CameraType camera_detect(const char *device) {
    // /dev/video0 -> /sys/class/video4linux/video0
    const std::string node = basename_of(device != NULL ? device : "");
    if (node.compare(0, 5, "video") != 0) return CAMERA_V4L2;
    const std::string sys = "/sys/class/video4linux/" + node;
    char target[PATH_MAX];
    const ssize_t n = readlink((sys + "/device/driver").c_str(), target, sizeof(target) - 1);
    std::string driver;
    if (n > 0) {
        target[n] = '\0';
        driver = basename_of(target);
    }
    if (driver == "uvcvideo") return CAMERA_V4L2;
    // Allwinner's video input (VIN) driver: nodes named vin_video<N>,
    // drivers like sunxi-vin or vin_v4l2.
    const std::string name = read_line(sys + "/name");
    if (name.compare(0, 4, "vin_") == 0 || driver.find("vin") != std::string::npos) return CAMERA_CSI;
    return CAMERA_V4L2;
}

std::string camera_csi_pipeline(const char *device) {
    // 1080p on the first node with en-largemode=0 is the mode that streams
    // cleanly (the 4K node runs an HDR stitch that tears continuous
    // capture). The middle 1440 x 1080 is the toy's 4:3 picture.
    std::string p = "v4l2src device=";
    p += device;
    p += " en-awisp=1 en-largemode=0"
         " ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1"
         " ! videocrop left=240 right=240"
         " ! videoscale ! video/x-raw,width=640,height=480"
         " ! videoconvert ! video/x-raw,format=BGR"
         " ! appsink drop=true max-buffers=1 sync=false";
    return p;
}

CameraSource::CameraSource(const HardwareConfig *hw)
    : hw_(hw), reported_missing_(false), seq_(0), returned_seq_(0), opened_(false), stop_(false),
      busy_since_sec_(0.0), had_frames_(false), hang_reported_(false), wedged_(false) {}

CameraSource::~CameraSource() {
    bool stuck = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        stuck = busy_since_sec_ > 0.0 && monotonic_time_sec() - busy_since_sec_ > 2.0;
    }
    new_frame_.notify_all();
    if (thread_.joinable()) {
        // A thread stuck inside a hung camera can't be joined; the process
        // is on its way out anyway.
        if (stuck) thread_.detach();
        else thread_.join();
    }
    if (!stuck && capture_.isOpened()) capture_.release();
}

void CameraSource::start() {
    thread_ = std::thread(&CameraSource::run, this);
}

bool CameraSource::open_camera() {
    const char *device = hw_->camera_device;
    const char *env_pipeline = getenv("GATOINO_CAMERA_PIPELINE");
    std::string pipeline;
    if (env_pipeline != NULL && env_pipeline[0] != '\0') {
        pipeline = env_pipeline;
        how_ = "the GStreamer pipeline in GATOINO_CAMERA_PIPELINE";
    } else if (strchr(device, '!') != NULL) {
        pipeline = device;
        how_ = "the GStreamer pipeline given as the camera";
    } else {
        CameraType type = (CameraType)hw_->camera_type;
        const bool detected = type == CAMERA_AUTO;
        if (detected) type = camera_detect(device);
        if (type == CAMERA_CSI) pipeline = camera_csi_pipeline(device);
        how_ = std::string(camera_type_name(type)) + " on " + device + (detected ? " (detected)" : "");
    }

    bool ok;
    if (pipeline.empty() && access(device, F_OK) != 0) {
        // Nothing plugged in (or the CSI overlay is off): don't ask OpenCV,
        // which would print its own warning every try.
        how_ = std::string("a camera at ") + device + " (there's no such device yet)";
        ok = false;
    } else if (!pipeline.empty()) {
        ok = capture_.open(pipeline, cv::CAP_GSTREAMER);
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 7)
        // Where this OpenCV's GStreamer backend has it (4.7 on), a read gives up
        // instead of hanging (ignored where it doesn't).
        if (ok) capture_.set(cv::CAP_PROP_READ_TIMEOUT_MSEC, 5000);
#endif
    } else {
        ok = capture_.open(device, cv::CAP_V4L2);
        // The newest frame matters, not every frame.
        if (ok) capture_.set(cv::CAP_PROP_BUFFERSIZE, 1);
    }
    if (ok) {
        fprintf(stderr, "Camera: %s\n", how_.c_str());
        if (!pipeline.empty()) fprintf(stderr, "Camera: %s\n", pipeline.c_str());
        reported_missing_ = false;
    } else if (!reported_missing_) {
        fprintf(stderr,
                "Camera: can't open %s. Trying again every %.0f s; the screen, the knob and Hardware check "
                "work meanwhile.\n",
                how_.c_str(), kRetrySec);
        if (!pipeline.empty()) {
            fprintf(stderr, "Camera: %s\n", pipeline.c_str());
            if (!opencv_has_gstreamer()) fprintf(stderr, "Camera: this OpenCV was built without GStreamer.\n");
        }
        reported_missing_ = true;
    }
    return ok;
}

void CameraSource::run() {
    int failed_reads = 0;
    for (;;) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_) break;
        }
        if (!capture_.isOpened()) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_since_sec_ = monotonic_time_sec();
            }
            const bool ok = open_camera();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                busy_since_sec_ = 0.0;
                opened_ = ok;
            }
            if (!ok) {
                sleep_unless(kRetrySec, &mutex_, &stop_);
                continue;
            }
            failed_reads = 0;
        }

        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            busy_since_sec_ = monotonic_time_sec();
        }
        const bool ok = capture_.read(frame) && !frame.empty();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            busy_since_sec_ = 0.0;
            if (ok) {
                latest_ = frame;
                seq_++;
                had_frames_ = true;
            }
        }
        if (ok) {
            failed_reads = 0;
            new_frame_.notify_all();
            continue;
        }
        if (++failed_reads >= kFailedReadsToReopen) {
            fprintf(stderr, "Camera: no frames from %s; closing it and trying again.\n", how_.c_str());
            capture_.release();
            reported_missing_ = false;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                opened_ = false;
            }
            sleep_unless(kRetrySec, &mutex_, &stop_);
        } else {
            usleep(20000);
        }
    }
}

bool CameraSource::read(cv::Mat &frame) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (opened_ && seq_ == returned_seq_) {
        new_frame_.wait_for(lock, std::chrono::milliseconds(kFrameWaitMs),
                            [this] { return seq_ != returned_seq_ || stop_; });
    }
    if (seq_ != returned_seq_) {
        frame = latest_;
        returned_seq_ = seq_;
        return true;
    }
    if (!hang_reported_ && busy_since_sec_ > 0.0 && monotonic_time_sec() - busy_since_sec_ > kWedgedSec) {
        hang_reported_ = true;
        if (had_frames_) {
            // It worked and then hung: a fresh start usually brings it back.
            wedged_ = true;
            fprintf(stderr, "Camera: stopped answering for %.0f s; shutting down so it can be restarted.\n",
                    kWedgedSec);
            raise(SIGTERM);
        } else {
            // It never worked (on the bench, say, with the CSI port switched on
            // and no camera on it): restarting wouldn't help, so carry on
            // without it.
            fprintf(stderr,
                    "Camera: stuck for %.0f s without a picture. Carrying on without it; plug it in and "
                    "restart the toy.\n",
                    kWedgedSec);
        }
    }
    return false;
}

int camera_test(const HardwareConfig *hw, volatile sig_atomic_t *stop) {
    CameraSource camera(hw);
    camera.start();
    const double start = monotonic_time_sec();
    double first = 0.0;
    int frames = 0;
    cv::Mat frame, last;
    while (!*stop) {
        const double now = monotonic_time_sec();
        if (first == 0.0 && now - start > 15.0) break;     // never came
        if (first > 0.0 && now - first > 5.0) break;
        if (!camera.read(frame)) {
            usleep(20000);  // read() already waits while the camera is open
            continue;
        }
        if (first == 0.0) {
            first = now;
            fprintf(stderr, "Camera test: first frame after %.1f s, %d x %d\n", now - start, frame.cols, frame.rows);
        }
        frames++;
        last = frame.clone();
    }
    if (frames == 0) {
        fprintf(stderr, "Camera test: no frames. See the Camera: lines above.\n");
        return -1;
    }
    const double sec = monotonic_time_sec() - first;
    fprintf(stderr, "Camera test: %d frames in %.1f s (%.1f fps)\n", frames, sec, sec > 0.0 ? frames / sec : 0.0);
    camera_flip(hw->camera_flip, last);
    const char *path = "/tmp/gatoino-camera.jpg";
    if (cv::imwrite(path, last)) {
        fprintf(stderr, "Camera test: saved %s (after Camera picture, as the toy sees it)\n", path);
    }
    return 0;
}

bool CameraSource::wedged() {
    std::lock_guard<std::mutex> lock(mutex_);
    return wedged_;
}
