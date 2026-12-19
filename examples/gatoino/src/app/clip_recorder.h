#ifndef GATOINO_APP_CLIP_RECORDER_H_
#define GATOINO_APP_CLIP_RECORDER_H_

#include <stdio.h>

#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/core.hpp>

#include "app/ports.h"
#include "config.h"

/*
 * Saves clips to config->clips_dir (see app/clip.h for the format). JPEG
 * encoding and disk writes run on a thread of their own so the control loop
 * keeps its pace; if the disk falls behind, frames are skipped rather than
 * queued without limit. Frames are saved at up to 15 a second. Only the newest config->clip.keep clips are kept.
 * Clips stay on the toy: nothing is sent anywhere.
 */
class ClipRecorder : public ClipSink {
public:
    explicit ClipRecorder(const GatoinoConfig *config);
    ~ClipRecorder() override;

    bool start(double now_sec) override;
    void stop() override;
    bool recording() const override { return recording_; }
    double recorded_sec(double now_sec) const override;
    void add(const cv::Mat &frame, const ClipTick &tick) override;
    std::string last_result() const override;

private:
    struct Job {
        enum Kind { OPEN, FRAME, CLOSE } kind;
        std::string dir;        // the clip's folder
        std::string text;       // FRAME: the clip.txt line(s)
        cv::Mat frame;
        int index;
        cv::Size size;
        CalibrationConfig calibration;
        DotFinderConfig finder;
    };

    void run();
    void prune(const std::string &keep_name);
    void push(const Job &job);

    const GatoinoConfig *config_;
    std::thread thread_;
    mutable std::mutex mutex_;
    std::condition_variable cond_;
    std::deque<Job> queue_;
    bool quit_;

    // Control-loop side.
    bool recording_;
    bool opened_;
    double start_sec_;
    double last_frame_t_;
    int frames_;
    int skipped_;
    std::string name_;
    CalibrationConfig calibration_;   // the last calibration written into the clip

    // Writer side (guarded by mutex_ where shared).
    FILE *index_;
    std::string dir_;
    bool failed_;
    std::string result_;
};

#endif
