#ifndef GATOINO_SIM_REPLAY_H_
#define GATOINO_SIM_REPLAY_H_

#include <stdint.h>

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "app/clip.h"
#include "app/ports.h"
#include "config.h"

/*
 * Plays a clip recorded on the toy (gatoino-sim --replay DIR) through the
 * real control loop: its frames are the camera, the cats and people the toy
 * detected are the detector, and the servo and laser commands go nowhere.
 *
 * While it plays, the Dot finder settings are scored against the clip's
 * known laser state, so they can be tuned live from Settings > Dot finder.
 */
class ReplaySource : public FrameSource, public Actuators {
public:
    ReplaySource(const Clip *clip, const GatoinoConfig *config);

    // FrameSource: the frame for the time since the replay (re)started, at the
    // clip's own pace, looping at the end.
    bool read(cv::Mat &frame) override;

    // Actuators: the clip's footage can't be steered.
    int set_angles(float, float) override { return 0; }
    int set_rails(bool) override { return 0; }
    int set_laser(bool) override { return 0; }

    // Detector for the inference worker: what the toy detected at this frame.
    // The worker runs behind read(), so the frame is matched to its row by a
    // fingerprint rather than taken as the row read() is on now.
    static int detect(void *user, const cv::Mat &frame, Yolov5CatTrackInfo *track,
                      Yolov5SceneDetections *scene);

    // Draws what the clip knew onto the camera view: the laser state, where
    // the servos pointed (calibrated clips) and the dot finder's score.
    void draw_overlay(cv::Mat &view) const;

    int loops() const { return loops_; }

private:
    void advance_to(size_t index);
    int row_of(const cv::Mat &frame) const;

    const Clip *clip_;
    const GatoinoConfig *config_;
    std::vector<int> labels_;
    double start_sec_;
    size_t index_;
    std::atomic<int> shared_index_;
    // The rows of the frames read() served lately, by fingerprint.
    static const int kRecent = 64;
    mutable std::mutex recent_mutex_;
    uint64_t recent_print_[kRecent];
    int recent_row_[kRecent];
    int recent_next_;
    int recent_count_;
    int loops_;
    cv::Mat frame_;
    LaserDotObservation seen_;
    DotFinderConfig scored_with_;
    DotScore score_;
};

#endif
