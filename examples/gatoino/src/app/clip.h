#ifndef GATOINO_APP_CLIP_H_
#define GATOINO_APP_CLIP_H_

#include <stdio.h>

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "app/ports.h"
#include "config.h"
#include "vision/tracking_utils.h"
#include "vision/yolov5_post_process.h"

/*
 * Clips: a folder per recording, written on the toy by Record a clip and
 * replayed by the simulator (gatoino-sim --replay DIR).
 *
 *   clip-20261217-113042/
 *     clip.txt        what the toy did each tick (format below)
 *     000000.jpg ...  the camera frame of each tick
 *
 * clip.txt is plain text, one record per line, '#' comments:
 *   gatoino-clip 1
 *   size W H
 *   calibration X_PER_DEG Y_PER_DEG CENTER_X CENTER_Y     (as in the settings)
 *   dot_finder SAT BRIGHT HUE MIN_AREA MAX_AREA ROUND RED  (as recorded)
 *   f FRAME T PAN TILT LASER STATE DOT DOT_X DOT_Y CATS [CONF X Y W H]... PEOPLE [CONF X Y W H]...
 *
 * A calibration line applies to the f lines after it. The recorder writes a
 * new one between f lines when the aim is calibrated (or recalibrated) while
 * recording, as happens when Calibrate aim runs during a clip.
 */

struct ClipRow {
    int frame;
    double t;                       // seconds since the clip started
    float pan_deg;                  // aim in camera terms
    float tilt_deg;
    bool laser;                     // laser meant to be on
    std::string state;
    bool dot;                       // the toy's dot finder saw the dot
    cv::Point2f dot_at;
    bool has_scene;                 // detections were recent
    Yolov5SceneDetections scene;
    CalibrationConfig calibration;  // the toy's aim calibration at this frame (zero: none yet)
};

struct Clip {
    std::string dir;
    cv::Size size;
    DotFinderConfig finder;         // the toy's dot finder settings while recording
    std::vector<ClipRow> rows;
    bool calibrated = false;        // some rows have a calibration, so dot positions can be checked

    std::string frame_path(int frame) const;
    double seconds() const { return rows.empty() ? 0.0 : rows.back().t; }
};

// Loads clip.txt from a clip folder. Returns false with *error set.
bool clip_load(const std::string &dir, Clip *clip, std::string *error);

// Writers used by the recorder.
void clip_write_header(FILE *f, const cv::Size &size, const CalibrationConfig &calibration,
                       const DotFinderConfig &finder);
std::string clip_format_calibration(const CalibrationConfig &calibration);
std::string clip_format_row(int frame, double t, const ClipTick &tick);
std::string clip_frame_name(int frame);

// ---- judging the dot finder on a clip
//
// The laser state is known for every frame, so a frame where the laser had
// been on for a moment should show the dot, and one where it had been off
// should not. When the toy was calibrated, the dot should also be near where
// the servos pointed.
enum ClipLabel { CLIP_SKIP = -1, CLIP_LASER_OFF = 0, CLIP_LASER_ON = 1 };

// One label per row: steady on, steady off, or skipped (just switched, or
// aimed outside the picture).
std::vector<int> clip_labels(const Clip &clip);
// Where the dot should be for this row; false when the row has no calibration.
bool clip_expected_dot(const Clip &clip, const ClipRow &row, cv::Point2f *at);
// How far from the expected spot a found dot may be and still count.
float clip_near_radius(const Clip &clip);

struct DotScore {
    int on_frames;      // laser steadily on
    int on_found;       // ... and the finder found a dot
    int on_near;        // ... near where the servos pointed (calibrated clips only)
    int off_frames;     // laser steadily off
    int off_found;      // ... and the finder still found a "dot"
    bool calibrated;

    DotScore() : on_frames(0), on_found(0), on_near(0), off_frames(0), off_found(0), calibrated(false) {}
    void add(int label, bool found, bool near);
    float found_rate() const;   // share of laser-on frames with the dot found (near it, when calibrated)
    float false_rate() const;   // share of laser-off frames with a dot found anyway
    float wrong_rate() const;   // calibrated: share of laser-on frames with a dot found far off
    float value() const;        // one number to maximise; false dots weigh most
};

// Scores the finder on every labelled frame (or every step-th one).
DotScore clip_score_dot_finder(const Clip &clip, const DotFinderConfig &finder, int step = 1);

// Searches the dot finder settings for the best score on this clip, starting
// from *finder, and leaves the best in *finder. Returns false with *error set
// when the clip can't judge the finder (too few laser-on or laser-off frames).
// progress, if given, is called with 0..1 as the search goes.
bool clip_tune_dot_finder(const Clip &clip, DotFinderConfig *finder, DotScore *before, DotScore *after,
                          std::string *error, void (*progress)(float done, void *user) = NULL,
                          void *progress_user = NULL);

#endif
