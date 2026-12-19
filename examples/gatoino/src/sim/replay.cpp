#include "sim/replay.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "util/common.h"

namespace {

// A hash of every pixel. The simulator's own clips are drawn, not filmed, so
// frames can differ by a few pixels only: a sample would miss that.
uint64_t frame_fingerprint(const cv::Mat &m) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ ((uint64_t)m.cols << 32) ^ ((uint64_t)m.rows << 8) ^ (uint64_t)m.type();
    const size_t row_bytes = (size_t)m.cols * m.elemSize();
    for (int y = 0; y < m.rows; ++y) {
        const uchar *p = m.ptr<uchar>(y);
        size_t i = 0;
        for (; i + 8 <= row_bytes; i += 8) {
            uint64_t v;
            memcpy(&v, p + i, 8);
            h = (h ^ v) * 0xff51afd7ed558ccdull;
            h ^= h >> 33;
        }
        for (; i < row_bytes; ++i) h = (h ^ p[i]) * 0x100000001b3ull;
    }
    return h;
}

}  // namespace

ReplaySource::ReplaySource(const Clip *clip, const GatoinoConfig *config)
    : clip_(clip), config_(config), labels_(clip_labels(*clip)), start_sec_(monotonic_time_sec()),
      index_((size_t)-1), shared_index_(0), recent_next_(0), recent_count_(0), loops_(0),
      scored_with_(config->dot) {
    seen_.detected = 0;
    seen_.center = cv::Point2f(0.0f, 0.0f);
    seen_.area = 0.0f;
    score_.calibrated = clip->calibrated;
}

void ReplaySource::advance_to(size_t index) {
    if (index == index_) return;
    index_ = index;
    shared_index_.store((int)index);
    const ClipRow &row = clip_->rows[index];
    cv::Mat f = cv::imread(clip_->frame_path(row.frame), cv::IMREAD_COLOR);
    if (f.empty()) {
        f = cv::Mat(clip_->size, CV_8UC3, cv::Scalar(0, 0, 0));
    }
    frame_ = f;
    {
        std::lock_guard<std::mutex> lock(recent_mutex_);
        recent_print_[recent_next_] = frame_fingerprint(frame_);
        recent_row_[recent_next_] = (int)index;
        recent_next_ = (recent_next_ + 1) % kRecent;
        if (recent_count_ < kRecent) recent_count_++;
    }

    // Score the finder as it is now; a settings change starts a new count.
    if (memcmp(&scored_with_, &config_->dot, sizeof(scored_with_)) != 0) {
        scored_with_ = config_->dot;
        const bool calibrated = score_.calibrated;
        score_ = DotScore();
        score_.calibrated = calibrated;
    }
    seen_ = detect_laser_dot(frame_, config_->dot);
    bool near = true;
    cv::Point2f at;
    if (seen_.detected && clip_expected_dot(*clip_, row, &at)) {
        const cv::Point2f d = seen_.center - at;
        near = sqrtf(d.x * d.x + d.y * d.y) <= clip_near_radius(*clip_);
    }
    score_.add(labels_[index], seen_.detected != 0, seen_.detected && near);
}

bool ReplaySource::read(cv::Mat &frame) {
    const double t0 = clip_->rows.front().t;
    double elapsed = monotonic_time_sec() - start_sec_;
    if (elapsed > clip_->seconds() - t0) {
        start_sec_ = monotonic_time_sec();
        elapsed = 0.0;
        index_ = (size_t)-1;
        loops_++;
    }
    size_t i = index_ == (size_t)-1 ? 0 : index_;
    while (i + 1 < clip_->rows.size() && clip_->rows[i + 1].t - t0 <= elapsed) ++i;
    advance_to(i);
    frame = frame_.clone();
    return true;
}

int ReplaySource::row_of(const cv::Mat &frame) const {
    const uint64_t print = frame_fingerprint(frame);
    std::lock_guard<std::mutex> lock(recent_mutex_);
    for (int k = 1; k <= recent_count_; ++k) {   // newest first
        const int slot = (recent_next_ - k + kRecent) % kRecent;
        if (recent_print_[slot] == print) return recent_row_[slot];
    }
    return shared_index_.load();   // not a frame read() served lately: take the current row
}

int ReplaySource::detect(void *user, const cv::Mat &frame, Yolov5CatTrackInfo *track,
                         Yolov5SceneDetections *scene) {
    ReplaySource *self = (ReplaySource *)user;
    const ClipRow &row = self->clip_->rows[(size_t)self->row_of(frame)];
    memset(track, 0, sizeof(*track));
    memset(scene, 0, sizeof(*scene));
    if (row.has_scene) *scene = row.scene;
    int best = -1;
    for (int i = 0; i < scene->cat_count; ++i) {
        if (best < 0 || scene->cats[i].confidence > scene->cats[best].confidence) best = i;
    }
    if (best >= 0) {
        const Yolov5TrackedBox &b = scene->cats[best];
        track->has_cat = 1;
        track->confidence = b.confidence;
        track->x = b.x;
        track->y = b.y;
        track->width = b.width;
        track->height = b.height;
    }
    return 0;
}

void ReplaySource::draw_overlay(cv::Mat &view) const {
    if (index_ == (size_t)-1) return;
    const ClipRow &row = clip_->rows[index_];
    const double sx = (double)view.cols / clip_->size.width;
    const double sy = (double)view.rows / clip_->size.height;

    // Where the servos pointed, if the clip knows the calibration.
    cv::Point2f at;
    if (row.laser && clip_expected_dot(*clip_, row, &at)) {
        const cv::Point c((int)(at.x * sx), (int)(at.y * sy));
        const int r = (int)(clip_near_radius(*clip_) * sx);
        cv::circle(view, c, r, cv::Scalar(200, 200, 200), 1, cv::LINE_AA);
        cv::line(view, c - cv::Point(8, 0), c + cv::Point(8, 0), cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        cv::line(view, c - cv::Point(0, 8), c + cv::Point(0, 8), cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    // What the dot finder sees with the current settings.
    if (seen_.detected) {
        const cv::Point c((int)(seen_.center.x * sx), (int)(seen_.center.y * sy));
        cv::circle(view, c, 9, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    }

    const std::string name = clip_->dir.substr(clip_->dir.find_last_of("/\\") + 1);
    char line1[200], line2[200];
    const int now = (int)(row.t - clip_->rows.front().t), total = (int)(clip_->seconds() - clip_->rows.front().t);
    snprintf(line1, sizeof(line1), "REPLAY %s  %d:%02d / %d:%02d   laser was %s   %s", name.c_str(), now / 60,
             now % 60, total / 60, total % 60, row.laser ? "ON" : "off", row.state.c_str());
    if (score_.on_frames + score_.off_frames == 0) {
        snprintf(line2, sizeof(line2), "Dot finder: scoring...");
    } else {
        char off[48];
        if (score_.off_frames > 0) snprintf(off, sizeof(off), "%.0f%%", 100.0f * score_.false_rate());
        else snprintf(off, sizeof(off), "-");
        snprintf(line2, sizeof(line2), "Dot finder: found %.0f%% with laser on%s, false %s with it off (%d frames)",
                 100.0f * score_.found_rate(), score_.calibrated ? " (near aim)" : "", off,
                 score_.on_frames + score_.off_frames);
    }
    const int h = 46;
    cv::Mat band = view(cv::Rect(0, view.rows - h, view.cols, h));
    cv::Mat dark(band.size(), band.type(), cv::Scalar(20, 20, 20));
    cv::addWeighted(band, 0.35, dark, 0.65, 0.0, band);
    cv::putText(view, line1, cv::Point(8, view.rows - 28), cv::FONT_HERSHEY_SIMPLEX, 0.45,
                row.laser ? cv::Scalar(120, 120, 255) : cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
    cv::putText(view, line2, cv::Point(8, view.rows - 9), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(230, 230, 230), 1,
                cv::LINE_AA);
}
