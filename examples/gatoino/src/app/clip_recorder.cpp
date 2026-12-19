#include "app/clip_recorder.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <vector>

#include <opencv2/core/utils/filesystem.hpp>
#include <opencv2/imgcodecs.hpp>

#include "app/clip.h"

namespace {

const size_t kMaxQueuedFrames = 6;   // past this the disk is behind: skip frames
const double kMinFrameGapSec = 0.06; // up to ~15 frames a second: plenty to judge the dot finder
const int kJpegQuality = 90;

std::string clip_folder_name() {
    char name[64];
    const time_t now = time(NULL);
    const struct tm *tm = localtime(&now);
    if (tm == NULL || strftime(name, sizeof(name), "clip-%Y%m%d-%H%M%S", tm) == 0) {
        snprintf(name, sizeof(name), "clip-%ld", (long)now);
    }
    return name;
}

}  // namespace

ClipRecorder::ClipRecorder(const GatoinoConfig *config)
    : config_(config), quit_(false), recording_(false), opened_(false), start_sec_(0.0), last_frame_t_(0.0),
      frames_(0),
      skipped_(0), index_(NULL), failed_(false) {
    memset(&calibration_, 0, sizeof(calibration_));
    thread_ = std::thread(&ClipRecorder::run, this);
}

ClipRecorder::~ClipRecorder() {
    stop();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    cond_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void ClipRecorder::push(const Job &job) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(job);
    }
    cond_.notify_all();
}

bool ClipRecorder::start(double now_sec) {
    if (recording_) return true;
    std::lock_guard<std::mutex> lock(mutex_);
    if (config_->clips_dir == NULL) {
        result_ = "Recording is off: no clips folder";
        return false;
    }
    const std::string base = config_->clips_dir;
    std::string name = clip_folder_name();
    try {
        cv::utils::fs::createDirectories(base);
        // Two clips in the same second get -2, -3, ...
        const std::string stem = name;
        for (int n = 2; cv::utils::fs::exists(cv::utils::fs::join(base, name)); ++n) {
            name = stem + "-" + std::to_string(n);
        }
        if (!cv::utils::fs::createDirectory(cv::utils::fs::join(base, name))) {
            result_ = "Can't record: clips folder not writable";
            fprintf(stderr, "Clips: %s (%s)\n", result_.c_str(), base.c_str());
            return false;
        }
    } catch (const cv::Exception &e) {
        result_ = "Can't record: clips folder not usable";
        fprintf(stderr, "Clips: %s (%s)\n", result_.c_str(), e.what());
        return false;
    }
    name_ = name;
    dir_ = cv::utils::fs::join(base, name);
    failed_ = false;
    result_.clear();
    recording_ = true;
    opened_ = false;
    start_sec_ = now_sec;
    frames_ = 0;
    skipped_ = 0;
    fprintf(stderr, "Clips: recording %s for %.0f s\n", dir_.c_str(), config_->clip.seconds);
    return true;
}

void ClipRecorder::stop() {
    if (!recording_) return;
    recording_ = false;
    if (!opened_) {
        // Stopped before the first frame: drop the empty folder.
        std::lock_guard<std::mutex> lock(mutex_);
        try { cv::utils::fs::remove_all(dir_); } catch (const cv::Exception &) {}
        result_ = "Recording stopped: no frames";
        return;
    }
    Job close;
    close.kind = Job::CLOSE;
    close.index = frames_;
    push(close);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!failed_) {
        char buf[160];
        snprintf(buf, sizeof(buf), "Clip saved: %s", name_.c_str());
        result_ = buf;
    }
    fprintf(stderr, "Clips: %s, %d frames%s\n", result_.c_str(), frames_,
            skipped_ ? (", " + std::to_string(skipped_) + " skipped (disk too slow)").c_str() : "");
}

double ClipRecorder::recorded_sec(double now_sec) const {
    return recording_ ? now_sec - start_sec_ : 0.0;
}

std::string ClipRecorder::last_result() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return result_;
}

void ClipRecorder::add(const cv::Mat &frame, const ClipTick &tick) {
    if (!recording_ || frame.empty()) return;
    const double t = tick.now_sec - start_sec_;
    if (t >= config_->clip.seconds) {
        stop();
        return;
    }
    if (frames_ > 0 && t - last_frame_t_ < kMinFrameGapSec) return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) {
            recording_ = false;
            return;
        }
    }
    if (!opened_) {
        Job open;
        open.kind = Job::OPEN;
        open.dir = dir_;
        open.index = 0;
        open.size = frame.size();
        open.calibration = config_->calibration;
        open.finder = config_->dot;
        push(open);
        opened_ = true;
        calibration_ = config_->calibration;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.size() > kMaxQueuedFrames) {
            skipped_++;
            return;
        }
    }
    Job job;
    job.kind = Job::FRAME;
    job.index = frames_;
    job.dir = dir_;
    job.frame = frame.clone();
    job.text = clip_format_row(frames_, t, tick);
    if (memcmp(&calibration_, &config_->calibration, sizeof(calibration_)) != 0) {
        // Calibrated while recording (Calibrate aim, or a restored setting):
        // the new calibration applies from this frame on.
        calibration_ = config_->calibration;
        job.text = clip_format_calibration(calibration_) + job.text;
    }
    last_frame_t_ = t;
    frames_++;
    push(job);
}

void ClipRecorder::prune(const std::string &keep_name) {
    if (config_->clips_dir == NULL) return;
    std::vector<cv::String> found;
    try {
        cv::utils::fs::glob(config_->clips_dir, "clip-*", found, false, true);
    } catch (const cv::Exception &) {
        return;
    }
    std::vector<std::string> clips;
    for (size_t i = 0; i < found.size(); ++i) {
        const std::string path = found[i];
        // Only folders this recorder made: a clip-* folder holding clip.txt.
        if (!cv::utils::fs::isDirectory(path)) continue;
        if (path.size() >= keep_name.size() && path.compare(path.size() - keep_name.size(), keep_name.size(),
                                                            keep_name) == 0) {
            continue;
        }
        if (!cv::utils::fs::exists(cv::utils::fs::join(path, "clip.txt"))) continue;
        clips.push_back(path);
    }
    std::sort(clips.begin(), clips.end());   // names carry the date, so oldest first
    const int keep_others = std::max(0, config_->clip.keep - 1);
    for (size_t i = 0; i + keep_others < clips.size(); ++i) {
        try {
            cv::utils::fs::remove_all(clips[i]);
            fprintf(stderr, "Clips: deleted the oldest clip, %s\n", clips[i].c_str());
        } catch (const cv::Exception &e) {
            fprintf(stderr, "Clips: could not delete %s: %s\n", clips[i].c_str(), e.what());
        }
    }
}

void ClipRecorder::run() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cond_.wait(lock, [this] { return quit_ || !queue_.empty(); });
            if (queue_.empty()) return;   // quit, with everything written
            job = queue_.front();
            queue_.pop_front();
        }
        switch (job.kind) {
            case Job::OPEN: {
                const std::string &dir = job.dir;
                const size_t slash = dir.find_last_of("/\\");
                prune(slash == std::string::npos ? dir : dir.substr(slash + 1));
                FILE *f = fopen(cv::utils::fs::join(dir, "clip.txt").c_str(), "w");
                std::lock_guard<std::mutex> lock(mutex_);
                if (index_) fclose(index_);
                index_ = f;
                if (f == NULL) {
                    failed_ = true;
                    result_ = "Recording failed: can't write the clip";
                    fprintf(stderr, "Clips: %s (%s)\n", result_.c_str(), dir.c_str());
                } else {
                    clip_write_header(f, job.size, job.calibration, job.finder);
                }
                break;
            }
            case Job::FRAME: {
                if (index_ == NULL) break;
                const std::string path = cv::utils::fs::join(job.dir, clip_frame_name(job.index));
                bool ok = false;
                try {
                    ok = cv::imwrite(path, job.frame, std::vector<int>{cv::IMWRITE_JPEG_QUALITY, kJpegQuality});
                } catch (const cv::Exception &) {
                    ok = false;
                }
                std::lock_guard<std::mutex> lock(mutex_);
                if (!ok) {
                    if (!failed_) {
                        failed_ = true;
                        result_ = "Recording stopped: disk full?";
                        fprintf(stderr, "Clips: %s (%s)\n", result_.c_str(), path.c_str());
                    }
                    break;
                }
                // The line goes in only once its frame is on disk.
                fputs(job.text.c_str(), index_);
                if ((job.index % 30) == 0) fflush(index_);
                break;
            }
            case Job::CLOSE: {
                std::lock_guard<std::mutex> lock(mutex_);
                if (index_) {
                    fclose(index_);
                    index_ = NULL;
                }
                break;
            }
        }
    }
}
