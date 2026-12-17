#include "app/clip.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <fstream>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {

const double kSteadySec = 0.3;      // the laser must have held its state this long
const int kMinLabelled = 20;        // frames of each kind needed to judge the finder
const int kMaxTuneFrames = 300;     // of each kind, spread over the clip

void read_box(std::istringstream &in, Yolov5TrackedBox *b) {
    in >> b->confidence >> b->x >> b->y >> b->width >> b->height;
}

}  // namespace

std::string Clip::frame_path(int frame) const {
    return dir + "/" + clip_frame_name(frame);
}

std::string clip_frame_name(int frame) {
    char name[32];
    snprintf(name, sizeof(name), "%06d.jpg", frame);
    return name;
}

void clip_write_header(FILE *f, const cv::Size &size, const CalibrationConfig &c, const DotFinderConfig &d) {
    fprintf(f, "gatoino-clip 1\n");
    fprintf(f, "# Recorded by Gatoino (Main menu > Record a clip). Replay: gatoino-sim --replay <this folder>\n");
    fprintf(f, "size %d %d\n", size.width, size.height);
    fputs(clip_format_calibration(c).c_str(), f);
    fprintf(f, "dot_finder %d %d %d %.1f %.1f %.2f %.1f\n", d.min_saturation, d.min_brightness, d.hue_width,
            d.min_area, d.max_area, d.min_roundness, d.min_redness);
    fprintf(f, "# f frame t pan tilt laser state dot dot_x dot_y cats [conf x y w h]... people [conf x y w h]...\n");
}

std::string clip_format_calibration(const CalibrationConfig &c) {
    char buf[120];
    snprintf(buf, sizeof(buf), "calibration %.6f %.6f %.4f %.4f\n", c.x_per_deg, c.y_per_deg, c.center_x,
             c.center_y);
    return buf;
}

std::string clip_format_row(int frame, double t, const ClipTick &tick) {
    std::ostringstream out;
    char buf[160];
    const LaserDotObservation *dot = tick.dot;
    snprintf(buf, sizeof(buf), "f %d %.3f %.2f %.2f %d %s %d %.1f %.1f", frame, t, tick.pan_deg, tick.tilt_deg,
             tick.laser ? 1 : 0, tick.state ? tick.state : "-", dot && dot->detected ? 1 : 0,
             dot ? dot->center.x : 0.0f, dot ? dot->center.y : 0.0f);
    out << buf;
    const Yolov5SceneDetections *s = tick.scene;
    const int cats = s ? std::min(s->cat_count, YOLOV5_MAX_SCENE_CATS) : 0;
    out << " " << cats;
    for (int i = 0; i < cats; ++i) {
        const Yolov5TrackedBox &b = s->cats[i];
        snprintf(buf, sizeof(buf), " %.2f %.1f %.1f %.1f %.1f", b.confidence, b.x, b.y, b.width, b.height);
        out << buf;
    }
    const int people = s ? std::min(s->person_count, YOLOV5_MAX_SCENE_PEOPLE) : 0;
    out << " " << (s ? people : -1);   // -1: no recent detections
    for (int i = 0; i < people; ++i) {
        const Yolov5TrackedBox &b = s->people[i];
        snprintf(buf, sizeof(buf), " %.2f %.1f %.1f %.1f %.1f", b.confidence, b.x, b.y, b.width, b.height);
        out << buf;
    }
    out << "\n";
    return out.str();
}

bool clip_load(const std::string &dir, Clip *clip, std::string *error) {
    *clip = Clip();
    clip->dir = dir;
    while (clip->dir.size() > 1 && (clip->dir.back() == '/' || clip->dir.back() == '\\')) clip->dir.pop_back();
    const std::string path = clip->dir + "/clip.txt";
    std::ifstream in(path.c_str());
    if (!in) {
        *error = "No clip.txt in " + dir + ". Point --replay at a clip folder.";
        return false;
    }
    std::string line;
    bool magic = false;
    int line_no = 0;
    CalibrationConfig calibration;   // applies to the f lines that follow it
    memset(&calibration, 0, sizeof(calibration));
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string kind;
        ls >> kind;
        if (kind == "gatoino-clip") {
            magic = true;
        } else if (kind == "size") {
            ls >> clip->size.width >> clip->size.height;
        } else if (kind == "calibration") {
            CalibrationConfig c;
            ls >> c.x_per_deg >> c.y_per_deg >> c.center_x >> c.center_y;
            if (ls.fail()) {
                fprintf(stderr, "Clip: %s line %d is damaged; skipped\n", path.c_str(), line_no);
                continue;
            }
            calibration = c;
        } else if (kind == "dot_finder") {
            DotFinderConfig &d = clip->finder;
            ls >> d.min_saturation >> d.min_brightness >> d.hue_width >> d.min_area >> d.max_area >>
                d.min_roundness >> d.min_redness;
        } else if (kind == "f") {
            ClipRow r;
            int laser = 0, dot = 0, cats = 0, people = 0;
            ls >> r.frame >> r.t >> r.pan_deg >> r.tilt_deg >> laser >> r.state >> dot >> r.dot_at.x >> r.dot_at.y >>
                cats;
            memset(&r.scene, 0, sizeof(r.scene));
            r.laser = laser != 0;
            r.dot = dot != 0;
            r.scene.cat_count = std::max(0, std::min(cats, YOLOV5_MAX_SCENE_CATS));
            for (int i = 0; i < r.scene.cat_count; ++i) read_box(ls, &r.scene.cats[i]);
            ls >> people;
            r.has_scene = people >= 0;
            r.calibration = calibration;
            r.scene.person_count = std::max(0, std::min(people, YOLOV5_MAX_SCENE_PEOPLE));
            for (int i = 0; i < r.scene.person_count; ++i) read_box(ls, &r.scene.people[i]);
            if (ls.fail()) {
                fprintf(stderr, "Clip: %s line %d is damaged; skipped\n", path.c_str(), line_no);
                continue;
            }
            clip->rows.push_back(r);
            if (calibration.x_per_deg > 0.0f && calibration.y_per_deg > 0.0f) clip->calibrated = true;
        }
    }
    if (!magic) {
        *error = path + " is not a Gatoino clip.";
        return false;
    }
    if (clip->rows.empty() || clip->size.width <= 0 || clip->size.height <= 0) {
        *error = "The clip in " + dir + " has no frames.";
        return false;
    }
    return true;
}

// ---- judging the dot finder

bool clip_expected_dot(const Clip &clip, const ClipRow &row, cv::Point2f *at) {
    const CalibrationConfig &c = row.calibration;
    if (c.x_per_deg <= 0.0f || c.y_per_deg <= 0.0f) return false;
    const float w = (float)clip.size.width, h = (float)clip.size.height;
    *at = cv::Point2f((c.center_x + c.x_per_deg * row.pan_deg) * w, (c.center_y + c.y_per_deg * row.tilt_deg) * h);
    return true;
}

float clip_near_radius(const Clip &clip) {
    // Generous: the servos lag the aim while moving fast.
    return std::max(30.0f, 0.12f * clip.size.width);
}

std::vector<int> clip_labels(const Clip &clip) {
    std::vector<int> labels(clip.rows.size(), CLIP_SKIP);
    if (clip.rows.empty()) return labels;
    const double t0 = clip.rows[0].t;
    for (size_t i = 0; i < clip.rows.size(); ++i) {
        const ClipRow &r = clip.rows[i];
        if (r.t - t0 < kSteadySec) continue;
        bool steady = true;
        for (size_t j = i; j-- > 0 && r.t - clip.rows[j].t <= kSteadySec;) {
            if (clip.rows[j].laser != r.laser) { steady = false; break; }
        }
        if (!steady) continue;
        if (r.laser) {
            // With a calibration, skip frames aimed outside the picture.
            cv::Point2f at;
            if (clip_expected_dot(clip, r, &at) &&
                (at.x < 0.0f || at.y < 0.0f || at.x >= clip.size.width || at.y >= clip.size.height)) {
                continue;
            }
        }
        labels[i] = r.laser ? CLIP_LASER_ON : CLIP_LASER_OFF;
    }
    return labels;
}

void DotScore::add(int label, bool found, bool near) {
    if (label == CLIP_LASER_ON) {
        on_frames++;
        if (found) on_found++;
        if (found && near) on_near++;
    } else if (label == CLIP_LASER_OFF) {
        off_frames++;
        if (found) off_found++;
    }
}

float DotScore::found_rate() const {
    if (on_frames == 0) return 0.0f;
    return (float)(calibrated ? on_near : on_found) / on_frames;
}

float DotScore::false_rate() const {
    return off_frames == 0 ? 0.0f : (float)off_found / off_frames;
}

float DotScore::wrong_rate() const {
    return (on_frames == 0 || !calibrated) ? 0.0f : (float)(on_found - on_near) / on_frames;
}

float DotScore::value() const {
    return found_rate() - 2.0f * wrong_rate() - 4.0f * false_rate();
}

static bool row_near(const Clip &clip, const ClipRow &row, const LaserDotObservation &seen) {
    cv::Point2f at;
    if (!clip_expected_dot(clip, row, &at)) return true;
    const cv::Point2f d = seen.center - at;
    return sqrtf(d.x * d.x + d.y * d.y) <= clip_near_radius(clip);
}

DotScore clip_score_dot_finder(const Clip &clip, const DotFinderConfig &finder, int step) {
    DotScore score;
    score.calibrated = clip.calibrated;
    const std::vector<int> labels = clip_labels(clip);
    int seen = 0;
    for (size_t i = 0; i < clip.rows.size(); ++i) {
        if (labels[i] == CLIP_SKIP) continue;
        if (step > 1 && (seen++ % step) != 0) continue;
        const cv::Mat frame = cv::imread(clip.frame_path(clip.rows[i].frame), cv::IMREAD_COLOR);
        if (frame.empty()) continue;
        const LaserDotObservation dot = detect_laser_dot(frame, finder);
        score.add(labels[i], dot.detected != 0, dot.detected && row_near(clip, clip.rows[i], dot));
    }
    return score;
}

// ---- tuning

namespace {

// The loosest settings the search tries. Each frame keeps only the patches
// that pass these, so trying a setting looks at a few small crops.
const int kLooseSaturation = 40;
const int kLooseBrightness = 100;
const int kLooseHue = 30;

struct Patch {
    cv::Mat bgr;
    cv::Mat hsv;
    cv::Point offset;
};

struct TuneFrame {
    int row;
    int label;
    std::vector<Patch> patches;
};

void make_patches(const cv::Mat &frame, TuneFrame *tf) {
    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    cv::Mat lo, hi, mask;
    cv::inRange(hsv, cv::Scalar(0, kLooseSaturation, kLooseBrightness), cv::Scalar(kLooseHue, 255, 255), lo);
    cv::inRange(hsv, cv::Scalar(182 - kLooseHue, kLooseSaturation, kLooseBrightness), cv::Scalar(179, 255, 255),
                hi);
    cv::bitwise_or(lo, hi, mask);
    cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));
    std::vector<std::vector<cv::Point> > contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const cv::Rect whole(0, 0, frame.cols, frame.rows);
    std::vector<cv::Rect> rects;
    long area = 0;
    for (size_t i = 0; i < contours.size(); ++i) {
        cv::Rect r = cv::boundingRect(contours[i]);
        r = cv::Rect(r.x - 6, r.y - 6, r.width + 12, r.height + 12) & whole;
        rects.push_back(r);
        area += (long)r.area();
    }
    if (area > whole.area() / 3) {   // red all over: just keep the whole frame
        rects.assign(1, whole);
    }
    for (size_t i = 0; i < rects.size(); ++i) {
        Patch p;
        p.bgr = frame(rects[i]).clone();
        p.hsv = hsv(rects[i]).clone();
        p.offset = rects[i].tl();
        tf->patches.push_back(p);
    }
}

LaserDotObservation find_in_patches(const TuneFrame &tf, const DotFinderConfig &finder, int *passing) {
    LaserDotObservation best = {0, cv::Point2f(0.0f, 0.0f), 0.0f};
    float best_score = -1.0f;
    *passing = 0;
    for (size_t i = 0; i < tf.patches.size(); ++i) {
        float score = -1.0f;
        int n = 0;
        LaserDotObservation o = detect_laser_dot_hsv(tf.patches[i].bgr, tf.patches[i].hsv, finder, &score, &n);
        *passing += n;
        if (o.detected && score > best_score) {
            best_score = score;
            best = o;
            best.center += cv::Point2f((float)tf.patches[i].offset.x, (float)tf.patches[i].offset.y);
        }
    }
    return best;
}

// The score, less a little for every extra look-alike blob that passes.
// Look-alikes cost nothing in the score while the best blob is the right one,
// but counting them lets the search see progress one look-alike at a time.
float tune_value(const Clip &clip, const std::vector<TuneFrame> &frames, const DotFinderConfig &finder,
                 bool calibrated, float *found_rate) {
    DotScore s;
    s.calibrated = calibrated;
    long extra = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        int passing = 0;
        const LaserDotObservation o = find_in_patches(frames[i], finder, &passing);
        s.add(frames[i].label, o.detected != 0, o.detected && row_near(clip, clip.rows[frames[i].row], o));
        extra += std::min(3, std::max(0, passing - 1));
    }
    *found_rate = s.found_rate();
    return s.value() - 0.5f * (float)extra / (float)frames.size();
}

// Picks up to max_n of the frames with this label, spread over the clip.
void pick(const std::vector<int> &labels, int label, int max_n, std::vector<int> *rows) {
    std::vector<int> all;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] == label) all.push_back((int)i);
    }
    if ((int)all.size() <= max_n) {
        rows->insert(rows->end(), all.begin(), all.end());
        return;
    }
    for (int k = 0; k < max_n; ++k) rows->push_back(all[(size_t)((double)k * all.size() / max_n)]);
}

}  // namespace

bool clip_tune_dot_finder(const Clip &clip, DotFinderConfig *finder, DotScore *before, DotScore *after,
                          std::string *error, void (*progress)(float, void *), void *progress_user) {
    const std::vector<int> labels = clip_labels(clip);
    int on = 0, off = 0;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (labels[i] == CLIP_LASER_ON) on++;
        if (labels[i] == CLIP_LASER_OFF) off++;
    }
    const bool calibrated = clip.calibrated;
    if (on < kMinLabelled) {
        char buf[320];
        snprintf(buf, sizeof(buf),
                 "The laser was steadily on in only %d frames. Record a clip while the toy plays, or while "
                 "Calibrate aim runs, with Laser brightness at 100%% (below that the laser blinks, so it is "
                 "never steadily on).", on);
        *error = buf;
        return false;
    }
    if (off < kMinLabelled && !calibrated) {
        char buf[240];
        snprintf(buf, sizeof(buf),
                 "The laser was steadily off in only %d frames, so false dots can't be judged. Record a clip "
                 "that also has the laser off for a while (Calibrate aim does both), or calibrate first.", off);
        *error = buf;
        return false;
    }

    std::vector<int> rows;
    pick(labels, CLIP_LASER_ON, kMaxTuneFrames, &rows);
    pick(labels, CLIP_LASER_OFF, kMaxTuneFrames, &rows);
    std::vector<TuneFrame> frames;
    for (size_t i = 0; i < rows.size(); ++i) {
        const cv::Mat frame = cv::imread(clip.frame_path(clip.rows[rows[i]].frame), cv::IMREAD_COLOR);
        if (frame.empty()) continue;
        TuneFrame tf;
        tf.row = rows[i];
        tf.label = labels[rows[i]];
        make_patches(frame, &tf);
        frames.push_back(tf);
        if (progress && (i % 20) == 0) progress(0.2f * (float)i / rows.size(), progress_user);
    }
    if (frames.empty()) {
        *error = "The clip's frames could not be read.";
        return false;
    }

    // Coordinate search: one setting at a time, over a few passes.
    static const float kSat[] = {40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240};
    static const float kBright[] = {100, 115, 130, 145, 160, 170, 180, 195, 210, 225, 240, 250};
    static const float kHue[] = {4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 30};
    static const float kMinArea[] = {1, 2, 3, 4, 6, 8, 12, 16};
    static const float kMaxArea[] = {40, 60, 100, 150, 250, 400, 600, 1000, 1500, 2500};
    static const float kRound[] = {0.0f, 0.1f, 0.2f, 0.3f, 0.35f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    static const float kRed[] = {0, 10, 20, 25, 30, 40, 50, 60, 80, 100, 120};
    struct Axis {
        const float *values;
        int count;
        int which;
    };
    const Axis axes[] = {
        {kSat, (int)(sizeof(kSat) / sizeof(kSat[0])), 0},
        {kBright, (int)(sizeof(kBright) / sizeof(kBright[0])), 1},
        {kHue, (int)(sizeof(kHue) / sizeof(kHue[0])), 2},
        {kMinArea, (int)(sizeof(kMinArea) / sizeof(kMinArea[0])), 3},
        {kMaxArea, (int)(sizeof(kMaxArea) / sizeof(kMaxArea[0])), 4},
        {kRound, (int)(sizeof(kRound) / sizeof(kRound[0])), 5},
        {kRed, (int)(sizeof(kRed) / sizeof(kRed[0])), 6},
    };
    const int axis_count = (int)(sizeof(axes) / sizeof(axes[0]));
    struct Setter {
        static void set(DotFinderConfig *d, int which, float v) {
            switch (which) {
                case 0: d->min_saturation = (int)v; break;
                case 1: d->min_brightness = (int)v; break;
                case 2: d->hue_width = (int)v; break;
                case 3: d->min_area = v; break;
                case 4: d->max_area = v; break;
                case 5: d->min_roundness = v; break;
                default: d->min_redness = v; break;
            }
        }
    };

    // Start from the current settings, pulled inside what the patches cover.
    DotFinderConfig best = *finder;
    best.min_saturation = std::max(best.min_saturation, kLooseSaturation);
    best.min_brightness = std::max(best.min_brightness, kLooseBrightness);
    best.hue_width = std::min(std::max(best.hue_width, 1), kLooseHue);
    if (best.max_area < best.min_area) best.max_area = best.min_area;
    float best_found = 0.0f;
    float best_value = tune_value(clip, frames, best, calibrated, &best_found);

    // Two stages. Tightening one setting at a time can clear every false dot
    // by losing the real one too, which scores better than many false dots;
    // so first only accept changes that keep the dot found in most of the
    // frames it was found in, which clears look-alikes one at a time. (Not
    // all: in a clip without a calibration, a look-alike also counts as
    // "found" while the real dot is out of the picture.) Then anything that
    // scores better.
    const int kPasses = 3;
    int total = 0;
    for (int a = 0; a < axis_count; ++a) total += axes[a].count;
    total *= 2 * kPasses;
    int done = 0;
    for (int stage = 0; stage < 2; ++stage) {
        const float found_floor = stage == 0 ? 0.6f * best_found : -1.0f;
        for (int pass = 0; pass < kPasses; ++pass) {
            bool improved = false;
            for (int a = 0; a < axis_count; ++a) {
                for (int k = 0; k < axes[a].count; ++k) {
                    DotFinderConfig trial = best;
                    Setter::set(&trial, axes[a].which, axes[a].values[k]);
                    ++done;
                    if (trial.max_area <= trial.min_area) continue;
                    float found = 0.0f;
                    const float v = tune_value(clip, frames, trial, calibrated, &found);
                    if (v > best_value + 1e-4f && found >= found_floor) {
                        best_value = v;
                        best_found = found;
                        best = trial;
                        improved = true;
                    }
                }
                if (progress) progress(0.2f + 0.7f * (float)done / total, progress_user);
            }
            if (!improved) {
                done += (kPasses - pass - 1) * total / (2 * kPasses);
                break;
            }
        }
    }

    // Report both on every judged frame, with the full-frame finder.
    *before = clip_score_dot_finder(clip, *finder);
    *after = clip_score_dot_finder(clip, best);
    if (progress) progress(1.0f, progress_user);
    if (after->value() >= before->value()) *finder = best;
    else *after = *before;   // the search found nothing better on the whole clip
    return true;
}
