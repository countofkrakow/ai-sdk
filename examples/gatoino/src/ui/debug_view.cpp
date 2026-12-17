#include "ui/debug_view.h"

#include <stdio.h>

#include <opencv2/imgproc.hpp>

static void draw_box(cv::Mat &image, const Yolov5TrackedBox &box, const cv::Scalar &color,
                     const char *label, int thickness) {
    const cv::Rect rect((int)box.x, (int)box.y, (int)box.width, (int)box.height);
    cv::rectangle(image, rect, color, thickness);

    char text[64];
    snprintf(text, sizeof(text), "%s %.0f%%", label, box.confidence * 100.0f);
    const int y = rect.y > 14 ? rect.y - 4 : rect.y + 14;
    cv::putText(image, text, cv::Point(rect.x, y), cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
}

cv::Mat render_debug_view(const cv::Mat &frame, const DebugViewInfo *info) {
    cv::Mat image = frame.clone();
    const cv::Scalar cat_color(0, 140, 255);
    const cv::Scalar person_color(255, 120, 0);
    const cv::Scalar target_color(0, 255, 0);

    if (info->scene != NULL) {
        for (int i = 0; i < info->scene->person_count; ++i) {
            draw_box(image, info->scene->people[i], person_color, "person", 1);
        }
        for (int i = 0; i < info->scene->cat_count; ++i) {
            draw_box(image, info->scene->cats[i], cat_color, "cat", 1);
        }
    }

    if (info->target_cat != NULL && info->target_cat->has_cat) {
        const Yolov5CatTrackInfo &cat = *info->target_cat;
        cv::rectangle(image, cv::Rect((int)cat.x, (int)cat.y, (int)cat.width, (int)cat.height),
                      cat_color, 3);
    }

    if (info->zones != NULL) {
        const cv::Scalar zone_color(0, 220, 255);
        for (int i = 0; i < info->zones->count; ++i) {
            const cv::Rect2f &r = info->zones->zones[i].padded;
            cv::rectangle(image, cv::Rect((int)r.x, (int)r.y, (int)r.width, (int)r.height), zone_color, 1);
        }
    }

    if (info->laser_detected) {
        cv::circle(image, info->laser, 8, cv::Scalar(0, 0, 255), 2);
    } else if (info->zones != NULL) {
        cv::circle(image, info->laser, 8, cv::Scalar(0, 0, 255), 1);   // estimated position
    }
    cv::drawMarker(image, info->target, target_color, cv::MARKER_CROSS, 16, 2);

    char status[96];
    snprintf(status, sizeof(status), "%s  %s",
             info->state_name ? info->state_name : "",
             info->mode_name ? info->mode_name : "");
    cv::putText(image, status, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                cv::Scalar(255, 255, 255), 2);
    return image;
}
