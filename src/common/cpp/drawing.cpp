/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "drawing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vision_common {

namespace {

void draw_oriented_detection(cv::Mat& image, const OrientedDetectionResult& detection,
    const std::vector<std::string>& labels, int thickness) {
    constexpr float kCoordinateLimit = 1 << 26;
    const cv::Scalar color(0, 255, 0);
    cv::Point points[4];
    for (size_t i = 0; i < detection.corners.size(); ++i) {
        const auto& p = detection.corners[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
            return;
        }
        points[i] = {cvRound(std::clamp(p.x, -kCoordinateLimit, kCoordinateLimit)),
            cvRound(std::clamp(p.y, -kCoordinateLimit, kCoordinateLimit))};
    }
    const cv::Point* contour = points;
    const int count = 4;
    cv::polylines(image, &contour, &count, 1, true, color, thickness, cv::LINE_AA);
    if (detection.label < 0) {
        return;
    }
    const auto index = static_cast<size_t>(detection.label);
    const std::string name = index < labels.size() ? labels[index] : "Class " + std::to_string(index);
    const auto* top = std::min_element(points, points + count,
        [](const cv::Point& a, const cv::Point& b) { return a.y < b.y; });
    const cv::Point origin(std::clamp(top->x, 0, image.cols - 1), std::clamp(top->y - 3, 0, image.rows - 1));
    const std::string text = name + ": " + std::to_string(detection.score).substr(0, 4);
    const cv::Point baseline(origin.x, std::max(origin.y, std::min(14, image.rows - 1)));
    cv::putText(image, text, baseline, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(image, text, baseline, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
}

}  // namespace

void draw_detections(
    cv::Mat& image,
    const std::vector<vision_common::DetectionResult>& detections,
    const std::vector<std::string>& labels,
    const cv::Scalar& box_color,
    int line_thickness) {
    if (detections.empty()) return;
    for (const auto& det : detections) {
        int ix1 = static_cast<int>(det.bbox.x1);
        int iy1 = static_cast<int>(det.bbox.y1);
        int ix2 = static_cast<int>(det.bbox.x2);
        int iy2 = static_cast<int>(det.bbox.y2);

        // Draw bounding box
        cv::rectangle(image, cv::Point(ix1, iy1), cv::Point(ix2, iy2), box_color, line_thickness);

        // Draw label and score (skip if class_id is -1, e.g., for face detection without labels)
        if (det.label >= 0) {
            std::string labelText;
            if (!labels.empty() && det.label < static_cast<int>(labels.size())) {
                labelText = labels[det.label] + ": " + std::to_string(det.score).substr(0, 4);
            } else {
                labelText = "Class " + std::to_string(det.label) + ": " + std::to_string(det.score).substr(0, 4);
            }

            cv::putText(image, labelText, cv::Point(ix1, iy1 - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.9, box_color, line_thickness);
        }
    }
}

void draw_keypoints(
    cv::Mat& image,
    const std::vector<vision_common::PoseResult>& results,
    float point_confidence_threshold,
    const cv::Scalar& box_color,
    const cv::Scalar& kp_color,
    int line_thickness,
    int kp_radius) {
    if (results.empty()) return;
    // Keypoint connections for pose estimation (COCO format: 17 keypoints)
    // These connections define the skeleton structure
    std::vector<std::pair<int, int>> kp_connections = {
        {16, 14}, {14, 12}, {15, 13}, {13, 11}, {12, 11},  // Head to shoulders
        {5, 7}, {7, 9}, {6, 8}, {8, 10},                   // Arms
        {5, 6}, {5, 11}, {6, 12},                          // Shoulders to torso
        {11, 13}, {12, 14},                                 // Torso to hips
        {0, 1}, {0, 2}, {1, 3}, {2, 4},                    // Face
        {0, 5}, {0, 6},                                     // Face to shoulders
        {3, 5}, {4, 6}  // Face to shoulders (alternate)
    };

    for (const auto& result : results) {
        int x1 = static_cast<int>(result.bbox.x1);
        int y1 = static_cast<int>(result.bbox.y1);
        int x2 = static_cast<int>(result.bbox.x2);
        int y2 = static_cast<int>(result.bbox.y2);

        // Draw bounding box
        cv::rectangle(image, cv::Point(x1, y1), cv::Point(x2, y2), box_color, line_thickness);

        // Draw label and score
        const bool is_face = result.keypoints.size() == 5;
        std::string labelText = std::string(is_face ? "Face: " : "Person: ") +
            std::to_string(result.score).substr(0, 4);
        cv::putText(image, labelText, cv::Point(x1, y1 - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.9, box_color, line_thickness);

        // Draw keypoints
        for (size_t i = 0; i < result.keypoints.size(); ++i) {
            const auto& kp = result.keypoints[i];
            if (kp.visibility < point_confidence_threshold) {
                continue;  // Skip invisible keypoints
            }
            // Draw keypoint circle
            cv::circle(image, cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)),
                        kp_radius, kp_color, -1);
        }

        // Five facial landmarks do not use the COCO body skeleton.
        if (is_face) continue;

        // Draw keypoint connections (skeleton)
        for (const auto& connection : kp_connections) {
            int start_idx = connection.first;
            int end_idx = connection.second;

            // Check bounds
            if (start_idx >= static_cast<int>(result.keypoints.size()) ||
                end_idx >= static_cast<int>(result.keypoints.size())) {
                continue;
            }

            const auto& start_kp = result.keypoints[start_idx];
            const auto& end_kp = result.keypoints[end_idx];

            // Only draw line if both keypoints are visible
            if (start_kp.visibility < point_confidence_threshold ||
                end_kp.visibility < point_confidence_threshold) {
                continue;
            }

            cv::line(image,
                    cv::Point(static_cast<int>(start_kp.x), static_cast<int>(start_kp.y)),
                    cv::Point(static_cast<int>(end_kp.x), static_cast<int>(end_kp.y)),
                    kp_color, line_thickness);
        }
    }
}

void draw_segmentation(
    cv::Mat& image,
    const std::vector<vision_common::SegmentationResult>& results,
    const std::vector<std::string>& labels,
    float alpha,
    const cv::Scalar& box_color,
    int line_thickness) {
    if (results.empty()) return;
    // Fixed palette for stable and visually pleasing mask colors (BGR).
    static const std::vector<cv::Scalar> kPalette = {
        cv::Scalar(56, 56, 255),   cv::Scalar(151, 157, 255), cv::Scalar(31, 112, 255),
        cv::Scalar(29, 178, 255),  cv::Scalar(49, 210, 207),  cv::Scalar(10, 249, 72),
        cv::Scalar(23, 204, 146),  cv::Scalar(134, 219, 61),  cv::Scalar(52, 147, 26),
        cv::Scalar(187, 212, 0),   cv::Scalar(212, 188, 0),   cv::Scalar(255, 157, 151),
        cv::Scalar(255, 56, 132),  cv::Scalar(255, 102, 187), cv::Scalar(255, 149, 200),
        cv::Scalar(44, 153, 168),  cv::Scalar(0, 194, 255),   cv::Scalar(52, 69, 147),
        cv::Scalar(100, 115, 255), cv::Scalar(152, 251, 152)
    };

    // Create overlay image for masks only
    cv::Mat overlay = image.clone();

    for (size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        const int color_index = (result.label >= 0)
            ? (result.label % static_cast<int>(kPalette.size()))
            : (static_cast<int>(i) % static_cast<int>(kPalette.size()));
        cv::Scalar color = kPalette[static_cast<size_t>(color_index)];

        // Draw mask if available
        if (result.mask != nullptr && !result.mask->empty()) {
            cv::Mat mask = *result.mask;

            // Ensure mask is CV_8U type (required by setTo)
            if (mask.type() != CV_8U) {
                cv::Mat mask_uint8;
                if (mask.type() == CV_32F) {
                    // Convert from float [0, 1] to uint8 [0, 255]
                    mask.convertTo(mask_uint8, CV_8U, 255.0);
                } else {
                    mask.convertTo(mask_uint8, CV_8U);
                }
                mask = mask_uint8;
            }

            // Resize mask if needed (must match image size)
            if (mask.size() != image.size()) {
                cv::Mat mask_resized;
                cv::resize(mask, mask_resized, image.size(), 0, 0, cv::INTER_NEAREST);
                mask = mask_resized;
            }

            // Ensure mask is single channel (required by setTo)
            if (mask.channels() != 1) {
                cv::Mat mask_single;
                if (mask.channels() == 3) {
                    cv::cvtColor(mask, mask_single, cv::COLOR_BGR2GRAY);
                } else {
                    // Extract first channel
                    std::vector<cv::Mat> channels;
                    cv::split(mask, channels);
                    mask_single = channels[0];
                }
                mask = mask_single;
            }

            // Apply mask to overlay (mask must be CV_8U, single channel, same size as overlay)
            overlay.setTo(color, mask);
        }
    }

    // Blend overlay with original image, then draw boxes/labels on top at full opacity
    cv::addWeighted(image, 1.0 - alpha, overlay, alpha, 0, image);

    for (size_t i = 0; i < results.size(); ++i) {
        const auto& result = results[i];
        // Negative bbox (e.g. x1 < 0) skips box/label overlay for mask-only semantic layers.
        if (result.bbox.x1 < 0.0f) {
            continue;
        }

        int x1 = static_cast<int>(result.bbox.x1);
        int y1 = static_cast<int>(result.bbox.y1);
        int x2 = static_cast<int>(result.bbox.x2);
        int y2 = static_cast<int>(result.bbox.y2);

        cv::rectangle(image, cv::Point(x1, y1), cv::Point(x2, y2), box_color, line_thickness);

        if (result.label >= 0) {
            std::string labelText;
            if (!labels.empty() && result.label < static_cast<int>(labels.size())) {
                labelText = labels[result.label] + ": " + std::to_string(result.score).substr(0, 4);
            } else {
                labelText = "Class " + std::to_string(result.label) + ": " + std::to_string(result.score).substr(0, 4);
            }
            int label_y = std::max(2, y1 - 10);
            cv::putText(image, labelText, cv::Point(x1, label_y),
                        cv::FONT_HERSHEY_SIMPLEX, 0.9, box_color, line_thickness);
        }
    }
}

/**
 * @brief Get color for track ID
 */
cv::Scalar get_track_color(int track_id) {
    // Use a simple hash to generate consistent colors for each track ID
    static const int colors[][3] = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0},
        {255, 0, 255}, {0, 255, 255}, {128, 0, 0}, {0, 128, 0},
        {0, 0, 128}, {128, 128, 0}, {128, 0, 128}, {0, 128, 128}
    };
    constexpr int num_colors = 12;
    int color_idx = (track_id % num_colors + num_colors) % num_colors;
    return cv::Scalar(colors[color_idx][0], colors[color_idx][1], colors[color_idx][2]);
}

void draw_tracking_results(
    cv::Mat& image,
    const std::vector<TrackingResult>& results,
    const std::vector<std::string>& labels,
    int line_thickness) {
    if (results.empty()) return;
    for (const auto& result : results) {
        // Get color for this track
        cv::Scalar color = get_track_color(result.track_id);

        // Draw bounding box
        cv::rectangle(image,
                        cv::Point(static_cast<int>(result.bbox.x1), static_cast<int>(result.bbox.y1)),
                        cv::Point(static_cast<int>(result.bbox.x2), static_cast<int>(result.bbox.y2)),
                        color, line_thickness);

        // Prepare label text: class ID score (one line)
        std::string label_text;
        if (result.label >= 0 && result.label < static_cast<int>(labels.size())) {
            label_text = labels[result.label] + " ID:" + std::to_string(result.track_id);
        } else {
            label_text = "ID:" + std::to_string(result.track_id);
        }
        label_text += " " + std::to_string(static_cast<int>(result.score * 100)) + "%";

        // Draw label background (clamp to image to avoid negative coordinates)
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label_text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        int label_y_top = std::max(0, static_cast<int>(result.bbox.y1) - text_size.height - 5);
        int label_y_bottom = static_cast<int>(result.bbox.y1);
        cv::rectangle(image,
                        cv::Point(static_cast<int>(result.bbox.x1), label_y_top),
                        cv::Point(static_cast<int>(result.bbox.x1) + text_size.width, label_y_bottom),
                        color, -1);

        // Draw label text
        cv::putText(image, label_text,
                        cv::Point(static_cast<int>(result.bbox.x1), std::max(2, static_cast<int>(result.bbox.y1) - 5)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
}

// Generic draw function that handles ModelResult variant
void draw_results(
    cv::Mat& image,
    const std::vector<ModelResult>& results,
    const std::vector<std::string>& labels,
    int line_thickness) {
    if (results.empty()) return;

    // Separate results by type
    std::vector<DetectionResult> detections;
    std::vector<OrientedDetectionResult> oriented_detections;
    std::vector<PoseResult> poses;
    std::vector<SegmentationResult> segmentations;
    std::vector<TrackingResult> trackings;
    std::vector<TextResult> texts;
    std::vector<DisparityResult> disparities;
    std::vector<DepthMapResult> depth_maps;
    std::vector<LocalFeaturesResult> local_features;

    for (const auto& result : results) {
        std::visit([&](const auto& r) {
            using T = std::decay_t<decltype(r)>;
            if constexpr (std::is_same_v<T, DetectionResult>) {
                detections.push_back(r);
            } else if constexpr (std::is_same_v<T, OrientedDetectionResult>) {
                oriented_detections.push_back(r);
            } else if constexpr (std::is_same_v<T, PoseResult>) {
                poses.push_back(r);
            } else if constexpr (std::is_same_v<T, SegmentationResult>) {
                segmentations.push_back(r);
            } else if constexpr (std::is_same_v<T, TrackingResult>) {
                trackings.push_back(r);
            } else if constexpr (std::is_same_v<T, TextResult>) {
                texts.push_back(r);
            } else if constexpr (std::is_same_v<T, DisparityResult>) {
                disparities.push_back(r);
            } else if constexpr (std::is_same_v<T, DepthMapResult>) {
                depth_maps.push_back(r);
            } else if constexpr (
                std::is_same_v<T, LocalFeaturesResult>) {
                local_features.push_back(r);
            }
        }, result);
    }

    if (!disparities.empty()) {
        const auto& disparity = disparities.front();
        if (disparity.map == nullptr || disparity.map->empty() ||
            disparity.map->type() != CV_32FC1 ||
            disparity.map->size() != image.size()) {
            throw std::runtime_error(
                "disparity draw expects a non-empty CV_32FC1 map "
                "matching the image size");
        }
        const cv::Mat& map = *disparity.map;
        float min_value = std::numeric_limits<float>::infinity();
        float max_value = -std::numeric_limits<float>::infinity();
        for (int y = 0; y < map.rows; ++y) {
            const float* row = map.ptr<float>(y);
            for (int x = 0; x < map.cols; ++x) {
                if (!std::isfinite(row[x])) {
                    continue;
                }
                min_value = std::min(min_value, row[x]);
                max_value = std::max(max_value, row[x]);
            }
        }
        if (!std::isfinite(min_value) || !std::isfinite(max_value)) {
            throw std::runtime_error(
                "disparity draw requires at least one finite value");
        }
        cv::Mat normalized(map.size(), CV_8UC1, cv::Scalar(0));
        const float scale = max_value > min_value
            ? 255.0f / (max_value - min_value)
            : 0.0f;
        for (int y = 0; y < map.rows; ++y) {
            const float* source = map.ptr<float>(y);
            uint8_t* destination = normalized.ptr<uint8_t>(y);
            for (int x = 0; x < map.cols; ++x) {
                if (std::isfinite(source[x])) {
                    destination[x] = cv::saturate_cast<uint8_t>(
                        (source[x] - min_value) * scale);
                }
            }
        }
        cv::applyColorMap(normalized, image, cv::COLORMAP_JET);
    }
    if (!depth_maps.empty()) {
        const auto& depth = depth_maps.front();
        if (depth.map == nullptr || depth.map->empty() ||
            depth.map->type() != CV_32FC1 ||
            depth.map->size() != image.size()) {
            throw std::runtime_error(
                "depth draw expects a non-empty CV_32FC1 map "
                "matching the image size");
        }
        const cv::Mat& map = *depth.map;
        float min_value = std::numeric_limits<float>::infinity();
        float max_value = -std::numeric_limits<float>::infinity();
        for (int y = 0; y < map.rows; ++y) {
            const float* row = map.ptr<float>(y);
            for (int x = 0; x < map.cols; ++x) {
                if (!std::isfinite(row[x]) || row[x] <= 0.0F) {
                    continue;
                }
                min_value = std::min(min_value, row[x]);
                max_value = std::max(max_value, row[x]);
            }
        }
        if (!std::isfinite(min_value) || !std::isfinite(max_value)) {
            throw std::runtime_error(
                "depth draw requires at least one positive finite value");
        }
        cv::Mat normalized(map.size(), CV_8UC1, cv::Scalar(0));
        cv::Mat invalid(map.size(), CV_8UC1, cv::Scalar(0));
        const float scale = max_value > min_value
            ? 255.0F / (max_value - min_value)
            : 0.0F;
        for (int y = 0; y < map.rows; ++y) {
            const float* source = map.ptr<float>(y);
            uint8_t* destination = normalized.ptr<uint8_t>(y);
            uint8_t* invalid_row = invalid.ptr<uint8_t>(y);
            for (int x = 0; x < map.cols; ++x) {
                if (std::isfinite(source[x]) && source[x] > 0.0F) {
                    destination[x] = cv::saturate_cast<uint8_t>(
                        (max_value - source[x]) * scale);
                } else {
                    invalid_row[x] = 255;
                }
            }
        }
        cv::applyColorMap(normalized, image, cv::COLORMAP_JET);
        image.setTo(cv::Scalar(0, 0, 0), invalid);
    }
    for (const auto& features : local_features) {
        for (const auto& point : features.keypoints) {
            if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                !std::isfinite(point.visibility) ||
                point.visibility <= 0.0f ||
                point.x < 0.0f || point.y < 0.0f ||
                point.x >= static_cast<float>(image.cols) ||
                point.y >= static_cast<float>(image.rows)) {
                continue;
            }
            cv::circle(
                image,
                cv::Point(
                    static_cast<int>(std::round(point.x)),
                    static_cast<int>(std::round(point.y))),
                2,
                cv::Scalar(0, 255, 0),
                -1);
        }
    }

    // Draw each type with appropriate function
    if (!detections.empty()) {
        draw_detections(image, detections, labels, cv::Scalar(0, 255, 0), line_thickness);
    }
    for (const auto& detection : oriented_detections) {
        draw_oriented_detection(image, detection, labels, line_thickness);
    }
    if (!poses.empty()) {
        draw_keypoints(image, poses, 0.2f, cv::Scalar(0, 255, 0), cv::Scalar(255, 0, 0), line_thickness, 5);
    }
    if (!segmentations.empty()) {
        draw_segmentation(image, segmentations, labels, 0.5f, cv::Scalar(0, 255, 0), line_thickness);
    }
    if (!trackings.empty()) {
        draw_tracking_results(image, trackings, labels, line_thickness);
    }
    if (!texts.empty()) {
        draw_text(image, texts, cv::Scalar(0, 255, 0), line_thickness);
    }
}

void draw_text(
    cv::Mat& image,
    const std::vector<vision_common::TextResult>& results,
    const cv::Scalar& color,
    int line_thickness) {
    for (const auto& r : results) {
        if (r.polygon.size() < 2) {
            continue;
        }
        // Draw the polygon outline (usually a quadrilateral).
        std::vector<cv::Point> pts;
        pts.reserve(r.polygon.size());
        for (const auto& kp : r.polygon) {
            pts.emplace_back(static_cast<int>(kp.x), static_cast<int>(kp.y));
        }
        const cv::Point* p = pts.data();
        int n = static_cast<int>(pts.size());
        cv::polylines(image, &p, &n, 1, true, color, line_thickness);

        // Put the recognized text above the first (top-left) corner.
        // NOTE: cv::putText renders ASCII only; non-ASCII (e.g. Chinese) shows
        // as '?'. The recognized string itself is intact in the result.
        const std::string label = r.text + " " + std::to_string(r.score).substr(0, 4);
        const int tx = pts[0].x;
        const int ty = std::max(pts[0].y - 5, 12);
        cv::putText(image, label, cv::Point(tx, ty), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    color, line_thickness);
    }
}

}  // namespace vision_common
