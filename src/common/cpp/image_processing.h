/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef IMAGE_PROCESSING_H
#define IMAGE_PROCESSING_H

#include <array>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <opencv2/opencv.hpp>

#include "datatype.h"
#include "operators/image_preprocess/image_preprocess_geometry.h"

namespace vision_common {

// Scan a CV_8UC1 label map once before producing per-class masks.
// Iterating rows also supports non-contiguous ROI input.
inline std::array<uint8_t, 256> collect_present_u8_labels(
    const cv::Mat& label_map) {
    std::array<uint8_t, 256> present{};
    for (int y = 0; y < label_map.rows; ++y) {
        const uint8_t* row = label_map.ptr<uint8_t>(y);
        for (int x = 0; x < label_map.cols; ++x) {
            present[row[x]] = 1;
        }
    }
    return present;
}

// Probability threshold for mask logits; nonpositive values select 0.5.
// Nonfinite values and thresholds above 1 are rejected.
float mask_logit_threshold(float threshold);

// Remove letterbox padding and threshold bilinearly sampled logits within the
// bbox in original-image coordinates. Returns a full-size binary uint8 mask.
cv::Mat restore_instance_mask(
    const cv::Mat& logits, const BoundingBox& box,
    const vision_operators::ImagePreprocessGeometry& geometry,
    float mask_threshold = 0.5f);

// Project the actual content rectangle to a dense output grid. Boundaries
// are rounded once; this does not perform fractional-padding resampling.
cv::Rect preprocess_content_rect(
    const vision_operators::ImagePreprocessGeometry& geometry,
    const cv::Size& map_size);

/**
 * @brief Letterbox preprocessing for YOLO models
 * @param image Input image in BGR format
 * @param target_size Target size (height, width)
 * @param pad_color Padding color (BGR)
 * @return Resized and padded image
 */
cv::Mat letterbox(
    const cv::Mat& image,
    const std::pair<int, int>& target_size,
    const cv::Scalar& pad_color = cv::Scalar(114, 114, 114)
);

/**
 * @brief Fused YOLO letterbox and BGR-to-RGB NCHW conversion
 * @param image Input CV_8UC3 image in BGR format
 * @param target_size Target size (height, width)
 * @param pad_color Letterbox padding color in BGR order
 * @param resized_scratch Optional reusable buffer; nullptr uses a
 *        thread-local buffer
 * @return Independent CV_32F tensor with shape [1, 3, height, width],
 *         scaled by 1/255
 */
cv::Mat letterbox_to_nchw_rgb_blob(
    const cv::Mat& image,
    const std::pair<int, int>& target_size,
    const cv::Scalar& pad_color = cv::Scalar(114, 114, 114),
    cv::Mat* resized_scratch = nullptr,
    vision_operators::ImagePreprocessGeometry* geometry = nullptr
);

// Validate RGB normalization before loading a classification model.
void validate_classification_normalization(const cv::Scalar& mean, const cv::Scalar& std);

/**
 * @brief Preprocess image for classification models
 * @param image Input image in BGR format
 * @param input_shape Target input shape (height, width)
 * @param mean Mean values for normalization (default: ImageNet mean)
 * @param std Std values for normalization (default: ImageNet std)
 * @param resize_size Resize to this size before cropping (if (0,0), skip resize)
 * @param center_crop Whether to center crop
 * @param interpolation OpenCV interpolation flag for resize (default INTER_LINEAR)
 * @return Preprocessed tensor ready for inference
 */
cv::Mat preprocess_classification(
    const cv::Mat& image,
    const std::pair<int, int>& input_shape,
    const cv::Scalar& mean = cv::Scalar(0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f),
    const cv::Scalar& std = cv::Scalar(0.229f * 255.0f, 0.224f * 255.0f, 0.225f * 255.0f),
    const cv::Size& resize_size = cv::Size(0, 0),
    bool center_crop = true,
    int interpolation = cv::INTER_LINEAR,
    vision_operators::ImagePreprocessGeometry* geometry = nullptr
);

/**
 * @brief Load labels from file (one label per line)
 * @param label_file Path to label file
 * @return Vector of label strings
 */
std::vector<std::string> load_labels(const std::string& label_file);

/**
 * @brief Resolve relative path for resource files (e.g. when running from build dir).
 * Tries path as-is, then "../" + path. Absolute paths unchanged.
 * @param path Path from config (e.g. "assets/labels/imagenet.txt")
 * @return Path that exists, or original path
 */
std::string resolve_path_for_resource(const std::string& path);

/**
 * @brief Load labels from ImageNet-format file (first token per line is WordNet ID, rest is name).
 * @param label_file Path to label file (e.g. imagenet.txt)
 * @return Vector of display names (one per line, WordNet ID stripped)
 */
std::vector<std::string> load_labels_imagenet(const std::string& label_file);

}  // namespace vision_common

#endif  // IMAGE_PROCESSING_H
