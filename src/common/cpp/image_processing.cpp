/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "image_processing.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <filesystem>  // NOLINT(build/c++17)

#include "operators/image_preprocess/cpu_image_preprocessor.h"

namespace fs = std::filesystem;

namespace vision_common {

namespace {

struct LinearSample {
    int first;
    int second;
    float fraction;
};

LinearSample linear_resize_sample(int dst, double scale, int source_size) {
    const float coord = static_cast<float>((dst + 0.5) * scale - 0.5);
    const int first = cvFloor(coord);
    return {std::clamp(first, 0, source_size - 1),
            std::clamp(first + 1, 0, source_size - 1), coord - first};
}

// Evaluate the full resize only at destination pixels inside roi. Returns
// false when float rounding could change a threshold decision.
bool try_restore_mask_roi(
    const cv::Mat& source, const cv::Rect& roi, float threshold, cv::Mat* mask) {
    const int64_t image_pixels = static_cast<int64_t>(mask->cols) * mask->rows;
    const int64_t roi_pixels = static_cast<int64_t>(roi.width) * roi.height;
    // Keep OpenCV's optimized path for small images, large boxes, identity
    // resizing and downsampling.
    constexpr int kMinOutputPixels = 1280 * 720;
    constexpr int kRoiAreaDivisor = 16;
    if (image_pixels < kMinOutputPixels || roi_pixels > image_pixels / kRoiAreaDivisor ||
        source.cols >= mask->cols || source.rows >= mask->rows ||
        !std::isfinite(threshold) || !cv::checkRange(source)) {
        return false;
    }

    double minimum, maximum;
    cv::minMaxLoc(source, &minimum, &maximum);
    const double magnitude = std::max({
        std::abs(minimum), std::abs(maximum), std::abs(static_cast<double>(threshold)),
        static_cast<double>(std::numeric_limits<float>::min())});
    if (magnitude > std::numeric_limits<float>::max() / 2.0) return false;
    // The float interpolation can round differently with FMA. Defer close
    // comparisons to the same OpenCV resize used by the reference path.
    const float rounding_margin = static_cast<float>(
        8.0 * std::numeric_limits<float>::epsilon() * magnitude);
    const double sx = 1.0 / (static_cast<double>(mask->cols) / source.cols);
    const double sy = 1.0 / (static_cast<double>(mask->rows) / source.rows);
    std::vector<LinearSample> columns;
    columns.reserve(roi.width);
    for (int x = 0; x < roi.width; ++x) {
        columns.push_back(linear_resize_sample(roi.x + x, sx, source.cols));
    }

    // The two source rows for bilinear interpolation are adjacent or equal.
    // Cache their horizontal results by parity across consecutive output rows.
    std::vector<float> horizontal(static_cast<size_t>(roi.width) * 2);
    std::array<int, 2> cached_rows{-1, -1};
    const auto horizontal_row = [&](int y) {
        const int slot = y % 2;
        float* row = horizontal.data() + static_cast<size_t>(slot) * roi.width;
        if (cached_rows[slot] != y) {
            const float* input = source.ptr<float>(y);
            for (int x = 0; x < roi.width; ++x) {
                const LinearSample& s = columns[x];
                row[x] = s.first == s.second ? input[s.first]
                    : input[s.first] * (1.0f - s.fraction) + input[s.second] * s.fraction;
            }
            cached_rows[slot] = y;
        }
        return row;
    };
    for (int y = 0; y < roi.height; ++y) {
        const LinearSample s = linear_resize_sample(roi.y + y, sy, source.rows);
        const float* first = horizontal_row(s.first);
        const float* second = horizontal_row(s.second);
        uint8_t* output = mask->ptr<uint8_t>(roi.y + y) + roi.x;
        bool certain = true;
        for (int x = 0; x < roi.width; ++x) {
            const float score = first[x] * (1.0f - s.fraction) + second[x] * s.fraction;
            certain &= std::abs(score - threshold) > rounding_margin;
            output[x] = score > threshold ? 255 : 0;
        }
        if (!certain) return false;
    }
    return true;
}

}  // namespace

float mask_logit_threshold(float threshold) {
    if (!std::isfinite(threshold) || threshold > 1.0f) {
        throw std::invalid_argument("mask_threshold must be finite and <= 1");
    }
    if (threshold <= 0.0f) threshold = 0.5f;
    return threshold == 1.0f ? std::numeric_limits<float>::infinity()
        : std::log(threshold / (1.0f - threshold));
}

cv::Rect preprocess_content_rect(
    const vision_operators::ImagePreprocessGeometry& geometry,
    const cv::Size& map_size) {
    geometry.validate();
    if (map_size.width <= 0 || map_size.height <= 0) {
        throw std::invalid_argument("dense output dimensions must be positive");
    }
    const double sx = static_cast<double>(map_size.width) / geometry.output_width;
    const double sy = static_cast<double>(map_size.height) / geometry.output_height;
    const int left = std::clamp(static_cast<int>(std::round(geometry.dst_x * sx - 0.1)), 0, map_size.width - 1);
    const int top = std::clamp(static_cast<int>(std::round(geometry.dst_y * sy - 0.1)), 0, map_size.height - 1);
    const int right = std::clamp(map_size.width - static_cast<int>(std::round(
        (geometry.output_width - geometry.dst_x - geometry.dst_width) * sx + 0.1)), left + 1, map_size.width);
    const int bottom = std::clamp(map_size.height - static_cast<int>(std::round(
        (geometry.output_height - geometry.dst_y - geometry.dst_height) * sy + 0.1)), top + 1, map_size.height);
    return cv::Rect(left, top, right - left, bottom - top);
}

cv::Mat restore_instance_mask(
    const cv::Mat& logits, const BoundingBox& box,
    const vision_operators::ImagePreprocessGeometry& geometry, float mask_threshold) {
    geometry.validate();
    const cv::Size original_size(geometry.original_width, geometry.original_height);
    if (geometry.src_x != 0.0F || geometry.src_y != 0.0F ||
        geometry.src_width != static_cast<float>(geometry.original_width) ||
        geometry.src_height != static_cast<float>(geometry.original_height)) {
        throw std::invalid_argument("instance mask restoration requires an uncropped source image");
    }
    const float threshold = mask_logit_threshold(mask_threshold);
    if (logits.empty() || logits.type() != CV_32FC1 || logits.dims != 2 ||
        original_size.width <= 0 || original_size.height <= 0) {
        throw std::invalid_argument("Invalid instance mask or original image size");
    }
    const cv::Rect content = preprocess_content_rect(geometry, logits.size());

    cv::Mat mask = cv::Mat::zeros(original_size, CV_8U);
    if (!std::isfinite(box.x1) || !std::isfinite(box.y1) ||
        !std::isfinite(box.x2) || !std::isfinite(box.y2)) return mask;
    // Match x1 <= x < x2 and y1 <= y < y2 on the integer pixel grid.
    // Both boundaries map to ceil; clip in double before converting to int.
    const auto pixel_boundary = [](float coordinate, int limit) {
        return static_cast<int>(std::ceil(std::clamp(
            static_cast<double>(coordinate), 0.0, static_cast<double>(limit))));
    };
    const int x1 = pixel_boundary(box.x1, original_size.width);
    const int y1 = pixel_boundary(box.y1, original_size.height);
    const int x2 = pixel_boundary(box.x2, original_size.width);
    const int y2 = pixel_boundary(box.y2, original_size.height);
    if (x1 >= x2 || y1 >= y2) return mask;

    const cv::Rect roi(x1, y1, x2 - x1, y2 - y1);
    const cv::Mat source = logits(content);
    if (!try_restore_mask_roi(source, roi, threshold, &mask)) {
        // Resize in full-image coordinates before cropping. This also
        // overwrites the entire ROI if the fast path had to stop partway.
        cv::Mat restored;
        cv::resize(source, restored, original_size, 0, 0, cv::INTER_LINEAR);
        cv::Mat destination = mask(roi);
        cv::compare(restored(roi), threshold, destination, cv::CMP_GT);
    }
    return mask;
}


cv::Mat letterbox(
    const cv::Mat& image,
    const std::pair<int, int>& target_size,
    const cv::Scalar& pad_color) {
    int input_h = target_size.first;   // height
    int input_w = target_size.second;  // width

    int orig_h = image.rows;
    int orig_w = image.cols;

    // Calculate scale ratio (similar to Python: min(input_h/orig_h, input_w/orig_w))
    float r = std::min(static_cast<float>(input_h) / orig_h,
                        static_cast<float>(input_w) / orig_w);

    // Compute new dimensions
    int new_w = static_cast<int>(std::round(orig_w * r));
    int new_h = static_cast<int>(std::round(orig_h * r));

    // Compute padding (similar to Python: dw, dh = (input_w - new_w)/2, (input_h - new_h)/2)
    float dw = (input_w - new_w) / 2.0f;
    float dh = (input_h - new_h) / 2.0f;

    // Resize image if needed
    cv::Mat resized;
    if (orig_w != new_w || orig_h != new_h) {
        cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = image;
    }

    // Add padding (similar to Python: top, bottom = round(dh-0.1), round(dh+0.1))
    int top = static_cast<int>(std::round(dh - 0.1));
    int bottom = static_cast<int>(std::round(dh + 0.1));
    int left = static_cast<int>(std::round(dw - 0.1));
    int right = static_cast<int>(std::round(dw + 0.1));

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right,
                        cv::BORDER_CONSTANT, pad_color);

    return padded;
}

cv::Mat letterbox_to_nchw_rgb_blob(
    const cv::Mat& image,
    const std::pair<int, int>& target_size,
    const cv::Scalar& pad_color,
    cv::Mat* resized_scratch,
    vision_operators::ImagePreprocessGeometry* geometry) {
    const int input_height = target_size.first;
    const int input_width = target_size.second;
    if (image.empty()) {
        throw std::invalid_argument(
            "letterbox_to_nchw_rgb_blob: input image is empty");
    }
    if (image.type() != CV_8UC3) {
        throw std::invalid_argument(
            "letterbox_to_nchw_rgb_blob: expected CV_8UC3 BGR input");
    }
    if (input_width <= 0 || input_height <= 0) {
        throw std::invalid_argument(
            "letterbox_to_nchw_rgb_blob: target size must be positive");
    }
    const float ratio = std::min(
        static_cast<float>(input_height) / image.rows,
        static_cast<float>(input_width) / image.cols);
    const int resized_width = static_cast<int>(
        std::round(image.cols * ratio));
    const int resized_height = static_cast<int>(
        std::round(image.rows * ratio));
    const float dw = (input_width - resized_width) / 2.0F;
    const float dh = (input_height - resized_height) / 2.0F;
    const int left = static_cast<int>(std::round(dw - 0.1F));
    const int right = static_cast<int>(std::round(dw + 0.1F));
    const int top = static_cast<int>(std::round(dh - 0.1F));
    const int bottom = static_cast<int>(std::round(dh + 0.1F));

    thread_local cv::Mat thread_resized_scratch;
    cv::Mat* resize_output =
        resized_scratch != nullptr
            ? resized_scratch
            : &thread_resized_scratch;
    const cv::Mat* resized = &image;
    if (image.cols != resized_width || image.rows != resized_height) {
        cv::resize(
            image,
            *resize_output,
            cv::Size(resized_width, resized_height),
            0.0,
            0.0,
            cv::INTER_LINEAR);
        resized = resize_output;
    }

    const int dimensions[] = {
        1, 3, input_height, input_width};
    cv::Mat output_blob(4, dimensions, CV_32F);
    float* output = output_blob.ptr<float>();
    const size_t plane_size =
        static_cast<size_t>(input_width) * input_height;
    constexpr float scale = 1.0F / 255.0F;
    const float channel_padding[] = {
        static_cast<float>(pad_color[2]) * scale,
        static_cast<float>(pad_color[1]) * scale,
        static_cast<float>(pad_color[0]) * scale};

    for (int channel = 0; channel < 3; ++channel) {
        float* plane = output +
            static_cast<size_t>(channel) * plane_size;
        const float padding = channel_padding[channel];
        if (top > 0) {
            std::fill(
                plane,
                plane + static_cast<size_t>(top) * input_width,
                padding);
        }
        if (bottom > 0) {
            std::fill(
                plane + static_cast<size_t>(top + resized_height) *
                    input_width,
                plane + plane_size,
                padding);
        }
        if (left > 0 || right > 0) {
            for (int y = 0; y < resized_height; ++y) {
                float* row = plane +
                    static_cast<size_t>(top + y) * input_width;
                std::fill(row, row + left, padding);
                std::fill(
                    row + left + resized_width,
                    row + input_width,
                    padding);
            }
        }
    }

    cv::parallel_for_(
        cv::Range(0, resized_height),
        [&](const cv::Range& rows) {
            float* red = output;
            float* green = output + plane_size;
            float* blue = output + plane_size * 2;
            for (int y = rows.start; y < rows.end; ++y) {
                const uint8_t* source = resized->ptr<uint8_t>(y);
                const size_t offset =
                    static_cast<size_t>(top + y) * input_width +
                    left;
                float* output_red = red + offset;
                float* output_green = green + offset;
                float* output_blue = blue + offset;
                for (int x = 0; x < resized_width; ++x) {
                    output_blue[x] = source[x * 3] * scale;
                    output_green[x] = source[x * 3 + 1] * scale;
                    output_red[x] = source[x * 3 + 2] * scale;
                }
            }
        });
    if (geometry) {
        *geometry = {};
        geometry->original_width = image.cols;
        geometry->original_height = image.rows;
        geometry->output_width = input_width;
        geometry->output_height = input_height;
        geometry->src_width = static_cast<float>(image.cols);
        geometry->src_height = static_cast<float>(image.rows);
        geometry->dst_x = left;
        geometry->dst_y = top;
        geometry->dst_width = resized_width;
        geometry->dst_height = resized_height;
    }
    return output_blob;
}

void validate_classification_normalization(const cv::Scalar& mean, const cv::Scalar& std) {
    for (int channel = 0; channel < 3; ++channel) {
        if (!std::isfinite(static_cast<float>(mean[channel]))) {
            throw std::invalid_argument("classification mean must be finite");
        }
        const float value = static_cast<float>(std[channel]);
        if (!std::isfinite(value) || value <= 0.0f || !std::isfinite(1.0f / value)) {
            throw std::invalid_argument(
                "classification std must be finite and positive with a finite float32 reciprocal");
        }
    }
}

cv::Mat preprocess_classification(
    const cv::Mat& image,
    const std::pair<int, int>& input_shape,
    const cv::Scalar& mean,
    const cv::Scalar& std,
    const cv::Size& resize_size,
    bool center_crop,
    int interpolation,
    vision_operators::ImagePreprocessGeometry* geometry) {
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = input_shape.second;
    spec.output_height = input_shape.first;
    auto actual = vision_operators::make_image_preprocess_geometry(spec, image.cols, image.rows);
    cv::Mat img = image;

    // Resize on uint8 first — much faster than resizing float32 data
    if (resize_size.width > 0 && resize_size.height > 0) {
        cv::resize(img, img, resize_size, 0, 0, interpolation);
    }

    // Center crop on uint8
    if (center_crop && (resize_size.width > 0 && resize_size.height > 0)) {
        int y0 = (img.rows - input_shape.first) / 2;
        int x0 = (img.cols - input_shape.second) / 2;
        actual.src_x = static_cast<float>(x0) * image.cols / img.cols;
        actual.src_y = static_cast<float>(y0) * image.rows / img.rows;
        actual.src_width = static_cast<float>(input_shape.second) * image.cols / img.cols;
        actual.src_height = static_cast<float>(input_shape.first) * image.rows / img.rows;
        img = img(cv::Rect(x0, y0, input_shape.second, input_shape.first));
    } else {
        cv::resize(img, img, cv::Size(input_shape.second, input_shape.first),
                    0, 0, interpolation);
    }

    if (geometry) *geometry = actual;

    if (img.type() == CV_8UC3) {
        vision_operators::ImagePreprocessSpec spec;
        spec.output_width = input_shape.second;
        spec.output_height = input_shape.first;
        vision_operators::CpuChannelTransform transform;
        transform.input_scale = {1.0F / 255.0F, 1.0F / 255.0F, 1.0F / 255.0F};
        for (int channel = 0; channel < 3; ++channel) {
            transform.mean[channel] = static_cast<float>(mean[channel]) / 255.0F;
            transform.output_scale[channel] = 255.0F / static_cast<float>(std[channel]);
        }
        return vision_operators::preprocess_bgr_to_nchw(img, spec, transform);
    }

    // Preserve the existing non-BGR8 path, including owned cropped storage.
    if (center_crop && resize_size.width > 0 && resize_size.height > 0) {
        img = img.clone();
    }
    // blobFromImage: BGR->RGB (swapRB), float conversion, 1/255 scale,
    // and HWC->CHW in one optimized call
    cv::Mat blob = cv::dnn::blobFromImage(img, 1.0 / 255.0,
                                            cv::Size(), cv::Scalar(),
                                            true, false, CV_32F);

    // Per-channel mean/std normalization directly on contiguous CHW memory
    const int channel_size = input_shape.first * input_shape.second;
    float* blob_data = blob.ptr<float>();
    for (int c = 0; c < 3; ++c) {
        float* ch = blob_data + c * channel_size;
        const float m = static_cast<float>(mean[c]) / 255.0f;
        const float inv_s = 255.0f / static_cast<float>(std[c]);
        for (int i = 0; i < channel_size; ++i) {
            ch[i] = (ch[i] - m) * inv_s;
        }
    }

    return blob;
}

std::vector<std::string> load_labels(const std::string& label_file) {
    std::vector<std::string> labels;
    std::ifstream file(label_file);

    if (!file.is_open()) {
        return labels;  // Return empty vector if file cannot be opened
    }

    std::string line;
    while (std::getline(file, line)) {
        // Trim whitespace from line
        if (!line.empty()) {
            // Remove trailing whitespace
            line.erase(line.find_last_not_of(" \t\r\n") + 1);
            if (!line.empty()) {
                labels.push_back(line);
            }
        }
    }

    file.close();
    return labels;
}

std::string resolve_path_for_resource(const std::string& path) {
    if (path.empty() || (path.size() >= 1 && path[0] == '/') ||
        (path.size() >= 2 && path[1] == ':')) {
        return path;
    }
    if (fs::exists(path)) return path;
    std::string with_parent = "../" + path;
    if (fs::exists(with_parent)) return with_parent;
    return path;
}

std::vector<std::string> load_labels_imagenet(const std::string& label_file) {
    std::vector<std::string> labels;
    std::ifstream file(label_file);
    if (!file.is_open()) return labels;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty()) {
            line.erase(line.find_last_not_of(" \t\r\n") + 1);
            if (line.empty()) continue;
            // ImageNet format: "n01440764 tench, Tinca tinca" -> "tench, Tinca tinca"
            size_t pos = line.find(' ');
            if (pos != std::string::npos && pos + 1 < line.size()) {
                labels.push_back(line.substr(pos + 1));
            } else {
                labels.push_back(line);
            }
        }
    }
    return labels;
}

}  // namespace vision_common
