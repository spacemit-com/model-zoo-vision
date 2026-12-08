/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "dinov2_image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/core/utility.hpp>

namespace vision_deploy {
namespace {

constexpr int kCoefficientBits = 22;
constexpr int64_t kRounding = int64_t{1} << (kCoefficientBits - 1);

struct Kernel {
    int first = 0;
    std::vector<int32_t> weights;
};

double cubic_weight(double distance) {
    const double x = std::abs(distance);
    if (x < 1) {
        return (1.5 * x - 2.5) * x * x + 1;
    }
    if (x < 2) {
        return -0.5 * (((x - 5) * x + 8) * x - 4);
    }
    return 0;
}

std::vector<Kernel> kernels(int source_size, int resized_size, int offset, int count) {
    const double scale = static_cast<double>(source_size) / resized_size;
    const double filter_scale = std::max(1.0, scale);
    const double reciprocal_scale = 1 / filter_scale;
    const double radius = 2 * filter_scale;
    std::vector<Kernel> result(count);
    for (int i = 0; i < count; ++i) {
        const double center = (offset + i + 0.5) * scale;
        auto& kernel = result[i];
        kernel.first = static_cast<int>(std::max(0.0, center - radius + 0.5));
        const int last = static_cast<int>(std::min(static_cast<double>(source_size), center + radius + 0.5));
        std::vector<double> weights(last - kernel.first);
        double sum = 0;
        for (size_t j = 0; j < weights.size(); ++j) {
            weights[j] = cubic_weight((kernel.first + j - center + 0.5) * reciprocal_scale);
            sum += weights[j];
        }
        kernel.weights.reserve(weights.size());
        for (double weight : weights) {
            kernel.weights.push_back(
                static_cast<int32_t>(std::lround(weight / sum * (int64_t{1} << kCoefficientBits))));
        }
    }
    return result;
}

uint8_t rounded_pixel(int64_t sum) {
    if (sum <= 0) {
        return 0;
    }
    return static_cast<uint8_t>(std::min<int64_t>(255, sum >> kCoefficientBits));
}

} // namespace

cv::Mat dinov2_bicubic_crop(const cv::Mat& bgr, cv::Size resized_size, cv::Rect crop) {
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3 || crop.x < 0 || crop.y < 0 || crop.width <= 0 ||
        crop.height <= 0 || resized_size.width <= 0 || resized_size.height <= 0 || crop.width > resized_size.width ||
        crop.height > resized_size.height || crop.x > resized_size.width - crop.width ||
        crop.y > resized_size.height - crop.height) {
        throw std::invalid_argument("Invalid DINOv2 bicubic resize/crop input");
    }
    const auto horizontal = kernels(bgr.cols, resized_size.width, crop.x, crop.width);
    const auto vertical = kernels(bgr.rows, resized_size.height, crop.y, crop.height);
    const int first_row = vertical.front().first;
    const int end_row = vertical.back().first + static_cast<int>(vertical.back().weights.size());
    cv::Mat intermediate(end_row - first_row, crop.width, CV_8UC3);
    cv::parallel_for_(cv::Range(0, intermediate.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto* source = bgr.ptr<uint8_t>(first_row + y);
            auto* destination = intermediate.ptr<uint8_t>(y);
            for (int x = 0; x < crop.width; ++x) {
                int64_t sum[3] = {kRounding, kRounding, kRounding};
                const auto& kernel = horizontal[x];
                for (size_t tap = 0; tap < kernel.weights.size(); ++tap) {
                    const auto* pixel = source + (kernel.first + tap) * 3;
                    for (int channel = 0; channel < 3; ++channel) {
                        sum[channel] += static_cast<int64_t>(pixel[channel]) * kernel.weights[tap];
                    }
                }
                for (int channel = 0; channel < 3; ++channel) {
                    destination[x * 3 + channel] = rounded_pixel(sum[channel]);
                }
            }
        }
    });
    cv::Mat output(crop.size(), CV_8UC3);
    cv::parallel_for_(cv::Range(0, output.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* destination = output.ptr<uint8_t>(y);
            const auto& kernel = vertical[y];
            for (int x = 0; x < output.cols; ++x) {
                int64_t sum[3] = {kRounding, kRounding, kRounding};
                for (size_t tap = 0; tap < kernel.weights.size(); ++tap) {
                    const auto* pixel =
                        intermediate.ptr<uint8_t>(kernel.first - first_row + static_cast<int>(tap)) + x * 3;
                    for (int channel = 0; channel < 3; ++channel) {
                        sum[channel] += static_cast<int64_t>(pixel[channel]) * kernel.weights[tap];
                    }
                }
                for (int channel = 0; channel < 3; ++channel) {
                    destination[x * 3 + channel] = rounded_pixel(sum[channel]);
                }
            }
        }
    });
    return output;
}

} // namespace vision_deploy
