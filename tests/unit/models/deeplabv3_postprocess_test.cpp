/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "deploy/deeplabv3/cpp/deeplabv3_segmentor.h"

namespace {
int failures = 0;
void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}
template <typename Callback>
void rejects(Callback callback, const std::string& message) {
    try {
        callback();
        check(false, message);
    } catch (const std::invalid_argument&) {
    }
}
}  // namespace

int main() {
    using vision_deploy::decode_deeplabv3_labels;
    // Three channels, a 2x2 spatial map; last pixel ties classes 0 and 1.
    const std::vector<float> scores = {
        .8F, .1F, .1F, .5F,
        .1F, .8F, .1F, .5F,
        .1F, .1F, .8F, 0.F,
    };
    const auto labels =
        decode_deeplabv3_labels(scores.data(), scores.size(), 3, 2, 2, {2, 2});
    check(labels.type() == CV_8UC1, "uint8 labels");
    check(labels.at<uint8_t>(0, 0) == 0, "background retained in label map");
    check(labels.at<uint8_t>(0, 1) == 1, "channel-major class 1");
    check(labels.at<uint8_t>(1, 0) == 2, "channel-major class 2");
    check(labels.at<uint8_t>(1, 1) == 0, "ties select first class");
    for (const auto size : {cv::Size(8, 2), cv::Size(2, 8)}) {
        const auto restored = decode_deeplabv3_labels(
            scores.data(), scores.size(), 3, 2, 2, size);
        check(restored.size() == size, "non-square size restored");
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                check(restored.at<uint8_t>(y, x) == labels.at<uint8_t>(y * 2 / size.height, x * 2 / size.width),
                    "nearest resize after argmax, no padding/cropping");
            }
        }
    }
    rejects([&] { decode_deeplabv3_labels(nullptr, 12, 3, 2, 2, {2, 2}); }, "null data");
    rejects(
        [&] { decode_deeplabv3_labels(scores.data(), 11, 3, 2, 2, {2, 2}); },
        "truncated tensor");
    rejects(
        [&] { decode_deeplabv3_labels(scores.data(), 13, 3, 2, 2, {2, 2}); },
        "oversized tensor");
    rejects(
        [&] { decode_deeplabv3_labels(scores.data(), 12, 0, 2, 2, {2, 2}); },
        "zero classes");
    rejects(
        [&] { decode_deeplabv3_labels(scores.data(), 12, 3, -2, 2, {2, 2}); },
        "negative dimension");
    rejects(
        [&] { decode_deeplabv3_labels(scores.data(), 12, 3, 2, 2, {0, 2}); },
        "empty destination");
    auto invalid = scores;
    invalid[5] = std::numeric_limits<float>::quiet_NaN();
    try {
        decode_deeplabv3_labels(invalid.data(), invalid.size(), 3, 2, 2, {2, 2});
        check(false, "reject non-finite values");
    } catch (const std::runtime_error&) {
    }
    std::cout << "DeepLabV3 postprocess failures: " << failures << '\n';
    return failures ? 1 : 0;
}
