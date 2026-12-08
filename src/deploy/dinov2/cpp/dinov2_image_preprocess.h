/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef DINOV2_IMAGE_PREPROCESS_H
#define DINOV2_IMAGE_PREPROCESS_H

#include <opencv2/core.hpp>

namespace vision_deploy {

// Pillow-compatible antialiased bicubic resize, evaluating only the crop.
// Resampling rounds/clamps to uint8 after each axis, as PIL RGB Resize does.
cv::Mat dinov2_bicubic_crop(const cv::Mat& bgr, cv::Size resized_size, cv::Rect crop);

} // namespace vision_deploy

#endif // DINOV2_IMAGE_PREPROCESS_H
