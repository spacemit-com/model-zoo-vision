/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef DEEPLABV3_SEGMENTOR_H
#define DEEPLABV3_SEGMENTOR_H

#include <cstddef>

#include <opencv2/core.hpp>

namespace vision_deploy {

// Channel-major probabilities. Ties select the lowest class id.
cv::Mat decode_deeplabv3_labels(const float* probabilities, size_t count,
    int classes, int height, int width, const cv::Size& original_size);

}  // namespace vision_deploy

#endif  // DEEPLABV3_SEGMENTOR_H
