/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef DINOV2_ENCODER_H
#define DINOV2_ENCODER_H

#include <memory>
#include <string>
#include <vector>

#include "vision_model_base.h"

namespace YAML {
class Node;
}

namespace vision_deploy {

class DINOv2Encoder final : public vision_core::BaseModel {
public:
    DINOv2Encoder(const std::string& model_path, int num_threads = 8, bool lazy_load = false,
        const std::string& provider = "SpaceMITExecutionProvider");

    void load_model() override;
    std::vector<vision_core::InferIntent> supported_intents() const override;
    static std::unique_ptr<vision_core::BaseModel> create(const YAML::Node& config, bool lazy_load);

protected:
    vision_core::InferResponse RunImpl(const vision_core::InferRequest& request) override;

private:
    cv::Mat preprocess(const cv::Mat& image, vision_operators::ImagePreprocessGeometry& geometry) const;

    int num_threads_;
    std::string provider_;
    size_t cls_index_ = 0;
};

} // namespace vision_deploy

#endif // DINOV2_ENCODER_H
