/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef YOLO_OBB_DETECTOR_H
#define YOLO_OBB_DETECTOR_H

#include "vision_model_base.h"

namespace YAML {
class Node;
}

namespace vision_deploy {

class YOLOOBBDetector final : public vision_core::BaseModel {
public:
    YOLOOBBDetector(
        const std::string& path, float conf, float iou, int threads, bool lazy_load, const std::string& provider);
    static std::unique_ptr<vision_core::BaseModel> create(const YAML::Node& config, bool lazy_load);
    void load_model() override;
    std::vector<vision_core::InferIntent> supported_intents() const override;
    std::vector<vision_core::ModelCapability> get_capabilities() const override;

protected:
    vision_core::InferResponse RunImpl(const vision_core::InferRequest& request) override;

private:
    float conf_threshold_;
    float iou_threshold_;
    int threads_;
    std::string provider_;
};

} // namespace vision_deploy

#endif // YOLO_OBB_DETECTOR_H
