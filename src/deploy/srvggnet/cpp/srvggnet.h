/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef SRVGGNET_H
#define SRVGGNET_H

#include <memory>
#include <string>
#include <vector>

#include "vision_model_base.h"

namespace YAML {
class Node;
}

namespace vision_deploy {

class SRVGGNet final : public vision_core::BaseModel {
public:
    SRVGGNet(const std::string& model_path, int threads, bool lazy_load, const std::string& provider);
    static std::unique_ptr<vision_core::BaseModel> create(const YAML::Node& config, bool lazy_load);
    void load_model() override;
    std::vector<vision_core::InferIntent> supported_intents() const override;

protected:
    vision_core::InferResponse RunImpl(const vision_core::InferRequest& request) override;

private:
    int threads_;
    std::string provider_;
    cv::Size ep_input_size_;
};

}  // namespace vision_deploy

#endif  // SRVGGNET_H
