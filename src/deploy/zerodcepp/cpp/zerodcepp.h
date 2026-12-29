/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZERODCEPP_H
#define ZERODCEPP_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "vision_model_base.h"

namespace YAML {
class Node;
}

namespace vision_deploy {

class ZeroDCEPP final : public vision_core::BaseModel {
public:
    ZeroDCEPP(const std::string& path, int threads, bool lazy_load, const std::string& provider);
    static std::unique_ptr<vision_core::BaseModel> create(const YAML::Node& config, bool lazy_load);
    void load_model() override;
    std::vector<vision_core::InferIntent> supported_intents() const override;

protected:
    vision_core::InferResponse RunImpl(const vision_core::InferRequest& request) override;

private:
    int threads_;
    std::string provider_;
    size_t enhanced_index_ = 0;
};

}  // namespace vision_deploy

#endif  // ZERODCEPP_H
