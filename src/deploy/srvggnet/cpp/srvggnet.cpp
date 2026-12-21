/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "srvggnet.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include "srvggnet_postprocess.h"
#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int kScale = 2;
constexpr auto kIntensityTable = [] {
    std::array<float, 256> table{};
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<float>(i) / 255.0F;
    }
    return table;
}();

double elapsed_ms(Clock::time_point first, Clock::time_point last) {
    return std::chrono::duration<double, std::milli>(last - first).count();
}

std::vector<int64_t> check_image_tensor(const Ort::TypeInfo& type, const char* direction) {
    if (type.GetONNXType() == ONNX_TYPE_TENSOR) {
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        auto shape = tensor.GetShape();
        if (tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
            shape.size() == 4 && shape[0] == 1 && shape[1] == 1 && shape[2] != 0 && shape[3] != 0) {
            return shape;
        }
    }
    throw std::runtime_error(std::string("SRVGGNet requires a float32 [1,1,H,W] ") + direction);
}

cv::Mat prepare_input(const cv::Mat& image) {
    cv::Mat tensor(image.rows, image.cols, CV_32FC1);
    for (int y = 0; y < image.rows; ++y) {
        const auto* src = image.ptr<cv::Vec3b>(y);
        auto* dst = tensor.ptr<float>(y);
        for (int x = 0; x < image.cols; ++x) {
            // The original pipeline selects channel 0, not weighted grayscale.
            dst[x] = kIntensityTable[src[x][0]];
        }
    }
    return tensor;
}

std::shared_ptr<cv::Mat> decode_image(const Ort::Value& output, int height, int width) {
    if (!output.IsTensor()) {
        throw std::runtime_error("SRVGGNet did not return an image tensor");
    }
    const auto info = output.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<int64_t>{1, 1, height, width}) {
        throw std::runtime_error("SRVGGNet output must be a float32 single-channel image at 2x the input size");
    }
    auto image = std::make_shared<cv::Mat>(height, width, CV_8UC1);
    detail::srvggnet_float_to_u8(output.GetTensorData<float>(), image->ptr<uint8_t>(), image->total());
    return image;
}

}  // namespace

SRVGGNet::SRVGGNet(const std::string& model_path, int threads, bool lazy_load, const std::string& provider)
    : BaseModel(model_path, lazy_load), threads_(threads), provider_(provider) {
    if (!lazy_load) {
        load_model();
    }
}

std::unique_ptr<vision_core::BaseModel> SRVGGNet::create(const YAML::Node& config, bool lazy_load) {
    namespace yaml = vision_core::yaml_utils;
    yaml::validateModelParams(config, {});
    return std::make_unique<SRVGGNet>(yaml::getString(config, "model_path"),
        yaml::getInt(config["default_params"], "num_threads", 8), lazy_load, yaml::getProvider(config));
}

void SRVGGNet::load_model() {
    if (model_loaded_) {
        return;
    }
    init_session(threads_, provider_);
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
        throw std::runtime_error("SRVGGNet requires one input and one output");
    }
    const auto input_shape = check_image_tensor(session_->GetInputTypeInfo(0), "input");
    const auto output_shape = check_image_tensor(session_->GetOutputTypeInfo(0), "output");
    for (size_t dim : {2U, 3U}) {
        if (input_shape[dim] > std::numeric_limits<int>::max() / kScale ||
            (input_shape[dim] > 0 && output_shape[dim] > 0 && output_shape[dim] != kScale * input_shape[dim])) {
            throw std::runtime_error("SRVGGNet must upscale height and width by 2");
        }
    }
    ep_input_size_ = {};
    model_loaded_ = true;
}

std::vector<vision_core::InferIntent> SRVGGNet::supported_intents() const {
    return {vision_core::InferIntent::kSuperResolution};
}

vision_core::InferResponse SRVGGNet::RunImpl(const vision_core::InferRequest& request) {
    const auto& input = std::get<vision_core::ImageInput>(request.input);
    const auto& image = input.image;
    constexpr int kMaxSide = std::numeric_limits<int>::max() / kScale;
    if (image.empty() || image.dims != 2 || input.format != vision_core::ImagePixelFormat::kBgr8 ||
        image.type() != CV_8UC3 || image.cols > kMaxSide || image.rows > kMaxSide) {
        return {{}, false, "SRVGGNet expects a nonempty BGR8 image with valid 2x output dimensions",
            vision_core::InferErrorCode::kInvalidArgument};
    }

    ensure_model_loaded();
    if ((input_shape_[2] > 0 && image.rows != input_shape_[2]) ||
        (input_shape_[3] > 0 && image.cols != input_shape_[3])) {
        return {{}, false, "SRVGGNet input image does not match the model's fixed size",
            vision_core::InferErrorCode::kInvalidArgument};
    }
    if (provider_ == "SpaceMITExecutionProvider") {
        // The EP specializes its kernels to the first input resolution in a session.
        if (!ep_input_size_.empty() && ep_input_size_ != image.size()) {
            release();
            ensure_model_loaded();
        }
        ep_input_size_ = image.size();
    }
    reset_runtime_profile();
    const auto start = Clock::now();
    cv::Mat tensor = prepare_input(image);
    const std::array<int64_t, 4> shape{1, 1, image.rows, image.cols};
    auto ort_tensor = Ort::Value::CreateTensor<float>(
        memory_info_, tensor.ptr<float>(), tensor.total(), shape.data(), shape.size());
    const auto infer_start = Clock::now();
    auto outputs = session_->Run(
        Ort::RunOptions{nullptr}, input_node_names_.data(), &ort_tensor, 1, output_node_names_.data(), 1);
    const auto post_start = Clock::now();
    auto upscaled = decode_image(outputs.front(), kScale * image.rows, kScale * image.cols);
    const auto end = Clock::now();
    set_runtime_preprocess_ms(elapsed_ms(start, infer_start));
    set_runtime_model_infer_ms(elapsed_ms(infer_start, post_start));
    set_runtime_postprocess_ms(elapsed_ms(post_start, end));
    set_runtime_total_ms(elapsed_ms(start, end));

    vision_core::InferResponse response;
    response.results.emplace_back(vision::SuperResolution{std::move(upscaled)});
    return response;
}

static vision_core::ModelRegistrar<SRVGGNet> registrar("SRVGGNet");

}  // namespace vision_deploy
