/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "dinov2_encoder.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <variant>

#include "dinov2_image_preprocess.h"
#include "embedding_utils.h"
#include "operators/image_preprocess/cpu_image_preprocessor.h"
#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {
namespace {

constexpr int kInputSize = 224;
constexpr int kResizeShortSide = 256;
constexpr int kEmbeddingSize = 384;

// Bicubic resize and center crop happen in the CPU callback. The common
// packer handles RGB conversion, ImageNet normalization and NCHW layout.
vision_operators::ImagePreprocessSpec packing_spec() {
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = kInputSize;
    spec.output_height = kInputSize;
    spec.output_rgb = true;
    spec.mean = {0.485F * 255.F, 0.456F * 255.F, 0.406F * 255.F};
    spec.scale = {1.F / (0.229F * 255.F), 1.F / (0.224F * 255.F), 1.F / (0.225F * 255.F)};
    return spec;
}

// torchvision CenterCrop uses round-to-even, including odd size differences.
int center_offset(int length) {
    const int difference = length - kInputSize;
    const int offset = difference / 2;
    return offset + (difference % 2 != 0 && offset % 2 != 0 ? 1 : 0);
}

vision_core::InferResponse invalid_input(const char* message) {
    vision_core::InferResponse response;
    response.ok = false;
    response.error_code = vision_core::InferErrorCode::kInvalidArgument;
    response.error_message = message;
    return response;
}

double elapsed_ms(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

std::unique_ptr<vision_core::BaseModel> DINOv2Encoder::create(const YAML::Node& config, bool lazy_load) {
    vision_core::yaml_utils::validateModelParams(config, {});
    const auto path = vision_core::yaml_utils::getString(config, "model_path");
    if (path.empty()) {
        throw std::invalid_argument("model_path not found in config for DINOv2Encoder");
    }
    return std::make_unique<DINOv2Encoder>(path,
        vision_core::yaml_utils::getInt(config["default_params"], "num_threads", 8), lazy_load,
        vision_core::yaml_utils::getProvider(config));
}

DINOv2Encoder::DINOv2Encoder(
    const std::string& model_path, int num_threads, bool lazy_load, const std::string& provider)
    : BaseModel(model_path, lazy_load), num_threads_(num_threads), provider_(provider) {
    if (!lazy_load) {
        load_model();
    }
}

void DINOv2Encoder::load_model() {
    if (model_loaded_) {
        return;
    }
    init_session(num_threads_, provider_);
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 2 ||
        input_shape_ != std::vector<int64_t>{1, 3, kInputSize, kInputSize} ||
        session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("DINOv2Encoder expects one float32 [1,3,224,224] input and CLS/patch outputs");
    }
    bool found_cls = false;
    bool found_patches = false;
    for (size_t i = 0; i < session_->GetOutputCount(); ++i) {
        const auto type = session_->GetOutputTypeInfo(i);
        const auto info = type.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("DINOv2Encoder expects float32 outputs");
        }
        const auto shape = info.GetShape();
        if (shape == std::vector<int64_t>{1, kEmbeddingSize}) {
            cls_index_ = i;
            found_cls = true;
        } else if (shape == std::vector<int64_t>{1, 256, kEmbeddingSize}) {
            found_patches = true;
        }
    }
    if (!found_cls || !found_patches) {
        throw std::runtime_error("DINOv2Encoder expects CLS [1,384] and patch [1,256,384] outputs");
    }
    model_loaded_ = true;
}

cv::Mat DINOv2Encoder::preprocess(const cv::Mat& image, vision_operators::ImagePreprocessGeometry& geometry) const {
    if (image.empty() || image.dims != 2 || image.type() != CV_8UC3) {
        throw std::invalid_argument("DINOv2Encoder expects a nonempty CV_8UC3 BGR image");
    }
    const int short_side = std::min(image.cols, image.rows);
    const int64_t width = static_cast<int64_t>(image.cols) * kResizeShortSide / short_side;
    const int64_t height = static_cast<int64_t>(image.rows) * kResizeShortSide / short_side;
    if (width > std::numeric_limits<int>::max() || height > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("DINOv2Encoder image aspect ratio is too large");
    }
    const cv::Size resized(static_cast<int>(width), static_cast<int>(height));
    const int x = center_offset(resized.width);
    const int y = center_offset(resized.height);
    const auto crop = dinov2_bicubic_crop(image, resized, cv::Rect(x, y, kInputSize, kInputSize));
    auto tensor = vision_operators::preprocess_bgr_to_nchw(crop, packing_spec(), &geometry);
    geometry.original_width = image.cols;
    geometry.original_height = image.rows;
    geometry.src_x = static_cast<float>(x) * image.cols / resized.width;
    geometry.src_y = static_cast<float>(y) * image.rows / resized.height;
    geometry.src_width = static_cast<float>(kInputSize) * image.cols / resized.width;
    geometry.src_height = static_cast<float>(kInputSize) * image.rows / resized.height;
    return tensor;
}

std::vector<vision_core::InferIntent> DINOv2Encoder::supported_intents() const {
    return {vision_core::InferIntent::kEmbed};
}

vision_core::InferResponse DINOv2Encoder::RunImpl(const vision_core::InferRequest& request) {
    reset_runtime_profile();
    const auto& input = std::get<vision_core::ImageInput>(request.input);
    if (input.image.empty() || input.image.dims != 2) {
        return invalid_input("DINOv2Encoder expects a nonempty two-dimensional image");
    }
    if (input.format == vision_core::ImagePixelFormat::kBgr8) {
        if (input.image.type() != CV_8UC3) {
            return invalid_input("DINOv2Encoder BGR input must have type CV_8UC3");
        }
    } else if (input.format == vision_core::ImagePixelFormat::kNv12) {
        if (input.image.type() != CV_8UC1 || input.image.cols % 2 != 0 || input.image.rows % 3 != 0) {
            return invalid_input("DINOv2Encoder NV12 input must have even width and valid Y/UV planes");
        }
    } else {
        return invalid_input("DINOv2Encoder received an unsupported image format");
    }
    ensure_model_loaded();
    const auto start = std::chrono::steady_clock::now();
    auto prepared = prepare_image(
        input, packing_spec(), [this](const cv::Mat& bgr, vision_operators::ImagePreprocessGeometry& geometry) {
            return preprocess(bgr, geometry);
        });
    set_runtime_preprocess_ms(elapsed_ms(start));
    const auto infer_start = std::chrono::steady_clock::now();
    auto outputs = run_session(prepared.tensor());
    set_runtime_model_infer_ms(elapsed_ms(infer_start));
    const auto post_start = std::chrono::steady_clock::now();
    vision_common::EmbeddingResult embedding;
    embedding.embedding = vision_common::normalize_embedding(read_output_vector(outputs, cls_index_));
    embedding.score = 1.F;
    set_runtime_postprocess_ms(elapsed_ms(post_start));
    set_runtime_total_ms(elapsed_ms(start));
    vision_core::InferResponse response;
    response.results.emplace_back(std::move(embedding));
    return response;
}

static vision_core::ModelRegistrar<DINOv2Encoder> registrar("DINOv2Encoder");

} // namespace vision_deploy
