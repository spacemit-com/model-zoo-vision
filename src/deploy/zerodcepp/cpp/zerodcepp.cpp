/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "zerodcepp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <utility>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#include "operators/image_preprocess/cpu_image_preprocessor.h"
#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {
namespace {

constexpr int kWidth = 640;
constexpr int kHeight = 400;
constexpr size_t kPlane = kWidth * kHeight;
constexpr std::array<int64_t, 4> kShape{1, 3, kHeight, kWidth};
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point first, Clock::time_point last) {
    return std::chrono::duration<double, std::milli>(last - first).count();
}

template <typename TensorInfo>
bool is_image_tensor(const TensorInfo& info) {
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        return false;
    }
    const auto shape = info.GetShape();
    return shape.size() == kShape.size() && std::equal(shape.begin(), shape.end(), kShape.begin());
}

void validate_tensor(const Ort::TypeInfo& type, const char* name) {
    if (type.GetONNXType() != ONNX_TYPE_TENSOR || !is_image_tensor(type.GetTensorTypeAndShapeInfo())) {
        throw std::runtime_error(std::string("Zero-DCE++ requires float32 [1,3,400,640] for ") + name);
    }
}

vision_operators::ImagePreprocessSpec image_spec(const cv::Size& source_size) {
    using vision_operators::PreprocessInterpolation;
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = kWidth;
    spec.output_height = kHeight;
    spec.resize_mode = vision_operators::PreprocessResizeMode::kStretch;
    spec.interpolation = source_size.width > kWidth || source_size.height > kHeight
        ? PreprocessInterpolation::kArea : PreprocessInterpolation::kBilinear;
    spec.output_rgb = true;
    spec.scale = {1.0F / 255.0F, 1.0F / 255.0F, 1.0F / 255.0F};
    return spec;
}

#if defined(__riscv_vector)
vuint8m1_t to_bytes(const float* src, size_t vl) {
    auto values = __riscv_vle32_v_f32m4(src, vl);
    values = __riscv_vfmax_vf_f32m4(values, 0.0F, vl);
    values = __riscv_vfmin_vf_f32m4(values, 1.0F, vl);
    values = __riscv_vfmul_vf_f32m4(values, 255.0F, vl);
    const auto rounded = __riscv_vfncvt_xu_f_w_u16m2_rm(values, __RISCV_FRM_RNE, vl);
    return __riscv_vncvt_x_x_w_u8m1(rounded, vl);
}
#else
uint8_t to_byte(float value) {
    return cv::saturate_cast<uint8_t>(std::min(1.0F, std::max(0.0F, value)) * 255.0F);
}
#endif

std::shared_ptr<cv::Mat> decode_image(const Ort::Value& output) {
    if (!output.IsTensor() || !is_image_tensor(output.GetTensorTypeAndShapeInfo())) {
        throw std::runtime_error("Zero-DCE++ enhanced output does not match float32 [1,3,400,640]");
    }
    const float* red = output.GetTensorData<float>();
    const float* green = red + kPlane;
    const float* blue = green + kPlane;
    auto image = std::make_shared<cv::Mat>(kHeight, kWidth, CV_8UC3);
#if defined(__riscv_vector)
    auto* pixels = image->ptr<uint8_t>();
    for (size_t i = 0; i < kPlane;) {
        const size_t vl = __riscv_vsetvl_e32m4(kPlane - i);
        // Convert RGB planes directly into interleaved BGR, with no temporary image.
        uint8_t* dst = pixels + 3 * i;
        __riscv_vsse8_v_u8m1(dst, 3, to_bytes(blue + i, vl), vl);
        __riscv_vsse8_v_u8m1(dst + 1, 3, to_bytes(green + i, vl), vl);
        __riscv_vsse8_v_u8m1(dst + 2, 3, to_bytes(red + i, vl), vl);
        i += vl;
    }
#else
    cv::Vec3b* pixels = image->ptr<cv::Vec3b>();
    for (size_t i = 0; i < kPlane; ++i) {
        pixels[i] = cv::Vec3b(to_byte(blue[i]), to_byte(green[i]), to_byte(red[i]));
    }
#endif
    return image;
}

}  // namespace

ZeroDCEPP::ZeroDCEPP(const std::string& path, int threads, bool lazy_load, const std::string& provider)
    : BaseModel(path, lazy_load), threads_(threads), provider_(provider) {
    if (!lazy_load) {
        load_model();
    }
}

std::unique_ptr<vision_core::BaseModel> ZeroDCEPP::create(const YAML::Node& config, bool lazy_load) {
    namespace yaml = vision_core::yaml_utils;
    yaml::validateModelParams(config, {});
    return std::make_unique<ZeroDCEPP>(yaml::getString(config, "model_path"),
        yaml::getInt(config["default_params"], "num_threads", 8), lazy_load, yaml::getProvider(config));
}

void ZeroDCEPP::load_model() {
    if (model_loaded_) {
        return;
    }
    init_session(threads_, provider_);
    if (session_->GetInputCount() != 1) {
        throw std::runtime_error("Zero-DCE++ requires one input tensor");
    }
    const auto enhanced = std::find(output_names_.begin(), output_names_.end(), "enhanced");
    if (enhanced == output_names_.end()) {
        throw std::runtime_error("Zero-DCE++ requires an output named enhanced");
    }
    enhanced_index_ = static_cast<size_t>(std::distance(output_names_.begin(), enhanced));
    validate_tensor(session_->GetInputTypeInfo(0), "input");
    validate_tensor(session_->GetOutputTypeInfo(enhanced_index_), "enhanced output");
    model_loaded_ = true;
}

std::vector<vision_core::InferIntent> ZeroDCEPP::supported_intents() const {
    return {vision_core::InferIntent::kEnhanceImage};
}

vision_core::InferResponse ZeroDCEPP::RunImpl(const vision_core::InferRequest& request) {
    const auto& input = std::get<vision_core::ImageInput>(request.input);
    if (input.image.empty() || input.image.dims != 2 || input.image.type() != CV_8UC3 ||
        input.format != vision_core::ImagePixelFormat::kBgr8) {
        return {{}, false, "Zero-DCE++ expects a nonempty BGR8 image", vision_core::InferErrorCode::kInvalidArgument};
    }

    ensure_model_loaded();
    reset_runtime_profile();
    const auto start = Clock::now();
    const auto spec = image_spec(input.image.size());
    auto prepared = prepare_image(input, spec,
        [&spec](const cv::Mat& image, vision_operators::ImagePreprocessGeometry& geometry) {
            return vision_operators::preprocess_bgr_to_nchw(image, spec, &geometry);
        });
    const cv::Mat& blob = prepared.tensor();
    auto tensor = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float*>(blob.ptr<float>()),
        blob.total(), kShape.data(), kShape.size());
    const auto infer_start = Clock::now();
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_node_names_.data(), &tensor, 1,
        output_node_names_.data() + enhanced_index_, 1);
    const auto post_start = Clock::now();
    prepared.complete();
    auto image = decode_image(outputs.front());
    const auto end = Clock::now();
    set_runtime_preprocess_ms(elapsed_ms(start, infer_start));
    set_runtime_model_infer_ms(elapsed_ms(infer_start, post_start));
    set_runtime_postprocess_ms(elapsed_ms(post_start, end));
    set_runtime_total_ms(elapsed_ms(start, end));

    vision_core::InferResponse response;
    response.results.emplace_back(vision::ImageEnhancement{std::move(image)});
    return response;
}

static vision_core::ModelRegistrar<ZeroDCEPP> registrar("ZeroDCEPP");

}  // namespace vision_deploy
