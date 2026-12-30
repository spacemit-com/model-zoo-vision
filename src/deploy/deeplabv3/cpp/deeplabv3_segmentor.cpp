/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "deeplabv3_segmentor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include "common/cpp/image_processing.h"
#include "operators/image_preprocess/cpu_image_preprocessor.h"
#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {

cv::Mat decode_deeplabv3_labels(const float* probabilities, size_t count,
    int classes, int height, int width, const cv::Size& original_size) {
    if (!probabilities || classes <= 0 || classes > 256 || height <= 0 ||
        width <= 0 || original_size.width <= 0 || original_size.height <= 0) {
        throw std::invalid_argument("DeepLabV3 invalid probability-map shape");
    }
    const size_t rows = static_cast<size_t>(height);
    const size_t channels = static_cast<size_t>(classes);
    const size_t pixels = count / channels;
    if (count % channels != 0 || pixels % rows != 0 || pixels / rows != static_cast<size_t>(width)) {
        throw std::invalid_argument("DeepLabV3 invalid probability-map shape");
    }
    cv::Mat labels(height, width, CV_8UC1, cv::Scalar(0));
    std::vector<float> best(pixels);
    for (int c = 0; c < classes; ++c) {
        const float* channel = probabilities + c * pixels;
        for (size_t i = 0; i < pixels; ++i) {
            const float value = channel[i];
            if (!std::isfinite(value)) {
                throw std::runtime_error("DeepLabV3 non-finite probability");
            }
            if (c == 0 || value > best[i]) {
                best[i] = value;
                labels.data[i] = static_cast<uint8_t>(c);
            }
        }
    }
    if (labels.size() == original_size) {
        return labels;
    }
    cv::Mat restored;
    cv::resize(labels, restored, original_size, 0, 0, cv::INTER_NEAREST);
    return restored;
}

namespace {

constexpr int kInputSize = 512;
constexpr int kClasses = 21;
constexpr std::array<int64_t, 4> kInputShape{1, 3, kInputSize, kInputSize};
constexpr std::array<int64_t, 4> kOutputShape{1, kClasses, kInputSize, kInputSize};

using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

vision_operators::ImagePreprocessSpec make_preprocess_spec() {
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = kInputSize;
    spec.output_height = kInputSize;
    spec.output_rgb = true;
    spec.mean = {127.5F, 127.5F, 127.5F};
    spec.scale = {1.0F / 127.5F, 1.0F / 127.5F, 1.0F / 127.5F};
    return spec;
}

template <typename TensorInfo>
bool matches_tensor(const TensorInfo& info, const std::array<int64_t, 4>& expected) {
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        return false;
    }
    const auto shape = info.GetShape();
    return std::equal(shape.begin(), shape.end(), expected.begin(), expected.end());
}

class DeepLabV3 final : public vision_core::BaseModel {
public:
    DeepLabV3(const std::string& path, int threads, bool lazy_load, std::string provider)
        : BaseModel(path, lazy_load), threads_(threads), provider_(std::move(provider)) {
        if (!lazy_load) {
            load_model();
        }
    }

    static std::unique_ptr<vision_core::BaseModel> create(const YAML::Node& config, bool lazy_load) {
        namespace yaml = vision_core::yaml_utils;
        yaml::validateModelParams(config, {});
        return std::make_unique<DeepLabV3>(
            yaml::getString(config, "model_path"),
            yaml::getInt(config["default_params"], "num_threads", 8),
            lazy_load, yaml::getProvider(config));
    }

    void load_model() override {
        if (model_loaded_) {
            return;
        }
        init_session(threads_, provider_);
        if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
            throw std::runtime_error("DeepLabV3 expects one input and one output");
        }
        const auto input_type = session_->GetInputTypeInfo(0);
        const auto output_type = session_->GetOutputTypeInfo(0);
        if (input_type.GetONNXType() != ONNX_TYPE_TENSOR ||
            !matches_tensor(input_type.GetTensorTypeAndShapeInfo(), kInputShape)) {
            throw std::runtime_error("DeepLabV3 input must be float32 [1,3,512,512]");
        }
        if (output_type.GetONNXType() != ONNX_TYPE_TENSOR ||
            !matches_tensor(output_type.GetTensorTypeAndShapeInfo(), kOutputShape)) {
            throw std::runtime_error("DeepLabV3 output must be float32 [1,21,512,512]");
        }
        model_loaded_ = true;
    }

    std::vector<vision_core::InferIntent> supported_intents() const override {
        return {vision_core::InferIntent::kSegment};
    }

    std::vector<vision_core::ModelCapability> get_capabilities() const override {
        return {vision_core::ModelCapability::kDraw};
    }

protected:
    vision_core::InferResponse RunImpl(const vision_core::InferRequest& request) override {
        const auto& input = std::get<vision_core::ImageInput>(request.input);
        if (input.image.empty() || input.image.dims != 2 || input.image.type() != CV_8UC3 ||
            input.format != vision_core::ImagePixelFormat::kBgr8) {
            return {{}, false, "DeepLabV3 expects a non-empty BGR8 image",
                vision_core::InferErrorCode::kInvalidArgument};
        }
        ensure_model_loaded();
        reset_runtime_profile();
        const auto begin = Clock::now();
        const auto spec = make_preprocess_spec();
        auto prepared = prepare_image(input, spec,
            [&spec](const cv::Mat& bgr, vision_operators::ImagePreprocessGeometry& geometry) {
                // Stretch the original image using the export's bicubic preprocessing.
                const cv::Size input_size(kInputSize, kInputSize);
                cv::Mat resized = bgr;
                if (bgr.size() != input_size) {
                    cv::resize(bgr, resized, input_size, 0, 0, cv::INTER_CUBIC);
                }
                geometry = vision_operators::make_image_preprocess_geometry(spec, bgr.cols, bgr.rows);
                return vision_operators::preprocess_bgr_to_nchw(resized, spec);
            });
        const auto pre_end = Clock::now();
        auto outputs = run_session(prepared.tensor());
        const auto infer_end = Clock::now();
        prepared.complete();
        if (outputs.size() != 1 || !outputs[0].IsTensor()) {
            throw std::runtime_error("DeepLabV3 returned an invalid output");
        }
        const auto info = outputs[0].GetTensorTypeAndShapeInfo();
        if (!matches_tensor(info, kOutputShape)) {
            throw std::runtime_error("DeepLabV3 runtime output contract changed");
        }
        const cv::Mat labels = decode_deeplabv3_labels(
            outputs[0].GetTensorData<float>(), info.GetElementCount(), kClasses,
            kInputSize, kInputSize, input.image.size());
        const auto present = vision_common::collect_present_u8_labels(labels);
        std::vector<vision::Segmentation> results;
        // VOC label 0 is background. Empty foreground is a valid prediction.
        for (int c = 1; c < kClasses; ++c) {
            if (!present[c]) {
                continue;
            }
            vision::Segmentation result;
            result.label = c;
            result.score = 1.0F;
            result.bbox = {-1.0F, -1.0F, -1.0F, -1.0F};
            result.mask = std::make_shared<cv::Mat>();
            cv::compare(labels, c, *result.mask, cv::CMP_EQ);
            results.emplace_back(std::move(result));
        }
        const auto end = Clock::now();
        set_runtime_preprocess_ms(milliseconds(begin, pre_end));
        set_runtime_model_infer_ms(milliseconds(pre_end, infer_end));
        set_runtime_postprocess_ms(milliseconds(infer_end, end));
        set_runtime_total_ms(milliseconds(begin, end));
        return vision_core::make_infer_response(std::move(results));
    }

private:
    int threads_;
    std::string provider_;
};

static vision_core::ModelRegistrar<DeepLabV3> registrar("DeepLabV3");

}  // namespace
}  // namespace vision_deploy
