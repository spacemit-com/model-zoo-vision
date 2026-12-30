/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "operators/image_preprocess/cpu_image_preprocessor.h"
#include "vision_model_base.h"
#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {
namespace {

constexpr int kInputSize = 640;
constexpr int kCandidates = 8525;
constexpr int kScoreChannels = 91;
constexpr int kTopKPerLevel = 1000;
constexpr int kMaxDetections = 100;
constexpr float kDefaultConf = 0.2F;
constexpr float kDefaultIou = 0.6F;
constexpr std::array<int, 5> kLevelSizes{6400, 1600, 400, 100, 25};
static_assert(kLevelSizes[0] + kLevelSizes[1] + kLevelSizes[2] + kLevelSizes[3] + kLevelSizes[4] == kCandidates);
constexpr std::array<int64_t, 4> kInputShape{1, 3, kInputSize, kInputSize};
constexpr std::array<int64_t, 3> kBoxesShape{1, kCandidates, 4};
constexpr std::array<int64_t, 3> kScoresShape{1, kCandidates, kScoreChannels};

// Map the compact COCO label order to the export's sparse category IDs.
constexpr std::array<int, 80> kCategoryIds{
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
    37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73,
    74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
};

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

vision_operators::ImagePreprocessSpec preprocess_spec() {
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = kInputSize;
    spec.output_height = kInputSize;
    spec.resize_mode = vision_operators::PreprocessResizeMode::kFitTopLeft;
    spec.resize_rounding = vision_operators::PreprocessResizeRounding::kTruncate;
    spec.output_rgb = true;
    spec.mean = {0.485F * 255, 0.456F * 255, 0.406F * 255};
    spec.scale = {1 / (0.229F * 255), 1 / (0.224F * 255), 1 / (0.225F * 255)};
    spec.padding = spec.mean;  // Zero in normalized RGB, matching Torchvision padding.
    return spec;
}

template <typename TensorInfo, size_t Rank>
bool matches_float_tensor(const TensorInfo& info, const std::array<int64_t, Rank>& expected) {
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return false;
    const auto shape = info.GetShape();
    return std::equal(shape.begin(), shape.end(), expected.begin(), expected.end());
}

struct Candidate {
    int row;
    int label;
    float score;
};

float continuous_iou(const vision::BoundingBox& a, const vision::BoundingBox& b) {
    const float width = std::max(0.0F, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float height = std::max(0.0F, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float intersection = width * height;
    const float union_area = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
    return union_area > 0.0F ? intersection / union_area : 0.0F;
}

std::vector<vision::Detection> decode(const float* boxes, const float* scores,
    const vision_operators::ImagePreprocessGeometry& geometry, float conf, float iou, int max_det) {
    geometry.validate();
    std::vector<vision::Detection> detections;
    std::vector<Candidate> level;
    level.reserve(kTopKPerLevel);
    const float width = static_cast<float>(geometry.original_width);
    const float height = static_cast<float>(geometry.original_height);
    int row = 0;
    for (const int count : kLevelSizes) {
        level.clear();
        for (const int end = row + count; row < end; ++row) {
            const float* row_scores = scores + row * kScoreChannels;
            for (size_t label = 0; label < kCategoryIds.size(); ++label) {
                const float score = row_scores[kCategoryIds[label]];
                if (score > conf && std::isfinite(score)) {
                    level.push_back({row, static_cast<int>(label), score});
                }
            }
        }
        if (level.size() > kTopKPerLevel) {
            std::nth_element(level.begin(), level.begin() + kTopKPerLevel, level.end(),
                [](const Candidate& a, const Candidate& b) {
                    if (a.score != b.score) return a.score > b.score;
                    if (a.row != b.row) return a.row < b.row;
                    return a.label < b.label;
                });
            level.resize(kTopKPerLevel);
        }
        for (const auto& candidate : level) {
            const float* box = boxes + candidate.row * 4;
            if (!std::all_of(box, box + 4, [](float v) { return std::isfinite(v); })) continue;
            const float x1 = std::clamp(geometry.restore_x(box[0]), 0.0F, width);
            const float y1 = std::clamp(geometry.restore_y(box[1]), 0.0F, height);
            const float x2 = std::clamp(geometry.restore_x(box[2]), 0.0F, width);
            const float y2 = std::clamp(geometry.restore_y(box[3]), 0.0F, height);
            if (x2 <= x1 || y2 <= y1) continue;
            vision::Detection detection;
            detection.bbox = {x1, y1, x2, y2};
            detection.label = candidate.label;
            detection.score = candidate.score;
            detections.emplace_back(detection);
        }
    }
    // FCOS uses continuous xyxy areas, unlike the shared inclusive-pixel NMS.
    std::stable_sort(detections.begin(), detections.end(),
        [](const auto& a, const auto& b) { return a.score > b.score; });
    const size_t limit = static_cast<size_t>(max_det);
    std::vector<vision::Detection> kept;
    kept.reserve(std::min(limit, detections.size()));
    std::array<std::vector<size_t>, kCategoryIds.size()> kept_by_label;
    for (const auto& detection : detections) {
        auto& same_label = kept_by_label[detection.label];
        const bool suppressed = std::any_of(same_label.begin(), same_label.end(), [&](size_t index) {
            return continuous_iou(kept[index].bbox, detection.bbox) > iou;
        });
        if (suppressed) continue;
        same_label.push_back(kept.size());
        kept.push_back(detection);
        if (kept.size() == limit) break;
    }
    return kept;
}

class FCOSDetector final : public vision_core::BaseModel {
public:
    FCOSDetector(const std::string& path, int threads, bool lazy_load, std::string provider, float conf, float iou)
        : BaseModel(path, lazy_load), threads_(threads), provider_(std::move(provider)),
        conf_(vision_core::resolve_probability_threshold(conf, kDefaultConf, "conf_threshold")),
        iou_(vision_core::resolve_probability_threshold(iou, kDefaultIou, "iou_threshold")) {
        if (!lazy_load) {
            load_model();
        }
    }

    static std::unique_ptr<vision_core::BaseModel> create(const YAML::Node& config, bool lazy_load) {
        namespace yaml = vision_core::yaml_utils;
        yaml::validateModelParams(config, {"conf_threshold", "iou_threshold"});
        const auto params = config["default_params"];
        return std::make_unique<FCOSDetector>(yaml::getString(config, "model_path"),
            yaml::getInt(params, "num_threads", 8), lazy_load, yaml::getProvider(config),
            yaml::getFloat(params, "conf_threshold", kDefaultConf), yaml::getFloat(params, "iou_threshold", kDefaultIou));
    }

    void load_model() override {
        if (model_loaded_) return;
        init_session(threads_, provider_);
        const auto input = session_->GetInputTypeInfo(0);
        if (session_->GetInputCount() != 1 || input.GetONNXType() != ONNX_TYPE_TENSOR ||
            !matches_float_tensor(input.GetTensorTypeAndShapeInfo(), kInputShape)) {
            throw std::runtime_error("FCOS requires one float32 [1,3,640,640] input");
        }
        if (session_->GetOutputCount() != 2) {
            throw std::runtime_error("FCOS requires exactly two outputs (boxes and scores)");
        }
        boxes_index_ = scores_index_ = 2;
        for (size_t i = 0; i < 2; ++i) {
            const auto output = session_->GetOutputTypeInfo(i);
            if (output.GetONNXType() != ONNX_TYPE_TENSOR) continue;
            const auto info = output.GetTensorTypeAndShapeInfo();
            if (matches_float_tensor(info, kBoxesShape)) {
                boxes_index_ = i;
            } else if (matches_float_tensor(info, kScoresShape)) {
                scores_index_ = i;
            }
        }
        if (boxes_index_ >= 2 || scores_index_ >= 2) {
            throw std::runtime_error("FCOS requires float32 boxes [1,8525,4] and scores [1,8525,91]");
        }
        model_loaded_ = true;
    }

    std::vector<vision_core::InferIntent> supported_intents() const override {
        return {vision_core::InferIntent::kDetect};
    }

    std::vector<vision_core::ModelCapability> get_capabilities() const override {
        return {vision_core::ModelCapability::kDraw};
    }

protected:
    vision_core::InferResponse RunImpl(const vision_core::InferRequest& request) override {
        const auto& input = std::get<vision_core::ImageInput>(request.input);
        if (input.image.empty() || input.image.dims != 2 || input.image.type() != CV_8UC3 ||
            input.format != vision_core::ImagePixelFormat::kBgr8) {
            return {{}, false, "FCOS expects a nonempty BGR8 image", vision_core::InferErrorCode::kInvalidArgument};
        }
        const auto& params = request.params;
        const float conf = vision_core::resolve_probability_threshold(params.conf_threshold, conf_, "conf_threshold");
        const float iou = vision_core::resolve_probability_threshold(params.iou_threshold, iou_, "iou_threshold");
        reset_runtime_profile();
        if (params.max_det == 0) return {};
        const int max_det = params.max_det < 0 ? kMaxDetections : params.max_det;
        ensure_model_loaded();

        const auto start = Clock::now();
        const auto spec = preprocess_spec();
        auto prepared = prepare_image(input, spec,
            [&spec](const cv::Mat& bgr, vision_operators::ImagePreprocessGeometry& geometry) {
                return vision_operators::preprocess_bgr_to_nchw(bgr, spec, &geometry);
            });
        const auto model_start = Clock::now();
        const auto outputs = run_session(prepared.tensor());
        const auto post_start = Clock::now();
        prepared.complete();
        const auto& boxes = outputs.at(boxes_index_);
        const auto& scores = outputs.at(scores_index_);
        if (!boxes.IsTensor() || !scores.IsTensor() ||
            !matches_float_tensor(boxes.GetTensorTypeAndShapeInfo(), kBoxesShape) ||
            !matches_float_tensor(scores.GetTensorTypeAndShapeInfo(), kScoresShape)) {
            throw std::runtime_error("FCOS runtime output does not match the boxes and scores contract");
        }
        auto detections = decode(boxes.GetTensorData<float>(), scores.GetTensorData<float>(),
            prepared.geometry(), conf, iou, max_det);
        const auto end = Clock::now();
        set_runtime_preprocess_ms(elapsed_ms(start, model_start));
        set_runtime_model_infer_ms(elapsed_ms(model_start, post_start));
        set_runtime_postprocess_ms(elapsed_ms(post_start, end));
        set_runtime_total_ms(elapsed_ms(start, end));
        return vision_core::make_infer_response(std::move(detections));
    }

private:
    int threads_;
    std::string provider_;
    float conf_;
    float iou_;
    size_t boxes_index_ = 2;
    size_t scores_index_ = 2;
};

static vision_core::ModelRegistrar<FCOSDetector> registrar("FCOSDetector");

}  // namespace
}  // namespace vision_deploy
