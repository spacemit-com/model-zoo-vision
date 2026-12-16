/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "yolo_obb_detector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {
namespace {

constexpr int kSize = 640;
constexpr int kClasses = 15;
constexpr int kChannels = 4 + kClasses + 1;
constexpr int kAnchors = 8400;
constexpr int kDefaultMaxDet = 300;
constexpr float kDefaultConf = 0.25F;
constexpr float kDefaultIou = 0.45F;
constexpr double kProbIoUEpsilon = 1e-7;
using Clock = std::chrono::steady_clock;

struct Candidate {
    cv::Point2f center;
    cv::Point2f half_width;
    cv::Point2f half_height;
    double cov_xx;
    double cov_yy;
    double cov_xy;
    double cov_det_root;
    float score;
    int label;
};

double elapsed_ms(Clock::time_point first, Clock::time_point last) {
    return std::chrono::duration<double, std::milli>(last - first).count();
}

vision_operators::ImagePreprocessSpec preprocess_spec() {
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = kSize;
    spec.output_height = kSize;
    spec.resize_mode = vision_operators::PreprocessResizeMode::kLetterbox;
    spec.padding = {114.0F, 114.0F, 114.0F};
    spec.scale = {1.0F / 255.0F, 1.0F / 255.0F, 1.0F / 255.0F};
    return spec;
}

// Compare Gaussian overlap in Bhattacharyya distance space. The IoU-to-distance
// conversion is monotone, so exp/sqrt need not run for each candidate pair.
bool suppresses(const Candidate& a, const Candidate& b, double limit, double translation_limit) {
    const double xx = a.cov_xx + b.cov_xx;
    const double yy = a.cov_yy + b.cov_yy;
    const double xy = a.cov_xy + b.cov_xy;
    const double det = std::max(0.0, xx * yy - xy * xy);
    const double dx = static_cast<double>(a.center.x) - b.center.x;
    const double dy = static_cast<double>(a.center.y) - b.center.y;
    const double translation = (yy * dx * dx + xx * dy * dy - 2 * xy * dx * dy) / (4 * (det + kProbIoUEpsilon));
    if (translation >= translation_limit) {
        return false;
    }
    const double shape = 0.5 * std::log(det / (4 * a.cov_det_root * b.cov_det_root + kProbIoUEpsilon) + kProbIoUEpsilon);
    return translation + shape < limit;
}

std::vector<vision::OrientedDetection> decode(
    const float* data, const vision_operators::ImagePreprocessGeometry& geometry, float conf, float iou, int max_det) {
    geometry.validate();
    if (max_det == 0) {
        return {};
    }
    std::vector<Candidate> candidates;
    for (int anchor = 0; anchor < kAnchors; ++anchor) {
        float score = conf;
        int label = -1;
        for (int cls = 0; cls < kClasses; ++cls) {
            const float value = data[(4 + cls) * kAnchors + anchor];
            if (value > score && std::isfinite(value)) {
                score = value;
                label = cls;
            }
        }
        if (label < 0) {
            continue;
        }
        const float x = data[anchor];
        const float y = data[kAnchors + anchor];
        const float w = data[2 * kAnchors + anchor];
        const float h = data[3 * kAnchors + anchor];
        const float angle = data[(kChannels - 1) * kAnchors + anchor];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || !std::isfinite(h) || !std::isfinite(angle) ||
            w <= 0 || h <= 0) {
            continue;
        }
        // Both exported heads already provide the angle in radians.
        const double c = std::cos(static_cast<double>(angle));
        const double s = std::sin(static_cast<double>(angle));
        const double vw = static_cast<double>(w) * w / 12;
        const double vh = static_cast<double>(h) * h / 12;
        candidates.push_back({{x, y}, {static_cast<float>(w * c / 2), static_cast<float>(w * s / 2)},
            {static_cast<float>(-h * s / 2), static_cast<float>(h * c / 2)}, vw * c * c + vh * s * s,
            vw * s * s + vh * c * c, (vw - vh) * c * s, static_cast<double>(w) * h / 12, score, label});
    }
    std::stable_sort(
        candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });

    std::vector<vision::OrientedDetection> results;
    results.reserve(std::min(static_cast<size_t>(max_det), candidates.size()));
    const double hellinger_limit = 1.0 - iou;
    const double limit = -std::log1p(kProbIoUEpsilon - hellinger_limit * hellinger_limit);
    // The nonnegative determinant bounds the shape term below by log(eps)/2.
    const double translation_limit = limit - 0.5 * std::log(kProbIoUEpsilon);
    for (auto candidate = candidates.begin(); candidate != candidates.end(); ++candidate) {
        // Fast-NMS considers all earlier same-class candidates, even suppressed ones.
        if (limit > kProbIoUEpsilon && std::any_of(candidates.begin(), candidate, [&](const Candidate& higher) {
                return higher.label == candidate->label && suppresses(higher, *candidate, limit, translation_limit);
            })) {
            continue;
        }
        const auto& c = candidate->center;
        const auto& u = candidate->half_width;
        const auto& v = candidate->half_height;
        vision::OrientedDetection result;
        result.label = candidate->label;
        result.score = candidate->score;
        result.corners = {c + u + v, c - u + v, c - u - v, c + u - v};
        for (auto& p : result.corners) {
            p = {geometry.restore_x(p.x), geometry.restore_y(p.y)};
        }
        const auto& first = result.corners.front();
        result.bbox = {first.x, first.y, first.x, first.y};
        for (const auto& p : result.corners) {
            result.bbox.x1 = std::min(result.bbox.x1, p.x);
            result.bbox.y1 = std::min(result.bbox.y1, p.y);
            result.bbox.x2 = std::max(result.bbox.x2, p.x);
            result.bbox.y2 = std::max(result.bbox.y2, p.y);
        }
        results.push_back(result);
        if (results.size() == static_cast<size_t>(max_det)) {
            break;
        }
    }
    return results;
}

void validate_tensor(const Ort::TypeInfo& type, const std::vector<int64_t>& shape, const char* description) {
    if (type.GetONNXType() == ONNX_TYPE_TENSOR) {
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && tensor.GetShape() == shape) {
            return;
        }
    }
    throw std::runtime_error(std::string("YOLO OBB requires ") + description);
}

} // namespace

YOLOOBBDetector::YOLOOBBDetector(
    const std::string& path, float conf, float iou, int threads, bool lazy_load, const std::string& provider)
    : BaseModel(path, lazy_load),
        conf_threshold_(vision_core::resolve_probability_threshold(conf, kDefaultConf, "conf_threshold")),
        iou_threshold_(vision_core::resolve_probability_threshold(iou, kDefaultIou, "iou_threshold")),
        threads_(threads), provider_(provider) {
    enable_accelerated_image_preprocess();
    if (!lazy_load) {
        load_model();
    }
}

std::unique_ptr<vision_core::BaseModel> YOLOOBBDetector::create(const YAML::Node& config, bool lazy_load) {
    namespace yaml = vision_core::yaml_utils;
    yaml::validateModelParams(config, {"conf_threshold", "iou_threshold"});
    const auto params = config["default_params"];
    return std::make_unique<YOLOOBBDetector>(yaml::getString(config, "model_path"),
        yaml::getFloat(params, "conf_threshold", kDefaultConf), yaml::getFloat(params, "iou_threshold", kDefaultIou),
        yaml::getInt(params, "num_threads", 8), lazy_load, yaml::getProvider(config));
}

void YOLOOBBDetector::load_model() {
    if (model_loaded_) {
        return;
    }
    init_session(threads_, provider_);
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
        throw std::runtime_error("YOLO OBB requires exactly one input and one output");
    }
    validate_tensor(session_->GetInputTypeInfo(0), {1, 3, kSize, kSize}, "a float32 [1,3,640,640] input");
    validate_tensor(session_->GetOutputTypeInfo(0), {1, kChannels, kAnchors}, "a float32 [1,20,8400] output");
    model_loaded_ = true;
}

std::vector<vision_core::InferIntent> YOLOOBBDetector::supported_intents() const {
    return {vision_core::InferIntent::kDetect};
}

std::vector<vision_core::ModelCapability> YOLOOBBDetector::get_capabilities() const {
    return {vision_core::ModelCapability::kDraw};
}

vision_core::InferResponse YOLOOBBDetector::RunImpl(const vision_core::InferRequest& request) {
    const auto& input = std::get<vision_core::ImageInput>(request.input);
    const bool bgr = input.format == vision_core::ImagePixelFormat::kBgr8 && input.image.type() == CV_8UC3;
    const bool nv12 = input.format == vision_core::ImagePixelFormat::kNv12 && input.image.type() == CV_8UC1 &&
        input.image.cols % 2 == 0 && input.image.rows % 3 == 0;
    if (input.image.empty() || input.image.dims != 2 || (!bgr && !nv12)) {
        return {{}, false, "YOLO OBB expects a nonempty BGR8 or valid NV12 image",
            vision_core::InferErrorCode::kInvalidArgument};
    }
    for (const float value : {request.params.conf_threshold, request.params.iou_threshold}) {
        if (!std::isfinite(value) || value > 1.0F) {
            return {{}, false, "YOLO OBB thresholds must be finite and <= 1",
                vision_core::InferErrorCode::kInvalidArgument};
        }
    }
    const float conf =
        vision_core::resolve_probability_threshold(request.params.conf_threshold, conf_threshold_, "conf_threshold");
    const float iou =
        vision_core::resolve_probability_threshold(request.params.iou_threshold, iou_threshold_, "iou_threshold");
    const int max_det = request.params.max_det < 0 ? kDefaultMaxDet : request.params.max_det;
    ensure_model_loaded();
    reset_runtime_profile();
    const auto start = Clock::now();
    const auto spec = preprocess_spec();
    auto prepared =
        prepare_image(input, spec, [&spec](const cv::Mat& image, vision_operators::ImagePreprocessGeometry& geometry) {
            return vision_operators::preprocess_bgr_to_nchw(image, spec, &geometry);
        });
    const auto infer_start = Clock::now();
    set_runtime_preprocess_ms(elapsed_ms(start, infer_start));
    auto output = run_session(prepared.tensor());
    const auto post_start = Clock::now();
    prepared.complete();
    auto results = decode(output.front().GetTensorData<float>(), prepared.geometry(), conf, iou, max_det);
    const auto end = Clock::now();
    set_runtime_model_infer_ms(elapsed_ms(infer_start, post_start));
    set_runtime_postprocess_ms(elapsed_ms(post_start, end));
    set_runtime_total_ms(elapsed_ms(start, end));
    return vision_core::make_infer_response(std::move(results));
}

static vision_core::ModelRegistrar<YOLOOBBDetector> registrar("YOLOOBBDetector");

} // namespace vision_deploy
