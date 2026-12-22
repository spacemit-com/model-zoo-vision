/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "benchmark_scenario.h"

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

namespace vision_benchmark {
namespace {

bool SetError(std::string *error, const std::string &message) {
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

std::string ConfigPath(VisionService *service, const std::string &key) {
    return service == nullptr ? std::string{}
                                : service->GetConfigPathValue(key);
}

bool LoadImage(const std::string &path, const char *label, cv::Mat *image,
                std::string *error) {
    if (path.empty()) {
        return SetError(error, std::string("no ") + label + " path configured");
    }
    *image = cv::imread(path);
    if (image->empty()) {
        return SetError(error,
                        std::string("could not read ") + label + ": " + path);
    }
    return true;
}

std::string PairDescription(const std::string &first,
                            const std::string &second) {
    return first + " | " + second;
}

class ImageScenario final : public BenchmarkScenario {
public:
    ImageScenario(std::string path, cv::Mat image,
                    std::vector<cv::Point2f> point_coords,
                    std::vector<int> point_labels, cv::Mat comparison)
        : path_(std::move(path)), image_(std::move(image)),
            point_coords_(std::move(point_coords)),
            point_labels_(std::move(point_labels)), comparison_(std::move(comparison)) {}

    const char *name() const override {
        return point_coords_.empty() ? "image" : "prompt_segmentation";
    }

    std::string input_description() const override { return path_; }

    const char *measured_scope() const override {
        return point_coords_.empty()
                    ? "one complete image Infer(); image decoding excluded"
                    : "prompted encoder+decoder Infer(); image decoding "
                    "excluded";
    }

    bool Initialize(VisionService *, std::string *) override { return true; }

    bool NextRequest(VisionServiceRequest *request,
                    std::string *error) override {
        if (request == nullptr) {
            return SetError(error, "request must not be null");
        }
        *request = VisionServiceRequest{};
        request->image = image_;
        request->point_coords = point_coords_;
        request->point_labels = point_labels_;
        return true;
    }

    const cv::Mat &draw_image() const override { return image_; }
    const cv::Mat *comparison_image() const override {
        return comparison_.empty() ? nullptr : &comparison_;
    }

private:
    std::string path_;
    cv::Mat image_;
    std::vector<cv::Point2f> point_coords_;
    std::vector<int> point_labels_;
    cv::Mat comparison_;
};

class TextScenario final : public BenchmarkScenario {
public:
    explicit TextScenario(std::string text) : text_(std::move(text)) {}

    const char *name() const override { return "text_encoding"; }
    std::string input_description() const override {
        return "text (" + std::to_string(text_.size()) + " bytes)";
    }
    const char *measured_scope() const override {
        return "one EncodeText() request including tokenization and embedding "
                "normalization";
    }

    bool Initialize(VisionService *, std::string *) override { return true; }

    bool NextRequest(VisionServiceRequest *request,
                    std::string *error) override {
        if (request == nullptr) {
            return SetError(error, "request must not be null");
        }
        *request = VisionServiceRequest{};
        return true;
    }

    VisionServiceStatus Infer(
        VisionService &service,
        const VisionServiceRequest &,
        VisionServiceResponse *response) override {
        response->results.clear();
        response->error_message.clear();
        vision::Embedding result;
        const auto status = service.EncodeText(text_, &result.embedding);
        response->ok = status == VISION_SERVICE_OK;
        if (response->ok) {
            response->results.emplace_back(std::move(result));
        }
        return status;
    }

    const cv::Mat &draw_image() const override { return empty_; }

private:
    std::string text_;
    cv::Mat empty_;
};

class SequenceScenario final : public BenchmarkScenario {
public:
    SequenceScenario(std::string description, std::vector<float> values,
                    cv::Size image_size)
        : description_(std::move(description)), values_(std::move(values)),
            image_size_(image_size) {}

    const char *name() const override { return "sequence"; }
    std::string input_description() const override { return description_; }
    const char *measured_scope() const override {
        return "one sequence Infer() with prepared synthetic input. "
                "Upstream feature extraction and sequence assembly are "
                "excluded.";
    }

    bool Initialize(VisionService *, std::string *) override { return true; }

    bool NextRequest(VisionServiceRequest *request,
                    std::string *error) override {
        if (request == nullptr) {
            return SetError(error, "request must not be null");
        }
        *request = VisionServiceRequest{};
        request->sequence_pts = values_.data();
        request->sequence_count = static_cast<int>(values_.size());
        request->sequence_width = image_size_.width;
        request->sequence_height = image_size_.height;
        return true;
    }

    const cv::Mat &draw_image() const override { return empty_; }

private:
    std::string description_;
    std::vector<float> values_;
    cv::Size image_size_;
    cv::Mat empty_;
};

std::unique_ptr<BenchmarkScenario> CreateSequenceScenario(
    const YAML::Node &benchmark, const std::vector<int> &expected_shape, std::string *error) {
    if (expected_shape.empty()) {
        SetError(error, "model does not declare a sequence input shape");
        return nullptr;
    }
    const YAML::Node shape = benchmark["sequence_shape"];
    if (!shape || !shape.IsSequence() ||
        (shape.size() != 2 && shape.size() != 3)) {
        SetError(error, "benchmark.sequence_shape must be [frames, features] "
                        "or [frames, keypoints, 3]");
        return nullptr;
    }
    const auto dimensions = shape.as<std::vector<int>>();
    const bool keypoints = dimensions.size() == 3;
    const int frames = dimensions[0];
    const int items = dimensions[1];
    const int channels = keypoints ? dimensions[2] : 1;
    if (frames <= 0 || items <= 0 || (keypoints && channels != 3) ||
        items > std::numeric_limits<int>::max() / frames / channels) {
        SetError(error, "invalid benchmark.sequence_shape");
        return nullptr;
    }
    if (dimensions != expected_shape) {
        YAML::Emitter expected;
        expected << YAML::Flow << expected_shape;
        SetError(error, std::string("benchmark.sequence_shape must match model input shape ") +
                        expected.c_str());
        return nullptr;
    }
    const auto count = static_cast<std::size_t>(frames) * items * channels;

    cv::Size image_size;
    const YAML::Node size = benchmark["sequence_image_size"];
    if (keypoints) {
        if (!size || !size.IsSequence() || size.size() != 2) {
            SetError(error, "keypoints require benchmark.sequence_image_size "
                            "[width, height]");
            return nullptr;
        }
        image_size = {size[0].as<int>(), size[1].as<int>()};
        if (image_size.width <= 0 || image_size.height <= 0) {
            SetError(error, "benchmark.sequence_image_size must be positive");
            return nullptr;
        }
    }

    std::vector<float> values;
    values.reserve(count);
    for (int frame = 0; frame < frames; ++frame) {
        for (int item = 0; item < items; ++item) {
            const int pattern = (frame % 17 + item % 17) % 17;
            if (keypoints) {
                values.push_back(image_size.width * (0.2F + 0.03F * pattern));
                values.push_back(
                    image_size.height * (0.3F + 0.04F * (item % 13)));
                values.push_back(0.9F);
            } else {
                values.push_back(static_cast<float>(pattern - 8) * 0.025F);
            }
        }
    }
    std::string description =
        "synthetic " + std::to_string(frames) + "x" + std::to_string(items);
    if (keypoints) {
        description += "x3 keypoints, source " +
                        std::to_string(image_size.width) + "x" +
                        std::to_string(image_size.height);
    } else {
        description += " features";
    }
    return std::make_unique<SequenceScenario>(
        std::move(description), std::move(values), image_size);
}

class StereoScenario final : public BenchmarkScenario {
public:
    StereoScenario(std::string left_path, std::string right_path, cv::Mat left,
                    cv::Mat right)
        : left_path_(std::move(left_path)), right_path_(std::move(right_path)),
            left_(std::move(left)), right_(std::move(right)) {}

    const char *name() const override { return "stereo"; }

    std::string input_description() const override {
        return PairDescription(left_path_, right_path_);
    }

    const char *measured_scope() const override {
        return "one complete stereo Infer(); image decoding excluded";
    }

    bool Initialize(VisionService *, std::string *) override { return true; }

    bool NextRequest(VisionServiceRequest *request,
                    std::string *error) override {
        if (request == nullptr) {
            return SetError(error, "request must not be null");
        }
        *request = VisionServiceRequest{};
        request->image = left_;
        request->image2 = right_;
        return true;
    }

    const cv::Mat &draw_image() const override { return left_; }

private:
    std::string left_path_;
    std::string right_path_;
    cv::Mat left_;
    cv::Mat right_;
};

bool ExtractFeatures(VisionService *extractor, const cv::Mat &image,
                    vision::LocalFeatures *features, std::string *error);

void AddStageTimings(VisionServiceTiming &total, const VisionServiceTiming &timing) {
    total.preprocess_ms += timing.preprocess_ms;
    total.model_infer_ms += timing.model_infer_ms;
    total.postprocess_ms += timing.postprocess_ms;
    total.infer_ms += timing.infer_ms;
}

class FeatureMatchingScenario final : public BenchmarkScenario {
public:
    FeatureMatchingScenario(std::string image_path1, std::string image_path2,
                            vision::LocalFeatures features1,
                            vision::LocalFeatures features2)
        : image_path1_(std::move(image_path1)),
            image_path2_(std::move(image_path2)),
            features1_(std::move(features1)), features2_(std::move(features2)) {}

    FeatureMatchingScenario(std::string image_path1, std::string image_path2,
                            cv::Mat image1, cv::Mat image2,
                            std::unique_ptr<VisionService> extractor)
        : image_path1_(std::move(image_path1)), image_path2_(std::move(image_path2)),
            image1_(std::move(image1)), image2_(std::move(image2)),
            extractor_(std::move(extractor)) {}

    const char *name() const override {
        return extractor_ ? "feature_matching_pipeline" : "feature_matching";
    }

    std::string input_description() const override {
        return PairDescription(image_path1_, image_path2_);
    }

    const char *measured_scope() const override {
        return extractor_
            ? "feature extraction for both images followed by matcher Infer(). "
                "Image decoding is excluded."
            : "matcher Infer() only. Feature extraction and image decoding "
                "are excluded.";
    }

    bool Initialize(VisionService *, std::string *) override {
        if (extractor_) {
            extractor_->SetTimingOptions({true, false});
        }
        return true;
    }

    bool NextRequest(VisionServiceRequest *request,
                    std::string *error) override {
        if (request == nullptr) {
            return SetError(error, "request must not be null");
        }
        *request = VisionServiceRequest{};
        request->local_features0 = &features1_;
        request->local_features1 = &features2_;
        return true;
    }

    VisionServiceStatus Infer(
        VisionService &service,
        const VisionServiceRequest &request,
        VisionServiceResponse *response) override {
        if (extractor_) {
            extractor_timing_ = {};
            extractor_profile_.components.clear();
            std::string error;
            if (!Extract(image1_, features1_, &error) ||
                !Extract(image2_, features2_, &error)) {
                *response = VisionServiceResponse{};
                response->ok = false;
                response->error_message = std::move(error);
                return VISION_SERVICE_INFER_FAILED;
            }
        }
        return service.Infer(request, response);
    }

    void AddAuxiliaryTiming(VisionServiceTiming &timing,
                            VisionServiceProfile &profile) const override {
        if (!extractor_) return;
        AddStageTimings(timing, extractor_timing_);
        profile.components.insert(profile.components.end(),
            extractor_profile_.components.begin(), extractor_profile_.components.end());
    }

    const cv::Mat &draw_image() const override { return empty_; }

private:
    bool Extract(const cv::Mat &image, vision::LocalFeatures &features, std::string *error) {
        if (!ExtractFeatures(extractor_.get(), image, &features, error)) {
            return false;
        }
        AddStageTimings(extractor_timing_, extractor_->GetLastTiming());
        auto profile = extractor_->GetLastProfile();
        for (auto &component : profile.components) {
            component.name.insert(0, "extractor.");
            extractor_profile_.components.push_back(std::move(component));
        }
        return true;
    }

    std::string image_path1_;
    std::string image_path2_;
    vision::LocalFeatures features1_;
    vision::LocalFeatures features2_;
    cv::Mat image1_;
    cv::Mat image2_;
    std::unique_ptr<VisionService> extractor_;
    VisionServiceTiming extractor_timing_;
    VisionServiceProfile extractor_profile_;
    cv::Mat empty_;
};

class VideoTrackingScenario final : public BenchmarkScenario {
public:
    VideoTrackingScenario(std::string path, bool has_initial_bbox,
                            vision::BoundingBox initial_bbox)
        : path_(std::move(path)), capture_(path_),
            has_initial_bbox_(has_initial_bbox), initial_bbox_(initial_bbox) {}

    bool is_open() const { return capture_.isOpened(); }

    const char *name() const override { return "video_tracking"; }

    std::string input_description() const override { return path_; }

    const char *measured_scope() const override {
        return "per-frame Infer() on sequential frames; video decode and "
                "tracker "
                "initialization excluded";
    }

    bool Initialize(VisionService *service, std::string *error) override {
        if (!has_initial_bbox_) {
            return true;
        }
        if (service == nullptr) {
            return SetError(error, "service must not be null");
        }
        if (!capture_.read(frame_) || frame_.empty()) {
            return SetError(
                error, "could not read tracker initialization frame: " + path_);
        }
        VisionServiceRequest request;
        request.image = frame_;
        request.has_initial_bbox = true;
        request.initial_bbox = initial_bbox_;
        VisionServiceResponse response;
        if (service->Infer(request, &response) != VISION_SERVICE_OK) {
            return SetError(error, "tracker initialization failed: " +
                                        service->LastError());
        }
        return true;
    }

    bool NextRequest(VisionServiceRequest *request,
                    std::string *error) override {
        if (request == nullptr) {
            return SetError(error, "request must not be null");
        }
        if (!capture_.read(frame_) || frame_.empty()) {
            return SetError(error, "video ended before all warmup and measured "
                                    "runs completed: " +
                                        path_);
        }
        *request = VisionServiceRequest{};
        request->image = frame_;
        return true;
    }

    const cv::Mat &draw_image() const override { return frame_; }

private:
    std::string path_;
    cv::VideoCapture capture_;
    bool has_initial_bbox_ = false;
    vision::BoundingBox initial_bbox_;
    cv::Mat frame_;
};

bool ExtractFeatures(VisionService *extractor, const cv::Mat &image,
                    vision::LocalFeatures *features, std::string *error) {
    VisionServiceResponse response;
    if (extractor->Infer(image, &response) != VISION_SERVICE_OK) {
        return SetError(error,
                        "feature extraction failed: " + extractor->LastError());
    }
    if (response.results.size() != 1) {
        return SetError(
            error, "feature extractor returned an unexpected result count");
    }
    auto *value =
        std::get_if<vision::LocalFeatures>(&response.results.front());
    if (value == nullptr) {
        return SetError(error,
                        "feature extractor did not return LocalFeatures");
    }
    *features = std::move(*value);
    return true;
}

bool ParsePrompt(const YAML::Node &benchmark, std::vector<cv::Point2f> *coords,
                std::vector<int> *labels, std::string *error) {
    const YAML::Node coord_nodes = benchmark["point_coords"];
    const YAML::Node label_nodes = benchmark["point_labels"];
    if (!coord_nodes || !coord_nodes.IsSequence() || !label_nodes ||
        !label_nodes.IsSequence() || coord_nodes.size() == 0 ||
        coord_nodes.size() != label_nodes.size()) {
        return SetError(error, "prompt_segmentation requires equally sized "
                                "benchmark.point_coords "
                                "and benchmark.point_labels");
    }
    for (std::size_t index = 0; index < coord_nodes.size(); ++index) {
        const YAML::Node point = coord_nodes[index];
        if (!point.IsSequence() || point.size() != 2) {
            return SetError(error,
                            "each benchmark.point_coords item must be [x, y]");
        }
        coords->emplace_back(point[0].as<float>(), point[1].as<float>());
        labels->push_back(label_nodes[index].as<int>());
    }
    return true;
}

bool ParseInitialBox(const YAML::Node &config, bool *has_box,
                    vision::BoundingBox *box, std::string *error) {
    const YAML::Node node = config["initial_bbox"];
    if (!node) {
        *has_box = false;
        return true;
    }
    try {
        const float x = node["x"].as<float>();
        const float y = node["y"].as<float>();
        const float width = node["w"].as<float>();
        const float height = node["h"].as<float>();
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(width) ||
            !std::isfinite(height) || width <= 0.0F || height <= 0.0F) {
            return SetError(
                error, "initial_bbox must contain a positive finite xywh box");
        }
        *has_box = true;
        *box = {x, y, x + width, y + height};
        return true;
    } catch (const std::exception &exception) {
        return SetError(error, std::string("invalid initial_bbox: ") +
                                    exception.what());
    }
}

} // namespace

std::unique_ptr<BenchmarkScenario>
CreateBenchmarkScenario(const std::string &config_path,
                        const ScenarioOverrides &overrides,
                        VisionService *service, std::string *error) {
    if (service == nullptr) {
        SetError(error, "service must not be null");
        return nullptr;
    }

    try {
        const YAML::Node config = YAML::LoadFile(config_path);
        const YAML::Node benchmark = config["benchmark"];
        std::string scenario = "image";
        if (benchmark && benchmark["scenario"]) {
            scenario = benchmark["scenario"].as<std::string>();
        }

        if (!overrides.text.empty()) {
            if (scenario != "image") {
                SetError(error, "--text requires a text-capable image model config");
                return nullptr;
            }
            return std::make_unique<TextScenario>(overrides.text);
        }
        if (overrides.include_feature_extraction && scenario != "feature_matching") {
            SetError(error, "--include-feature-extraction requires feature_matching");
            return nullptr;
        }
        if (!overrides.input_path2.empty() && scenario != "image" &&
            scenario != "stereo" && scenario != "feature_matching") {
            SetError(error, "--image2 requires stereo, feature matching or image embedding");
            return nullptr;
        }

        if (scenario == "image" || scenario == "prompt_segmentation") {
            std::string path = overrides.input_path;
            if (path.empty()) {
                path = service->GetDefaultImage();
            }
            if (path.empty()) {
                path = ConfigPath(service, "test_image1");
            }
            if (path.empty() && scenario == "image") {
                path = ConfigPath(service, "test_query");
            }
            cv::Mat image;
            if (!LoadImage(path, "input image", &image, error)) {
                return nullptr;
            }
            std::vector<cv::Point2f> coords;
            std::vector<int> labels;
            if (scenario == "prompt_segmentation" &&
                !ParsePrompt(benchmark, &coords, &labels, error)) {
                return nullptr;
            }
            cv::Mat comparison;
            if (!overrides.input_path2.empty() &&
                !LoadImage(overrides.input_path2, "comparison image", &comparison, error)) {
                return nullptr;
            }
            return std::make_unique<ImageScenario>(
                std::move(path), std::move(image), std::move(coords),
                std::move(labels), std::move(comparison));
        }

        if (scenario == "sequence") {
            if (!overrides.input_path.empty()) {
                SetError(error, "sequence benchmarks use the configured shape "
                                "and do not accept image overrides");
                return nullptr;
            }
            return CreateSequenceScenario(
                benchmark, service->GetExpectedSequenceShape(), error);
        }

        if (scenario == "stereo") {
            const std::string left_path =
                overrides.input_path.empty()
                    ? ConfigPath(service, "test_image1")
                    : overrides.input_path;
            const std::string right_path =
                overrides.input_path2.empty()
                    ? ConfigPath(service, "test_image2")
                    : overrides.input_path2;
            cv::Mat left;
            cv::Mat right;
            if (!LoadImage(left_path, "left image", &left, error) ||
                !LoadImage(right_path, "right image", &right, error)) {
                return nullptr;
            }
            return std::make_unique<StereoScenario>(
                left_path, right_path, std::move(left), std::move(right));
        }

        if (scenario == "feature_matching") {
            const std::string image_path1 =
                overrides.input_path.empty()
                    ? ConfigPath(service, "test_image1")
                    : overrides.input_path;
            const std::string image_path2 =
                overrides.input_path2.empty()
                    ? ConfigPath(service, "test_image2")
                    : overrides.input_path2;
            cv::Mat image1;
            cv::Mat image2;
            if (!LoadImage(image_path1, "first feature image", &image1,
                            error) ||
                !LoadImage(image_path2, "second feature image", &image2,
                            error)) {
                return nullptr;
            }
            const std::string extractor_config =
                ConfigPath(service, "superpoint_config_path");
            if (extractor_config.empty()) {
                SetError(error,
                        "feature_matching requires superpoint_config_path");
                return nullptr;
            }
            auto extractor = VisionService::Create(extractor_config, "", false);
            if (!extractor) {
                SetError(error, "could not create feature extractor: " +
                                    VisionService::LastCreateError());
                return nullptr;
            }
            if (overrides.include_feature_extraction) {
                return std::make_unique<FeatureMatchingScenario>(
                    image_path1, image_path2, std::move(image1),
                    std::move(image2), std::move(extractor));
            }
            vision::LocalFeatures features1;
            vision::LocalFeatures features2;
            if (!ExtractFeatures(extractor.get(), image1, &features1, error) ||
                !ExtractFeatures(extractor.get(), image2, &features2, error)) {
                return nullptr;
            }
            return std::make_unique<FeatureMatchingScenario>(
                image_path1, image_path2, std::move(features1),
                std::move(features2));
        }

        if (scenario == "video_tracking") {
            const std::string path = overrides.input_path.empty()
                                        ? ConfigPath(service, "test_video")
                                        : overrides.input_path;
            if (path.empty()) {
                SetError(error, "video_tracking requires test_video or --image "
                                "<video>");
                return nullptr;
            }
            bool has_initial_bbox = false;
            vision::BoundingBox initial_bbox;
            if (!ParseInitialBox(config, &has_initial_bbox, &initial_bbox,
                                error)) {
                return nullptr;
            }
            auto video = std::make_unique<VideoTrackingScenario>(
                path, has_initial_bbox, initial_bbox);
            if (!video->is_open()) {
                SetError(error, "could not open input video: " + path);
                return nullptr;
            }
            return video;
        }

        SetError(error, "unsupported benchmark.scenario: " + scenario);
        return nullptr;
    } catch (const std::exception &exception) {
        SetError(error, std::string("failed to prepare benchmark scenario: ") +
                            exception.what());
        return nullptr;
    }
}

} // namespace vision_benchmark
