/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "siglip2_encoder.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <stdexcept>
#include <utility>
#include <variant>

#include "operators/image_preprocess/cpu_image_preprocessor.h"
#include "tokenizer/gemma_tokenizer.h"
#include "vision_model_config.h"
#include "vision_model_factory.h"

namespace vision_deploy {

namespace {
constexpr int kImageSize = 224;
constexpr int kTextMaxLen = 64;
}  // namespace

std::unique_ptr<vision_core::BaseModel> Siglip2Encoder::create(const YAML::Node& config, bool lazy_load) {
    vision_core::yaml_utils::validateModelParams(config, {"text_model_path", "tokenizer_path"});
    std::string model_path = vision_core::yaml_utils::getString(config, "model_path");
    if (model_path.empty()) {
        throw std::runtime_error("model_path not found in config for Siglip2Encoder");
    }

    YAML::Node default_params = config["default_params"];
    if (!default_params) {
        throw std::runtime_error("default_params not found in config for Siglip2Encoder");
    }

    std::string text_model_path = vision_core::yaml_utils::getString(default_params, "text_model_path");
    if (text_model_path.empty()) {
        throw std::runtime_error("text_model_path not found in default_params for Siglip2Encoder");
    }
    std::string tokenizer_path = vision_core::yaml_utils::getString(default_params, "tokenizer_path");
    if (tokenizer_path.empty()) {
        throw std::runtime_error("tokenizer_path not found in default_params for Siglip2Encoder");
    }

    int num_threads = vision_core::yaml_utils::getInt(default_params, "num_threads", 4);
    std::string provider = vision_core::yaml_utils::getProvider(config);

    return std::make_unique<Siglip2Encoder>(
        model_path, text_model_path, tokenizer_path, num_threads, lazy_load, provider);
}

Siglip2Encoder::Siglip2Encoder(const std::string& vision_model_path,
                                const std::string& text_model_path,
                                const std::string& tokenizer_path,
                                int num_threads,
                                bool lazy_load,
                                const std::string& provider)
    : BaseModel(vision_model_path, lazy_load),
        text_model_path_(text_model_path),
        tokenizer_path_(tokenizer_path),
        num_threads_(num_threads),
        provider_(provider) {
    if (!lazy_load) {
        load_model();
    }
}

void Siglip2Encoder::init_text_session() {
    Ort::SessionOptions opts;
    configure_session_options(opts, 1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    text_session_ = std::make_unique<Ort::Session>(
        vision_core::shared_ort_env(), text_model_path_.c_str(), opts);

    const size_t num_inputs = text_session_->GetInputCount();
    text_input_names_.resize(num_inputs);
    text_input_names_str_.resize(num_inputs);
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = text_session_->GetInputNameAllocated(i, allocator_);
        text_input_names_str_[i] = name.get();
        text_input_names_[i] = text_input_names_str_[i].c_str();
    }

    const size_t num_outputs = text_session_->GetOutputCount();
    text_output_names_.resize(num_outputs);
    text_output_names_str_.resize(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = text_session_->GetOutputNameAllocated(i, allocator_);
        text_output_names_str_[i] = name.get();
        text_output_names_[i] = text_output_names_str_[i].c_str();
    }
}

void Siglip2Encoder::load_model() {
    if (model_loaded_) {
        return;
    }
    release();
    prepare_session_configs({{num_threads_, provider_}, {num_threads_, provider_}});
    init_session(num_threads_, provider_);
    init_text_session();
    tokenizer_ = std::make_unique<vision_common::GemmaTokenizer>(tokenizer_path_);
    model_loaded_ = true;
}

void Siglip2Encoder::release() {
    text_session_.reset();
    tokenizer_.reset();
    text_input_names_.clear();
    text_output_names_.clear();
    text_input_names_str_.clear();
    text_output_names_str_.clear();
    BaseModel::release();
}

cv::Mat Siglip2Encoder::preprocess(const cv::Mat& image, vision_operators::ImagePreprocessGeometry* geometry) {
    if (image.empty()) {
        throw std::runtime_error("Input image is empty");
    }
    ensure_model_loaded();

    int input_width = static_cast<int>(input_shape_[3]);
    int input_height = static_cast<int>(input_shape_[2]);
    if (input_width <= 0 || input_height <= 0) {
        input_width = kImageSize;
        input_height = kImageSize;
    }

    if (image.type() == CV_8UC3) {
        vision_operators::ImagePreprocessSpec spec;
        spec.output_width = input_width;
        spec.output_height = input_height;
        spec.mean = {127.5F, 127.5F, 127.5F};
        const float scale = static_cast<float>(1.0 / 127.5);
        spec.scale = {scale, scale, scale};
        return vision_operators::preprocess_bgr_to_nchw(image, spec, geometry);
    }

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(input_width, input_height), 0, 0, cv::INTER_LINEAR);
    if (geometry) {
        vision_operators::ImagePreprocessSpec spec;
        spec.output_width = resized.cols;
        spec.output_height = resized.rows;
        *geometry = vision_operators::make_image_preprocess_geometry(spec, image.cols, image.rows);
    }
    return cv::dnn::blobFromImage(resized, 1.0 / 127.5, cv::Size(input_width, input_height),
                                cv::Scalar(127.5, 127.5, 127.5), true, false, CV_32F);
}

std::vector<float> Siglip2Encoder::postprocess_embedding(std::vector<Ort::Value>& outputs) {
    return vision_common::normalize_embedding(read_output_vector(outputs));
}

std::vector<Ort::Value> Siglip2Encoder::run_text(const std::vector<int64_t>& ids) {
    ensure_model_loaded();
    std::array<int64_t, 2> shape = {1, kTextMaxLen};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<int64_t>(
        memory_info, const_cast<int64_t*>(ids.data()), ids.size(), shape.data(), shape.size());

    const auto infer_begin = std::chrono::steady_clock::now();
    auto outputs = text_session_->Run(
        Ort::RunOptions{nullptr}, text_input_names_.data(), &input_tensor, 1,
        text_output_names_.data(), text_output_names_.size());
    const auto infer_end = std::chrono::steady_clock::now();
    set_runtime_model_infer_ms(
        std::chrono::duration<double, std::milli>(infer_end - infer_begin).count());
    return outputs;
}

vision_common::EmbeddingResult
Siglip2Encoder::infer_embedding_input(
    const vision_core::ImageInput& input) {
    ensure_model_loaded();
    reset_runtime_profile();
    const auto t0 = std::chrono::steady_clock::now();

    const auto t_pre0 = std::chrono::steady_clock::now();
    vision_operators::ImagePreprocessSpec spec;
    spec.output_width = static_cast<int>(input_shape_[3]);
    spec.output_height = static_cast<int>(input_shape_[2]);
    spec.output_rgb = true;
    spec.mean = {127.5F, 127.5F, 127.5F};
    spec.scale = {
        1.0F / 127.5F,
        1.0F / 127.5F,
        1.0F / 127.5F};
    auto prepared = prepare_image(
        input, spec,
        [this](const cv::Mat& bgr, vision_operators::ImagePreprocessGeometry& geometry) {
            return preprocess(bgr, &geometry);
        });
    const auto t_pre1 = std::chrono::steady_clock::now();
    set_runtime_preprocess_ms(std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count());

    auto outputs = run_session(prepared.tensor());
    const auto post_begin = std::chrono::steady_clock::now();
    std::vector<float> embedding = postprocess_embedding(outputs);
    const auto post_end = std::chrono::steady_clock::now();
    set_runtime_postprocess_ms(
        std::chrono::duration<double, std::milli>(post_end - post_begin).count());
    set_runtime_total_ms(
        std::chrono::duration<double, std::milli>(post_end - t0).count());
    add_runtime_component_timing("siglip2.vision.infer", runtime_profile_.model_infer_ms);

    vision_common::EmbeddingResult result;
    result.embedding = std::move(embedding);
    result.score = 1.0f;
    return result;
}

vision_common::EmbeddingResult Siglip2Encoder::encode_text(const std::string& text) {
    ensure_model_loaded();
    reset_runtime_profile();
    const auto t0 = std::chrono::steady_clock::now();

    const auto t_pre0 = std::chrono::steady_clock::now();
    std::string lower = text;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    vision_common::TokenizerOptions options;
    options.max_length = kTextMaxLen;
    options.truncation = true;
    options.add_special_tokens = true;
    options.padding = vision_common::TokenizerPadding::kMaxLength;
    const auto encoded = tokenizer_->Encode(lower, options);
    const auto t_pre1 = std::chrono::steady_clock::now();
    set_runtime_preprocess_ms(std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count());

    auto outputs = run_text(encoded.input_ids);
    const auto post_begin = std::chrono::steady_clock::now();
    std::vector<float> embedding = postprocess_embedding(outputs);
    const auto post_end = std::chrono::steady_clock::now();
    set_runtime_postprocess_ms(
        std::chrono::duration<double, std::milli>(post_end - post_begin).count());
    set_runtime_total_ms(
        std::chrono::duration<double, std::milli>(post_end - t0).count());
    add_runtime_component_timing("siglip2.text.infer", runtime_profile_.model_infer_ms);

    vision_common::EmbeddingResult result;
    result.embedding = std::move(embedding);
    result.score = 1.0f;
    return result;
}

vision_core::InferResponse Siglip2Encoder::RunImpl(const vision_core::InferRequest& request) {
    vision_core::InferResponse response;
    if (request.intent == vision_core::InferIntent::kEmbed) {
        const auto& image_input = std::get<vision_core::ImageInput>(request.input);
        response.results.emplace_back(
            infer_embedding_input(image_input));
        return response;
    }
    const auto& text_input = std::get<vision_core::TextInput>(request.input);
    response.results.emplace_back(encode_text(text_input.text));
    return response;
}

std::vector<vision_core::InferIntent> Siglip2Encoder::supported_intents() const {
    return {vision_core::InferIntent::kEmbed, vision_core::InferIntent::kEmbedText};
}

std::vector<vision_core::ModelCapability> Siglip2Encoder::get_capabilities() const {
    return {};
}

static vision_core::ModelRegistrar<Siglip2Encoder> registrar("Siglip2Encoder");

}  // namespace vision_deploy
