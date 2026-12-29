/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "vision_model_base.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <filesystem>  // NOLINT(build/c++17)

namespace vision_core {

namespace fs = std::filesystem;

static bool is_url(const std::string& path) {
    return path.rfind("http://", 0) == 0 || path.rfind("https://", 0) == 0;
}

static fs::path get_vision_root_dir() {
#ifdef CV_MODELZOO_VISION_ROOT
    return fs::path(CV_MODELZOO_VISION_ROOT);
#else
    return fs::current_path();
#endif
}
static std::string download_script_hint() {
    const fs::path hint =
        get_vision_root_dir() / "examples" / "<model>" / "scripts" / "download_models.sh";
    return hint.lexically_normal().string();
}

static std::string expand_tilde(const std::string& path) {
    if (path.empty() || path[0] != '~') return path;
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') return path;
    if (path.size() == 1 || path[1] == '/')
        return std::string(home) + path.substr(1);
    return path;
}

static std::string resolve_and_check_model_path(const std::string& raw_path) {
    if (raw_path.empty()) {
        throw std::runtime_error("Model path is empty");
    }
    if (is_url(raw_path)) {
        std::ostringstream oss;
        oss << "Model URL is not supported: " << raw_path
            << ". Please download the model first, e.g. run: " << download_script_hint();
        throw std::runtime_error(oss.str());
    }

    std::string expanded = expand_tilde(raw_path);
    fs::path p(expanded);
    p = p.lexically_normal();

    fs::path candidate;
    if (p.is_absolute()) {
        candidate = p;
        if (fs::exists(candidate)) {
            return candidate.string();
        }
    } else {
        candidate = fs::current_path() / p;
        candidate = candidate.lexically_normal();
        if (fs::exists(candidate)) {
            return candidate.string();
        }

        candidate = get_vision_root_dir() / p;
        candidate = candidate.lexically_normal();
        if (fs::exists(candidate)) {
            return candidate.string();
        }
    }

    {
        std::ostringstream oss;
        oss << "Model file not found: " << p.string()
            << ". Please download the model first, e.g. run: " << download_script_hint();
        throw std::runtime_error(oss.str());
    }
}

BaseModel::BaseModel(const std::string& model_path, bool lazy_load)
    : model_path_(model_path), model_loaded_(false), lazy_load_(lazy_load) {
#ifdef DEBUG
    owner_thread_ = std::thread::id{};  // 初始化为空，第一次调用时设置
#endif

    if (!lazy_load) {
        (void)0;  // Subclass may load in constructor
    }
}

BaseModel::~BaseModel() {
    release();
}

void BaseModel::warmup() {
    ensure_model_loaded();
}

void BaseModel::release() {
    image_preprocess_dispatcher_.reset();
    session_.reset();
    session_configs_.clear();
    input_shape_.clear();
    input_node_names_.clear();
    output_node_names_.clear();
    input_names_.clear();
    output_names_.clear();
    output_num_ = 0;
    model_loaded_ = false;
}

std::vector<ModelCapability> BaseModel::get_capabilities() const {
    return {};
}

bool BaseModel::supports_capability(ModelCapability capability) const {
    const std::vector<ModelCapability> capabilities = get_capabilities();
    for (const auto& cap : capabilities) {
        if (cap == capability) {
            return true;
        }
    }
    return false;
}

std::vector<int64_t> BaseModel::get_input_shape() const {
    return input_shape_;
}

std::string BaseModel::get_model_info() const {
    std::string info = "Model Path: " + model_path_ + "\n";
    info += "Input Shape: ";
    for (size_t i = 0; i < input_shape_.size(); ++i) {
        info += std::to_string(input_shape_[i]);
        if (i < input_shape_.size() - 1) {
            info += ", ";
        }
    }
    return info;
}

RuntimeProfile BaseModel::get_runtime_profile() const {
    return runtime_profile_;
}

void BaseModel::reset_runtime_profile() {
    runtime_profile_ = RuntimeProfile{};
}

void BaseModel::set_runtime_preprocess_ms(double ms) {
    runtime_profile_.preprocess_ms = ms;
}

void BaseModel::set_runtime_model_infer_ms(double ms) {
    runtime_profile_.model_infer_ms = ms;
}

void BaseModel::set_runtime_postprocess_ms(double ms) {
    runtime_profile_.postprocess_ms = ms;
}

void BaseModel::set_runtime_detect_ms(double ms) {
    runtime_profile_.detect_ms = ms;
}

void BaseModel::set_runtime_track_ms(double ms) {
    runtime_profile_.track_ms = ms;
}

void BaseModel::set_runtime_total_ms(double ms) {
    runtime_profile_.total_ms = ms;
}

void BaseModel::add_runtime_component_timing(
    const std::string& name, double elapsed_ms, uint64_t calls) {
    if (name.empty() || elapsed_ms < 0.0 || calls == 0) {
        return;
    }
    // A name identifies one logical component within this profile. Repeated
    // calls intentionally accumulate; callers must disambiguate distinct
    // roles/model instances in the name.
    for (auto& entry : runtime_profile_.components) {
        if (entry.name == name) {
            entry.total_ms += elapsed_ms;
            entry.calls += calls;
            return;
        }
    }
    runtime_profile_.components.push_back({name, elapsed_ms, calls});
}

void BaseModel::ensure_model_loaded() {
    if (!model_loaded_) {
        load_model();
        model_loaded_ = true;
    }
}

void BaseModel::prepare_session_configs(
    const std::vector<SessionRequest>& requests) {
    if (session_ || requests.empty()) {
        throw std::logic_error("Session configuration must precede model loading");
    }
    session_configs_ = plan_session_configs(requests);
}

void BaseModel::configure_session_options(
    Ort::SessionOptions& options, size_t session_index) const {
    if (session_index >= session_configs_.size()) {
        throw std::logic_error("Model session was not included in its core plan");
    }
    vision_core::configure_session_options(options, session_configs_[session_index]);
}

void BaseModel::init_session(
    int num_threads,
    const std::string& provider) {
    // Idempotent: composite wrappers (e.g. ByteTrack) may call load_model() on an
    // eager-loaded sub-model; skip re-creating the ONNX session and re-acquiring EP cores.
    if (session_) {
        return;
    }

    if (provider != "SpaceMITExecutionProvider" && provider != "CPUExecutionProvider") {
        throw std::invalid_argument("Unsupported execution provider: " + provider);
    }

    model_path_ = resolve_and_check_model_path(model_path_);

    if (session_configs_.empty()) {
        prepare_session_configs({{num_threads, provider}});
    }
    Ort::Env& env = shared_ort_env();
    Ort::SessionOptions session_options;
    configure_session_options(session_options);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    session_ = std::make_unique<Ort::Session>(env, model_path_.c_str(), session_options);
    if (provider == "SpaceMITExecutionProvider") {
        std::cout << "SpaceMIT EP initialized: " << model_path_ << std::endl;
    }

    size_t num_inputs = session_->GetInputCount();
    input_node_names_.resize(num_inputs);
    input_names_.resize(num_inputs, "");

    for (size_t i = 0; i < num_inputs; ++i) {
        auto input_name = session_->GetInputNameAllocated(i, allocator_);
        input_names_[i] = input_name.get();
        input_node_names_[i] = input_names_[i].c_str();
    }

    Ort::TypeInfo input_type_info = session_->GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    input_shape_ = input_tensor_info.GetShape();

    size_t num_outputs = session_->GetOutputCount();
    output_node_names_.resize(num_outputs);
    output_names_.resize(num_outputs, "");
    output_num_ = num_outputs;

    for (size_t i = 0; i < num_outputs; ++i) {
        auto output_name = session_->GetOutputNameAllocated(i, allocator_);
        output_names_[i] = output_name.get();
        output_node_names_[i] = output_names_[i].c_str();
    }

    memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
}

std::vector<Ort::Value> BaseModel::run_session(const cv::Mat& input_blob) {
    check_thread_safety("run_session");
    ensure_model_loaded();

    if (input_blob.empty()) {
        throw std::runtime_error("Input blob is empty");
    }

    std::vector<int64_t> tensor_shape = input_shape_;

    if (!tensor_shape.empty() && tensor_shape[0] <= 0) {
        tensor_shape[0] = 1;
    }

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info_,
        const_cast<float*>(input_blob.ptr<float>()),
        input_blob.total(),
        tensor_shape.data(),
        tensor_shape.size());

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Ort::Value> outputs = session_->Run(
        Ort::RunOptions{nullptr},
        input_node_names_.data(),
        &input_tensor,
        1,
        output_node_names_.data(),
        output_node_names_.size());
    const auto t1 = std::chrono::steady_clock::now();
    runtime_profile_.model_infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return outputs;
}

#ifdef DEBUG
void BaseModel::check_thread_safety(const char* method_name) const {
    std::thread::id current_thread = std::this_thread::get_id();

    if (owner_thread_ == std::thread::id{}) {
        // 第一次调用，记录线程 ID
        owner_thread_ = current_thread;
    } else if (owner_thread_ != current_thread) {
        // 检测到线程安全违规
        std::ostringstream oss;
        oss << "\n"
            << "========================================\n"
            << "THREAD SAFETY VIOLATION DETECTED!\n"
            << "========================================\n"
            << "Method: BaseModel::" << method_name << "()\n"
            << "Expected thread: " << owner_thread_ << "\n"
            << "Actual thread:   " << current_thread << "\n"
            << "\n"
            << "This model instance is being accessed from multiple threads.\n"
            << "ONNX Runtime Session::Run() is NOT thread-safe.\n"
            << "\n"
            << "Solutions:\n"
            << "1. Create separate model instances for each thread (RECOMMENDED)\n"
            << "2. Use a thread pool with one model per worker\n"
            << "3. Protect with mutex (NOT recommended)\n"
            << "\n"
            << "See docs/THREAD_SAFETY.md for examples.\n"
            << "========================================\n";

        std::cerr << oss.str() << std::endl;
        throw std::runtime_error("Thread safety violation in " + std::string(method_name));
    }
}
#endif

size_t BaseModel::expected_sequence_size() const {
    return 0;
}

std::vector<int> BaseModel::expected_sequence_shape() const {
    return {};
}

std::vector<std::string> BaseModel::get_sequence_class_names() const {
    return {};
}

std::vector<std::string> BaseModel::get_dynamic_class_names() const {
    return {};
}

void BaseModel::configure_preprocess_backend(
    const std::string& backend)
{
    const vision_operators::PreprocessBackendPolicy policy =
        vision_operators::parse_preprocess_backend_policy(backend);
    if (!accelerated_image_preprocess_enabled_) {
        if (policy != vision_operators::PreprocessBackendPolicy::kCpu &&
            policy != vision_operators::PreprocessBackendPolicy::kAuto &&
            preprocess_fallback_ == vision_operators::PreprocessFallback::kError) {
            throw std::runtime_error(
                "This model does not enable accelerated image preprocessing");
        }
        if (policy != vision_operators::PreprocessBackendPolicy::kCpu &&
            policy != vision_operators::PreprocessBackendPolicy::kAuto) {
            std::cerr << "[WARN] model has a dedicated CPU preprocessing path; using CPU\n";
        }
        image_preprocess_dispatcher_.configure("cpu");
        return;
    }
    image_preprocess_dispatcher_.configure(backend);
}

void BaseModel::configure_preprocess_fallback(const std::string& fallback)
{
    preprocess_fallback_ = vision_operators::parse_preprocess_fallback(fallback);
    image_preprocess_dispatcher_.configure_fallback(fallback);
}

void BaseModel::configure_preprocess_opencl_sampling(
    const std::string& sampling)
{
    preprocess_opencl_sampling_ =
        vision_operators::parse_preprocess_opencl_sampling(
            sampling);
    image_preprocess_dispatcher_.reset();
}

BaseModel::PreparedImage BaseModel::prepare_image(
    const ImageInput& input,
    const vision_operators::ImagePreprocessSpec& spec,
    const vision_operators::CpuImagePreprocess& cpu_preprocess)
{
    const auto start = std::chrono::steady_clock::now();
    vision_operators::ImagePreprocessSpec effective_spec = spec;
    effective_spec.opencl_sampling =
        preprocess_opencl_sampling_;
    if (!input_shape_.empty() && input_shape_[0] > 0) {
        effective_spec.batch_size =
            static_cast<int>(input_shape_[0]);
    }
    PreparedImage prepared =
        accelerated_image_preprocess_enabled_
        ? image_preprocess_dispatcher_.process(
            input, effective_spec, cpu_preprocess)
        : vision_operators::run_cpu_image_preprocess(
            input, cpu_preprocess);
    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            end - start).count();
    add_runtime_component_timing(
        std::string("image_preprocess.") +
            vision_operators::preprocess_backend_name(prepared.backend_used()),
        elapsed_ms);
    return prepared;
}

std::vector<float> BaseModel::read_output_vector(
    const std::vector<Ort::Value>& outputs, size_t index) {
    if (index >= outputs.size() || !outputs[index] || !outputs[index].IsTensor()) {
        throw std::runtime_error("output vector must be a tensor");
    }
    const auto& output = outputs[index];
    const auto info = output.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("output vector must have float32 elements");
    }
    const auto shape = info.GetShape();
    if (shape.empty() || std::any_of(shape.begin(), shape.end(),
            [](int64_t dimension) { return dimension <= 0; })) {
        throw std::runtime_error("output vector must have nonempty dimensions");
    }
    const size_t batch = shape.size() > 1 ? static_cast<size_t>(shape[0]) : 1;
    const size_t count = info.GetElementCount() / batch;
    if (count == 0) {
        throw std::runtime_error("output vector must not be empty");
    }
    const float* data = output.GetTensorData<float>();
    if (data == nullptr || !std::all_of(data, data + count,
            [](float score) { return std::isfinite(score); })) {
        throw std::runtime_error("output vector values must be finite");
    }
    return std::vector<float>(data, data + count);
}

void BaseModel::enable_accelerated_image_preprocess() noexcept
{
    accelerated_image_preprocess_enabled_ = true;
}

InferResponse BaseModel::Run(const InferRequest& request)
{
    if (request.intent == InferIntent::kUnspecified) {
        InferResponse response;
        response.ok = false;
        response.error_code = InferErrorCode::kInvalidArgument;
        response.error_message = "inference intent must be specified";
        return response;
    }
    const auto intents = supported_intents();
    if (std::find(intents.begin(), intents.end(), request.intent) == intents.end()) {
        return unsupported_intent_response(request.intent);
    }

    bool input_matches = false;
    switch (request.intent) {
    case InferIntent::kUnspecified:
        break;
    case InferIntent::kStereoDepth:
        input_matches = std::holds_alternative<StereoImageInput>(request.input);
        break;
    case InferIntent::kMatchLocalFeatures:
        input_matches = std::holds_alternative<LocalFeaturePairInput>(request.input);
        break;
    case InferIntent::kInferSequence:
        input_matches = std::holds_alternative<SequenceInput>(request.input);
        break;
    case InferIntent::kEmbedText:
        input_matches = std::holds_alternative<TextInput>(request.input);
        break;
    case InferIntent::kDetect:
    case InferIntent::kClassify:
    case InferIntent::kEstimatePose:
    case InferIntent::kSegment:
    case InferIntent::kTrack:
    case InferIntent::kEmbed:
    case InferIntent::kOcr:
    case InferIntent::kMonocularDepth:
    case InferIntent::kExtractLocalFeatures:
    case InferIntent::kSuperResolution:
    case InferIntent::kEnhanceImage:
        input_matches = std::holds_alternative<ImageInput>(request.input);
        break;
    }
    if (!input_matches) {
        InferResponse response;
        response.ok = false;
        response.error_code = InferErrorCode::kInvalidArgument;
        response.error_message = "intent and input type mismatch";
        return response;
    }
    return RunImpl(request);
}

InferResponse BaseModel::unsupported_intent_response(
    InferIntent requested_intent) const
{
    const auto intent_name = [](InferIntent intent) {
        switch (intent) {
        case InferIntent::kUnspecified: return "kUnspecified";
        case InferIntent::kDetect: return "kDetect";
        case InferIntent::kClassify: return "kClassify";
        case InferIntent::kEstimatePose: return "kEstimatePose";
        case InferIntent::kSegment: return "kSegment";
        case InferIntent::kTrack: return "kTrack";
        case InferIntent::kEmbed: return "kEmbed";
        case InferIntent::kEmbedText: return "kEmbedText";
        case InferIntent::kInferSequence: return "kInferSequence";
        case InferIntent::kOcr: return "kOcr";
        case InferIntent::kStereoDepth: return "kStereoDepth";
        case InferIntent::kMonocularDepth: return "kMonocularDepth";
        case InferIntent::kExtractLocalFeatures: return "kExtractLocalFeatures";
        case InferIntent::kMatchLocalFeatures: return "kMatchLocalFeatures";
        case InferIntent::kSuperResolution: return "kSuperResolution";
        case InferIntent::kEnhanceImage: return "kEnhanceImage";
        }
        return "unknown";
    };

    InferResponse response;
    response.ok = false;
    response.error_code = InferErrorCode::kInvalidArgument;
    response.error_message = "unsupported inference intent " +
        std::string(intent_name(requested_intent)) + "; supported: ";
    const std::vector<InferIntent> supported = supported_intents();
    for (size_t index = 0; index < supported.size(); ++index) {
        if (index != 0) response.error_message += ", ";
        response.error_message += intent_name(supported[index]);
    }
    return response;
}

}  // namespace vision_core
