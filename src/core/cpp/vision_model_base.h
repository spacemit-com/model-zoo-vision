/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef VISION_MODEL_BASE_H
#define VISION_MODEL_BASE_H

#include <cstdint>
#include <memory>
#include <string>
#include <functional>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>  // NOLINT(build/include_order)

#include "spacemit_ort_env.h"
#include "vision_infer_types.h"
#include "vision_session_config.h"
#include "operators/image_preprocess/cpu_image_preprocessor.h"
#include "operators/image_preprocess/image_preprocess_dispatcher.h"
#include "operators/image_preprocess/image_preprocess_result.h"
#include "operators/image_preprocess/image_preprocess_spec.h"

#ifdef DEBUG
#include <thread>
#endif

namespace vision_core {

struct RuntimeProfileEntry {
    // The same logical model instance may accumulate repeated calls under one
    // name. Different roles or model instances must use distinct names.
    std::string name;
    double total_ms = 0.0;
    uint64_t calls = 0;
};

struct RuntimeProfile {
    double preprocess_ms = 0.0;
    double model_infer_ms = 0.0;
    double postprocess_ms = 0.0;
    double detect_ms = 0.0;
    double track_ms = 0.0;
    double total_ms = 0.0;
    std::vector<RuntimeProfileEntry> components;
};

enum class ModelCapability {
    kDraw,
};

/**
 * @brief Base class for all vision models
 *
 * @thread_safety IMPORTANT: This class is NOT thread-safe.
 *
 * Thread Safety Rules:
 * 1. load_model(), warmup(), release() must be called from a single thread
 * 2. Run() CANNOT be called concurrently
 *    on the same instance from multiple threads
 * 3. Input buffers, tracker state and profiling data belong to the model instance
 *
 * Correct Multi-threading Usage:
 * - Option 1: Create separate model instances for each thread (RECOMMENDED)
 * - Option 2: Use a thread pool with one model instance per worker thread
 * - Option 3: Protect with mutex (NOT recommended, serializes inference)
 *
 */
class BaseModel {
public:
    using PreparedImage =
        vision_operators::ImagePreprocessResult;

    explicit BaseModel(const std::string& model_path, bool lazy_load = false);
    virtual ~BaseModel();

    /**
     * @brief Load model from disk
     * @thread_safety NOT thread-safe. Must be called before any inference.
     */
    virtual void load_model() = 0;

    /**
     * @brief Warm up the model with dummy input
     * @thread_safety NOT thread-safe. Call after load_model(), before inference.
     */
    virtual void warmup();

    /**
     * @brief Release model resources
     * @thread_safety NOT thread-safe. Do not call while inference is running.
     */
    virtual void release();

    /**
     * @brief Get model capabilities
     * @thread_safety Thread-safe (read-only after construction)
     */
    virtual std::vector<ModelCapability> get_capabilities() const;

    /**
     * @brief Check if model supports a capability
     * @thread_safety Thread-safe (read-only after construction)
     */
    bool supports_capability(ModelCapability capability) const;

    /**
     * @brief Get input shape
     * @thread_safety Thread-safe after load_model() completes
     */
    virtual std::vector<int64_t> get_input_shape() const;

    /**
     * @brief Get model information
     * @thread_safety Thread-safe (read-only)
     */
    virtual std::string get_model_info() const;

    /**
     * @brief Get runtime profiling data
     * @thread_safety NOT thread-safe. Only call from the same thread that ran inference.
     */
    RuntimeProfile get_runtime_profile() const;

    /**
     * @brief Reset runtime profiling data
     * @thread_safety NOT thread-safe.
     */
    void reset_runtime_profile();

    /**
     * @brief Unified inference entry (internal; not part of public vision_service.h API).
     * @note Requires an explicit intent. Validates intent/input types, then calls RunImpl.
     * @thread_safety NOT thread-safe.
     */
    // This is the first virtual declaration; final prevents bypassing validation.
    virtual InferResponse Run(const InferRequest& request) final;  // NOLINT(readability/inheritance)

    /**
     * @brief Declared inference intents for dispatch validation.
     * @thread_safety Thread-safe (read-only after construction).
     */
    virtual std::vector<InferIntent> supported_intents() const = 0;

    /**
     * @brief Expected number of floats in the raw sequence input buffer.
     * Sequence models override this; default returns 0 (not a sequence model).
     */
    virtual size_t expected_sequence_size() const;

    /** Shape of the raw sequence buffer in caller order. Empty for other models. */
    virtual std::vector<int> expected_sequence_shape() const;

    /**
     * @brief Sequence action class names (empty unless sequence-action model).
     */
    virtual std::vector<std::string> get_sequence_class_names() const;

    /**
     * @brief Model-provided class names that are only known at runtime, e.g.
     * open-vocabulary detectors (YOLO-World) whose labels come from the active
     * text prompts rather than a static label_file_path. Empty by default;
     * VisionService::GetClassNames() falls back to this when the config
     * declares no labels.
     */
    virtual std::vector<std::string> get_dynamic_class_names() const;

    /**
     * @brief Select image preprocessing backend.
     *
     * cpu / opencl / v2d / auto. Explicit hardware backends are strict by
     * default; configure fallback before selecting a backend to opt into CPU.
     */
    virtual void configure_preprocess_backend(const std::string& backend);
    virtual void configure_preprocess_fallback(const std::string& fallback);

    /**
     * @brief Select OpenCL NV12 sampling behavior.
     *
     * "opencv_compatible" preserves conversion-before-resize semantics.
     * "fast" resizes Y/UV first and performs one color conversion.
     */
    virtual void configure_preprocess_opencl_sampling(
        const std::string& sampling);

protected:
    // Run validates the declared intent and input variant before dispatching here.
    // Models retain validation of input contents and task-specific parameters.
    virtual InferResponse RunImpl(const InferRequest& request) = 0;

    vision_operators::PreprocessFallback preprocess_fallback_{
        vision_operators::PreprocessFallback::kError};
    std::string model_path_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<int64_t> input_shape_;
    bool model_loaded_;
    bool lazy_load_;

    std::vector<const char*> input_node_names_;
    std::vector<const char*> output_node_names_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    size_t output_num_ = 0;
    Ort::AllocatorWithDefaultOptions allocator_;

    void ensure_model_loaded();

    void init_session(
        int num_threads = 4,
        const std::string& provider = "SpaceMITExecutionProvider");

    // Composite models declare all sessions before loading the first one.
    void prepare_session_configs(const std::vector<SessionRequest>& requests);
    void configure_session_options(
        Ort::SessionOptions& options, size_t session_index = 0) const;

    /**
     * @brief Run ONNX Runtime inference
     * @thread_safety NOT thread-safe: updates this model's runtime profile.
     */
    std::vector<Ort::Value> run_session(const cv::Mat& input_blob);

    // Read a finite float32 output vector. Rank-one tensors are unbatched;
    // higher ranks flatten only the first batch slot, matching single-input inference.
    static std::vector<float> read_output_vector(
        const std::vector<Ort::Value>& outputs, size_t index = 0);

    PreparedImage prepare_image(
        const ImageInput& input,
        const vision_operators::ImagePreprocessSpec& spec,
        const vision_operators::CpuImagePreprocess& cpu_preprocess);

    void enable_accelerated_image_preprocess() noexcept;

    // Creates the common non-fatal response used when a caller dispatches an
    // intent that this model does not implement.
    InferResponse unsupported_intent_response(
        InferIntent requested_intent) const;

    Ort::MemoryInfo memory_info_{nullptr};
    RuntimeProfile runtime_profile_;

    void set_runtime_preprocess_ms(double ms);
    void set_runtime_model_infer_ms(double ms);
    void set_runtime_postprocess_ms(double ms);
    void set_runtime_detect_ms(double ms);
    void set_runtime_track_ms(double ms);
    void set_runtime_total_ms(double ms);
    void add_runtime_component_timing(
        const std::string& name,
        double elapsed_ms,
        uint64_t calls = 1);

private:
    std::vector<SessionConfig> session_configs_;
    bool accelerated_image_preprocess_enabled_{false};
    vision_operators::PreprocessOpenClSampling
        preprocess_opencl_sampling_{
            vision_operators::PreprocessOpenClSampling::
                kOpenCvCompatible};
    vision_operators::ImagePreprocessDispatcher
        image_preprocess_dispatcher_;

#ifdef DEBUG
    /**
     * @brief Check thread safety in debug mode
     * @note Only active in DEBUG builds. Zero overhead in release builds.
     */
    void check_thread_safety(const char* method_name) const;

    mutable std::thread::id owner_thread_;
#else
    void check_thread_safety(const char* method_name) const {}
#endif
};

}  // namespace vision_core

#endif  // VISION_MODEL_BASE_H
