/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef BENCHMARK_SCENARIO_H
#define BENCHMARK_SCENARIO_H

#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "vision_service.h"

namespace vision_benchmark {

struct ScenarioOverrides {
    std::string input_path;
    std::string input_path2;
    std::string text;
    bool include_feature_extraction = false;
};

// Supplies task-correct requests and runs the selected workload. Input decoding
// and tracker initialization are outside the timed workload.
class BenchmarkScenario {
public:
    virtual ~BenchmarkScenario() = default;

    virtual const char *name() const = 0;
    virtual std::string input_description() const = 0;
    virtual const char *measured_scope() const = 0;

    // Initialize stateful models outside warmup and timed runs.
    virtual bool Initialize(VisionService *service, std::string *error) = 0;

    // Prepare the next request. For video scenarios this decodes the next
    // sequential frame before timing starts.
    virtual bool NextRequest(VisionServiceRequest *request,
                            std::string *error) = 0;

    virtual VisionServiceStatus Infer(
        VisionService &service, const VisionServiceRequest &request,
        VisionServiceResponse *response) {
        return service.Infer(request, response);
    }

    // Some workloads run additional models before the main service.
    virtual void AddAuxiliaryTiming(VisionServiceTiming &,
                                    VisionServiceProfile &) const {}

    // Image corresponding to the most recently prepared request. It is used
    // only for separately reported Draw() timing.
    virtual const cv::Mat &draw_image() const = 0;

    // Optional second image for embedding similarity after the timed runs.
    virtual const cv::Mat *comparison_image() const { return nullptr; }
};

// Reads the optional top-level `benchmark.scenario` declaration and builds a
// scenario. Configs without a declaration use the normal single-image path.
std::unique_ptr<BenchmarkScenario>
CreateBenchmarkScenario(const std::string &config_path,
                        const ScenarioOverrides &overrides,
                        VisionService *service, std::string *error);

} // namespace vision_benchmark

#endif // BENCHMARK_SCENARIO_H
