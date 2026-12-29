/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <iostream>
#include <string>
#include <variant>

#include <opencv2/imgcodecs.hpp>

#include "vision_service.h"

int main(int argc, char* argv[]) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: " << argv[0]
            << " <config_yaml> [--image <path>] [--model-path <path>] [--output <path>]\n";
        return argc < 2 ? 1 : 0;
    }
    std::string image_path, model_path;
    std::string output_path = "zerodcepp_result.png";
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--image" && i + 1 < argc) {
            image_path = argv[++i];
        } else if (arg == "--model-path" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete option: " << arg << '\n';
            return 1;
        }
    }

    auto service = VisionService::Create(argv[1], model_path);
    if (!service) {
        std::cerr << "Create failed: " << VisionService::LastCreateError() << '\n';
        return 1;
    }
    if (image_path.empty()) {
        image_path = service->GetDefaultImage();
    }
    const cv::Mat input = cv::imread(image_path, cv::IMREAD_COLOR);
    if (input.empty()) {
        std::cerr << "Cannot read image: " << image_path << '\n';
        return 1;
    }
    VisionServiceResponse response;
    if (service->Infer(input, &response) != VISION_SERVICE_OK) {
        std::cerr << "Infer failed: " << service->LastError() << '\n';
        return 1;
    }
    const auto* result = response.results.size() == 1
        ? std::get_if<vision::ImageEnhancement>(&response.results.front()) : nullptr;
    if (!result || !result->image || result->image->empty() || result->image->type() != CV_8UC3) {
        std::cerr << "No valid enhanced BGR image returned\n";
        return 1;
    }
    if (!cv::imwrite(output_path, *result->image)) {
        std::cerr << "Cannot save image: " << output_path << '\n';
        return 1;
    }
    std::cout << "Input: " << input.cols << 'x' << input.rows << ", output: " << result->image->cols
        << 'x' << result->image->rows << '\n';
    std::cout << "Result image saved to: " << output_path << '\n';
    return 0;
}
