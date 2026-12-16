/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef YOLO_OBB_EXAMPLE_H
#define YOLO_OBB_EXAMPLE_H

#include <iomanip>
#include <iostream>
#include <string>
#include <variant>

#include <opencv2/imgcodecs.hpp>

#include "vision_service.h"

namespace vision_example {

inline int run_yolo_obb(int argc, char* argv[], const char* default_output) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: " << argv[0]
            << " <config_yaml> [--image <path>] [--model-path <path>] [--output <path>]\n";
        return argc < 2 ? 1 : 0;
    }
    std::string model_path, image_path;
    std::string output_path = default_output;
    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--model-path" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (argument == "--image" && i + 1 < argc) {
            image_path = argv[++i];
        } else if (argument == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete option: " << argument << '\n';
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
    const cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Cannot read image: " << image_path << '\n';
        return 1;
    }
    VisionServiceResponse response;
    if (service->Infer(image, &response) != VISION_SERVICE_OK) {
        std::cerr << "Infer failed: " << service->LastError() << '\n';
        return 1;
    }
    const auto names = service->GetClassNames();
    std::cout << "Detected " << response.results.size() << " objects\n" << std::fixed;
    for (const auto& item : response.results) {
        const auto* detection = std::get_if<vision::OrientedDetection>(&item);
        if (!detection || detection->label < 0 || static_cast<size_t>(detection->label) >= names.size()) {
            std::cerr << "Invalid oriented detection result or missing class labels\n";
            return 1;
        }
        std::cout << names[detection->label] << ' ' << std::setprecision(6) << detection->score << ':';
        for (const auto& p : detection->corners) {
            std::cout << ' ' << std::setprecision(2) << '(' << p.x << ',' << p.y << ')';
        }
        std::cout << '\n';
    }
    cv::Mat drawn;
    if (service->Draw(image, response, &drawn) != VISION_SERVICE_OK) {
        std::cerr << "Draw failed: " << service->LastError() << '\n';
        return 1;
    }
    if (!cv::imwrite(output_path, drawn)) {
        std::cerr << "Cannot save image: " << output_path << '\n';
        return 1;
    }
    std::cout << "Result image saved to: " << output_path << '\n';
    return 0;
}

}  // namespace vision_example

#endif  // YOLO_OBB_EXAMPLE_H
