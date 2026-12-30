/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <iomanip>
#include <iostream>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "vision_service.h"

int main(int argc, char* argv[]) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: " << argv[0]
            << " <config_yaml> [--model-path <path>] [--image <path>] [--output <path>]\n";
        return argc < 2 ? 1 : 0;
    }

    std::string model_path, image_path, output_path = "fcos_result.jpg";
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--model-path" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (option == "--image" && i + 1 < argc) {
            image_path = argv[++i];
        } else if (option == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete option: " << option << '\n';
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
    const auto image = cv::imread(image_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read image: " << image_path << '\n';
        return 1;
    }

    VisionServiceResponse response;
    if (service->Infer(image, &response) != VISION_SERVICE_OK) {
        std::cerr << "Infer failed: " << service->LastError() << '\n';
        return 1;
    }
    const auto names = service->GetClassNames();
    std::cout << "Detections: " << response.results.size() << '\n';
    for (const auto& result : response.results) {
        const int label = vision::get_label(result);
        const auto box = vision::get_bbox(result);
        const auto name = label >= 0 && static_cast<size_t>(label) < names.size()
            ? names[label] : "class " + std::to_string(label);
        std::cout << "  " << name << " (" << label << "), score: " << std::fixed << std::setprecision(4)
            << vision::get_score(result) << ", box: [" << std::setprecision(2)
            << box.x1 << ", " << box.y1 << ", " << box.x2 << ", " << box.y2 << "]\n";
    }

    cv::Mat output = image;
    if (!response.results.empty() &&
        (service->Draw(image, response, &output) != VISION_SERVICE_OK || output.empty())) {
        std::cerr << "Draw failed: " << service->LastError() << '\n';
        return 1;
    }
    if (!cv::imwrite(output_path, output)) {
        std::cerr << "Could not save: " << output_path << '\n';
        return 1;
    }
    std::cout << "Saved: " << output_path << '\n';
    return 0;
}
