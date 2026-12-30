/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <exception>
#include <iostream>
#include <string>
#include <variant>

#include <opencv2/imgcodecs.hpp>

#include "vision_service.h"

namespace {
void usage(const char* program) {
    std::cout << "Usage: " << program << " <config_yaml> [options]\n"
        << "  --model-path <path>  Override model_path\n"
        << "  --image <path>       Default: test_image from YAML\n"
        << "  --output <path>      Default: deeplabv3_result.jpg\n"
        << "  --help               Show help\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        usage(argv[0]);
        return argc < 2 ? 1 : 0;
    }
    std::string model_path, image_path, output_path = "deeplabv3_result.jpg";
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--help") {
            usage(argv[0]);
            return 0;
        }
        if (i + 1 < argc && option == "--model-path") {
            model_path = argv[++i];
        } else if (i + 1 < argc && option == "--image") {
            image_path = argv[++i];
        } else if (i + 1 < argc && option == "--output") {
            output_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete option: " << option << '\n';
            return 1;
        }
    }
    try {
        auto service = VisionService::Create(argv[1], model_path);
        if (!service) {
            std::cerr << VisionService::LastCreateError() << '\n';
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
            std::cerr << service->LastError() << '\n';
            return 1;
        }
        const auto names = service->GetClassNames();
        for (const auto& item : response.results) {
            const auto* segmentation = std::get_if<vision::Segmentation>(&item);
            if (!segmentation || !segmentation->mask || segmentation->mask->empty()) {
                std::cerr << "No valid segmentation mask returned\n";
                return 1;
            }
            const auto label = static_cast<size_t>(segmentation->label);
            const auto name = label < names.size() ? names[label] : std::to_string(segmentation->label);
            std::cout << name << ": " << cv::countNonZero(*segmentation->mask) << " pixels\n";
        }
        cv::Mat output;
        if (response.results.empty()) {
            output = image;
        } else if (service->Draw(image, response, &output) != VISION_SERVICE_OK) {
            std::cerr << service->LastError() << '\n';
            return 1;
        }
        if (!cv::imwrite(output_path, output)) {
            std::cerr << "Could not save: " << output_path << '\n';
            return 1;
        }
        std::cout << "Saved: " << output_path << " (" << response.results.size()
            << " foreground class masks)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
