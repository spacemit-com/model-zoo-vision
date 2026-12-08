/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "vision_service.h"

namespace {

void usage(const char* program) {
    std::cout << "Usage: " << program << " <config_yaml> [--image <path>] [--image2 <path>] [--model-path <path>]\n";
}

std::vector<float> extract(VisionService& service, const std::string& path) {
    VisionServiceResponse response;
    if (service.Infer(path, &response) != VISION_SERVICE_OK) {
        throw std::runtime_error(service.LastError());
    }
    if (response.results.size() != 1) {
        throw std::runtime_error("Expected one image embedding");
    }
    const auto* result = std::get_if<vision::Embedding>(&response.results.front());
    if (!result || result->embedding.size() != 384) {
        throw std::runtime_error("Expected a 384-dimensional DINOv2 embedding");
    }
    return result->embedding;
}

void print_embedding(const std::string& path, const std::vector<float>& embedding) {
    double norm = 0;
    for (float value : embedding) {
        norm += static_cast<double>(value) * value;
    }
    std::cout << "Image: " << path << "\nEmbedding dimension: " << embedding.size() << "\nL2 norm: " << std::fixed
        << std::setprecision(6) << std::sqrt(norm) << "\nFirst 8 values:";
    for (size_t i = 0; i < std::min<size_t>(8, embedding.size()); ++i) {
        std::cout << ' ' << embedding[i];
    }
    std::cout << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
        usage(argv[0]);
        return argc < 2 ? 1 : 0;
    }
    try {
        std::string image, image2, model;
        for (int i = 2; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--help" || argument == "-h") {
                usage(argv[0]);
                return 0;
            }
            if ((argument != "--image" && argument != "--image2" && argument != "--model-path") || i + 1 == argc) {
                throw std::invalid_argument("Unknown or incomplete argument: " + argument);
            }
            const std::string value = argv[++i];
            if (argument == "--image") {
                image = value;
            } else if (argument == "--image2") {
                image2 = value;
            } else {
                model = value;
            }
        }
        auto service = VisionService::Create(argv[1], model);
        if (!service) {
            throw std::runtime_error(VisionService::LastCreateError());
        }
        if (image.empty()) {
            image = service->GetDefaultImage();
        }
        if (image.empty()) {
            throw std::invalid_argument("Provide --image or set test_image in config");
        }
        const auto first = extract(*service, image);
        print_embedding(image, first);
        if (image2.empty()) {
            image2 = service->GetConfigPathValue("test_image2");
        }
        if (!image2.empty()) {
            const auto second = extract(*service, image2);
            print_embedding(image2, second);
            std::cout << "Cosine similarity: " << VisionService::EmbeddingSimilarity(first, second) << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
