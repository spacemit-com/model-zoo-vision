/*
 * Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "vision_service.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// Legacy flat result type for backward-compatible Python API (x1/y1/x2/y2/...).
struct PyFlatResult {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int label = -1;
    int track_id = -1;
    std::vector<vision::KeyPoint> keypoints;
    cv::Mat mask;
    std::vector<float> class_scores;
    std::string text;                          // OCR: recognized string
    std::vector<vision::KeyPoint> polygon;     // OCR and oriented detection corners
    cv::Mat disparity;
    cv::Mat depth;
    cv::Mat image;
    std::vector<float> descriptors;
    int descriptor_dim = 0;
    int image_width = 0;
    int image_height = 0;
    std::string feature_type;
    int query_index = -1;
    int train_index = -1;
    vision::KeyPoint query_point;
    vision::KeyPoint train_point;
};

PyFlatResult ToFlatResult(const vision::Result& r) {
    PyFlatResult out{};
    out.score = vision::get_score(r);
    out.label = vision::get_label(r);
    out.track_id = vision::get_track_id(r);
    const vision::BoundingBox bbox = vision::get_bbox(r);
    out.x1 = bbox.x1;
    out.y1 = bbox.y1;
    out.x2 = bbox.x2;
    out.y2 = bbox.y2;

    if (const vision::Pose* p = std::get_if<vision::Pose>(&r)) {
        out.keypoints = p->keypoints;
    } else if (const vision::Segmentation* s = std::get_if<vision::Segmentation>(&r)) {
        if (s->mask && !s->mask->empty()) {
            // Share immutable native storage; NumPy getters still return copies.
            out.mask = *s->mask;
        }
    } else if (const vision::Classification* c = std::get_if<vision::Classification>(&r)) {
        out.class_scores = c->class_scores;
    } else if (const vision::Action* a = std::get_if<vision::Action>(&r)) {
        out.class_scores = a->class_scores;
    } else if (const vision::Text* t = std::get_if<vision::Text>(&r)) {
        out.text = t->text;
        out.polygon = t->polygon;
    } else if (const auto* obb = std::get_if<vision::OrientedDetection>(&r)) {
        out.polygon.reserve(obb->corners.size());
        for (const auto& corner : obb->corners) {
            out.polygon.push_back({corner.x, corner.y, 0.0F});
        }
    } else if (const vision::Disparity* d = std::get_if<vision::Disparity>(&r)) {
        if (d->map && !d->map->empty()) {
            out.disparity = *d->map;
        }
    } else if (const vision::DepthMap* d = std::get_if<vision::DepthMap>(&r)) {
        if (d->map && !d->map->empty()) {
            out.depth = *d->map;
        }
    } else if (const auto* sr = std::get_if<vision::SuperResolution>(&r)) {
        if (sr->image) {
            out.image = *sr->image;
        }
    } else if (const auto* enhanced = std::get_if<vision::ImageEnhancement>(&r)) {
        if (enhanced->image) {
            out.image = *enhanced->image;
        }
    } else if (const vision::LocalFeatures* f =
                std::get_if<vision::LocalFeatures>(&r)) {
        out.keypoints = f->keypoints;
        out.descriptors = f->descriptors;
        out.descriptor_dim = f->descriptor_dim;
        out.image_width = f->image_width;
        out.image_height = f->image_height;
        out.feature_type = f->feature_type;
    } else if (const vision::FeatureMatch* match =
                std::get_if<vision::FeatureMatch>(&r)) {
        out.query_index = match->query_index;
        out.train_index = match->train_index;
        out.query_point = match->query_point;
        out.train_point = match->train_point;
    }
    return out;
}

std::vector<PyFlatResult> FlattenResults(const vision::ResultList& results) {
    std::vector<PyFlatResult> flat;
    flat.reserve(results.size());
    for (const vision::Result& r : results) {
        flat.push_back(ToFlatResult(r));
    }
    return flat;
}

// Python responses are immutable after inference. Cache the owned flat
// snapshot once; returned flat objects and NumPy properties remain copies.
struct PyResponse : VisionServiceLabeledResponse {
    const std::vector<PyFlatResult>& FlatResults() const {
        if (!flat_results_) flat_results_ = FlattenResults(results);
        return *flat_results_;
    }

private:
    mutable std::optional<std::vector<PyFlatResult>> flat_results_;
};

template <typename Callable>
auto CallWithoutGil(Callable&& call) {
    py::gil_scoped_release release;
    return std::forward<Callable>(call)();
}

py::tuple MakeFlatResponse(VisionServiceStatus status, PyResponse response) {
    // The response is still local here, so its first snapshot can be built
    // without the GIL. Published response caches are only accessed with it.
    const auto* flat = CallWithoutGil([&] { return &response.FlatResults(); });
    py::object results = py::cast(*flat, py::return_value_policy::copy);
    return py::make_tuple(status, std::move(results), std::move(response));
}

VisionServiceInferParams MakeParams(
    std::optional<float> conf,
    std::optional<float> iou,
    VisionServiceInferParams params) {
    // Explicit legacy arguments override the copied params, including default
    // sentinels (0/negative). Never mutate the caller's reusable params object.
    if (conf.has_value()) params.conf_threshold = *conf;
    if (iou.has_value()) params.iou_threshold = *iou;
    return params;
}

cv::Mat NumpyToMatBgr(const py::array& arr) {
    py::buffer_info info = arr.request();
    if (info.ndim != 3) {
        throw std::invalid_argument("image must be a 3-D array HxWx3 (BGR uint8)");
    }
    if (info.shape[2] != 3) {
        throw std::invalid_argument("image must have 3 channels (BGR)");
    }
    if (info.itemsize != 1 || info.format != py::format_descriptor<uint8_t>::format()) {
        throw std::invalid_argument("image dtype must be uint8");
    }
    if (info.shape[0] > std::numeric_limits<int>::max() ||
        info.shape[1] > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("image dimensions exceed OpenCV limits");
    }
    if ((arr.flags() & py::array::c_style) == 0) {
        throw std::invalid_argument("image must be C-contiguous HxWx3 (use numpy.ascontiguousarray)");
    }
    const int rows = static_cast<int>(info.shape[0]);
    const int cols = static_cast<int>(info.shape[1]);
    return cv::Mat(rows, cols, CV_8UC3, info.ptr);
}

py::array_t<uint8_t> MatToNumpyBGR(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array_t<uint8_t>();
    }
    if (mat.type() != CV_8UC3) {
        throw std::runtime_error("internal: expected BGR uint8 output");
    }
    const ssize_t h = mat.rows;
    const ssize_t w = mat.cols;
    const ssize_t c = 3;
    py::array_t<uint8_t> out({h, w, c});
    py::buffer_info dst = out.request();
    cv::Mat dst_wrapped(static_cast<int>(h), static_cast<int>(w), CV_8UC3, dst.ptr);
    mat.copyTo(dst_wrapped);
    return out;
}

py::array MatToNumpy(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array();
    }
    cv::Mat contiguous = mat.isContinuous() ? mat : mat.clone();
    if (contiguous.type() == CV_32FC1) {
        py::array_t<float> out({contiguous.rows, contiguous.cols});
        py::buffer_info dst = out.request();
        cv::Mat dst_wrapped(
            contiguous.rows, contiguous.cols, CV_32FC1, dst.ptr);
        contiguous.copyTo(dst_wrapped);
        return out;
    }
    const int channels = contiguous.channels();
    if (channels == 1) {
        py::array_t<uint8_t> out({contiguous.rows, contiguous.cols});
        py::buffer_info dst = out.request();
        cv::Mat dst_wrapped(contiguous.rows, contiguous.cols, CV_8UC1, dst.ptr);
        contiguous.copyTo(dst_wrapped);
        return out;
    }
    if (channels == 3) {
        return MatToNumpyBGR(contiguous);
    }
    throw std::runtime_error("unsupported cv::Mat channels in VisionServiceResult.mask");
}

cv::Mat NumpyToMat(const py::array& obj) {
    py::buffer_info info = obj.request();
    if (info.itemsize != 1 || info.format != py::format_descriptor<uint8_t>::format()) {
        throw std::invalid_argument("mask dtype must be uint8");
    }
    if (info.ndim == 2) {
        if (info.shape[0] > std::numeric_limits<int>::max() ||
            info.shape[1] > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("mask dimensions exceed OpenCV limits");
        }
        if ((obj.flags() & py::array::c_style) == 0) {
            throw std::invalid_argument(
                "mask must be C-contiguous (use numpy.ascontiguousarray)");
        }
        const int rows = static_cast<int>(info.shape[0]);
        const int cols = static_cast<int>(info.shape[1]);
        return cv::Mat(rows, cols, CV_8UC1, info.ptr).clone();
    }
    if (info.ndim == 3 && info.shape[2] == 3) {
        return NumpyToMatBgr(obj).clone();
    }
    throw std::invalid_argument("mask must be HxW or HxWx3 uint8 numpy array");
}

template <typename Result>
const Result* RequireSingleResult(
    VisionServiceStatus status, const VisionServiceResponse& response,
    const char* method, const char* result_name) {
    if (status != VISION_SERVICE_OK) {
        return nullptr;
    }
    if (response.results.size() == 1) {
        if (const auto* result = std::get_if<Result>(&response.results.front())) {
            return result;
        }
    }
    throw std::invalid_argument(
        std::string(method) + " requires exactly one " + result_name +
        " result; check the configured model task");
}

template <typename Result>
py::object ExtractDenseMap(
    VisionServiceStatus status, const VisionServiceResponse& response,
    const char* method, const char* result_name) {
    const auto* result = RequireSingleResult<Result>(
        status, response, method, result_name);
    if (result == nullptr) {
        return py::none();
    }
    if (!result->map || result->map->empty() || result->map->type() != CV_32FC1) {
        throw std::runtime_error(
            std::string(method) + " returned an invalid float32 map");
    }
    return MatToNumpy(*result->map);
}

const std::vector<float>& ExtractEmbedding(
    VisionServiceStatus status, const VisionServiceResponse& response) {
    const auto* result = RequireSingleResult<vision::Embedding>(
        status, response, "infer_embedding", "Embedding");
    if (result != nullptr) {
        return result->embedding;
    }
    static const std::vector<float> empty;
    return empty;
}

const std::vector<float>& ExtractClassScores(const VisionServiceResponse& response) {
    if (response.results.empty()) {
        static const std::vector<float> empty;
        return empty;
    }
    if (const vision::Action* a = std::get_if<vision::Action>(&response.results.front())) {
        return a->class_scores;
    }
    if (const vision::Classification* c = std::get_if<vision::Classification>(&response.results.front())) {
        return c->class_scores;
    }
    throw std::runtime_error("infer_sequence: model did not return an Action/Classification result");
}

}  // namespace

PYBIND11_MODULE(_vision_service_cpp, m) {
    m.doc() = "Bindings for C++ VisionService (libvision).";

    py::enum_<VisionServiceStatus>(m, "VisionServiceStatus")
        .value("OK", VISION_SERVICE_OK)
        .value("INVALID_ARGUMENT", VISION_SERVICE_INVALID_ARGUMENT)
        .value("CREATE_FAILED", VISION_SERVICE_CREATE_FAILED)
        .value("INFER_FAILED", VISION_SERVICE_INFER_FAILED)
        .value("IO_FAILED", VISION_SERVICE_IO_FAILED)
        .export_values();

    py::class_<vision::KeyPoint>(m, "VisionServiceKeypoint")
        .def(py::init<>())
        .def_readwrite("x", &vision::KeyPoint::x)
        .def_readwrite("y", &vision::KeyPoint::y)
        .def_readwrite("visibility", &vision::KeyPoint::visibility);

    py::class_<vision::LocalFeatures>(m, "VisionServiceLocalFeatures")
        .def(py::init<>())
        .def_readwrite("keypoints", &vision::LocalFeatures::keypoints)
        .def_readwrite("descriptors", &vision::LocalFeatures::descriptors)
        .def_readwrite(
            "descriptor_dim", &vision::LocalFeatures::descriptor_dim)
        .def_readwrite("image_width", &vision::LocalFeatures::image_width)
        .def_readwrite("image_height", &vision::LocalFeatures::image_height)
        .def_readwrite("feature_type", &vision::LocalFeatures::feature_type)
        .def_readwrite("score", &vision::LocalFeatures::score)
        .def_readwrite("label", &vision::LocalFeatures::label);

    py::class_<PyFlatResult>(m, "VisionServiceResult")
        .def_readwrite("x1", &PyFlatResult::x1)
        .def_readwrite("y1", &PyFlatResult::y1)
        .def_readwrite("x2", &PyFlatResult::x2)
        .def_readwrite("y2", &PyFlatResult::y2)
        .def_readwrite("score", &PyFlatResult::score)
        .def_readwrite("label", &PyFlatResult::label)
        .def_readwrite("track_id", &PyFlatResult::track_id)
        .def_readwrite("keypoints", &PyFlatResult::keypoints)
        .def_readwrite("class_scores", &PyFlatResult::class_scores)
        .def_readwrite("text", &PyFlatResult::text)
        .def_readwrite("polygon", &PyFlatResult::polygon)
        .def_readwrite("descriptors", &PyFlatResult::descriptors)
        .def_readwrite("descriptor_dim", &PyFlatResult::descriptor_dim)
        .def_readwrite("image_width", &PyFlatResult::image_width)
        .def_readwrite("image_height", &PyFlatResult::image_height)
        .def_readwrite("feature_type", &PyFlatResult::feature_type)
        .def_readwrite("query_index", &PyFlatResult::query_index)
        .def_readwrite("train_index", &PyFlatResult::train_index)
        .def_readwrite("query_point", &PyFlatResult::query_point)
        .def_readwrite("train_point", &PyFlatResult::train_point)
        .def_property(
            "mask",
            [](const PyFlatResult& r) -> py::object {
                if (r.mask.empty()) {
                    return py::none();
                }
                return MatToNumpy(r.mask);
            },
            [](PyFlatResult& r, const py::object& obj) {
                if (obj.is_none()) {
                    r.mask = cv::Mat();
                    return;
                }
                r.mask = NumpyToMat(obj.cast<py::array>());
            })
        .def_property_readonly(
            "disparity",
            [](const PyFlatResult& r) -> py::object {
                if (r.disparity.empty()) {
                    return py::none();
                }
                return MatToNumpy(r.disparity);
            })
        .def_property_readonly(
            "depth",
            [](const PyFlatResult& r) -> py::object {
                if (r.depth.empty()) {
                    return py::none();
                }
                return MatToNumpy(r.depth);
            })
        .def_property_readonly(
            "image",
            [](const PyFlatResult& r) -> py::object {
                if (r.image.empty()) {
                    return py::none();
                }
                return MatToNumpy(r.image);
            })
        .def("__repr__", [](const PyFlatResult& r) {
            return "<VisionServiceResult x1=" + std::to_string(r.x1) + " y1=" + std::to_string(r.y1) +
                " x2=" + std::to_string(r.x2) + " y2=" + std::to_string(r.y2) +
                " score=" + std::to_string(r.score) + " label=" + std::to_string(r.label) +
                " track_id=" + std::to_string(r.track_id) +
                " keypoints=" + std::to_string(r.keypoints.size()) +
                " class_scores=" + std::to_string(r.class_scores.size()) +
                " has_mask=" + (r.mask.empty() ? "false" : "true") + ">";
        });

    py::class_<VisionServiceInferParams>(m, "VisionServiceInferParams")
        .def(py::init<>())
        .def_readwrite("conf_threshold", &VisionServiceInferParams::conf_threshold)
        .def_readwrite("iou_threshold", &VisionServiceInferParams::iou_threshold)
        .def_readwrite("top_k", &VisionServiceInferParams::top_k)
        .def_readwrite("kp_threshold", &VisionServiceInferParams::kp_threshold)
        .def_readwrite("mask_threshold", &VisionServiceInferParams::mask_threshold)
        .def_readwrite("max_det", &VisionServiceInferParams::max_det);

    py::class_<PyResponse>(m, "VisionServiceResponse")
        .def(py::init<>())
        .def_readonly("ok", &VisionServiceResponse::ok)
        .def_readonly("error_message", &VisionServiceResponse::error_message)
        .def_readonly("class_names", &VisionServiceLabeledResponse::class_names)
        .def_property_readonly(
            "flat_results",
            [](const PyResponse& r) { return r.FlatResults(); })
        .def_property_readonly(
            "results",
            [](const PyResponse& r) { return r.FlatResults(); });

    py::class_<VisionServiceProfileEntry>(m, "VisionServiceProfileEntry")
        .def_readonly("name", &VisionServiceProfileEntry::name)
        .def_readonly("total_ms", &VisionServiceProfileEntry::total_ms)
        .def_readonly("calls", &VisionServiceProfileEntry::calls);

    py::class_<VisionServiceProfile>(m, "VisionServiceProfile")
        .def_readonly("components", &VisionServiceProfile::components);

    py::class_<VisionServiceTiming>(m, "VisionServiceTiming")
        .def_readwrite("preprocess_ms", &VisionServiceTiming::preprocess_ms)
        .def_readwrite("model_infer_ms", &VisionServiceTiming::model_infer_ms)
        .def_readwrite("postprocess_ms", &VisionServiceTiming::postprocess_ms)
        .def_readwrite("detect_ms", &VisionServiceTiming::detect_ms)
        .def_readwrite("track_ms", &VisionServiceTiming::track_ms)
        .def_readwrite("infer_ms", &VisionServiceTiming::infer_ms)
        .def_readwrite("draw_ms", &VisionServiceTiming::draw_ms)
        .def_readwrite("embedding_ms", &VisionServiceTiming::embedding_ms)
        .def_readwrite("sequence_ms", &VisionServiceTiming::sequence_ms);

    py::class_<VisionServiceTimingOptions>(m, "VisionServiceTimingOptions")
        .def(py::init<>())
        .def_readwrite("enabled", &VisionServiceTimingOptions::enabled)
        .def_readwrite("print_to_stdout", &VisionServiceTimingOptions::print_to_stdout);

    py::class_<VisionService>(m, "VisionService",
        "Native service: callers must serialize operations on each instance.")
        .def_static(
            "create",
            [](const std::string& config_path, const std::string& model_path_override, bool lazy_load) {
                auto svc = CallWithoutGil([&] {
                    return VisionService::Create(config_path, model_path_override, lazy_load);
                });
                if (!svc) {
                    throw py::value_error(VisionService::LastCreateError());
                }
                return svc;
            },
            py::arg("config_path"),
            py::arg("model_path_override") = std::string(),
            py::arg("lazy_load") = false)
        .def_static("last_create_error", []() { return VisionService::LastCreateError(); })
        .def(
            "infer",
            [](VisionService& self, const std::string& path, const VisionServiceInferParams& params) {
                PyResponse response;
                const auto options = params;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.Infer(path, response, options);
                });
                return py::make_tuple(st, std::move(response));
            },
            py::arg("image_path"),
            py::arg("params") = VisionServiceInferParams{})
        .def(
            "infer",
            [](VisionService& self, const py::array& arr, const VisionServiceInferParams& params) {
                cv::Mat mat = NumpyToMatBgr(arr);
                PyResponse response;
                const auto options = params;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.Infer(mat, response, options);
                });
                return py::make_tuple(st, std::move(response));
            },
            py::arg("image_bgr_uint8"),
            py::arg("params") = VisionServiceInferParams{})
        .def(
            "infer_image",
            [](VisionService& self, const std::string& path,
                std::optional<float> conf, std::optional<float> iou,
                const VisionServiceInferParams& params) {
                PyResponse response;
                const auto options = MakeParams(conf, iou, params);
                const VisionServiceStatus st =
                    CallWithoutGil([&] {
                        return self.Infer(path, response, options);
                    });
                return MakeFlatResponse(st, std::move(response));
            },
            py::arg("image_path"),
            py::arg("conf") = py::none(),
            py::arg("iou") = py::none(),
            py::kw_only(),
            py::arg("params") = VisionServiceInferParams{})
        .def(
            "infer_image",
            [](VisionService& self, const py::array& arr,
                std::optional<float> conf, std::optional<float> iou,
                const VisionServiceInferParams& params) {
                cv::Mat mat = NumpyToMatBgr(arr);
                PyResponse response;
                const auto options = MakeParams(conf, iou, params);
                const VisionServiceStatus st =
                    CallWithoutGil([&] {
                        return self.Infer(mat, response, options);
                    });
                return MakeFlatResponse(st, std::move(response));
            },
            py::arg("image_bgr_uint8"),
            py::arg("conf") = py::none(),
            py::arg("iou") = py::none(),
            py::kw_only(),
            py::arg("params") = VisionServiceInferParams{})
        .def(
            // Open-vocabulary variant (e.g. YOLO-World): pass text prompts.
            // Empty prompts -> use the model's configured default vocabulary.
            "infer_image_prompts",
            [](VisionService& self, const py::array& arr,
                const std::vector<std::string>& prompts,
                std::optional<float> conf, std::optional<float> iou,
                const VisionServiceInferParams& params) {
                cv::Mat mat = NumpyToMatBgr(arr);
                VisionServiceRequest request{};
                request.image = mat;
                request.prompts = prompts;
                request.params = MakeParams(conf, iou, params);
                PyResponse response;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.Infer(request, response);
                });
                return MakeFlatResponse(st, std::move(response));
            },
            py::arg("image_bgr_uint8"),
            py::arg("prompts"),
            py::arg("conf") = py::none(),
            py::arg("iou") = py::none(),
            py::kw_only(),
            py::arg("params") = VisionServiceInferParams{})
        .def(
            "infer_image_visual_prompts",
            [](VisionService& self, const py::array& image,
                const std::vector<std::string>& prompts,
                const py::list& references,
                std::optional<float> conf, std::optional<float> iou,
                const VisionServiceInferParams& params) {
                VisionServiceRequest request{};
                request.image = NumpyToMatBgr(image);
                request.prompts = prompts;
                request.params = MakeParams(conf, iou, params);
                for (const auto& entry : references) {
                    const auto reference = py::cast<py::dict>(entry);
                    if (!reference.contains("class_name") ||
                        !reference.contains("image") ||
                        !reference.contains("bboxes")) {
                        throw std::invalid_argument(
                            "Visual prompt needs class_name, image and bboxes");
                    }
                    vision::VisualPrompt visual;
                    visual.class_name =
                        reference["class_name"].cast<std::string>();
                    visual.image = NumpyToMatBgr(
                        reference["image"].cast<py::array>());
                    const auto boxes = reference["bboxes"].cast<
                        std::vector<std::vector<float>>>();
                    for (const auto& box : boxes) {
                        if (box.size() != 4) {
                            throw std::invalid_argument(
                                "Each visual box must have 4 coordinates");
                        }
                        visual.bboxes.push_back(
                            {box[0], box[1], box[2], box[3]});
                    }
                    request.visual_prompts.push_back(std::move(visual));
                }
                PyResponse response;
                const auto status = CallWithoutGil([&] {
                    return self.Infer(request, response);
                });
                return MakeFlatResponse(status, std::move(response));
            },
            py::arg("image_bgr_uint8"), py::arg("prompts"),
            py::arg("visual_prompts"),
            py::arg("conf") = py::none(), py::arg("iou") = py::none(),
            py::kw_only(), py::arg("params") = VisionServiceInferParams{})
        .def(
            "infer_image_points",
            [](VisionService& self, const py::array& arr,
                const std::vector<std::vector<float>>& points,
                const std::vector<int>& labels,
                const VisionServiceInferParams& params) {
                VisionServiceRequest request{};
                request.image = NumpyToMatBgr(arr);
                request.params = params;
                for (const auto& point : points) {
                    if (point.size() != 2) {
                        throw std::invalid_argument(
                            "Each point must contain x,y");
                    }
                    request.point_coords.emplace_back(point[0], point[1]);
                }
                request.point_labels = labels;
                PyResponse response;
                const auto status = CallWithoutGil([&] {
                    return self.Infer(request, response);
                });
                return MakeFlatResponse(status, std::move(response));
            },
            py::arg("image_bgr_uint8"),
            py::arg("points"),
            py::arg("labels"),
            py::kw_only(),
            py::arg("params") = VisionServiceInferParams{})
        .def(
            "infer_stereo",
            [](VisionService& self,
                const py::array& left,
                const py::array& right) {
                cv::Mat left_mat = NumpyToMatBgr(left);
                cv::Mat right_mat = NumpyToMatBgr(right);
                VisionServiceRequest request{};
                request.image = left_mat;
                request.image2 = right_mat;
                PyResponse response;
                const VisionServiceStatus status =
                    CallWithoutGil([&] {
                        return self.Infer(request, response);
                    });
                py::object disparity = ExtractDenseMap<vision::Disparity>(
                    status, response, "infer_stereo", "Disparity");
                return py::make_tuple(status, std::move(disparity), std::move(response));
            },
            py::arg("left_bgr_uint8"),
            py::arg("right_bgr_uint8"))
        .def(
            "infer_depth",
            [](VisionService& self, const py::array& image) {
                cv::Mat mat = NumpyToMatBgr(image);
                PyResponse response;
                const VisionServiceStatus status =
                    CallWithoutGil([&] {
                        return self.Infer(mat, response);
                    });
                py::object depth = ExtractDenseMap<vision::DepthMap>(
                    status, response, "infer_depth", "DepthMap");
                return py::make_tuple(status, std::move(depth), std::move(response));
            },
            py::arg("image_bgr_uint8"))
        .def(
            "extract_local_features",
            [](VisionService& self, const py::array& image) {
                cv::Mat mat = NumpyToMatBgr(image);
                PyResponse response;
                const VisionServiceStatus status =
                    CallWithoutGil([&] {
                        return self.Infer(mat, response);
                    });
                vision::LocalFeatures features;
                const auto* value = RequireSingleResult<vision::LocalFeatures>(
                    status, response, "extract_local_features", "LocalFeatures");
                if (value != nullptr) {
                    features = *value;
                }
                return py::make_tuple(status, std::move(features), std::move(response));
            },
            py::arg("image_bgr_uint8"))
        .def(
            "match_local_features",
            [](VisionService& self,
                const vision::LocalFeatures& query,
                const vision::LocalFeatures& train) {
                VisionServiceRequest request{};
                request.local_features0 = &query;
                request.local_features1 = &train;
                PyResponse response;
                const VisionServiceStatus status =
                    CallWithoutGil([&] {
                        return self.Infer(request, response);
                    });
                return MakeFlatResponse(status, std::move(response));
            },
            py::arg("query"),
            py::arg("train"))
        .def(
            "track",
            [](VisionService& self,
                const py::array& image,
                const std::vector<float>& initial_bbox_xyxy) {
                if (!initial_bbox_xyxy.empty() &&
                    initial_bbox_xyxy.size() != 4) {
                    throw std::invalid_argument(
                        "initial_bbox_xyxy must be empty or have four values");
                }
                cv::Mat mat = NumpyToMatBgr(image);
                VisionServiceRequest request{};
                request.image = mat;
                if (!initial_bbox_xyxy.empty()) {
                    request.has_initial_bbox = true;
                    request.initial_bbox = {
                        initial_bbox_xyxy[0],
                        initial_bbox_xyxy[1],
                        initial_bbox_xyxy[2],
                        initial_bbox_xyxy[3]};
                }
                PyResponse response;
                const VisionServiceStatus status =
                    CallWithoutGil([&] {
                        return self.Infer(request, response);
                    });
                return MakeFlatResponse(status, std::move(response));
            },
            py::arg("image_bgr_uint8"),
            py::arg("initial_bbox_xyxy") = std::vector<float>{})
        .def(
            "infer_embedding",
            [](VisionService& self, const std::string& path) {
                PyResponse response;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.Infer(path, response);
                });
                py::object values = py::cast(ExtractEmbedding(st, response));
                return py::make_tuple(st, std::move(values), std::move(response));
            },
            py::arg("image_path"))
        .def(
            "infer_embedding",
            [](VisionService& self, const py::array& arr) {
                cv::Mat mat = NumpyToMatBgr(arr);
                PyResponse response;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.Infer(mat, response);
                });
                py::object values = py::cast(ExtractEmbedding(st, response));
                return py::make_tuple(st, std::move(values), std::move(response));
            },
            py::arg("image_bgr_uint8"))
        .def(
            "encode_text",
            [](VisionService& self, const std::string& text) {
                std::vector<float> embedding;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.EncodeText(text, &embedding);
                });
                return py::make_tuple(st, embedding);
            },
            py::arg("text"))
        .def_static(
            "embedding_similarity",
            [](const std::vector<float>& a, const std::vector<float>& b) {
                return VisionService::EmbeddingSimilarity(a, b);
            },
            py::arg("embedding_a"),
            py::arg("embedding_b"))
        .def(
            "infer_sequence",
            [](VisionService& self, py::array_t<float> pts, int image_width, int image_height) {
                py::buffer_info info = pts.request();
                if (info.ndim != 1) {
                    throw std::invalid_argument("pts must be a 1-D float32 array");
                }
                if (info.itemsize != static_cast<ssize_t>(sizeof(float))) {
                    throw std::invalid_argument("pts dtype must be float32");
                }
                if (info.strides[0] != static_cast<ssize_t>(sizeof(float))) {
                    throw std::invalid_argument("pts must be C-contiguous");
                }
                if (info.shape[0] == 0) {
                    throw std::invalid_argument("pts must not be empty");
                }
                if (info.shape[0] > std::numeric_limits<int>::max()) {
                    throw std::invalid_argument("pts length exceeds sequence_count limits");
                }
                VisionServiceRequest request{};
                request.sequence_pts = static_cast<const float*>(info.ptr);
                request.sequence_count = static_cast<int>(info.shape[0]);
                request.sequence_width = image_width;
                request.sequence_height = image_height;
                PyResponse response;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.Infer(request, response);
                });
                py::object values = py::cast(ExtractClassScores(response));
                return py::make_tuple(st, std::move(values), std::move(response));
            },
            py::arg("pts"),
            py::arg("image_width"),
            py::arg("image_height"))
        .def("get_class_names", &VisionService::GetClassNames)
        .def(
            "get_sequence_class_names",
            &VisionService::GetClassNames,
            "Deprecated alias for get_class_names().")
        .def(
            "get_fall_down_class_index",
            [](VisionService& self) {
                const std::string value = self.GetConfigPathValue("fall_down_index");
                if (value.empty()) {
                    return -1;
                }
                try {
                    return std::stoi(value);
                } catch (...) {
                    return -1;
                }
            },
            "Read fall_down_index from config if present; otherwise -1.")
        .def(
            "draw",
            [](VisionService& self, const py::array& arr, const PyResponse& response) {
                cv::Mat in = NumpyToMatBgr(arr);
                cv::Mat out;
                const VisionServiceStatus st = CallWithoutGil([&] {
                    return self.DrawLabeled(in, response, &out);
                });
                return py::make_tuple(st, MatToNumpyBGR(out));
            },
            py::arg("image_bgr_uint8"),
            py::arg("response"))
        .def("supports_draw", &VisionService::SupportsDraw)
        .def("release", &VisionService::Release)
        .def("set_timing_options", &VisionService::SetTimingOptions)
        .def("get_last_timing", &VisionService::GetLastTiming)
        .def("get_last_profile", &VisionService::GetLastProfile)
        .def("get_default_image", &VisionService::GetDefaultImage)
        .def("get_config_path_value", &VisionService::GetConfigPathValue, py::arg("config_key"))
        .def("last_error", [](const VisionService& self) { return self.LastError(); });
}
