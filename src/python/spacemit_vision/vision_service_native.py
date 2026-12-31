# Copyright 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
#
# SPDX-License-Identifier: Apache-2.0

"""
Call the C++ :cpp:class:`VisionService` from Python via pybind11 module ``_vision_service_cpp``.

Build the extension::

    cd src/python
    ./build_wheel.sh --build-ext

Example::

    import cv2
    from spacemit_vision import VisionServiceNative, VisionServiceStatus

    svc = VisionServiceNative.create("examples/yolov8/config/yolov8.yaml")
    img = cv2.imread("test.jpg")
    status, results = svc.infer_image(img)
    assert status == VisionServiceStatus.OK
"""

from __future__ import annotations

import ctypes
import os
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt


def _preload_libvision() -> None:
    """Load bundled libvision.so before the extension so ldd NEEDED libvision resolves."""
    pkg_dir = Path(__file__).resolve().parent
    lib = pkg_dir / "libvision.so"
    if not lib.is_file():
        return
    mode = getattr(os, "RTLD_GLOBAL", ctypes.RTLD_GLOBAL)
    ctypes.CDLL(str(lib), mode=mode)


_preload_libvision()

try:
    from . import _vision_service_cpp as _ext
except ImportError:
    try:
        import _vision_service_cpp as _ext
    except ImportError as _import_error:  # pragma: no cover - extension optional at import time
        _ext = None
        _IMPORT_ERROR = _import_error
    else:
        _IMPORT_ERROR = None
else:
    _IMPORT_ERROR = None

__all__ = [
    "VisionServiceNative",
    "VisionServiceResult",
    "VisionServiceKeypoint",
    "VisionServiceLocalFeatures",
    "VisionServiceInferParams",
    "VisionServiceResponse",
    "VisionServiceProfile",
    "VisionServiceProfileEntry",
    "VisionServiceTiming",
    "VisionServiceTimingOptions",
    "VisionServiceStatus",
    "extension_available",
    "extension_import_error",
]


def extension_available() -> bool:
    return _ext is not None


def extension_import_error() -> ImportError | None:
    return _IMPORT_ERROR


def _require_ext() -> None:
    if _ext is None:
        raise ImportError(
            "Cannot load native extension. After `pip install spacemit_vision`, the wheel "
            "should contain spacemit_vision/_vision_service_cpp*.so and libvision.so. "
            "Reinstall/rebuild the wheel; if import still fails, check ldd on the .so for "
            "missing system libraries (OpenCV, onnxruntime, etc.)."
        ) from _IMPORT_ERROR


VisionServiceStatus = None  # type: ignore[assignment,misc]
VisionServiceResult = None  # type: ignore[assignment,misc]
VisionServiceKeypoint = None  # type: ignore[assignment,misc]
VisionServiceLocalFeatures = None  # type: ignore[assignment,misc]
VisionServiceInferParams = None  # type: ignore[assignment,misc]
VisionServiceResponse = None  # type: ignore[assignment,misc]
VisionServiceProfile = None  # type: ignore[assignment,misc]
VisionServiceProfileEntry = None  # type: ignore[assignment,misc]
VisionServiceTiming = None  # type: ignore[assignment,misc]
VisionServiceTimingOptions = None  # type: ignore[assignment,misc]

if _ext is not None:
    VisionServiceStatus = _ext.VisionServiceStatus
    VisionServiceResult = _ext.VisionServiceResult
    VisionServiceKeypoint = _ext.VisionServiceKeypoint
    VisionServiceLocalFeatures = _ext.VisionServiceLocalFeatures
    VisionServiceInferParams = _ext.VisionServiceInferParams
    VisionServiceResponse = _ext.VisionServiceResponse
    VisionServiceProfile = _ext.VisionServiceProfile
    VisionServiceProfileEntry = _ext.VisionServiceProfileEntry
    VisionServiceTiming = _ext.VisionServiceTiming
    VisionServiceTimingOptions = _ext.VisionServiceTimingOptions


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


class VisionServiceNative:
    """
    Thin wrapper around :cpp:class:`VisionService` with typed hints for NumPy images.

    Operations on one wrapper are serialized; separate instances may run concurrently.

    Images must be ``uint8``, shape ``(H, W, 3)``, BGR, C-contiguous (OpenCV default).
    Keep input buffers and feature objects unchanged until their call returns.

    The last successful ``infer_*`` response is cached so ``draw(image)`` works without
    passing a response explicitly (C++ ``Draw`` is stateless and requires one).
    """

    __slots__ = ("_svc", "_last_response", "_lock")

    def __init__(self, impl: object) -> None:
        self._lock = RLock()
        _require_ext()
        self._svc = impl
        self._last_response: Optional[object] = None

    @staticmethod
    def create(
        config_path: str,
        model_path_override: str = "",
        lazy_load: bool = False,
        timing_enabled: bool = False,
        timing_print_to_stdout: bool = False,
    ) -> VisionServiceNative:
        # Examples do not warm up; cold-start timings are misleading, so keep
        # stdout printing off by default (same as C++ VisionServiceTimingOptions).
        _require_ext()
        impl = _ext.VisionService.create(config_path, model_path_override, lazy_load)
        svc = VisionServiceNative(impl)
        options = VisionServiceTimingOptions()
        options.enabled = timing_enabled
        options.print_to_stdout = timing_print_to_stdout
        svc.set_timing_options(options)
        return svc

    @staticmethod
    def last_create_error() -> str:
        _require_ext()
        return _ext.VisionService.last_create_error()

    def _make_params(
        self,
        conf: float = -1.0,
        iou: float = -1.0,
        top_k: int = -1,
        kp_threshold: float = -1.0,
        mask_threshold: float = -1.0,
        max_det: int = -1,
    ) -> object:
        params = VisionServiceInferParams()
        params.conf_threshold = conf
        params.iou_threshold = iou
        params.top_k = top_k
        params.kp_threshold = kp_threshold
        params.mask_threshold = mask_threshold
        params.max_det = max_det
        return params

    @_serialized
    def infer(
        self,
        image_or_path: Union[str, npt.NDArray[np.uint8]],
        params: Optional[object] = None,
    ) -> Tuple[object, object]:
        """Return ``(status, VisionServiceResponse)``.

        Open-vocabulary responses capture their class names in
        ``response.class_names``.
        """
        if params is None:
            params = VisionServiceInferParams()
        if isinstance(image_or_path, str):
            status, response = self._svc.infer(image_path=image_or_path, params=params)
        else:
            arr = np.ascontiguousarray(image_or_path)
            if arr.dtype != np.uint8:
                raise TypeError("image must be uint8 BGR (HxWx3)")
            status, response = self._svc.infer(image_bgr_uint8=arr, params=params)
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, response

    @_serialized
    def infer_image(
        self,
        image_or_path: Union[str, npt.NDArray[np.uint8]],
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        prompts: Optional[List[str]] = None,
        *,
        params: Optional[object] = None,
        visual_prompts: Optional[List[dict]] = None,
    ) -> Tuple[object, List]:
        """Run image inference; returns flat ``VisionServiceResult`` list for compatibility.

        ``params`` accepts all per-call overrides supported by the model.
        Explicit ``conf`` / ``iou`` override the corresponding fields in ``params``;
        None leaves them unchanged. Values <= 0 use model defaults. The supplied
        params object is never modified.

        ``prompts`` is only used by open-vocabulary models (e.g. YOLO-World): pass a list of
        text labels to set/override the vocabulary for this call. Empty/None -> use the
        model's configured default vocabulary. Ignored by other models. Requires a numpy
        image (not a path).

        ``visual_prompts`` is a list of dictionaries with ``class_name``,
        a uint8 BGR numpy ``image``, and xyxy ``bboxes`` in reference-image
        pixels. YOLOE detection uses visual prompting when only these are
        supplied, and fusion when explicit ``prompts`` are also supplied.
        """
        if params is None:
            params = VisionServiceInferParams()
        if visual_prompts:
            if isinstance(image_or_path, str):
                raise TypeError("visual_prompts requires a numpy target image")
            arr = np.ascontiguousarray(image_or_path)
            if arr.dtype != np.uint8:
                raise TypeError("image must be uint8 BGR (HxWx3)")
            references = []
            for reference in visual_prompts:
                if not isinstance(reference, dict) or not all(
                    key in reference for key in ("class_name", "image", "bboxes")
                ):
                    raise ValueError(
                        "Visual prompt needs class_name, image and bboxes"
                    )
                ref_image = np.ascontiguousarray(reference["image"])
                if ref_image.dtype != np.uint8:
                    raise TypeError("reference image must be uint8 BGR (HxWx3)")
                references.append({**reference, "image": ref_image})
            status, results, response = self._svc.infer_image_visual_prompts(
                image_bgr_uint8=arr, prompts=list(prompts or []),
                visual_prompts=references, conf=conf, iou=iou, params=params,
            )
        elif prompts:
            arr = np.ascontiguousarray(image_or_path)
            if arr.dtype != np.uint8:
                raise TypeError("image must be uint8 BGR (HxWx3)")
            status, results, response = self._svc.infer_image_prompts(
                image_bgr_uint8=arr, prompts=list(prompts), conf=conf, iou=iou,
                params=params,
            )
        elif isinstance(image_or_path, str):
            status, results, response = self._svc.infer_image(
                image_path=image_or_path, conf=conf, iou=iou, params=params
            )
        else:
            arr = np.ascontiguousarray(image_or_path)
            if arr.dtype != np.uint8:
                raise TypeError("image must be uint8 BGR (HxWx3)")
            status, results, response = self._svc.infer_image(
                image_bgr_uint8=arr, conf=conf, iou=iou, params=params
            )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, results

    @_serialized
    def infer_image_points(
        self, image, points, labels, *, params: Optional[object] = None,
    ) -> Tuple[object, List]:
        """Use original-image (x,y) points and SAM labels, with optional params.

        Only parameters consumed by the model affect its output.
        """
        if params is None:
            params = VisionServiceInferParams()
        arr = np.ascontiguousarray(image)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
            raise TypeError("image must be uint8 BGR (HxWx3)")
        status, results, response = self._svc.infer_image_points(
            image_bgr_uint8=arr, points=points, labels=labels, params=params
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, results

    @_serialized
    def infer_embedding(
        self,
        image_or_path: Union[str, npt.NDArray[np.uint8]],
    ) -> Tuple[object, List[float]]:
        """Extract an embedding; a mismatched model result raises ValueError."""
        if isinstance(image_or_path, str):
            status, embedding, response = self._svc.infer_embedding(image_path=image_or_path)
        else:
            arr = np.ascontiguousarray(image_or_path)
            if arr.dtype != np.uint8:
                raise TypeError("image must be uint8 BGR (HxWx3)")
            status, embedding, response = self._svc.infer_embedding(image_bgr_uint8=arr)
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, embedding

    @_serialized
    def infer_stereo(
        self,
        left_bgr_uint8: npt.NDArray[np.uint8],
        right_bgr_uint8: npt.NDArray[np.uint8],
    ) -> Tuple[object, Optional[npt.NDArray[np.float32]]]:
        """Return a float32 disparity map; a mismatched model result raises ValueError."""
        left = np.ascontiguousarray(left_bgr_uint8)
        right = np.ascontiguousarray(right_bgr_uint8)
        if left.dtype != np.uint8 or right.dtype != np.uint8:
            raise TypeError("stereo images must be uint8 BGR (HxWx3)")
        status, disparity, response = self._svc.infer_stereo(
            left_bgr_uint8=left, right_bgr_uint8=right
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, disparity

    @_serialized
    def infer_depth(
        self,
        image_bgr_uint8: npt.NDArray[np.uint8],
    ) -> Tuple[object, Optional[npt.NDArray[np.float32]]]:
        """Return monocular metric depth in metres; a mismatched model result raises ValueError."""
        image = np.ascontiguousarray(image_bgr_uint8)
        if image.dtype != np.uint8:
            raise TypeError("image must be uint8 BGR (HxWx3)")
        status, depth, response = self._svc.infer_depth(
            image_bgr_uint8=image
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, depth

    @_serialized
    def extract_local_features(
        self,
        image_bgr_uint8: npt.NDArray[np.uint8],
    ) -> Tuple[object, object]:
        """Extract local features; a mismatched model result raises ValueError."""
        image = np.ascontiguousarray(image_bgr_uint8)
        if image.dtype != np.uint8:
            raise TypeError("image must be uint8 BGR (HxWx3)")
        status, features, response = self._svc.extract_local_features(
            image_bgr_uint8=image
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, features

    @_serialized
    def match_local_features(
        self,
        query: object,
        train: object,
    ) -> Tuple[object, List]:
        """Match two frontend-independent LocalFeatures objects."""
        status, matches, response = self._svc.match_local_features(
            query=query, train=train
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, matches

    @_serialized
    def track(
        self,
        image_bgr_uint8: npt.NDArray[np.uint8],
        initial_bbox_xyxy: Optional[List[float]] = None,
    ) -> Tuple[object, List]:
        """Track one object; provide an xyxy box to initialize or reset."""
        image = np.ascontiguousarray(image_bgr_uint8)
        if image.dtype != np.uint8:
            raise TypeError("image must be uint8 BGR (HxWx3)")
        status, results, response = self._svc.track(
            image_bgr_uint8=image,
            initial_bbox_xyxy=initial_bbox_xyxy or [],
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, results

    @_serialized
    def encode_text(self, text: str) -> Tuple[object, List[float]]:
        _require_ext()
        status, embedding = self._svc.encode_text(text=text)
        return status, embedding

    @staticmethod
    def embedding_similarity(a: List[float], b: List[float]) -> float:
        _require_ext()
        return _ext.VisionService.embedding_similarity(embedding_a=a, embedding_b=b)

    @_serialized
    def infer_sequence(
        self,
        pts: npt.NDArray[np.float32],
        image_width: int,
        image_height: int,
    ) -> Tuple[object, List[float]]:
        arr = np.ascontiguousarray(pts, dtype=np.float32)
        status, scores, response = self._svc.infer_sequence(
            pts=arr, image_width=image_width, image_height=image_height
        )
        if status == VisionServiceStatus.OK:
            self._last_response = response
        return status, scores

    @_serialized
    def get_class_names(self) -> List[str]:
        """Return the configured class names or the currently active vocabulary."""
        return self._svc.get_class_names()

    @_serialized
    def get_sequence_class_names(self) -> List[str]:
        """Deprecated alias for :meth:`get_class_names`."""
        return self.get_class_names()

    @_serialized
    def get_fall_down_class_index(self) -> int:
        """Read ``fall_down_index`` from model/app yaml when present; otherwise ``-1``."""
        return self._svc.get_fall_down_class_index()

    @_serialized
    def draw(
        self,
        image_bgr_uint8: npt.NDArray[np.uint8],
        response: Optional[object] = None,
    ) -> Tuple[object, npt.NDArray[np.uint8]]:
        """Draw the supplied or last successful response using its saved vocabulary."""
        arr = np.ascontiguousarray(image_bgr_uint8)
        if arr.dtype != np.uint8:
            raise TypeError("image must be uint8 BGR (HxWx3)")
        resp = response if response is not None else self._last_response
        if resp is None:
            raise RuntimeError(
                "draw() requires a prior infer_* call or an explicit response argument"
            )
        return self._svc.draw(image_bgr_uint8=arr, response=resp)

    @_serialized
    def supports_draw(self) -> bool:
        return self._svc.supports_draw()

    @_serialized
    def release(self) -> None:
        self._svc.release()

    @_serialized
    def set_timing_options(self, options: object) -> None:
        self._svc.set_timing_options(options)

    @_serialized
    def get_last_timing(self) -> object:
        return self._svc.get_last_timing()

    @_serialized
    def get_last_profile(self) -> object:
        return self._svc.get_last_profile()

    @_serialized
    def get_default_image(self) -> str:
        return self._svc.get_default_image()

    @_serialized
    def get_config_path_value(self, config_key: str) -> str:
        return self._svc.get_config_path_value(config_key)

    @_serialized
    def last_error(self) -> str:
        return self._svc.last_error()
