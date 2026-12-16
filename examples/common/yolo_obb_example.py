# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Shared image runner for the YOLO OBB examples."""

import argparse
from pathlib import Path
import sys

import cv2

from spacemit_vision import VisionServiceNative, VisionServiceStatus


def main(example_dir: Path, model_name: str):
    example_name = example_dir.name
    parser = argparse.ArgumentParser(description=f"Run {model_name} with VisionService.")
    parser.add_argument("--config", type=Path, default=example_dir / "config" / f"{example_name}.yaml")
    parser.add_argument("--image", help="Override test_image in config")
    parser.add_argument("--model-path", default="", help="Override model_path in config")
    parser.add_argument("--output", default=f"{example_name}_result.jpg")
    args = parser.parse_args()
    service = None
    try:
        service = VisionServiceNative.create(str(args.config.expanduser()), model_path_override=args.model_path)
        path = str(Path(args.image).expanduser()) if args.image else service.get_default_image()
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        status, results = service.infer_image(image)
        if status != VisionServiceStatus.OK:
            raise RuntimeError(service.last_error())
        names = service.get_class_names()
        print(f"Detected {len(results)} objects")
        for detection in results:
            if len(detection.polygon) != 4 or not 0 <= detection.label < len(names):
                raise RuntimeError("Invalid oriented detection result or missing class labels")
            corners = " ".join(f"({p.x:.2f},{p.y:.2f})" for p in detection.polygon)
            print(f"{names[detection.label]} {detection.score:.6f}: {corners}")
        status, drawn = service.draw(image)
        if status != VisionServiceStatus.OK:
            raise RuntimeError(service.last_error())
        if not cv2.imwrite(args.output, drawn):
            raise ValueError(f"Cannot save image: {args.output}")
        print(f"Result image saved to: {args.output}")
        return 0
    except (ValueError, RuntimeError, TypeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.release()
