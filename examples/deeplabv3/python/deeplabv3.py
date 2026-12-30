#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

"""DeepLabV3+ semantic segmentation through the shared native service."""

import argparse
from pathlib import Path
import sys

import cv2

from spacemit_vision import VisionServiceNative, VisionServiceStatus


def main():
    parser = argparse.ArgumentParser(description="DeepLabV3+ image segmentation")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "config/deeplabv3.yaml"),
    )
    parser.add_argument("--model-path", type=Path, help="Override model_path")
    parser.add_argument("--image", type=Path, help="Default: test_image from YAML")
    parser.add_argument("--output", type=Path, default=Path("deeplabv3_result.jpg"))
    args = parser.parse_args()
    service = None
    try:
        service = VisionServiceNative.create(
            str(Path(args.config).expanduser()),
            model_path_override=str(args.model_path.expanduser()) if args.model_path else "",
        )
        image_path = args.image or service.get_default_image()
        image = cv2.imread(str(Path(image_path).expanduser()), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        status, results = service.infer_image(image)
        if status != VisionServiceStatus.OK:
            raise RuntimeError(service.last_error())
        names = service.get_class_names()
        for result in results:
            if result.mask is None or result.mask.shape != image.shape[:2]:
                raise RuntimeError("No valid segmentation mask returned")
            label = int(result.label)
            name = names[label] if 0 <= label < len(names) else str(label)
            print(f"{name}: {cv2.countNonZero(result.mask)} pixels")
        output = image
        if results:
            status, output = service.draw(image)
            if status != VisionServiceStatus.OK:
                raise RuntimeError(service.last_error())
        output_path = str(args.output.expanduser())
        if not cv2.imwrite(output_path, output):
            raise RuntimeError(f"Could not save: {output_path}")
        print(f"Saved: {output_path} ({len(results)} foreground class masks)")
        return 0
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.release()


if __name__ == "__main__":
    sys.exit(main())
