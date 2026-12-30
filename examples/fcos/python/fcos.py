#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run FCOS object detection through VisionService."""

import argparse
from pathlib import Path
import sys

import cv2

from spacemit_vision import VisionServiceNative, VisionServiceStatus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parents[1] / "config" / "fcos.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--model-path", type=Path, help="Override model_path")
    parser.add_argument("--image", type=Path, help="Override test_image")
    parser.add_argument("--output", type=Path, default=Path("fcos_result.jpg"))
    args = parser.parse_args()

    service = None
    try:
        model_path = str(args.model_path.expanduser()) if args.model_path else ""
        service = VisionServiceNative.create(str(args.config.expanduser()), model_path_override=model_path)
        image_path = str(args.image.expanduser()) if args.image else service.get_default_image()
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        status, results = service.infer_image(image)
        if status != VisionServiceStatus.OK:
            raise RuntimeError(service.last_error())

        names = service.get_class_names()
        print(f"Detections: {len(results)}")
        for result in results:
            label = result.label
            name = names[label] if 0 <= label < len(names) else f"class {label}"
            print(
                f"  {name} ({label}), score: {result.score:.4f}, "
                f"box: [{result.x1:.2f}, {result.y1:.2f}, {result.x2:.2f}, {result.y2:.2f}]"
            )

        output = image
        if results:
            status, output = service.draw(image)
            if status != VisionServiceStatus.OK or output is None:
                raise RuntimeError(service.last_error())
        output_path = str(args.output.expanduser())
        if not cv2.imwrite(output_path, output):
            raise ValueError(f"Could not save: {output_path}")
        print(f"Saved: {output_path}")
        return 0
    except (ValueError, RuntimeError, TypeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.release()


if __name__ == "__main__":
    sys.exit(main())
