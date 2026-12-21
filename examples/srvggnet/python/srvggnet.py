#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run single-image SRVGGNet super-resolution with VisionService."""

import argparse
from pathlib import Path
import sys

import cv2

from spacemit_vision import VisionServiceNative, VisionServiceStatus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parents[1] / "config" / "srvggnet.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--image", type=Path, help="Override test_image in the config")
    parser.add_argument("--model-path", type=Path, help="Override model_path in the config")
    parser.add_argument("--output", type=Path, default=Path("srvggnet_result.png"))
    args = parser.parse_args()

    service = None
    try:
        model_path = str(args.model_path.expanduser()) if args.model_path else ""
        service = VisionServiceNative.create(str(args.config.expanduser()), model_path_override=model_path)
        image_path = str(args.image.expanduser()) if args.image else service.get_default_image()
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        status, results = service.infer_image(image)
        if status != VisionServiceStatus.OK:
            raise RuntimeError(service.last_error())
        output = results[0].image if len(results) == 1 else None
        height, width = image.shape[:2]
        if output is None or output.shape != (2 * height, 2 * width) or output.dtype != "uint8":
            raise RuntimeError("No valid super-resolved image returned")
        output_path = str(args.output.expanduser())
        if not cv2.imwrite(output_path, output):
            raise ValueError(f"Cannot save image: {output_path}")
        print(f"Input: {width}x{height}, output: {output.shape[1]}x{output.shape[0]}")
        print(f"Result image saved to: {output_path}")
        return 0
    except (ValueError, RuntimeError, TypeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.release()


if __name__ == "__main__":
    raise SystemExit(main())
