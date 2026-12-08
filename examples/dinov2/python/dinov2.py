#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Extract DINOv2 image embeddings and compare cosine similarity."""

import argparse
import math
from pathlib import Path
import sys

from spacemit_vision import VisionServiceNative, VisionServiceStatus


def extract(service, path):
    status, embedding = service.infer_embedding(str(Path(path).expanduser()))
    if status != VisionServiceStatus.OK:
        raise RuntimeError(service.last_error())
    if len(embedding) != 384 or not all(math.isfinite(value) for value in embedding):
        raise RuntimeError("Expected a finite 384-dimensional DINOv2 embedding")
    return embedding


def print_embedding(path, embedding):
    norm = math.sqrt(sum(value * value for value in embedding))
    print(f"Image: {path}")
    print(f"Embedding dimension: {len(embedding)}")
    print(f"L2 norm: {norm:.6f}")
    print("First 8 values:", " ".join(f"{value:.6f}" for value in embedding[:8]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "config/dinov2.yaml")
    parser.add_argument("--image", help="First image; defaults to config test_image")
    parser.add_argument("--image2", help="Second image; defaults to config test_image2")
    parser.add_argument("--model-path", default="", help="Override model_path in config")
    args = parser.parse_args()
    service = None
    try:
        service = VisionServiceNative.create(str(args.config.expanduser()), model_path_override=args.model_path)
        image = args.image or service.get_default_image()
        if not image:
            raise ValueError("Provide --image or set test_image in config")
        first = extract(service, image)
        print_embedding(image, first)
        image2 = args.image2 or service.get_config_path_value("test_image2")
        if image2:
            second = extract(service, image2)
            print_embedding(image2, second)
            similarity = VisionServiceNative.embedding_similarity(first, second)
            print(f"Cosine similarity: {similarity:.6f}")
        return 0
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if service is not None:
            service.release()


if __name__ == "__main__":
    sys.exit(main())
