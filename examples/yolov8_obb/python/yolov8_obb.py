#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import runpy

if __name__ == "__main__":
    example_dir = Path(__file__).resolve().parents[1]
    runner = runpy.run_path(str(example_dir.parent / "common" / "yolo_obb_example.py"))
    raise SystemExit(runner["main"](example_dir, "YOLOv8-OBB"))
