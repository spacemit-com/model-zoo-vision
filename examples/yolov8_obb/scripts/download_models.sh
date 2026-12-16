#!/bin/sh
# Download the DOTA YOLOv8-OBB weights.

exec sh "$(dirname "$0")/../../common/download_yolo_obb_models.sh" yolov8
