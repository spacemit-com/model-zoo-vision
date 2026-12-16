#!/bin/sh
# Download the DOTA YOLO26-OBB weights.

exec sh "$(dirname "$0")/../../common/download_yolo_obb_models.sh" yolo26
