#!/bin/sh
# Download DINOv2 ViT-S/14 to ~/.cache/models/vision/dinov2/.

set -eu
MODEL_DIR="${MODEL_DIR:-${HOME}/.cache/models/vision/dinov2}"
BASE_URL="${BASE_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/vision/dinov2}"
MODEL_FILE="dinov2_vits14.fp16.onnx"
TARGET="$MODEL_DIR/$MODEL_FILE"
PART_FILE="$TARGET.part"

mkdir -p "$MODEL_DIR"

if [ -s "$TARGET" ]; then
  echo "Exists: $TARGET"
  exit 0
fi

trap 'rm -f "$PART_FILE"' EXIT
echo "Downloading $MODEL_FILE ..."
if command -v curl >/dev/null 2>&1; then
  curl -fL -o "$PART_FILE" "${BASE_URL%/}/$MODEL_FILE"
elif command -v wget >/dev/null 2>&1; then
  wget -O "$PART_FILE" "${BASE_URL%/}/$MODEL_FILE"
else
  echo "Error: need curl or wget." >&2
  exit 1
fi
if [ ! -s "$PART_FILE" ]; then
  echo "Error: model file is empty." >&2
  exit 1
fi
mv "$PART_FILE" "$TARGET"
echo "Done. Model: $TARGET"
