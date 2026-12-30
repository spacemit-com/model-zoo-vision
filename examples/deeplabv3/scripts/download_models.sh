#!/bin/sh
# Download MobileNetV3-Large FP16 to ~/.cache/models/vision/deeplabv3/.

set -eu
MODEL_DIR="${MODEL_DIR:-${HOME}/.cache/models/vision/deeplabv3}"
BASE_URL="${BASE_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/vision/deeplabv3}"
name=deeplabv3plus_mobilenetv3large.fp16.onnx
target="$MODEL_DIR/$name"
mkdir -p "$MODEL_DIR"

if [ -f "$target" ] && [ -s "$target" ]; then
  echo "Exists: $target"
  exit 0
fi

part="$(mktemp "$target.part.XXXXXX")"
trap 'rm -f "$part"' EXIT
echo "Downloading $name ..."
if command -v curl >/dev/null 2>&1; then
  curl -fL -o "$part" "${BASE_URL%/}/$name"
elif command -v wget >/dev/null 2>&1; then
  wget -O "$part" "${BASE_URL%/}/$name"
else
  echo 'Error: need curl or wget.' >&2
  exit 1
fi
if [ ! -s "$part" ]; then
  echo "Error: empty model response: $name" >&2
  exit 1
fi
mv -fT -- "$part" "$target"
echo "Done: $target"
