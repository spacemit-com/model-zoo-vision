#!/bin/sh
# Download FCOS ResNet-50-FPN FP16; --with-fp32 also downloads the reference model.

set -eu
MODEL_DIR="${MODEL_DIR:-${HOME}/.cache/models/vision/fcos}"
BASE_URL="${BASE_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/vision/fcos}"

case "$#:$*" in
  0:|1:--with-fp32) ;;
  *) echo "Usage: $0 [--with-fp32]" >&2; exit 1 ;;
esac

mkdir -p "$MODEL_DIR"
download() (
  model="$1"
  target="$MODEL_DIR/$model"
  if [ -f "$target" ] && [ -s "$target" ]; then
    echo "Exists: $target"
    return 0
  fi
  part="$(mktemp "$target.part.XXXXXX")"
  trap 'rm -f "$part"' EXIT
  echo "Downloading $model ..."
  if command -v curl >/dev/null 2>&1; then
    curl -fL -o "$part" "${BASE_URL%/}/$model"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$part" "${BASE_URL%/}/$model"
  else
    echo 'Error: need curl or wget.' >&2
    return 1
  fi
  if [ ! -s "$part" ]; then
    echo "Error: empty model response: $model" >&2
    return 1
  fi
  mv -fT -- "$part" "$target"
  echo "Done: $target"
)

download fcos_r50.fp16.onnx
if [ "$#" -eq 1 ]; then
  download fcos_r50.onnx
fi
