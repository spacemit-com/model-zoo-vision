#!/bin/sh
# Download the DOTA YOLOv8-OBB and YOLO26-OBB weights.

set -eu
ROOT="$(CDPATH='' cd -- "$(dirname "$0")/../.." && pwd)"
CACHE_BASE="${HOME}/.cache/models/vision"
BASE_URL="${YOLO_OBB_BASE_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/vision}"

family="${1:-}"
case "$family" in
  yolov8|yolo26) ;;
  *) echo "Usage: $0 <yolov8|yolo26>" >&2; exit 1 ;;
esac

download() (
  name="$1"
  target="$CACHE_BASE/${family}_obb/$name"
  if [ -s "$target" ]; then
    echo "Exists: $target"
    return
  fi
  mkdir -p "$(dirname "$target")"
  part="$(mktemp "$target.part.XXXXXX")"
  trap 'rm -f "$part"' EXIT
  if [ -s "$ROOT/$name" ]; then
    echo "Using local model: $ROOT/$name"
    cp "$ROOT/$name" "$part"
  elif command -v curl >/dev/null 2>&1; then
    curl -fL -o "$part" "${BASE_URL%/}/${family}_obb/$name"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$part" "${BASE_URL%/}/${family}_obb/$name"
  else
    echo "Error: need curl or wget." >&2
    return 1
  fi
  test -s "$part" || { echo "Error: model file is empty: $name" >&2; return 1; }
  mv "$part" "$target"
  echo "Done: $target"
)

for size in n s m; do
  download "${family}${size}-obb.fp16.onnx"
done
