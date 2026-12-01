#!/bin/sh
# 仅下载 examples/、applications/ 配置中引用的图片、视频到 ~/.cache/assets
# 远程：https://archive.spacemit.com/spacemit-ai/model_zoo/assets/
# 在 cv 组件根目录执行: bash scripts/download_assets.sh

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_URL="${VISION_ASSETS_URL:-https://archive.spacemit.com/spacemit-ai/model_zoo/assets}"
CACHE="${HOME}/.cache/assets"
mkdir -p "$CACHE"

echo "========== Download referenced assets to $CACHE =========="
echo "Remote: $BASE_URL"
echo "Scan: $ROOT/examples, $ROOT/applications (*.yaml)"

ASSET_PATHS=$(find "$ROOT/examples" "$ROOT/applications" -name '*.yaml' \
  -exec grep -hoE '\.cache/assets/(image|video)/[A-Za-z0-9._/-]+' {} + 2>/dev/null | sort -u)

if [ -z "$ASSET_PATHS" ]; then
  echo "Warning: no asset paths found in yaml configs."
  exit 0
fi

download_one() {
(
  rel="$1"
  case "/$rel/" in
    */../*|*/./*) echo "Error: invalid asset path: $rel" >&2; return 1 ;;
  esac
  dest="$CACHE/$rel"
  if ! mkdir -p "$(dirname "$dest")"; then
    echo "Error: cannot create asset directory: $(dirname "$dest")" >&2
    return 1
  fi
  if { [ -e "$dest" ] || [ -L "$dest" ]; } && [ ! -f "$dest" ]; then
    echo "Error: asset destination is not a regular file: $dest" >&2
    return 1
  fi
  if [ -f "$dest" ] && [ -s "$dest" ]; then
    echo "  Exists: $dest"
    return 0
  fi
  url="$BASE_URL/$rel"
  echo "  >>> $rel"
  if ! asset_temp="$(mktemp "$dest.part.XXXXXX")"; then
    echo "Error: cannot create temporary file for $dest" >&2
    return 1
  fi
  trap 'rm -f "$asset_temp"' 0
  trap 'exit 1' HUP INT TERM
  if command -v wget >/dev/null 2>&1; then
    if ! wget -q --show-progress -O "$asset_temp" "$url"; then
      echo "Error: download failed: $url" >&2
      return 1
    fi
  elif command -v curl >/dev/null 2>&1; then
    if ! curl -fsSL -o "$asset_temp" "$url"; then
      echo "Error: download failed: $url" >&2
      return 1
    fi
  else
    echo "Error: need wget or curl." >&2
    return 1
  fi
  if [ ! -s "$asset_temp" ]; then
    echo "Error: empty asset response: $url" >&2
    return 1
  fi
  if ! mv -f "$asset_temp" "$dest"; then
    echo "Error: cannot move completed download to $dest" >&2
    return 1
  fi
  trap - 0 HUP INT TERM
)
}

failures=""
cosplace_needed=0

record_failure() {
  item="$1"
  if [ -n "$failures" ]; then
    failures="$failures
  $item"
  else
    failures="  $item"
  fi
}

for path in $ASSET_PATHS; do
  case "$path" in
    .cache/assets/*) rel="${path#.cache/assets/}" ;;
    *) echo "Skip invalid path: $path"; continue ;;
  esac
  case "$rel" in
    image/barcelona/*)
      cosplace_needed=1
      continue
      ;;
  esac
  if ! download_one "$rel"; then
    record_failure "$rel"
  fi
done

if [ "$cosplace_needed" -eq 1 ]; then
  cosplace_downloader="$ROOT/examples/cosplace/scripts/download_assets.sh"
  echo "  >>> CosPlace Barcelona dataset (archive and extract)"
  if [ -f "$cosplace_downloader" ]; then
    if ! bash "$cosplace_downloader"; then
      record_failure "image/barcelona (CosPlace dataset)"
    fi
  else
    echo "Error: CosPlace dataset downloader not found: $cosplace_downloader" >&2
    record_failure "image/barcelona (CosPlace downloader missing)"
  fi
fi

if [ -n "$failures" ]; then
  echo "" >&2
  echo "========== Failed assets ==========" >&2
  printf '%s\n' "$failures" >&2
  echo "Some downloads failed; successful assets were kept in $CACHE." >&2
  exit 1
fi

echo ""
echo "========== Done =========="
echo "Assets cache: $CACHE"
ls -la "$CACHE/image" "$CACHE/video" 2>/dev/null || true
