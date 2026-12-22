#!/usr/bin/env bash
set -euo pipefail

WHEEL_ROOT="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$WHEEL_ROOT/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
AUTO_BUILD_EXT=0
if [[ "${1:-}" == "--build-ext" ]]; then
  AUTO_BUILD_EXT=1
  shift
fi
BUILD_DIR="${1:-$REPO_ROOT/build-python}"

if [[ "${BUILD_DIR}" == -D* ]]; then
  echo "error: '$BUILD_DIR' looks like a CMake definition, not a build directory."
  echo "usage:"
  echo "  ./build_wheel.sh                      # use default build dir: $REPO_ROOT/build-python"
  echo "  ./build_wheel.sh /path/to/build       # custom build dir"
  echo ""
  echo "build C++ first (repo root):"
  echo "  cmake -S \"$REPO_ROOT\" -B \"$REPO_ROOT/build-python\" -DBUILD_PYTHON_BINDINGS=ON -DBUILD_PYTHON_WHEEL=OFF"
  echo "  cmake --build \"$REPO_ROOT/build-python\" --target _vision_service_cpp -j"
  exit 2
fi

echo "[1/4] Using build dir: $BUILD_DIR"
echo "[1/4] Using python: $("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
echo "[1/4] Python version: $("$PYTHON_BIN" -c 'import sys; print(sys.version.split()[0])')"

# Standalone builds can share the output directory with other Python versions.
find_extension_so() {
  local suffix matches platform="${_PYTHON_HOST_PLATFORM:-}"
  suffix="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
  if [[ "$platform" == linux-* && "$suffix" =~ ^(\.cpython-[^-]+)- ]]; then
    matches=("$BUILD_DIR/python/_vision_service_cpp${BASH_REMATCH[1]}-${platform#linux-}-linux-"*.so)
    if [[ ${#matches[@]} -ne 1 ]]; then
      echo "error: ambiguous $platform extensions" >&2
      return 1
    fi
    printf '%s\n' "${matches[0]}"
  else
    printf '%s\n' "$BUILD_DIR/python/_vision_service_cpp${suffix}"
  fi
}

EXT_SO="${2:-$(find_extension_so)}"
if [[ ! -f "$EXT_SO" ]]; then
  if [[ "$AUTO_BUILD_EXT" -eq 1 ]]; then
    echo "[1/4] Extension not found, building extension via root CMake (BUILD_PYTHON_BINDINGS=ON) ..."
    cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
      -DBUILD_PYTHON_BINDINGS=ON \
      -DBUILD_PYTHON_WHEEL=OFF \
      -DPython3_EXECUTABLE="$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
    cmake --build "$BUILD_DIR" --target _vision_service_cpp -j
    EXT_SO="$(find_extension_so)"
  fi
  if [[ ! -f "$EXT_SO" ]]; then
    echo "error: missing $EXT_SO"
    echo "hint: build the extension via root CMake:"
    echo "    cmake -S \"$REPO_ROOT\" -B \"$BUILD_DIR\" -DBUILD_PYTHON_BINDINGS=ON -DBUILD_PYTHON_WHEEL=OFF"
    echo "    cmake --build \"$BUILD_DIR\" --target _vision_service_cpp -j"
    echo "  or let this script do it:"
    echo "    ./build_wheel.sh --build-ext \"$BUILD_DIR\""
    exit 1
  fi
fi

LIBVISION_SO=""
if [[ -f "$BUILD_DIR/libvision.so" ]]; then
  LIBVISION_SO="$BUILD_DIR/libvision.so"
elif [[ -f "$BUILD_DIR/src/libvision.so" ]]; then
  LIBVISION_SO="$BUILD_DIR/src/libvision.so"
else
  echo "error: missing libvision.so in $BUILD_DIR or $BUILD_DIR/src"
  exit 1
fi

echo "[2/4] Copying binaries into package"
echo "      EXT_SO: $EXT_SO"
echo "      LIBVISION_SO: $LIBVISION_SO"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/spacemit_vision"
cp "$WHEEL_ROOT"/{pyproject.toml,setup.py,MANIFEST.in} "$stage/"
cp "$WHEEL_ROOT"/spacemit_vision/*.py "$EXT_SO" "$stage/spacemit_vision/"
cp "$LIBVISION_SO" "$stage/spacemit_vision/libvision.so"

echo "[3/4] Building wheel"
"$PYTHON_BIN" -m build --wheel --no-isolation --outdir "$WHEEL_ROOT/dist" "$stage"

echo "[4/4] Done: $WHEEL_ROOT/dist"
