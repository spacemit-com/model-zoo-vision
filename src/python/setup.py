import os
import sysconfig
from pathlib import Path

from setuptools import find_packages, setup
from setuptools.dist import Distribution


class BinaryDistribution(Distribution):
    """Force platform-specific wheel so .so files are included."""
    def has_ext_modules(self):
        return True


def board_target():
    target = os.environ.get("BUILD_TARGET")
    if target:
        return target.split("-", 1)[0]

    platform = os.environ.get("_PYTHON_HOST_PLATFORM")
    if platform == "linux-riscv64":
        raise RuntimeError("Set BUILD_TARGET=k1 or BUILD_TARGET=k3 when cross-compiling a RISC-V wheel.")
    if platform:
        return None

    # Standalone native builds can run without an SDK target.
    try:
        compatible = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
    except OSError:
        return None
    if b"spacemit,k1-x" in compatible:
        return "k1"
    if any(value == b"spacemit,k3" or value.startswith(b"spacemit,k3-") for value in compatible):
        return "k3"
    return None


# Wheel tags come from the packaging interpreter, even when cross-compiling.
python_abi = sysconfig.get_config_var("SOABI")
target_os, _, target_arch = os.environ.get("_PYTHON_HOST_PLATFORM", "").partition("-")
for extension in Path(__file__).parent.glob("spacemit_vision/_vision_service_cpp.cpython-*.so"):
    abi = extension.name.split(".", 2)[1]
    if target_os == "linux" and f"-{target_arch}-linux-" not in abi:
        raise RuntimeError(f"{extension.name} does not match the target architecture {target_arch}.")
    if abi.split("-", 2)[:2] != python_abi.split("-", 2)[:2]:
        raise RuntimeError(
            f"{extension.name} is incompatible with {python_abi}. "
            "Build the wheel with a Python interpreter matching the target ABI."
        )


# Both boards use the system opencv-spacemit package, not a PyPI OpenCV wheel.
# K1's cv2 extension additionally requires the NumPy 1.x ABI.
board = board_target()
if board == "k1":
    vision_deps = ["numpy>=1.26.0,<2"]
elif board == "k3":
    vision_deps = ["numpy>=1.26.0"]
else:
    vision_deps = ["numpy>=1.26.0", "opencv-python>=4.8.0"]


setup(
    name="spacemit_vision",
    version=f"0.1.3+{board}" if board in ("k1", "k3") else "0.1.3",
    description="Python wheel for VisionService C++ bindings",
    package_dir={"": "."},
    packages=find_packages(where="."),
    include_package_data=True,
    package_data={
        "spacemit_vision": [
            "_vision_service_cpp*.so",
            "libvision.so",
        ]
    },
    install_requires=[*vision_deps, "pyyaml>=6.0"],
    python_requires=">=3.10",
    distclass=BinaryDistribution,
)

