"""Exercise board detection and setuptools metadata without building native code."""

import os
import runpy
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


SETUP = Path(__file__).resolve().parents[3] / "src/python/setup.py"


class WheelMetadataTest(unittest.TestCase):
    def metadata(self, env, compatible=None):
        def read_compatible(path):
            self.assertEqual(path, Path("/proc/device-tree/compatible"))
            if compatible is None:
                raise FileNotFoundError(path)
            return compatible

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, env, clear=True))
            stack.enter_context(patch.object(Path, "read_bytes", read_compatible))
            # Do not inspect stale native binaries in an existing checkout;
            # ABI validation is exercised by the real wheel build.
            stack.enter_context(patch.object(Path, "glob", return_value=[]))
            setup = stack.enter_context(patch("setuptools.setup"))
            runpy.run_path(str(SETUP))
            return setup.call_args.kwargs

    def assert_metadata(self, metadata, version, depends):
        self.assertEqual(metadata["version"], version)
        self.assertEqual(metadata["install_requires"], [*depends, "pyyaml>=6.0"])

    def test_native_k1(self):
        self.assert_metadata(
            self.metadata({}, b"spacemit,k1-x\0"),
            "0.1.3+k1", ["numpy>=1.26.0,<2"],
        )

    def test_native_k3(self):
        for compatible in (b"spacemit,k3-pico-itx\0", b"spacemit,k3-bs01dcma\0", b"spacemit,k3\0"):
            with self.subTest(compatible=compatible):
                self.assert_metadata(
                    self.metadata({}, compatible), "0.1.3+k3", ["numpy>=1.26.0"],
                )

    def test_sdk_cross_targets(self):
        for board, target, numpy_dep in (
            ("k1", "k1-muse-pipro-minimal", "numpy>=1.26.0,<2"),
            ("k3", "k3-com260-minimal", "numpy>=1.26.0"),
        ):
            with self.subTest(target=target):
                self.assert_metadata(
                    self.metadata({"BUILD_TARGET": target, "_PYTHON_HOST_PLATFORM": "linux-riscv64"}),
                    f"0.1.3+{board}", [numpy_dep],
                )

    def test_sdk_explicit_target_overrides_board(self):
        self.assert_metadata(
            self.metadata({"BUILD_TARGET": "k3"}, b"spacemit,k1-x\0"),
            "0.1.3+k3", ["numpy>=1.26.0"],
        )

    def test_generic_platform_keeps_opencv_dependency(self):
        for env in ({}, {"_PYTHON_HOST_PLATFORM": "linux-x86_64"}):
            with self.subTest(env=env):
                self.assert_metadata(
                    self.metadata(env), "0.1.3", ["numpy>=1.26.0", "opencv-python>=4.8.0"],
                )

    def test_cross_riscv_requires_board(self):
        with self.assertRaisesRegex(RuntimeError, "Set BUILD_TARGET=k1 or BUILD_TARGET=k3"):
            self.metadata({"_PYTHON_HOST_PLATFORM": "linux-riscv64"})


if __name__ == "__main__":
    unittest.main()
