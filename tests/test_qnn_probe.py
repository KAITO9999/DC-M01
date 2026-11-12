import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.backend_stack.probes import _probe_qnn_components


class QnnProbeTests(unittest.TestCase):
    def test_vendor_stub_is_not_mistaken_for_an_executable_npu(self):
        original_is_file = Path.is_file

        def fake_is_file(path):
            if str(path) == "/vendor/lib64/libSnpeHtpV81Stub.so":
                return True
            if str(path).startswith("/vendor/"):
                return False
            return original_is_file(path)

        with patch.dict(os.environ, {}, clear=True), \
             patch("src.backend_stack.probes.ctypes.util.find_library", return_value=None), \
             patch("src.backend_stack.probes.shutil.which", return_value=None), \
             patch("src.backend_stack.probes.Path.is_file", fake_is_file):
            report = _probe_qnn_components()
        self.assertEqual(report["state"], "vendor_stub_only")
        self.assertFalse(report["executor_ready"])
        self.assertTrue(report["vendor_stubs"])

    def test_complete_qnn_runtime_libraries_are_detected_but_not_marked_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library_dir = root / "lib" / "aarch64-android"
            library_dir.mkdir(parents=True)
            for name in ("libQnnSystem.so", "libQnnHtp.so"):
                (library_dir / name).write_bytes(b"stub-for-probe-only")
            with patch.dict(os.environ, {"QNN_SDK_ROOT": str(root)}, clear=True), \
                 patch("src.backend_stack.probes.ctypes.util.find_library", return_value=None), \
                 patch("src.backend_stack.probes.shutil.which", return_value=None):
                report = _probe_qnn_components()
            self.assertEqual(report["state"], "qnn_runtime_detected_execution_unverified")
            self.assertFalse(report["executor_ready"])
            self.assertEqual(len(report["sdk_libraries"]), 2)

    def test_partial_sdk_is_not_marked_as_full_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library_dir = root / "lib" / "aarch64-android"
            library_dir.mkdir(parents=True)
            (library_dir / "libQnnSystem.so").write_bytes(b"partial")
            with patch.dict(os.environ, {"QNN_SDK_ROOT": str(root)}, clear=True), \
                 patch("src.backend_stack.probes.ctypes.util.find_library", return_value=None), \
                 patch("src.backend_stack.probes.shutil.which", return_value=None):
                report = _probe_qnn_components()
            self.assertEqual(report["state"], "qnn_sdk_partial_execution_unverified")
            self.assertFalse(report["executor_ready"])


if __name__ == "__main__":
    unittest.main()
