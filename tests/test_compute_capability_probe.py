import tempfile
import unittest
from pathlib import Path

from src.foundations.compute.capability_probe import (
    probe_compute_capabilities,
    probe_nnapi_devices,
    probe_termux_npu_access,
)


class ComputeCapabilityProbeTests(unittest.TestCase):
    def test_candidate_qnn_and_nnapi_libraries_are_not_claimed_as_verified(self):
        with tempfile.TemporaryDirectory() as root:
            vendor = Path(root) / "vendor" / "lib64"
            vendor.mkdir(parents=True)
            (vendor / "libQnnHtp.so").write_bytes(b"candidate")
            (vendor / "libneuralnetworks_packageinfo.so").write_bytes(b"candidate")
            nnapi_report = {
                "status": "reference_device_only", "runtime_library": "libneuralnetworks.so",
                "device_count": 1, "devices": [{"name": "nnapi-reference", "type": "unknown"}],
                "accelerator_count": 0, "execution_verified": False,
            }
            report = probe_compute_capabilities(
                library_roots=(root,), clinfo_output="Number of platforms 0", cpu_count=8,
                nnapi_device_report=nnapi_report,
                qnn_runtime_report={"status": "client_runtime_not_loadable", "loadable_libraries": [],
                                   "checked_libraries": [], "errors": {}, "execution_verified": False},
            )
            self.assertEqual(report["cpu"]["logical_cpu_count"], 8)
            self.assertEqual(report["opencl"]["status"], "no_platform")
            self.assertEqual(report["qualcomm_qnn_htp"]["status"],
                             "candidate_libraries_found_but_client_runtime_unavailable")
            self.assertFalse(report["qualcomm_qnn_htp"]["execution_verified"])
            self.assertEqual(report["android_nnapi"]["status"], "reference_device_only")
            self.assertEqual(report["android_nnapi"]["candidate_library_status"], "candidate_library_found")
            self.assertFalse(report["android_nnapi"]["execution_verified"])

    def test_qnn_header_files_are_not_misreported_as_runtime_libraries(self):
        with tempfile.TemporaryDirectory() as root:
            vendor = Path(root) / "vendor" / "lib64"
            vendor.mkdir(parents=True)
            (vendor / "hexagon_types.h").write_text("header", encoding="utf-8")
            (vendor / "libHexlpQnnHtp.so").write_bytes(b"vendor candidate")
            (vendor / "libQnnHtp.so.1").write_bytes(b"versioned candidate")
            report = probe_compute_capabilities(
                library_roots=(root,), clinfo_output="Number of platforms 0", cpu_count=4,
                nnapi_device_report={"status": "runtime_not_loadable", "execution_verified": False},
                qnn_runtime_report={"status": "client_runtime_not_loadable", "loadable_libraries": [],
                                   "checked_libraries": [], "errors": {}, "execution_verified": False},
            )
            candidates = report["qualcomm_qnn_htp"]["candidate_libraries"]
            self.assertEqual(candidates, [str(vendor / "libHexlpQnnHtp.so"), str(vendor / "libQnnHtp.so.1")])

    def test_nnapi_probe_is_explicit_about_runtime_and_execution_state(self):
        report = probe_nnapi_devices()
        self.assertIn(report["status"], {
            "runtime_not_loadable", "runtime_api_incomplete", "device_enumeration_failed",
            "no_devices", "reference_device_only", "no_accelerator_device_exposed",
            "accelerator_enumerated_not_execution_verified",
        })
        self.assertFalse(report["execution_verified"])
        if report["device_count"]:
            self.assertEqual(len(report["devices"]), report["device_count"])
            self.assertEqual(report["accelerator_count"], sum(
                row["type"] == "accelerator" for row in report["devices"]
            ))

    def test_missing_candidate_libraries_are_reported_not_guessed(self):
        with tempfile.TemporaryDirectory() as root:
            report = probe_compute_capabilities(
                library_roots=(root,), clinfo_output="Number of platforms 1", cpu_count=4,
                nnapi_device_report={"status": "not_detected", "execution_verified": False},
                qnn_runtime_report={"status": "client_runtime_not_loadable", "loadable_libraries": [],
                                   "checked_libraries": [], "errors": {}, "execution_verified": False},
            )
            self.assertEqual(report["opencl"]["status"], "available")
            self.assertEqual(report["qualcomm_qnn_htp"]["status"], "client_runtime_not_loadable")
            self.assertEqual(report["android_nnapi"]["status"], "not_detected")


    def test_termux_npu_access_probe_distinguishes_presence_from_dispatch(self):
        report = probe_termux_npu_access(device_nodes=("/path/that/does/not/exist",),
                                         client_libraries=("/path/that/does/not/exist.so",))
        self.assertFalse(report["executor_ready"])
        self.assertFalse(report["model_dispatch_verified"])
        self.assertFalse(report["fastrpc_node_open"])
        self.assertFalse(report["qnn_client_library_loadable"])
        self.assertIn("security_context", report)

    def test_compute_report_includes_termux_npu_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            report = probe_compute_capabilities(
                library_roots=(root,), clinfo_output="Number of platforms 0", cpu_count=4,
                nnapi_device_report={"status": "no_accelerator_device_exposed", "execution_verified": False},
                qnn_runtime_report={"status": "client_runtime_not_loadable", "loadable_libraries": [],
                                    "checked_libraries": [], "errors": {}, "execution_verified": False},
            )
            self.assertIn("termux_npu_access", report)
            self.assertFalse(report["termux_npu_access"]["executor_ready"])


if __name__ == "__main__":
    unittest.main()
