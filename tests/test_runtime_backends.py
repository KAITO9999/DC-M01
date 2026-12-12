import json
import tempfile
import unittest
from pathlib import Path

from src.runtime_backends import (
    BACKENDS,
    BackendRegistry,
    RuntimeSettings,
    detect_backends,
    resolve_backend,
)


class RuntimeBackendTests(unittest.TestCase):
    def test_exposes_legacy_backends_and_host_auto(self):
        self.assertEqual(set(BACKENDS), {"AUTO", "CPU", "GPU", "NPU", "DC_CPU", "DC_GPU", "DC_NPU"})

    def test_cpu_and_legacy_adaptive_memory_are_available_without_gpu(self):
        status = {"Termux_CPU": "OK", "Vulkan_GPU": "WARNING", "OpenCL_NPU": "404_error", "adaptive_memory": "OK"}
        result = resolve_backend("DC_GPU", status, user_selected=False)
        self.assertEqual(result["effective_backend"], "DC_CPU")
        self.assertTrue(result["fallback"])
        self.assertFalse(result["persisted_user_setting_changed"])
        self.assertEqual(result["reason"], "gpu_path_warning")

    def test_explicit_user_setting_is_not_overwritten_by_fallback(self):
        status = {"Termux_CPU": "OK", "Vulkan_GPU": "WARNING", "OpenCL_NPU": "404_error", "adaptive_memory": "OK"}
        result = resolve_backend("GPU", status, user_selected=True)
        self.assertEqual(result["effective_backend"], "CPU")
        self.assertEqual(result["configured_backend"], "GPU")
        self.assertFalse(result["persisted_user_setting_changed"])
        self.assertTrue(result["fallback"])

    def test_gpu_is_usable_only_after_compute_probe_passes(self):
        status = {"Termux_CPU": "OK", "Vulkan_GPU": "WARNING", "OpenCL_NPU": "404_error", "adaptive_memory": "OK"}
        self.assertEqual(resolve_backend("GPU", status)["effective_backend"], "CPU")
        status["Vulkan_GPU"] = "OK"
        self.assertEqual(resolve_backend("GPU", status)["effective_backend"], "GPU")

    def test_auto_uses_gpu_only_after_model_parity_and_performance_probe(self):
        status = {"Termux_CPU": "OK", "Vulkan_GPU": "WARNING", "NPU_Runtime": "NOT_INTEGRATED"}
        cpu = resolve_backend("AUTO", status)
        self.assertEqual(cpu["effective_backend"], "CPU")
        self.assertTrue(cpu["fallback"])
        self.assertIn("cpu_fallback", cpu["reason"])
        status["Vulkan_GPU"] = "OK"
        gpu = resolve_backend("AUTO", status)
        self.assertEqual(gpu["effective_backend"], "GPU")
        self.assertFalse(gpu["fallback"])
        self.assertEqual(gpu["reason"], "auto_gpu_parity_and_performance_verified")

    def test_auto_does_not_select_unintegrated_npu(self):
        status = {"Termux_CPU": "OK", "Vulkan_GPU": "WARNING", "NPU_Runtime": "OK"}
        result = resolve_backend("AUTO", status)
        self.assertEqual(result["effective_backend"], "CPU")

    def test_auto_setting_can_be_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RuntimeSettings(Path(tmp) / "settings.json")
            settings.save({"configured_backend": "AUTO"})
            self.assertEqual(settings.load()["configured_backend"], "AUTO")

    def test_detection_does_not_probe_accelerators_when_feature_frozen(self):
        from unittest.mock import patch

        class FrozenPolicy:
            def is_frozen(self, feature):
                return feature == "compute.gpu.execute"

        with patch("src.runtime_backends._vulkan_device_summary", side_effect=AssertionError("GPU probe must be skipped")), \
             patch("src.foundations.compute.executor.OpenCLExecutor.probe", side_effect=AssertionError("OpenCL probe must be skipped")):
            status = detect_backends(run_compute_probe=True, freeze_policy=FrozenPolicy())
        self.assertEqual(status["Vulkan_GPU"], "FEATURE_FROZEN")
        self.assertEqual(status["OpenCL_Compute"], "404_error")

    def test_settings_are_atomic_and_preserve_model_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RuntimeSettings(Path(tmp) / "settings.json")
            settings.save({"configured_backend": "GPU", "model_id": "tiny-char-gru"})
            settings.update({"model_id": "test-numeric"})
            saved = settings.load()
            self.assertEqual(saved["configured_backend"], "GPU")
            self.assertEqual(saved["model_id"], "test-numeric")
            self.assertEqual(saved["memory_executor"], "AUTO")
            self.assertTrue(saved["memory_first"])

    def test_context_budget_settings_are_persisted_and_constrained(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RuntimeSettings(Path(tmp) / "settings.json")
            settings.save({
                "configured_backend": "CPU",
                "context_budget": {
                    "input_tokens": 2048,
                    "output_tokens": 2048,
                    "context_tokens": 4096,
                },
            })
            result = settings.load()["context_budget"]
            self.assertEqual(result["context_display"], "4K")
            self.assertEqual(result["context_tokens"], 4096)
            self.assertGreaterEqual(result["budget_ratio"], 2.0)
            self.assertLessEqual(result["budget_ratio"], 4.0)
            self.assertTrue(result["phase_weighting_enabled"])
            self.assertEqual(result["raw_intake_tokens"], 3072)

    def test_provider_selection_is_persisted_and_unknown_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RuntimeSettings(Path(tmp) / "settings.json")
            settings.save({"configured_backend": "CPU", "provider_id": "smollm2-memory"})
            self.assertEqual(settings.load()["provider_id"], "smollm2-memory")
            with self.assertRaisesRegex(ValueError, "provider"):
                settings.save({"configured_backend": "CPU", "provider_id": "unknown-provider"})

    def test_memory_executor_setting_accepts_distinct_backend_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = RuntimeSettings(Path(tmp) / "settings.json")
            settings.save({"configured_backend": "CPU", "memory_executor": "opencl"})
            self.assertEqual(settings.load()["memory_executor"], "OPENCL")
            settings.save({"configured_backend": "CPU", "memory_executor": "RUST"})
            self.assertEqual(settings.load()["memory_executor"], "RUST")
            settings.save({"configured_backend": "CPU", "memory_executor": "WGPU"})
            self.assertEqual(settings.load()["memory_executor"], "WGPU")
            with self.assertRaisesRegex(ValueError, "memory_executor"):
                settings.save({"configured_backend": "CPU", "memory_executor": "CUDA"})

    def test_legacy_dc_backend_migrates_to_explicit_compute_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({
                "configured_backend": "DC_GPU",
                "memory_first": True,
                "model_id": "tiny-char-gru",
            }), encoding="utf-8")
            saved = RuntimeSettings(path).load()
            self.assertEqual(saved["configured_backend"], "GPU")
            self.assertTrue(saved["memory_first"])

    def test_missing_settings_default_to_cpu_and_dc_route_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = RuntimeSettings(Path(tmp) / "missing.json").load()
            self.assertEqual(saved["configured_backend"], "CPU")
            self.assertTrue(saved["memory_first"])
            self.assertTrue(saved["curiosity_enabled"])
            self.assertEqual(saved["curiosity_budget"], 1)

    def test_detection_status_contains_required_display_fields_and_cpu_is_available(self):
        status = detect_backends(run_compute_probe=False)
        for key in (
            "Termux_CPU", "Vulkan_GPU", "OpenCL_Compute", "OpenCL_Detail",
            "OpenCL_Vendor_Driver", "OpenCL_Vendor_Load", "NNAPI_Status",
            "NPU_Runtime", "OpenCL_NPU", "adaptive_memory", "DC-M_backend",
        ):
            self.assertIn(key, status)
        self.assertEqual(status["Termux_CPU"], "OK")

    def test_detection_exposes_vendor_opencl_namespace_failure_without_claiming_gpu(self):
        from unittest.mock import patch

        report = {
            "available": False,
            "reason": "vendor_driver_present_but_android_namespace_blocked",
            "vendor_driver": {"present": True, "loadable": False, "status": "namespace_blocked"},
        }
        with patch("src.runtime_backends._vulkan_device_summary", return_value=(True, "Adreno Vulkan device")), patch(
            "src.runtime_backends._vulkan_model_backend_ready", return_value=(True, "Vulkan ready")
        ), patch("src.foundations.compute.executor.OpenCLExecutor.probe", return_value=report):
            status = detect_backends(run_compute_probe=True)
        self.assertEqual(status["OpenCL_Compute"], "404_error")
        self.assertEqual(status["OpenCL_Detail"], "vendor_driver_present_but_android_namespace_blocked")
        self.assertEqual(status["OpenCL_Vendor_Driver"], "PRESENT")
        self.assertEqual(status["OpenCL_Vendor_Load"], "namespace_blocked")

    def test_legacy_registry_resolves_dc_gpu_to_memory_first_route(self):
        spec = BackendRegistry().get("DC_GPU")
        self.assertEqual(spec["memory_mode"], "adaptive")
        self.assertEqual(spec["compute_backend"], "GPU")

    def test_invalid_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_backend("MAGIC", {})

    def test_opencl_alias_never_enables_npu_routing(self):
        status = {
            "Termux_CPU": "OK",
            "Vulkan_GPU": "WARNING",
            "OpenCL_Compute": "OK",
            "OpenCL_NPU": "OK",
            "NPU_Runtime": "NOT_INTEGRATED",
        }
        result = resolve_backend("NPU", status)
        self.assertEqual(result["effective_backend"], "CPU")
        self.assertTrue(result["fallback"])
        detected = detect_backends(run_compute_probe=False)
        self.assertEqual(detected["NPU_Runtime"], "NOT_INTEGRATED")
        self.assertEqual(detected["OpenCL_NPU"], "DEPRECATED_NOT_AN_NPU_INDICATOR")


    def test_litert_sidecar_detection_reports_task_scoped_devices(self):
        from unittest.mock import patch
        from src.runtime_backends import _litert_sidecar_status

        class FakeClient:
            def __init__(self, *, timeout):
                self.timeout = timeout

            def probe(self):
                return {
                    "backend": "LiteRT",
                    "cpu_available": True,
                    "npu_available": True,
                    "available_accelerators": ["CPU", "NPU"],
                    "gpu_execution_fully_confirmed": False,
                }

        with patch("src.foundations.compute.litert_npu_sidecar.LiteRTNpuSidecarClient", FakeClient):
            status = _litert_sidecar_status(gpu_allowed=True, npu_allowed=True)
        self.assertEqual(status["LiteRT_Sidecar"], "ONLINE")
        self.assertEqual(status["LiteRT_CPU"], "OK")
        self.assertEqual(status["LiteRT_NPU"], "OK")
        self.assertEqual(status["LiteRT_GPU"], "NOT_READY")

    def test_litert_sidecar_detection_respects_feature_freeze(self):
        from unittest.mock import patch
        from src.runtime_backends import _litert_sidecar_status

        class FakeClient:
            def __init__(self, *, timeout):
                self.timeout = timeout

            def probe(self):
                return {
                    "backend": "LiteRT",
                    "cpu_available": True,
                    "npu_available": True,
                    "available_accelerators": ["CPU", "NPU"],
                    "gpu_execution_fully_confirmed": False,
                }

        with patch("src.foundations.compute.litert_npu_sidecar.LiteRTNpuSidecarClient", FakeClient):
            status = _litert_sidecar_status(gpu_allowed=True, npu_allowed=False)
        self.assertEqual(status["LiteRT_CPU"], "OK")
        self.assertEqual(status["LiteRT_NPU"], "FEATURE_FROZEN")
        self.assertEqual(status["LiteRT_GPU"], "NOT_READY")

    def test_litert_sidecar_absence_degrades_without_failing_cpu_runtime(self):
        from unittest.mock import patch
        from src.runtime_backends import _litert_sidecar_status

        class OfflineClient:
            def __init__(self, *, timeout):
                self.timeout = timeout

            def probe(self):
                raise ConnectionError("sidecar offline")

        with patch("src.foundations.compute.litert_npu_sidecar.LiteRTNpuSidecarClient", OfflineClient):
            status = _litert_sidecar_status(gpu_allowed=True, npu_allowed=True)
        self.assertEqual(status["LiteRT_Sidecar"], "NOT_READY:ConnectionError")
        self.assertEqual(status["LiteRT_CPU"], "NOT_READY")
        self.assertEqual(status["LiteRT_NPU"], "NOT_READY")


if __name__ == "__main__":
    unittest.main()
