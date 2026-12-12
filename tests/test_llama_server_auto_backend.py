import unittest

from src.ai.external.llama_server import resolve_llama_backend


class LlamaServerAutoBackendTests(unittest.TestCase):
    def test_auto_selects_only_a_hardware_gpu_device(self):
        result = resolve_llama_backend(
            "AUTO",
            "Available devices:\n  Vulkan0: Adreno (TM) 840\n",
        )
        self.assertEqual(result["backend_actual"], "GPU")
        self.assertEqual(result["device_ids"], ["Vulkan0"])
        self.assertEqual(result["reason"], "hardware_gpu_device_detected")

    def test_auto_rejects_software_vulkan_and_falls_back_to_cpu(self):
        result = resolve_llama_backend(
            "AUTO",
            "Available devices:\n  Vulkan0: llvmpipe (LLVM 21.1.8, 128 bits)\n",
        )
        self.assertEqual(result["backend_actual"], "CPU")
        self.assertEqual(result["device_ids"], [])

    def test_auto_respects_gpu_feature_freeze_even_when_a_device_is_listed(self):
        result = resolve_llama_backend(
            "AUTO", "Available devices:\n  Vulkan0: Adreno (TM) 840\n", gpu_allowed=False,
        )
        self.assertEqual(result["backend_actual"], "CPU")
        self.assertEqual(result["reason"], "gpu_execution_blocked_by_feature_freeze")

    def test_explicit_gpu_rejects_feature_frozen_execution(self):
        with self.assertRaisesRegex(RuntimeError, "feature freeze"):
            resolve_llama_backend(
                "GPU", "Available devices:\n  Vulkan0: Adreno (TM) 840\n", gpu_allowed=False,
            )

    def test_auto_falls_back_when_no_device_is_reported(self):
        result = resolve_llama_backend("AUTO", "Available devices:\n  (none)\n")
        self.assertEqual(result["backend_actual"], "CPU")

    def test_explicit_gpu_fails_closed_without_a_hardware_gpu(self):
        with self.assertRaisesRegex(RuntimeError, "hardware GPU"):
            resolve_llama_backend("GPU", "Available devices:\n  (none)\n")

    def test_explicit_npu_selects_only_a_reported_hexagon_device(self):
        result = resolve_llama_backend(
            "NPU", "Available devices:\n  HTP0: Qualcomm Hexagon v81\n",
        )
        self.assertEqual(result["backend_actual"], "NPU")
        self.assertEqual(result["device_ids"], ["HTP0"])
        self.assertEqual(result["reason"], "explicit_hexagon_htp_device_detected")

    def test_explicit_npu_fails_closed_without_htp_device(self):
        with self.assertRaisesRegex(RuntimeError, "no compatible hardware NPU"):
            resolve_llama_backend("NPU", "Available devices:\n  OpenCL0: Adreno 840\n")

    def test_explicit_npu_respects_npu_feature_freeze(self):
        with self.assertRaisesRegex(RuntimeError, "compute.npu.execute"):
            resolve_llama_backend(
                "NPU", "Available devices:\n  HTP0: Qualcomm Hexagon v81\n", npu_allowed=False,
            )

    def test_invalid_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "backend must be"):
            resolve_llama_backend("MAGIC", "")


if __name__ == "__main__":
    unittest.main()
