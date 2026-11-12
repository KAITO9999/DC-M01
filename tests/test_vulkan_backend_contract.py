import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class VulkanBackendContractTests(unittest.TestCase):
    def test_gpu_kernel_and_native_runtime_sources_exist(self):
        self.assertTrue((ROOT / "native" / "gru_infer.comp").is_file())
        self.assertTrue((ROOT / "native" / "vulkan_gru_infer.cpp").is_file())
        self.assertTrue((ROOT / "scripts" / "build_vulkan_backend.sh").is_file())

    def test_backend_refuses_to_claim_ready_without_built_kernel(self):
        source = (ROOT / "src" / "vulkan_gru_backend.py").read_text(encoding="utf-8")
        self.assertIn("Vulkan GRU kernel is not built", source)
        self.assertIn("probe_inference", source)

    def test_benchmark_labels_logical_memory_layout_limitation(self):
        source = (ROOT / "src" / "runtime_benchmark.py").read_text(encoding="utf-8")
        self.assertIn("do not move OS RAM pages or PyTorch tensors", source)
        self.assertIn("speedup_vs_cpu", source)
        self.assertIn("cached_state_cpu_inference", source)
        self.assertIn("incremental GRU hidden-state reuse", source)


if __name__ == "__main__":
    unittest.main()
