import unittest

from src.backend_stack import detect_environment, probe_backend_stack


class FakeRustExecutor:
    implementation = "rust_native"

    def vector_binary(self, operation, left, right):
        if operation == "add":
            return [a + b for a, b in zip(left, right)]
        raise ValueError(operation)


class FakeOpenCLGPU:
    def __init__(self, device_preference="AUTO", device_type="GPU", mismatch=False):
        self.device_preference = device_preference
        self.device_type = device_type
        self.mismatch = mismatch

    def probe(self):
        return {
            "available": True,
            "devices": [{"name": "test-device", "type": self.device_type}],
        }

    def vector_binary(self, operation, left, right):
        if self.mismatch:
            return [999.0 for _ in left]
        return [a + b for a, b in zip(left, right)]

    def close(self):
        return None


class FakeWgpuExecutor:
    def __init__(self, available=True, device_type="IntegratedGpu"):
        self.available = available
        self.adapter_info = {"device_type": device_type, "name": "fake wgpu"}
        self.closed = False

    def probe(self):
        return {
            "available": self.available,
            "state": "execution_verified" if self.available else "not_found",
            "device": dict(self.adapter_info),
            "backend": "Vulkan",
            "tested_operation": "memory_vector.add",
        }

    def close(self):
        self.closed = True


class BackendProbeTests(unittest.TestCase):
    def setUp(self):
        self.android = detect_environment(
            system="Linux",
            machine="aarch64",
            sys_platform="linux",
            environ={"ANDROID_ROOT": "/system", "TERMUX_VERSION": "0.1"},
        )

    def test_probe_requires_native_rust_execution_and_parity(self):
        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=FakeOpenCLGPU,
            vulkan_probe=lambda: (False, "not built"),
            wgpu_executor_factory=FakeWgpuExecutor,
        )
        self.assertTrue(report["readiness"]["android.cpu.rust_neon"])
        rust = report["reports"]["android.cpu.rust_neon"]
        self.assertEqual(rust["state"], "execution_verified")
        candidate = next(
            row for row in report["candidates"]
            if row["backend_id"] == "android.cpu.rust_neon"
        )
        self.assertTrue(candidate["ready"])
        self.assertEqual(candidate["operations"], ("memory_vector",))

    def test_opencl_gpu_requires_gpu_enumeration_and_kernel_parity(self):
        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=FakeOpenCLGPU,
            vulkan_probe=lambda: (False, "not built"),
            wgpu_executor_factory=FakeWgpuExecutor,
        )
        self.assertTrue(report["readiness"]["android.gpu.opencl"])
        self.assertEqual(
            report["reports"]["android.gpu.opencl"]["state"],
            "execution_verified",
        )

        def accelerator_only(**kwargs):
            return FakeOpenCLGPU(device_type="ACCELERATOR")
        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=accelerator_only,
            vulkan_probe=lambda: (False, "not built"),
            wgpu_executor_factory=FakeWgpuExecutor,
        )
        self.assertFalse(report["readiness"]["android.gpu.opencl"])
        self.assertNotIn("android.npu.qualcomm_qnn_htp", report["readiness"])

    def test_opencl_parity_mismatch_does_not_promote_gpu(self):
        def mismatch(**kwargs):
            return FakeOpenCLGPU(mismatch=True)
        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=mismatch,
            vulkan_probe=lambda: (False, "not built"),
            wgpu_executor_factory=FakeWgpuExecutor,
        )
        self.assertFalse(report["readiness"]["android.gpu.opencl"])
        self.assertEqual(
            report["reports"]["android.gpu.opencl"]["state"],
            "parity_mismatch",
        )

    def test_vulkan_probe_is_scoped_to_tiny_char_gru_not_general_qwen(self):
        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=lambda **kwargs: FakeOpenCLGPU(device_type="ACCELERATOR"),
            vulkan_probe=lambda: (True, "tiny-gru-probe-ok"),
            wgpu_executor_factory=FakeWgpuExecutor,
        )
        candidate = next(
            row for row in report["candidates"]
            if row["backend_id"] == "android.gpu.vulkan_tiny_gru"
        )
        self.assertTrue(candidate["ready"])
        self.assertEqual(candidate["operations"], ("tiny_char_gru_generation",))
        self.assertEqual(report["reports"]["android.gpu.vulkan_tiny_gru"]["scope"],
                         "tiny_char_gru_generation_only")

    def test_wgpu_is_ready_only_after_physical_gpu_execution_probe(self):
        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=FakeOpenCLGPU,
            vulkan_probe=lambda: (False, "not built"),
            wgpu_executor_factory=FakeWgpuExecutor,
        )
        self.assertTrue(report["readiness"]["android.gpu.wgpu_vulkan"])
        candidate = next(
            row for row in report["candidates"]
            if row["backend_id"] == "android.gpu.wgpu_vulkan"
        )
        self.assertTrue(candidate["ready"])
        self.assertEqual(candidate["operations"], ("memory_vector",))

        report = probe_backend_stack(
            self.android,
            rust_executor_factory=FakeRustExecutor,
            opencl_factory=FakeOpenCLGPU,
            vulkan_probe=lambda: (False, "not built"),
            wgpu_executor_factory=lambda: FakeWgpuExecutor(
                available=True, device_type="Cpu"
            ),
        )
        self.assertFalse(report["readiness"]["android.gpu.wgpu_vulkan"])

    def test_pc_rust_candidate_is_marked_ready_only_when_native_ffi_works(self):
        pc = detect_environment(
            system="Linux",
            machine="x86_64",
            sys_platform="linux",
            environ={},
        )
        report = probe_backend_stack(
            pc,
            rust_executor_factory=FakeRustExecutor,
        )
        self.assertTrue(report["readiness"]["pc.cpu.rust_native"])


if __name__ == "__main__":
    unittest.main()
