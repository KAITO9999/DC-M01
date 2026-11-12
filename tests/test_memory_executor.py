import unittest
from typing import ClassVar

from src.compute_executor import (
    CPUExecutor,
    OpenCLExecutor,
    VerifiedFallbackExecutor,
    create_memory_executor,
)


class ComputeExecutorTests(unittest.TestCase):
    def test_cpu_executor_supports_bounded_binary_operations(self):
        executor = CPUExecutor()
        self.assertEqual(executor.binary_op("add", 2, 3), 5.0)
        self.assertEqual(executor.binary_op("sub", 7, 2), 5.0)
        self.assertEqual(executor.binary_op("mul", 2, 3), 6.0)
        self.assertEqual(executor.binary_op("div", 8, 2), 4.0)
        self.assertEqual(executor.binary_op("min", 8, 2), 2.0)
        self.assertEqual(executor.binary_op("max", 8, 2), 8.0)

    def test_cpu_executor_rejects_division_by_zero_and_unknown_ops(self):
        executor = CPUExecutor()
        with self.assertRaises(ZeroDivisionError):
            executor.binary_op("div", 1, 0)
        with self.assertRaises(ValueError):
            executor.binary_op("pow", 2, 3)

    def test_cpu_vector_operation_preserves_shape(self):
        result = CPUExecutor().vector_binary("mul", [1, 2, 3], [4, 5, 6])
        self.assertEqual(result, [4.0, 10.0, 18.0])

    def test_opencl_probe_is_nonfatal_when_no_platform_is_installed(self):
        executor = OpenCLExecutor()
        report = executor.probe()
        self.assertIn("available", report)
        self.assertIn("platform_count", report)
        if report["platform_count"] == 0:
            self.assertFalse(report["available"])
            self.assertIn("no_platform", report["reason"])

    def test_opencl_runtime_failure_switches_to_cpu_and_stays_there(self):
        class BrokenOpenCL:
            name = "OPENCL"
            def __init__(self):
                self.calls = 0
            def vector_binary(self, operation, left, right):
                self.calls += 1
                raise RuntimeError("driver failure")
        primary = BrokenOpenCL()
        executor = VerifiedFallbackExecutor(primary)
        self.assertEqual(executor.vector_binary("add", [1, 2], [3, 4]), [4.0, 6.0])
        self.assertEqual(executor.name, "CPU_FALLBACK")
        self.assertIn("driver failure", executor.fallback_reason)
        self.assertEqual(executor.vector_binary("mul", [2], [5]), [10.0])
        self.assertEqual(primary.calls, 1)

    def test_auto_executor_stays_on_reference_until_workload_profile_exists(self):
        executor, selection = create_memory_executor("AUTO", opencl_factory=OpenCLExecutor)
        self.assertEqual(selection["backend"], "CPU")
        self.assertTrue(selection["fallback"])
        self.assertEqual(executor.name, "CPU")
        self.assertIn("workload_specific", selection["reason"])

    def test_explicit_wgpu_uses_a_verified_gpu_and_cached_fallback(self):
        class FakeWgpu:
            name = "WGPU_TEST"
            def __init__(self, device_type="IntegratedGpu"):
                self.adapter_info = {"device_type": device_type, "name": "test gpu"}
                self.calls = 0
                self.closed = False
            def probe(self):
                return {
                    "available": True,
                    "state": "execution_verified",
                    "device": self.adapter_info,
                }
            def vector_binary(self, operation, left, right):
                self.calls += 1
                return CPUExecutor().vector_binary(operation, left, right)
            def close(self):
                self.closed = True

        gpu = FakeWgpu()
        executor, selection = create_memory_executor("WGPU", wgpu_factory=lambda: gpu)
        self.assertEqual(selection["backend"], "WGPU_VULKAN_GPU")
        self.assertEqual(executor.vector_binary("add", [1], [2]), [3.0])
        self.assertEqual(executor.vector_binary("add", [1], [2]), [3.0])
        self.assertEqual(gpu.calls, 2)
        self.assertEqual(executor.name, "WGPU_TEST")

    def test_explicit_wgpu_rejects_software_cpu_adapter(self):
        class FakeWgpuCpu:
            adapter_info: ClassVar[dict[str, str]] = {"device_type": "Cpu", "name": "software"}
            closed = False
            def probe(self):
                return {"available": True, "state": "execution_verified"}
            def close(self):
                self.closed = True
        gpu = FakeWgpuCpu()
        executor, selection = create_memory_executor("WGPU", wgpu_factory=lambda: gpu)
        self.assertEqual(selection["backend"], "CPU")
        self.assertTrue(selection["fallback"])
        self.assertTrue(gpu.closed)
        self.assertEqual(executor.vector_binary("add", [1], [2]), [3.0])

    def test_explicit_rust_executor_is_a_separate_choice(self):
        _executor, selection = create_memory_executor("RUST")
        self.assertEqual(selection["configured"], "RUST")
        self.assertIn(selection["backend"], {"RUST_CPU", "CPU"})
        self.assertIn(selection["implementation"], {"rust_native", "python_reference"})

    def test_accelerator_fallback_checks_first_output_then_periodically_audits(self):
        class CountingReference(CPUExecutor):
            def __init__(self):
                self.calls = 0
            def vector_binary(self, operation, left, right):
                self.calls += 1
                return super().vector_binary(operation, left, right)

        class StableAccelerator:
            name = "TEST_GPU"
            def __init__(self):
                self.calls = 0
            def vector_binary(self, operation, left, right):
                self.calls += 1
                return CPUExecutor().vector_binary(operation, left, right)

        reference = CountingReference()
        primary = StableAccelerator()
        executor = VerifiedFallbackExecutor(primary, reference, audit_interval=3)
        for _ in range(4):
            self.assertEqual(executor.vector_binary("add", [1, 2], [3, 4]), [4.0, 6.0])
        self.assertEqual(primary.calls, 4)
        self.assertEqual(reference.calls, 2)

    def test_accelerator_output_mismatch_falls_back_and_is_quarantined(self):
        class BadAccelerator:
            name = "BAD_GPU"
            def __init__(self):
                self.calls = 0
            def vector_binary(self, operation, left, right):
                self.calls += 1
                return [999.0 for _ in left]

        primary = BadAccelerator()
        executor = VerifiedFallbackExecutor(primary, audit_interval=64)
        self.assertEqual(executor.vector_binary("add", [1, 2], [3, 4]), [4.0, 6.0])
        self.assertIn("ArithmeticError", executor.fallback_reason)
        self.assertEqual(executor.name, "CPU_FALLBACK")
        self.assertEqual(executor.vector_binary("add", [1], [2]), [3.0])
        self.assertEqual(primary.calls, 1)


if __name__ == "__main__":
    unittest.main()
