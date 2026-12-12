import unittest
from typing import ClassVar

from src.compute_executor import (
    AutoMemoryExecutor,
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
            self.assertIn(report["reason"], {
                "no_platform", "vendor_driver_present_but_android_namespace_blocked",
            })
            if report["reason"] == "vendor_driver_present_but_android_namespace_blocked":
                self.assertTrue(report["vendor_driver"]["present"])
                self.assertFalse(report["vendor_driver"]["loadable"])

    def test_opencl_probe_distinguishes_vendor_driver_from_termux_namespace_access(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            vendor_library = Path(directory) / "libOpenCL.so"
            vendor_library.write_bytes(b"vendor library marker")
            executor = OpenCLExecutor(vendor_library_path=str(vendor_library))
            with patch.object(executor, "_enumerate", return_value=([], 0)), patch(
                "src.foundations.compute.executor.ctypes.CDLL",
                side_effect=OSError('not accessible for the namespace "(default)"'),
            ):
                report = executor.probe()

        self.assertFalse(report["available"])
        self.assertEqual(report["reason"], "vendor_driver_present_but_android_namespace_blocked")
        self.assertTrue(report["vendor_driver"]["present"])
        self.assertFalse(report["vendor_driver"]["loadable"])
        self.assertEqual(report["vendor_driver"]["status"], "namespace_blocked")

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

    def test_auto_executor_uses_cpu_when_no_physical_accelerator_is_available(self):
        class FakeWgpuCpu:
            def __init__(self):
                self.adapter_info = {"device_type": "Cpu", "name": "software"}
                self.closed = False

            def probe(self):
                return {"available": True, "state": "execution_verified"}
            def close(self):
                self.closed = True

        software = FakeWgpuCpu()
        executor, selection = create_memory_executor(
            "AUTO", opencl_factory=OpenCLExecutor, wgpu_factory=lambda: software,
            nnapi_factory=lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("no NNAPI accelerator")),
        )
        self.assertIsInstance(executor, AutoMemoryExecutor)
        from src.rust_cpu_executor import RustCPUExecutor
        expected_backend = (
            "RUST_CPU" if RustCPUExecutor().implementation == "rust_native" else "CPU"
        )
        self.assertEqual(selection["backend"], expected_backend)
        self.assertTrue(selection["fallback"])
        self.assertEqual(executor.name, expected_backend)
        self.assertEqual(selection["reason"], "no_verified_hardware_accelerators")
        self.assertTrue(software.closed)

    def test_auto_executor_exposes_in_place_cpu_reference_path(self):
        from array import array

        executor, _selection = create_memory_executor(
            "AUTO", freeze_policy=type("FrozenPolicy", (), {
                "is_frozen": lambda self, _feature: True
            })(),
        )
        output = array("d", [0.0, 0.0, 0.0])
        executor.vector_binary_into(
            "mul", array("d", [2.0, 3.0, 4.0]),
            array("d", [5.0, 6.0, 7.0]), output,
        )
        self.assertEqual(list(output), [10.0, 18.0, 28.0])

    def test_auto_executor_obeys_compute_feature_freezes_before_probing_devices(self):
        class FrozenPolicy:
            def is_frozen(self, feature):
                return feature in {"compute.gpu.execute", "compute.npu.execute"}

        def should_not_probe(**_kwargs):
            raise AssertionError("a frozen accelerator must not be probed")

        executor, selection = create_memory_executor(
            "AUTO", opencl_factory=should_not_probe, wgpu_factory=should_not_probe,
            nnapi_factory=should_not_probe, freeze_policy=FrozenPolicy(),
        )
        self.assertEqual(executor.vector_binary("add", [1], [2]), [3.0])
        self.assertEqual(selection["blocked_by_feature_freeze"], ["GPU", "NPU"])
        self.assertEqual(selection["probes"]["GPU"]["state"], "blocked")
        self.assertEqual(selection["probes"]["NPU"]["state"], "blocked")

    def test_auto_executor_selects_only_a_measured_faster_parity_checked_candidate(self):
        from unittest.mock import patch

        class FastGPU:
            name = "FAST_GPU"
            def __init__(self):
                self.calls = 0
            def vector_binary(self, operation, left, right):
                self.calls += 1
                return CPUExecutor().vector_binary(operation, left, right)

        gpu = FastGPU()
        selection = {}
        executor = AutoMemoryExecutor(
            {"GPU": gpu}, min_vector_size=1, min_speedup=0.15,
            benchmark_repeats=3, selection=selection,
        )
        clock = [0, .010, 1, 1.010, 2, 2.010, 3, 3.004, 4, 4.004, 5, 5.004]
        with patch("src.foundations.compute.executor.time.perf_counter", side_effect=clock):
            result = executor.vector_binary("add", [1, 2], [3, 4])
        self.assertEqual(result, [4.0, 6.0])
        self.assertEqual(selection["backend"], "GPU")
        self.assertEqual(selection["reason"], "workload_specific_measured_speedup_and_parity")
        self.assertEqual(selection["workload_routes"]["add:2"]["selected_backend"], "GPU")
        self.assertEqual(selection["workload_routes"]["add:2"]["initial_call_backend"], "CPU_reference_benchmark")
        self.assertEqual(gpu.calls, 3)
        self.assertEqual(executor.vector_binary("add", [1, 2], [3, 4]), [4.0, 6.0])
        self.assertEqual(gpu.calls, 4)

    def test_auto_executor_keeps_cpu_when_accelerator_does_not_repay_transfer_cost(self):
        from unittest.mock import patch

        class SlowGPU:
            def vector_binary(self, operation, left, right):
                return CPUExecutor().vector_binary(operation, left, right)

        auto = AutoMemoryExecutor({"GPU": SlowGPU()}, min_vector_size=1, benchmark_repeats=3)
        clock = [0, .001, 1, 1.001, 2, 2.001, 3, 3.010, 4, 4.010, 5, 5.010]
        with patch("src.foundations.compute.executor.time.perf_counter", side_effect=clock):
            result = auto.vector_binary("mul", [2, 3], [4, 5])
        self.assertEqual(result, [8.0, 15.0])
        self.assertEqual(auto.selection["backend"], "CPU")
        self.assertTrue(auto.selection["fallback"])
        self.assertEqual(auto.routes[("mul", 2)].name, "CPU")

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

    def test_auto_executor_quarantines_a_parity_mismatch(self):
        class BadGPU:
            def __init__(self):
                self.closed = False
            def vector_binary(self, operation, left, right):
                return [999.0 for _ in left]
            def close(self):
                self.closed = True

        gpu = BadGPU()
        auto = AutoMemoryExecutor({"GPU": gpu}, min_vector_size=1)
        self.assertEqual(auto.vector_binary("add", [1, 2], [3, 4]), [4.0, 6.0])
        self.assertTrue(gpu.closed)
        self.assertEqual(auto.selection["backend"], "CPU")
        self.assertEqual(auto.selection["workload_routes"]["add:2"]["reason"], "no_accelerator_cleared_speedup_and_parity_gate")
        self.assertEqual(auto.candidates, {})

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
