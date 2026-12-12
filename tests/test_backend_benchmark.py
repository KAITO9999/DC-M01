import unittest

from src.foundations.compute.backend_benchmark import (
    benchmark_backend,
    benchmark_memory_residency,
    benchmark_resident_chain,
    run_backend_comparison,
)
from src.foundations.compute.executor import CPUExecutor
from src.rust_wgpu_executor import RustWgpuExecutor


class _FakeResidentBuffer:
    def __init__(self, capacity: int, executor):
        self.capacity = capacity
        self.executor = executor
        self.values = []
        self.closed = False
        self.active = True

    def upload(self, values):
        self.values = list(values)
        self.executor.metrics["host_upload_count"] += 1
        self.executor.metrics["host_upload_bytes"] += len(self.values) * 4

    def read(self):
        self.executor.metrics["readback_count"] += 1
        self.executor.metrics["readback_bytes"] += len(self.values) * 4
        return list(self.values)

    def release(self):
        if not self.active:
            raise RuntimeError("fake buffer lease already released")
        self.active = False
        self.executor.pool.setdefault(self.capacity, []).append(self)
        return True

    def close(self):
        self.closed = True
        self.active = False


class _FakeResidentExecutor:
    def __init__(self, device_type="DiscreteGpu"):
        self.adapter_info = {"device_type": device_type, "name": "fake-device"}
        self.metrics = {}
        self.reset_transfer_metrics()
        self.buffers = []
        self.pool = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.closed = False

    def probe(self):
        return {"available": True, "state": "execution_verified"}

    def wait_idle(self):
        return None

    def create_resident_buffer(self, capacity):
        buffer = _FakeResidentBuffer(capacity, self)
        self.buffers.append(buffer)
        return buffer

    def create_reusable_resident_buffer(self, capacity):
        cached = self.pool.get(capacity, [])
        if cached:
            self.cache_hits += 1
            buffer = cached.pop()
            buffer.active = True
            buffer.closed = False
            return buffer
        self.cache_misses += 1
        return self.create_resident_buffer(capacity)

    def resident_buffer_cache_metrics(self):
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "entries": sum(len(rows) for rows in self.pool.values()),
            "cached_bytes": 0,
            "limit_bytes": 1024 * 1024,
        }

    def execute_resident(self, operation, left, right, output, vector_size):
        if operation != "add":
            raise ValueError("unsupported fake operation")
        output.values = [
            left.values[index] + right.values[index]
            for index in range(vector_size)
        ]

    def reset_transfer_metrics(self):
        self.metrics = {
            "host_upload_count": 0,
            "host_upload_bytes": 0,
            "readback_count": 0,
            "readback_bytes": 0,
        }

    def resident_transfer_metrics(self):
        return dict(self.metrics)

    def device_execution_metrics(self):
        return {"timestamp_query_supported": False}

    def close(self):
        self.closed = True


class BackendBenchmarkTests(unittest.TestCase):
    def test_cpu_report_has_parity_and_separates_unavailable_counters(self):
        report = benchmark_backend(CPUExecutor(), vector_size=32, warmup=1, repeats=3)
        self.assertEqual(report["correctness"], "pass")
        self.assertIsNone(report["execution_start_latency_ms"])
        self.assertIsNone(report["host_dispatch_latency"]["median_ms"])
        self.assertEqual(report["host_dispatch_latency_status"], "not_measured_no_explicit_host_queue")
        self.assertEqual(report["execution_lifecycle"]["start_count"], 3)
        self.assertEqual(report["execution_lifecycle"]["completion_count"], 3)
        self.assertEqual(report["backend_class"], "cpu")
        self.assertEqual(report["utilization_status"], "unavailable_without_driver_counter")
        self.assertEqual(report["timing_scope"], "host_call_to_result_available_end_to_end")
        self.assertEqual(report["transfer_count"], 0)
        self.assertEqual(report["transfer_bytes"], 0)
        self.assertEqual(report["transfer_status"], "not_applicable_cpu")

    def test_real_gpu_report_separates_device_duration_from_host_timing(self):
        executor = RustWgpuExecutor()
        if not executor.available:
            self.skipTest(executor.error or "Vulkan GPU unavailable")
        try:
            report = benchmark_backend(executor, vector_size=16, warmup=1, repeats=2)
            self.assertEqual(report["correctness"], "pass")
            self.assertEqual(report["transfer_count"], 6)
            if executor.timestamp_query_supported:
                self.assertEqual(report["device_compute_duration"]["status"],
                                 "measured_device_duration")
                self.assertEqual(report["device_compute_duration"]["samples"], 2)
                self.assertIn("median_ns", report["device_compute_duration"]["timing_ns"])
            else:
                self.assertEqual(report["device_compute_duration"]["status"],
                                 "unavailable_without_device_timestamp_support")
            self.assertIn("device_kernel_start_not_available", report["execution_start_latency_status"])
        finally:
            executor.close()

    def test_resident_chain_reports_host_payload_transfer_reduction(self):
        report = benchmark_resident_chain(vector_size=32, warmup=0, repeats=2)
        if report["status"] == "unavailable":
            self.skipTest(report.get("reason", "Vulkan resident buffers unavailable"))
        self.assertEqual(report["correctness"], "pass")
        host = report["host_roundtrip_chain"]["transfers"]
        resident = report["resident_chain"]["transfers"]
        setup = report["resident_chain"]["initial_uploads"]
        self.assertEqual(host["host_upload_count"], 8)
        self.assertEqual(host["readback_count"], 4)
        self.assertEqual(resident["host_upload_count"], 0)
        self.assertEqual(resident["readback_count"], 2)
        self.assertEqual(setup["host_upload_count"], 2)
        self.assertEqual(setup["host_upload_bytes"], 32 * 2 * 4)
        self.assertIn("host_enqueue_latency", report["batched_chain"])
        self.assertEqual(report["batched_chain"]["queue_submits_per_chain"], 1)
        self.assertEqual(report["latency_scope"]["gpu_execution_start"],
                         "unavailable_without_device_timestamp_queries")

    def test_memory_residency_benchmark_compares_host_and_disk_backups(self):
        for mode, expected_host_records in (("host", 3), ("disk", 1)):
            report = benchmark_memory_residency(
                vector_size=32,
                warmup=1,
                repeats=2,
                gpu_backup_mode=mode,
                gpu_executor_factory=lambda: _FakeResidentExecutor(),
            )
            self.assertEqual(report["status"], "measured")
            self.assertEqual(report["correctness"], "pass")
            self.assertEqual(report["gpu"]["backup_mode"], mode)
            self.assertEqual(report["gpu"]["backend_reserved_bytes"], 32 * 3 * 8)
            self.assertEqual(
                report["gpu"]["host_payload_resident_records"], expected_host_records,
            )
            self.assertEqual(
                report["gpu"]["steady_state_transfers"]["readback_count"], 2,
            )
            self.assertEqual(
                report["gpu"]["steady_state_transfers"]["host_upload_count"], 0,
            )
            self.assertEqual(report["gpu"]["buffer_cache"]["hits_during_probe"], 2)
            self.assertEqual(report["gpu"]["buffer_cache"]["reuse_cycles"], 2)
            self.assertGreater(report["cpu"]["host_payload_python_bytes_estimate"], 0)
            self.assertIsNone(report["comparison"]["winner"])
            if mode == "disk":
                self.assertGreater(report["gpu"]["disk_checkpoint_bytes"], 0)

    def test_memory_residency_benchmark_rejects_software_adapter(self):
        report = benchmark_memory_residency(
            vector_size=16,
            warmup=0,
            repeats=1,
            gpu_executor_factory=lambda: _FakeResidentExecutor(device_type="Cpu"),
        )
        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["reason"], "hardware_gpu_not_confirmed")
        self.assertEqual(report["vector_size"], 16)
        self.assertEqual(report["gpu_backup_mode"], "disk")
        self.assertIsNone(report["physical_owner_selected"])

    def test_comparison_order_contains_cpu(self):
        report = run_backend_comparison(vector_size=16, warmup=0, repeats=1,
                                        opencl_factory=lambda **_: _NoOpenCL(),
                                        wgpu_factory=lambda: _NoOpenCL())
        self.assertEqual(report["fastest_measured_order"], ["CPU"])
        self.assertEqual(report["schema_version"], 3)
        self.assertGreaterEqual(report["results"][0]["route_activation_latency_ms"], 0.0)
        self.assertEqual(report["execution_counts_by_class"]["cpu"]["available_routes"], 1)
        self.assertEqual(report["execution_counts_by_class"]["gpu"]["available_routes"], 0)
        self.assertEqual(report["execution_counts_by_class"]["npu"]["available_routes"], 0)


class _NoOpenCL:
    def probe(self):
        return {"available": False, "reason": "test_unavailable"}

    def close(self):
        pass




class _ScriptedExecutor:
    name = "CPU"

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)

    def vector_binary(self, operation, left, right):
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class BackendBenchmarkFailureTests(unittest.TestCase):
    def test_every_timed_output_is_checked_not_only_the_last(self):
        from src.foundations.compute.executor import CPUExecutor

        left = [((i % 101) - 50) / 13.0 for i in range(4)]
        right = [((i % 67) + 1) / 17.0 for i in range(4)]
        correct = CPUExecutor().vector_binary("add", left, right)
        wrong = list(correct)
        wrong[0] += 1.0
        executor = _ScriptedExecutor([wrong, correct])

        report = benchmark_backend(executor, vector_size=4, warmup=0, repeats=2)

        self.assertEqual(report["correctness"], "fail")
        self.assertEqual(report["correctness_samples"], 2)
        self.assertEqual(report["correctness_failures"], 1)
        self.assertEqual(report["status"], "correctness_failed")

    def test_runtime_failure_returns_partial_measurement_instead_of_losing_samples(self):
        from src.foundations.compute.executor import CPUExecutor

        left = [((i % 101) - 50) / 13.0 for i in range(4)]
        right = [((i % 67) + 1) / 17.0 for i in range(4)]
        correct = CPUExecutor().vector_binary("add", left, right)
        executor = _ScriptedExecutor([correct, correct, RuntimeError("device lost")])

        report = benchmark_backend(executor, vector_size=4, warmup=0, repeats=3)

        self.assertEqual(report["status"], "partial_failure")
        self.assertEqual(report["execution_lifecycle"]["start_count"], 3)
        self.assertEqual(report["execution_lifecycle"]["completion_count"], 2)
        self.assertEqual(report["execution_lifecycle"]["failure_count"], 1)
        self.assertEqual(report["timing"]["sample_count"], 2)
        self.assertIn("device lost", report["failures"][0]["message"])

    def test_boolean_benchmark_sizes_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_backend(CPUExecutor(), vector_size=True)
        with self.assertRaises(ValueError):
            benchmark_backend(CPUExecutor(), repeats=True)

    def test_memory_residency_reports_unexpected_factory_errors(self):
        def broken_factory():
            raise KeyError("adapter factory failed")

        report = benchmark_memory_residency(
            vector_size=16,
            warmup=0,
            repeats=1,
            gpu_executor_factory=broken_factory,
        )

        self.assertEqual(report["status"], "unavailable")
        self.assertEqual(report["error_type"], "KeyError")
        self.assertIn("adapter factory failed", report["reason"])


class _TimestampScriptedExecutor(_ScriptedExecutor):
    name = "GPU"
    timestamp_query_supported = True

    def set_device_timestamp_queries(self, enabled):
        self.timestamps_enabled = enabled

    @property
    def last_device_compute_duration_ns(self):
        return 100


class _BadTransferResetExecutor(_ScriptedExecutor):
    name = "GPU"

    def reset_transfer_metrics(self):
        raise RuntimeError("counter reset failed")

    def transfer_metrics(self):
        return {"host_upload_count": 4, "readback_count": 4,
                "host_upload_bytes": 64, "readback_bytes": 64}


class BackendBenchmarkInstrumentationTests(unittest.TestCase):
    def test_warmup_failure_is_reported_separately(self):
        executor = _ScriptedExecutor([RuntimeError("warmup device error")])
        report = benchmark_backend(executor, vector_size=4, warmup=1, repeats=2)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["warmup_lifecycle"]["start_count"], 1)
        self.assertEqual(report["warmup_lifecycle"]["completion_count"], 0)
        self.assertEqual(report["warmup_lifecycle"]["failure_count"], 1)
        self.assertEqual(report["execution_lifecycle"]["start_count"], 0)

    def test_timestamp_parity_does_not_inflate_timed_sample_count(self):
        from src.foundations.compute.executor import CPUExecutor
        left = [((i % 101) - 50) / 13.0 for i in range(4)]
        right = [((i % 67) + 1) / 17.0 for i in range(4)]
        correct = CPUExecutor().vector_binary("add", left, right)
        wrong = list(correct)
        wrong[0] += 1.0
        report = benchmark_backend(
            _TimestampScriptedExecutor([correct, wrong]),
            vector_size=4, warmup=0, repeats=1,
        )
        self.assertEqual(report["correctness_samples"], 1)
        self.assertEqual(report["correctness_failures"], 0)
        self.assertEqual(report["timestamp_correctness_failures"], 1)
        self.assertEqual(report["status"], "correctness_failed")

    def test_transfer_counters_are_not_reported_after_reset_failure(self):
        from src.foundations.compute.executor import CPUExecutor
        left = [((i % 101) - 50) / 13.0 for i in range(4)]
        right = [((i % 67) + 1) / 17.0 for i in range(4)]
        correct = CPUExecutor().vector_binary("add", left, right)
        report = benchmark_backend(
            _BadTransferResetExecutor([correct]),
            vector_size=4, warmup=0, repeats=1,
        )
        self.assertIsNone(report["transfer_count"])
        self.assertIsNone(report["transfer_bytes"])
        self.assertEqual(report["transfer_status"], "unavailable_transfer_counters_not_reset")
        self.assertEqual(report["status"], "measured")

    def test_non_string_operation_is_rejected_as_value_error(self):
        with self.assertRaises(ValueError):
            benchmark_backend(CPUExecutor(), operation=["add"])


if __name__ == "__main__":
    unittest.main()
