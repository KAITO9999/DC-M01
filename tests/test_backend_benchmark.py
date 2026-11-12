import unittest

from src.foundations.compute.backend_benchmark import (
    benchmark_backend,
    benchmark_resident_chain,
    run_backend_comparison,
)
from src.foundations.compute.executor import CPUExecutor
from src.rust_wgpu_executor import RustWgpuExecutor


class BackendBenchmarkTests(unittest.TestCase):
    def test_cpu_report_has_parity_and_separates_unavailable_counters(self):
        report = benchmark_backend(CPUExecutor(), vector_size=32, warmup=1, repeats=3)
        self.assertEqual(report["correctness"], "pass")
        self.assertIsNone(report["execution_start_latency_ms"])
        self.assertGreaterEqual(report["host_dispatch_latency"]["median_ms"], 0.0)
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


if __name__ == "__main__":
    unittest.main()
