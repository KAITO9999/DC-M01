import tempfile
import unittest
from pathlib import Path

from src.rust_wgpu_executor import RustWgpuExecutor


class RustWgpuExecutorTests(unittest.TestCase):
    def test_missing_library_is_reported_as_unavailable_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = RustWgpuExecutor(library_path=Path(tmp) / "missing.so")
            try:
                self.assertFalse(executor.available)
                self.assertIn("not found", executor.error.lower())
            finally:
                executor.close()

    def test_vector_validation_happens_before_device_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = RustWgpuExecutor(library_path=Path(tmp) / "missing.so")
            try:
                with self.assertRaisesRegex(ValueError, "equal lengths"):
                    executor.vector_binary("add", [1.0], [1.0, 2.0])
                with self.assertRaises(ZeroDivisionError):
                    executor.vector_binary("div", [1.0], [0.0])
                with self.assertRaises(ValueError):
                    executor.vector_binary("invalid", [1.0], [2.0])
                with self.assertRaises(ValueError):
                    executor.vector_binary("add", [float("nan")], [2.0])
                with self.assertRaisesRegex(ValueError, "1..=64"):
                    executor.execute_resident_batch([])
            finally:
                executor.close()

    def test_resident_buffers_support_device_side_chaining_and_explicit_readback(self):
        executor = RustWgpuExecutor()
        if not executor.available:
            self.skipTest(executor.error or "WGPU native library is not built")
        try:
            left = executor.create_resident_buffer(4)
            right = executor.create_resident_buffer(4)
            intermediate = executor.create_resident_buffer(4)
            output = executor.create_resident_buffer(4)
            try:
                left.upload([1.0, 2.0, 3.0, 4.0])
                right.upload([10.0, 20.0, 30.0, 40.0])
                executor.execute_resident("add", left, right, intermediate, 4)
                executor.execute_resident("mul", intermediate, right, output, 4)
                self.assertEqual(output.read(), [110.0, 440.0, 990.0, 1760.0])
                metrics = executor.resident_transfer_metrics()
                self.assertEqual(metrics["host_upload_count"], 2)
                self.assertEqual(metrics["host_upload_bytes"], 32)
                self.assertEqual(metrics["readback_count"], 1)
                self.assertEqual(metrics["readback_bytes"], 16)
            finally:
                left.close()
                right.close()
                intermediate.close()
                output.close()
        finally:
            executor.close()

    def test_resident_fused_two_op_dispatch_matches_sequential_chain(self):
        executor = RustWgpuExecutor()
        if not executor.available:
            self.skipTest(executor.error or "WGPU native library is not built")
        try:
            lhs = [float(i - 20) / 3.0 for i in range(128)]
            rhs = [float(i + 1) / 7.0 for i in range(128)]
            left = executor.create_resident_buffer(len(lhs))
            right = executor.create_resident_buffer(len(rhs))
            sequential = executor.create_resident_buffer(len(lhs))
            fused = executor.create_resident_buffer(len(lhs))
            intermediate = executor.create_resident_buffer(len(lhs))
            try:
                left.upload(lhs)
                right.upload(rhs)
                executor.execute_resident("add", left, right, intermediate, len(lhs))
                executor.execute_resident("mul", intermediate, right, sequential, len(lhs))
                executor.execute_resident_fused2("add", "mul", left, right, fused, len(lhs))
                expected = [(a + b) * b for a, b in zip(lhs, rhs)]
                actual_sequential = sequential.read()
                actual_fused = fused.read()
                for expected_value, sequential_value, fused_value in zip(
                    expected, actual_sequential, actual_fused
                ):
                    self.assertAlmostEqual(sequential_value, expected_value, delta=max(1e-5, abs(expected_value) * 1e-5))
                    self.assertAlmostEqual(fused_value, expected_value, delta=max(1e-5, abs(expected_value) * 1e-5))
            finally:
                left.close()
                right.close()
                sequential.close()
                fused.close()
                intermediate.close()
        finally:
            executor.close()

    def test_resident_batch_encodes_multiple_ops_into_one_submission(self):
        executor = RustWgpuExecutor()
        if not executor.available:
            self.skipTest(executor.error or "WGPU native library is not built")
        try:
            lhs = [float(i - 9) / 4.0 for i in range(96)]
            rhs = [float(i + 1) / 8.0 for i in range(96)]
            left = executor.create_resident_buffer(len(lhs))
            right = executor.create_resident_buffer(len(rhs))
            intermediate = executor.create_resident_buffer(len(lhs))
            output = executor.create_resident_buffer(len(lhs))
            try:
                left.upload(lhs)
                right.upload(rhs)
                executor.execute_resident_batch([
                    ("add", left, right, intermediate, len(lhs)),
                    ("mul", intermediate, right, output, len(lhs)),
                ])
                expected = [(a + b) * b for a, b in zip(lhs, rhs)]
                actual = output.read()
                for expected_value, actual_value in zip(expected, actual):
                    self.assertAlmostEqual(actual_value, expected_value,
                                           delta=max(1e-5, abs(expected_value) * 1e-5))
            finally:
                left.close()
                right.close()
                intermediate.close()
                output.close()
        finally:
            executor.close()

    def test_wait_idle_requires_the_native_queue_wait_symbol(self):
        executor = RustWgpuExecutor.__new__(RustWgpuExecutor)
        executor._library = object()
        executor._handle = 1
        executor._wait_idle_supported = False
        with self.assertRaisesRegex(RuntimeError, "dc_wgpu_wait_idle"):
            executor.wait_idle()

    def test_wait_idle_calls_the_native_queue_wait_symbol(self):
        class Library:
            def dc_wgpu_wait_idle(self, handle):
                self.handle = handle
                return 0

        executor = RustWgpuExecutor.__new__(RustWgpuExecutor)
        executor._wait_idle_supported = True
        executor._library = Library()
        executor._handle = 17
        executor.wait_idle()
        self.assertEqual(executor._library.handle, 17)

    def test_close_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = RustWgpuExecutor(library_path=Path(tmp) / "missing.so")
            executor.close()
            executor.close()
            self.assertFalse(executor.available)

    def test_real_android_wgpu_adapter_executes_and_matches_cpu(self):
        executor = RustWgpuExecutor()
        if not executor.available:
            self.skipTest(executor.error or "WGPU native library is not built")
        try:
            self.assertIn(executor.adapter_info["device_type"],
                          {"IntegratedGpu", "DiscreteGpu"})
            left = [1.25, -2.0, 4.5, 0.125]
            right = [0.75, 0.5, -1.5, 0.375]
            actual = executor.vector_binary("add", left, right)
            expected = [a + b for a, b in zip(left, right)]
            self.assertEqual(len(actual), len(expected))
            self.assertTrue(all(abs(a - b) <= 1e-5 for a, b in zip(actual, expected)))
            device_metrics = executor.device_execution_metrics()
            self.assertEqual(device_metrics["timestamp_query_supported"], executor.timestamp_query_supported)
            self.assertIsNone(device_metrics["device_compute_duration_ns"])  # disabled by default
            if executor.timestamp_query_supported:
                executor.set_device_timestamp_queries(True)
                try:
                    executor.vector_binary("add", left, right)
                    device_metrics = executor.device_execution_metrics()
                    self.assertIsInstance(device_metrics["device_compute_duration_ns"], int)
                    self.assertGreaterEqual(device_metrics["device_compute_duration_ns"], 0)
                finally:
                    executor.set_device_timestamp_queries(False)
            else:
                self.assertIsNone(device_metrics["device_compute_duration_ns"])
            for size in (64, 8, 512, 32):
                lhs = [float(i) / 7.0 for i in range(size)]
                rhs = [float(i + 1) / 11.0 for i in range(size)]
                result = executor.vector_binary("mul", lhs, rhs)
                self.assertEqual(len(result), size)
                self.assertTrue(all(
                    abs(value - (a * b)) <= max(1e-5, abs(a * b) * 1e-5)
                    for value, a, b in zip(result, lhs, rhs)
                ))
        finally:
            executor.close()


if __name__ == "__main__":
    unittest.main()
