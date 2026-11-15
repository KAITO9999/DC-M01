import unittest

from src.foundations.compute.capability_probe import probe_nnapi_devices
from src.foundations.compute.executor import CPUExecutor
from src.foundations.compute.nnapi_executor import (
    NNAPIExecutor,
    NNAPIUnavailable,
)


class NNAPIExecutorTests(unittest.TestCase):
    def test_exact_cpu_reference_device_executes_binary_ops_and_matches_cpu(self):
        try:
            executor = NNAPIExecutor(device_type="cpu")
        except NNAPIUnavailable as exc:
            self.skipTest(str(exc))
        cpu = CPUExecutor()
        left = [float(index - 11) for index in range(32)]
        right = [float((index % 7) + 1) for index in range(32)]
        try:
            for operation in ("add", "sub", "mul", "div", "min", "max"):
                with self.subTest(operation=operation):
                    actual = executor.vector_binary(operation, left, right)
                    expected = cpu.vector_binary(operation, left, right)
                    self.assertEqual(len(actual), len(expected))
                    self.assertTrue(all(abs(a - b) <= 1e-5 for a, b in zip(actual, expected)))
            self.assertTrue(executor.execution_verified)
            duration_metrics = executor.device_execution_metrics()
            if duration_metrics["device_compute_duration_ns"] is not None:
                self.assertGreaterEqual(duration_metrics["device_compute_duration_ns"], 0)
            self.assertEqual(duration_metrics["duration_source"], "ANeuralNetworksExecution_getDuration")
            self.assertEqual(executor.describe()["cached_graph_count"], 6)
            metrics = executor.transfer_metrics()
            self.assertEqual(metrics["host_upload_count"], 12)
            self.assertEqual(metrics["readback_count"], 6)
            self.assertEqual(metrics["host_upload_bytes"], 32 * 2 * 4 * 6)
            self.assertEqual(metrics["readback_bytes"], 32 * 4 * 6)
        finally:
            executor.close()

    def test_nnapi_probe_marks_the_adapter_as_legacy_only(self):
        try:
            executor = NNAPIExecutor(device_type="cpu")
        except NNAPIUnavailable as exc:
            self.skipTest(str(exc))
        try:
            report = executor.probe()
            self.assertTrue(report["deprecated"])
            self.assertEqual(report["deprecated_since_android"], 15)
            self.assertFalse(report["recommended_for_new_projects"])
            self.assertEqual(report["role"], "explicit_legacy_compatibility_only")
        finally:
            executor.close()

    def test_division_by_zero_and_nonfinite_inputs_are_rejected_before_dispatch(self):
        try:
            executor = NNAPIExecutor(device_type="cpu")
        except NNAPIUnavailable as exc:
            self.skipTest(str(exc))
        try:
            with self.assertRaises(ZeroDivisionError):
                executor.vector_binary("div", [1.0], [0.0])
            with self.assertRaises(ValueError):
                executor.vector_binary("add", [float("nan")], [1.0])
            self.assertEqual(executor.describe()["cached_graph_count"], 0)
        finally:
            executor.close()

    def test_accelerator_selection_never_falls_back_to_reference_cpu(self):
        devices = probe_nnapi_devices()
        if devices.get("accelerator_count", 0) == 0:
            with self.assertRaisesRegex(NNAPIUnavailable, "accelerator"):
                NNAPIExecutor(device_type="accelerator")
        else:
            with NNAPIExecutor(device_type="accelerator") as executor:
                self.assertEqual(executor.device_info["type"], "accelerator")
                self.assertEqual(executor.probe()["selected_device_only"], True)

    def test_close_is_idempotent_and_execution_after_close_is_rejected(self):
        try:
            executor = NNAPIExecutor(device_type="cpu")
        except NNAPIUnavailable as exc:
            self.skipTest(str(exc))
        executor.close()
        executor.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            executor.vector_binary("add", [1.0], [2.0])


if __name__ == "__main__":
    unittest.main()
