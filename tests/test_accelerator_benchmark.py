import unittest

from scripts.accelerator_benchmark import compare_outputs, percentile, run_backend


class FakeClient:
    def __init__(self, output=None, error=None):
        self.output = output or [1.0, 2.0]
        self.error = error
        self.requested = []
        self.profiles = []

    def infer(self, _model, _inputs, *, accelerator, profile=False):
        self.requested.append(accelerator)
        self.profiles.append(profile)
        if self.error:
            raise RuntimeError(self.error)
        return self.output

    def probe(self):
        return {
            "last_execution": {
                "requested_accelerator": self.requested[-1],
                "inference_ms": 1.25,
            }
        }


class AcceleratorBenchmarkTests(unittest.TestCase):
    def test_percentile_uses_nearest_rank(self):
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.95), 4.0)
        self.assertEqual(percentile([], 0.95), None)

    def test_compare_outputs_reports_error_metrics(self):
        result = compare_outputs([1.0, 2.0, 3.0], [1.1, 1.8, 3.0])
        self.assertAlmostEqual(result["max_abs_error"], 0.2)
        self.assertAlmostEqual(result["mean_abs_error"], 0.1)

    def test_compare_outputs_marks_shape_mismatch(self):
        result = compare_outputs([1.0], [1.0, 2.0])
        self.assertIsNone(result["max_abs_error"])
        self.assertEqual(result["reference_elements"], 1)
        self.assertEqual(result["candidate_elements"], 2)

    def test_run_backend_requests_the_selected_accelerator_and_reports_latency(self):
        client = FakeClient([4.0, 5.0])
        result = run_backend(client, b"model", [0.0], "GPU", warmup=1, iterations=2)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(client.requested, ["GPU", "GPU", "GPU"])
        self.assertEqual(result["last_runtime_inference_ms"], 1.25)
        self.assertEqual(result["output_elements"], 2)

    def test_run_backend_enables_optrace_only_for_requested_npu(self):
        client = FakeClient([4.0, 5.0])
        result = run_backend(
            client, b"model", [0.0], "NPU", warmup=1, iterations=1, profile_npu=True
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(client.profiles, [True, True])

    def test_run_backend_reports_failures_without_fallback(self):
        client = FakeClient(error="NPU runtime unavailable")
        result = run_backend(client, b"model", [0.0], "NPU", warmup=0, iterations=1)
        self.assertEqual(result["status"], "failed")
        self.assertIn("NPU runtime unavailable", result["error"])
        self.assertEqual(client.requested, ["NPU"])


if __name__ == "__main__":
    unittest.main()
