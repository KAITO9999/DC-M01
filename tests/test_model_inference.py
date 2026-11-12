import subprocess
import unittest
from unittest.mock import patch

from src import model_inference
from src.external_llm import ModelRuntimeError


class ModelInferenceRouteTests(unittest.TestCase):
    def test_npu_refuses_fake_fallback(self):
        with self.assertRaisesRegex(ModelRuntimeError, "npu_executor_unavailable"):
            model_inference.infer("test", backend="npu")

    def test_gpu_refuses_when_llama_reports_no_devices(self):
        completed = subprocess.CompletedProcess(
            args=["llama-cli", "--list-devices"],
            returncode=0,
            stdout="Available devices:\n  (none)\n",
            stderr="",
        )
        with (
            patch("src.model_inference.shutil.which", return_value="/bin/llama-cli"),
            patch("src.model_inference.subprocess.run", return_value=completed),
            self.assertRaisesRegex(ModelRuntimeError, "gpu_device_not_available"),
        ):
            model_inference.infer("test", backend="gpu")

    def test_cpu_route_uses_gguf_runner(self):
        generated = {
            "text": "19",
            "runtime": "/bin/llama-cli",
            "model_path": "/model.gguf",
            "max_new_tokens": 24,
            "timeout_seconds": 20,
            "returncode": 0,
        }
        with patch("src.model_inference.ExternalLLMRunner.generate", return_value=generated) as run:
            result = model_inference.infer("12+7", backend="cpu", max_new_tokens=24)
        self.assertEqual(result["backend_actual"], "cpu")
        self.assertTrue(result["execution_verified"])
        self.assertEqual(run.call_args.kwargs["extra_args"], ("-ngl", "0"))

    def test_backend_probe_npu_is_explicitly_unavailable(self):
        report = model_inference.probe_backend("npu")
        self.assertEqual(report["state"], "not_executable")
        self.assertFalse(report["execution_verified"])


if __name__ == "__main__":
    unittest.main()
