import json
import tempfile
import unittest
from pathlib import Path

from src.memory_compute_runtime import (
    append_diagnostic_log,
    format_user_result,
    run_benchmark,
)


class MemoryComputeRuntimeTests(unittest.TestCase):
    def test_user_result_is_concise_japanese_and_omits_trace(self):
        result = {"status": "completed", "outputs": [73], "trace": [{"op": "read", "index": 0}],
                  "committed": True, "instructions_executed": 2}
        text = format_user_result("run", result)
        self.assertIn("完了", text)
        self.assertIn("73", text)
        self.assertNotIn("trace", text)
        self.assertNotIn("index", text)

    def test_refusal_is_user_readable(self):
        text = format_user_result("run", {"status": "refused", "reason": "未対応", "outputs": [], "trace": [], "committed": False})
        self.assertIn("実行を見送り", text)
        self.assertIn("未対応", text)

    def test_diagnostic_log_is_separate_jsonl_and_keeps_full_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            payload = {"status": "completed", "trace": [{"op": "read", "index": 0}]}
            append_diagnostic_log(path, "run", payload)
            entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(entry["event"], "memory_compute.run")
            self.assertEqual(entry["result"]["trace"][0]["op"], "read")

    def test_benchmark_compares_native_and_memory_paths_with_correctness(self):
        result = run_benchmark(repeats=2, write_report=False)
        self.assertEqual(result["schema_version"], 1)
        self.assertIn("native_reference", result["modes"])
        self.assertIn("memory_compute", result["modes"])
        for mode in result["modes"].values():
            self.assertGreater(mode["sample_count"], 0)
            self.assertIn("exact_accuracy", mode)
            self.assertIn("median_latency_ms", mode)
        self.assertEqual(result["modes"]["native_reference"]["exact_accuracy"], 1.0)
        self.assertEqual(result["modes"]["memory_compute"]["exact_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
