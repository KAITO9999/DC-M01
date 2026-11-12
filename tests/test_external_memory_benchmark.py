import tempfile
import unittest
from pathlib import Path

from src.ai.external.memory_benchmark import run_memory_comparison


class ExternalMemoryBenchmarkTests(unittest.TestCase):
    def test_runs_paired_baseline_and_memory_assisted_trials(self):
        def infer(prompt, **kwargs):
            if "Known fact: DC-M uses logical memory" in prompt:
                return {"text": "logical memory", "backend_actual": "cpu", "execution_verified": True}
            return {"text": "unknown", "backend_actual": "cpu", "execution_verified": True}

        tasks = [
            {"id": "t1", "prompt": "What does DC-M use?", "expected": "logical memory",
             "observed_state": {"fact": "Known fact: DC-M uses logical memory"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            result = run_memory_comparison(tasks, infer=infer, memory_root=Path(tmp))
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["baseline"]["task_count"], 1)
        self.assertEqual(result["memory_assisted"]["task_count"], 1)
        self.assertEqual(result["memory_assisted"]["exact_match"], 1.0)
        self.assertEqual(result["evidence_tier"], "logical_memory_bridge")

    def test_rejects_empty_or_malformed_task_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_memory_comparison([], infer=lambda *_args, **_kwargs: {"text": "x"}, memory_root=tmp)
            with self.assertRaises(ValueError):
                run_memory_comparison([{"prompt": "p"}], infer=lambda *_args, **_kwargs: {"text": "x"}, memory_root=tmp)
            with self.assertRaises(TypeError):
                run_memory_comparison(["bad-task"], infer=lambda *_args, **_kwargs: {"text": "x"}, memory_root=tmp)


if __name__ == "__main__":
    unittest.main()
