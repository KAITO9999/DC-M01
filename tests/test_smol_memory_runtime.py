import tempfile
import unittest
from pathlib import Path

from src.smol_memory_runtime import SmolMemoryRuntime


class SmolMemoryRuntimeTests(unittest.TestCase):
    def test_response_uses_memory_graph_and_persists_observation_and_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            calls = []
            def fake_infer(prompt, **kwargs):
                calls.append((prompt, kwargs))
                return {"text": "The runtime is CPU-backed.", "backend_actual": "cpu",
                        "execution_verified": True, "latency_ms": 12.5}

            runtime = SmolMemoryRuntime(
                infer=fake_infer, memory_root=Path(temporary), model_id="test-smol",
            )
            report = runtime.respond(
                "What do you observe?",
                observed_state={"runtime": {"backend": "cpu"}, "memory": {"active": 4}},
            )

            self.assertEqual(report["answer"], "The runtime is CPU-backed.")
            self.assertTrue(report["memory_commit"]["answer_verified"])
            self.assertEqual(report["memory_trace"][-1]["phase"], "commit")
            self.assertIn("Observed runtime state", calls[0][0])
            self.assertEqual(calls[0][1]["backend"], "cpu")
            saved = runtime.store.load_snapshot("smol_memory_runtime")
            self.assertEqual(saved["turn_count"], 1)
            self.assertEqual(saved["history"][0]["answer"], report["answer"])
            self.assertEqual(saved["observed_state"]["memory"]["active"], 4)

    def test_persisted_turn_history_is_restored_by_a_new_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            memory_root = Path(temporary)
            first = SmolMemoryRuntime(
                infer=lambda prompt, **kwargs: {"text": "saved response", "backend_actual": "cpu"},
                memory_root=memory_root, model_id="test-smol",
            )
            first.respond("Remember this", observed_state={"status": "test"})
            second = SmolMemoryRuntime(
                infer=lambda prompt, **kwargs: {"text": "next response", "backend_actual": "cpu"},
                memory_root=memory_root, model_id="test-smol",
            )
            self.assertEqual(second.turn_count, 1)
            self.assertEqual(second.history[0]["prompt"], "Remember this")
            self.assertEqual(second.history[0]["answer"], "saved response")
            static = second.store.load_snapshot("workbench_static_v1")
            self.assertEqual(len(static["placements"]), 3)
            self.assertTrue(all(row["address"]["desk"] == "STATIC" for row in static["placements"]))
            self.assertEqual(second.reasoning_core.workbench.list_placements(desk="DYNAMIC"), [])

    def test_observed_state_must_be_json_safe_and_bounded(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = SmolMemoryRuntime(
                infer=lambda prompt, **kwargs: {"text": "ok", "backend_actual": "cpu"},
                memory_root=Path(temporary), model_id="test-smol",
            )
            with self.assertRaisesRegex(ValueError, "JSON-safe"):
                runtime.respond("inspect", observed_state={"bad": object()})

    def test_empty_generation_does_not_commit_or_persist_turn(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = SmolMemoryRuntime(
                infer=lambda prompt, **kwargs: {"text": "", "backend_actual": "cpu"},
                memory_root=Path(temporary), model_id="test-smol",
            )
            with self.assertRaisesRegex(RuntimeError, "empty"):
                runtime.respond("inspect")
            with self.assertRaises(FileNotFoundError):
                runtime.store.load_snapshot("smol_memory_runtime")


if __name__ == "__main__":
    unittest.main()
