import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark_dashboard import control


class ModelInferenceControlTests(unittest.TestCase):
    def test_model_generate_records_an_inference_event(self):
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "events.jsonl"
            result = {
                "text": "19",
                "backend_actual": "cpu",
                "backend_requested": "cpu",
                "execution_verified": True,
            }
            with patch("src.benchmark_dashboard.MODEL_EVENTS", event_path), patch(
                "src.model_inference.infer", return_value=result
            ):
                output = control("model_generate", {"prompt": "12 + 7", "backend": "cpu"})
            self.assertEqual(output["text"], "19")
            event = json.loads(event_path.read_text().splitlines()[0])
            self.assertEqual(event["event"], "model_inference")
            self.assertEqual(event["prompt"], "12 + 7")
            self.assertIn("latency_ms", event)

    def test_memory_reasoning_control_executes_graph_then_actual_model_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "events.jsonl"
            generated = {
                "text": "memory-backed response", "backend_actual": "cpu",
                "encoding_status": "repaired_by_model", "encoding_repair_attempted": True,
                "encoding_repair_succeeded": True, "format_penalty": 1.0,
            }
            with patch("src.benchmark_dashboard.MODEL_EVENTS", event_path), patch(
                "src.model_inference.infer", return_value=generated
            ) as infer:
                output = control(
                    "memory_reasoning_test",
                    {
                        "prompt": "What fact should be used?",
                        "context": ["A stored fact that should be included."],
                        "backend": "cpu",
                    },
                )
            self.assertTrue(output["graph_answer_verified"])
            self.assertEqual(output["answer"], "memory-backed response")
            self.assertEqual(output["encoding"]["encoding_status"], "repaired_by_model")
            self.assertEqual(output["encoding"]["format_penalty"], 1.0)
            self.assertIn("A stored fact that should be included.", output["assembled_prompt"])
            self.assertEqual(infer.call_count, 1)
            self.assertTrue(any(row["phase"] == "retrieve" for row in output["memory_trace"]))

    def test_dialogue_is_bounded_and_declares_shared_model_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "events.jsonl"
            generated = {"text": "a response", "backend_actual": "cpu"}
            with patch("src.benchmark_dashboard.MODEL_EVENTS", event_path), patch(
                "src.model_inference.infer", return_value=generated
            ) as infer:
                output = control("model_dialogue", {"prompt": "topic", "rounds": 2, "max_new_tokens": 32})
            self.assertEqual(len(output["transcript"]), 4)
            self.assertEqual(infer.call_count, 4)
            self.assertTrue(output["not_two_independent_models"])
            self.assertIn("same SmolLM2-360M weights", output["model_identity"])

    def test_dialogue_rejects_unbounded_rounds(self):
        with self.assertRaisesRegex(ValueError, "rounds"):
            control("model_dialogue", {"prompt": "topic", "rounds": 5})


if __name__ == "__main__":
    unittest.main()
