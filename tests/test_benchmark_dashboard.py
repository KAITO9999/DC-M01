import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark_dashboard import control


class DashboardControlTests(unittest.TestCase):
    def test_dashboard_refuses_unregistered_actions(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            control("shell", {"command": "id"})

    def test_dashboard_rejects_invalid_calculator_payload_before_spawning(self):
        with self.assertRaisesRegex(ValueError, "expression"):
            control("force_calculator", {"expression": " "})
        with self.assertRaisesRegex(ValueError, "expression"):
            control("force_calculator", {"expression": "1" * 161})

    def test_dashboard_rejects_non_string_candidate(self):
        with self.assertRaisesRegex(ValueError, "candidate"):
            control("force_calculator", {"expression": "1 + 1", "candidate": 2})

    def test_character_calculator_api_uses_visible_text_and_records_action_training_data(self):
        with tempfile.TemporaryDirectory() as directory, patch("src.benchmark_dashboard.ROOT", Path(directory)):
            result = control("calculator_read", {"visible_text": "計算問題: 12 + 7 = ?"})
            self.assertEqual(result["calculator_input"], "12 + 7")
            self.assertEqual(result["result"], "19")
            self.assertEqual("".join(row["character"] for row in result["trace"]), "12 + 7")
            self.assertIn("learning_record", result)
            self.assertTrue(result["learning_record"]["tool_result_verified"])
            self.assertFalse(result["learning_record"]["checkpoint_updated"])

    def test_problem_commit_routes_and_stores_lossless_resolution(self):
        with tempfile.TemporaryDirectory() as directory, patch("src.benchmark_dashboard.ROOT", Path(directory)):
            result = control("problem_commit", {
                "text": "未知条件AとBを比較して解く",
                "resolution": "条件を分解し、反例がないことを確認した",
                "task_family": "logic",
                "consequence": 0.9,
                "urgency": 0.5,
                "uncertainty": 0.8,
            })
            self.assertFalse(result["verified"])
            self.assertFalse(result["router_reward_updated"])
            self.assertTrue(result["selected_specialists"])
            self.assertEqual(result["stored"]["codec"], "fp32")
            from src.problem_solving import SpecialistMemoryStore
            store = SpecialistMemoryStore(Path(directory) / "memory" / "problem_specialists.jsonl")
            recalled = store.retrieve("未知条件AとBを比較して解く", top_k=1)[0]
            self.assertEqual(recalled["resolution"], "条件を分解し、反例がないことを確認した")

    def test_memory_recompress_api_preserves_exact_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.benchmark_dashboard.ROOT", root):
                from src.problem_solving import SpecialistMemoryStore
                store = SpecialistMemoryStore(root / "memory" / "problem_specialists.jsonl")
                saved = store.add(
                    "未知条件AとBを比較して問題を解く",
                    resolution="条件を分解して反例を検査した",
                    specialists=["logic", "verification"],
                    importance=0.3, priority=0.3, codec="fp32",
                )
                result = control("memory_recompress", {"id": saved["id"], "codec": "auto"})
                self.assertTrue(result["updated"])
                self.assertTrue(result["raw_text_sha256_unchanged"])

    def test_curiosity_explore_runs_bounded_local_actions_and_records_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.benchmark_dashboard.ROOT", root):
                result = control("curiosity_explore", {
                    "text": "未知の条件AとBを分解し、14 * 3を計算して反例を検証する",
                    "uncertainty": 0.9,
                    "relevance": 0.9,
                    "learning_potential": 0.8,
                    "budget": 5,
                })
                self.assertLessEqual(len(result["outcomes"]), 5)
                self.assertTrue(result["plan"]["selected_actions"])
                self.assertEqual(
                    result["execution_boundary"],
                    "local_allowlisted_adapters_only_no_shell_no_network_no_model_checkpoint_update",
                )
                from src.curiosity import CuriosityMemoryStore
                events = CuriosityMemoryStore(root / "memory" / "curiosity_events.jsonl")
                self.assertGreaterEqual(len(events.list_recent(limit=20)), 2)
                self.assertTrue((root / "memory" / "curiosity_state.json").is_file())

    def test_curiosity_explore_rejects_unbounded_budget(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            control("curiosity_explore", {"text": "未知の問題", "budget": 6})

    def test_problem_commit_rejects_missing_resolution(self):
        with self.assertRaisesRegex(ValueError, "resolution"):
            control("problem_commit", {"text": "test", "resolution": ""})

    def test_random_benchmark_bounds_are_enforced_before_spawn(self):
        with self.assertRaisesRegex(ValueError, "cases"):
            control("random_benchmark_start", {"cases": 201, "seed": 1})
        with self.assertRaisesRegex(ValueError, "top_k"):
            control("memory_codec_benchmark", {
                "records": 8, "dimensions": 32, "top_k": 9, "seed": 1,
            })


if __name__ == "__main__":
    unittest.main()
