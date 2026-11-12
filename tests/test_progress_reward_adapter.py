import json
import tempfile
import unittest
from pathlib import Path

from src.reward_control import RewardCurveController
from src.train_sft import build_progress_rewards, read_jsonl


class ProgressRewardAdapterTests(unittest.TestCase):
    def test_dataset_metadata_alone_cannot_create_training_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            rows = [{"prompt": "task", "completion": "result", "progress_key": "task-a", "progress_potential": 1.0}]
            self.assertEqual(build_progress_rewards(rows, controller, {"progress_reward_scale": 0.05}), [0.0])
            self.assertEqual(controller.state["progress_reserves"], {})

    def test_verified_environment_signals_become_nonnegative_high_water_deltas(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json", dataset_fingerprint="dataset"
            )
            rows = [
                {"prompt": "task", "completion": "result", "progress_key": "task-a", "progress_potential": 0.6},
                {"prompt": "task", "completion": "result", "progress_key": "task-a", "progress_potential": 0.2},
                {"prompt": "task", "completion": "result", "progress_key": "task-a", "progress_potential": 0.8},
                {"prompt": "other", "completion": "result"},
            ]
            signals = [
                {"key": "task-a", "potential": 0.6, "task_family": "numeric", "evaluator": "test-evaluator"},
                {"key": "task-a", "potential": 0.2, "task_family": "numeric", "evaluator": "test-evaluator"},
                {"key": "task-a", "potential": 0.8, "task_family": "numeric", "evaluator": "test-evaluator"},
                None,
            ]
            rewards = build_progress_rewards(rows, controller, {"progress_reward_scale": 0.05}, verified_signals=signals)
            self.assertAlmostEqual(rewards[0], 0.03)
            self.assertEqual(rewards[1], 0.0)
            self.assertAlmostEqual(rewards[2], 0.01)
            self.assertEqual(rewards[3], 0.0)
            self.assertTrue(all(value >= 0.0 for value in rewards))

    def test_verified_signal_schema_and_row_alignment_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            rows = [{"prompt": "p", "completion": "c"}]
            with self.assertRaisesRegex(ValueError, "match dataset rows"):
                build_progress_rewards(rows, controller, {}, verified_signals=[])
            with self.assertRaisesRegex(ValueError, "evaluator"):
                build_progress_rewards(rows, controller, {}, verified_signals=[{"key": "k", "potential": 0.5, "task_family": "test"}])
            with self.assertRaises(TypeError):
                build_progress_rewards(rows, controller, {}, verified_signals=["not-an-object"])
            with self.assertRaises(TypeError):
                build_progress_rewards(
                    rows, controller, {},
                    verified_signals=[{"key": "k", "potential": "0.5", "task_family": "test", "evaluator": "trusted"}],
                )
            with self.assertRaises(ValueError):
                build_progress_rewards(rows, controller, {}, verified_signals=[{"key": "k", "potential": 0.5, "task_family": "test", "evaluator": "x" * 129}])

    def test_missing_progress_metadata_produces_zero_rewards(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json", dataset_fingerprint="dataset"
            )
            self.assertEqual(
                build_progress_rewards(
                    [{"prompt": "p", "completion": "c"}],
                    controller,
                    {"progress_reward_scale": 0.05},
                ),
                [0.0],
            )

    def test_jsonl_rejects_invalid_progress_potential_and_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            for extra in (
                {"progress_potential": 1.01},
                {"progress_potential": True},
                {"progress_potential": float("nan")},
                {"progress_key": ""},
                {"progress_key": "x" * 257},
            ):
                row = {"prompt": "p", "completion": "c", **extra}
                path.write_text(json.dumps(row, allow_nan=True) + "\n", encoding="utf-8")
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    read_jsonl(path)

    def test_external_metadata_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            row = {
                "prompt": "p",
                "completion": "c",
                "source": "environment",
                "license": "CC-BY-4.0",
                "progress_key": "trajectory-1",
                "progress_potential": 0.4,
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = read_jsonl(path)
            self.assertEqual(loaded[0], row)


if __name__ == "__main__":
    unittest.main()
