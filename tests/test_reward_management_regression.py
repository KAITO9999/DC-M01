import json
import tempfile
import unittest
from pathlib import Path

from src.reward_control import RewardCurveController, RewardReserve
from src.train_sft import _dataset_fingerprint, read_jsonl, score_validation


class RewardManagementRegressionTests(unittest.TestCase):
    def test_curve_controller_detects_abnormal_upward_spike(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json",
                dataset_fingerprint="dataset",
                warmup=3,
                absolute_drop_floor=0.01,
            )
            for _ in range(4):
                controller.observe(0.5, sample_count=20)
            result = controller.observe(0.9, sample_count=20)
            self.assertTrue(result["anomaly"])
            self.assertEqual(result["anomaly_direction"], "spike")
            self.assertTrue(result["reward_spike"])
            self.assertLess(result["learning_rate_scale"], 1.0)

    def test_progress_reward_balance_is_monotonic_and_persistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            first = RewardCurveController(path, dataset_fingerprint="dataset")
            high = first.observe_progress(0.6, key="validation-loss", scale=0.05)
            regression = first.observe_progress(0.2, key="validation-loss", scale=0.05)
            improvement = first.observe_progress(0.8, key="validation-loss", scale=0.05)
            self.assertAlmostEqual(high["progress_reward"], 0.03)
            self.assertAlmostEqual(regression["progress_reward"], 0.03)
            self.assertEqual(regression["progress_reward_delta"], 0.0)
            self.assertAlmostEqual(improvement["progress_reward"], 0.04)
            self.assertAlmostEqual(improvement["progress_reward_delta"], 0.01)
            self.assertGreaterEqual(regression["progress_reward"], 0.0)
            self.assertTrue(regression["progress_reward_monotonic"])

            restored = RewardCurveController(path, dataset_fingerprint="dataset")
            lower_after_restart = restored.observe_progress(
                0.1, key="validation-loss", scale=0.05
            )
            self.assertAlmostEqual(lower_after_restart["progress_reward"], 0.04)
            self.assertEqual(lower_after_restart["progress_reward_delta"], 0.0)

    def test_validation_repeat_penalty_is_per_prompt_not_global(self):
        class RepeatingModel:
            def generate(self, prompt, tokenizer, max_new_tokens):
                return "wrong"

        rows = [
            {"prompt": "first", "completion": "right"},
            {"prompt": "second", "completion": "right"},
        ]
        scores = score_validation(RepeatingModel(), rows, tokenizer=None)
        self.assertEqual(scores["repeat_penalty"], 0.0)
        self.assertEqual([row["repeated_wrong_count"] for row in scores["rows"]], [0, 0])

    def test_same_prompt_repetition_is_still_penalized(self):
        class RepeatingModel:
            def generate(self, prompt, tokenizer, max_new_tokens):
                return "wrong"

        rows = [
            {"prompt": "same", "completion": "right"},
            {"prompt": "same", "completion": "right"},
        ]
        scores = score_validation(RepeatingModel(), rows, tokenizer=None)
        self.assertGreater(scores["repeat_penalty"], 0.0)
        self.assertEqual([row["repeated_wrong_count"] for row in scores["rows"]], [0, 1])

    def test_external_dataset_metadata_is_preserved_and_fingerprinted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(
                json.dumps({
                    "prompt": "question",
                    "completion": "answer",
                    "source": "dataset-x",
                    "license": "CC-BY-4.0",
                    "task": "instruction",
                }) + "\n",
                encoding="utf-8",
            )
            rows = read_jsonl(path)
            self.assertEqual(rows[0]["license"], "CC-BY-4.0")
            changed = [dict(rows[0], license="other-license")]
            self.assertNotEqual(_dataset_fingerprint(rows, rows), _dataset_fingerprint(changed, changed))

    def test_per_row_progress_potential_uses_persistent_high_water_increment(self):
        from src.train_sft import build_progress_rewards

        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(
                Path(tmp) / "curve.json", dataset_fingerprint="dataset"
            )
            row = {
                "prompt": "task",
                "completion": "result",
                "progress_key": "task-group",
                "progress_potential": 0.6,
            }
            config = {"progress_reward_scale": 0.05}
            first = build_progress_rewards(
                [row], controller, config,
                verified_signals=[{"key": "task-group", "task_family": "numeric",
                                   "evaluator": "test-evaluator", "potential": 0.6}],
            )
            lower = build_progress_rewards(
                [dict(row, progress_potential=0.2)], controller, config,
                verified_signals=[{"key": "task-group", "task_family": "numeric",
                                   "evaluator": "test-evaluator", "potential": 0.2}],
            )
            higher = build_progress_rewards(
                [dict(row, progress_potential=0.8)], controller, config,
                verified_signals=[{"key": "task-group", "task_family": "numeric",
                                   "evaluator": "test-evaluator", "potential": 0.8}],
            )
            self.assertAlmostEqual(first[0], 0.03)
            self.assertEqual(lower[0], 0.0)
            self.assertAlmostEqual(higher[0], 0.01)

    def test_progress_potential_requires_explicit_bounded_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(
                json.dumps({"prompt": "p", "completion": "c", "progress_potential": 0.5}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "requires an explicit progress_key"):
                read_jsonl(path)

    def test_reward_reserve_keeps_previous_manifest_with_previous_checkpoint(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "reserve"
            reserve = RewardReserve(root, dataset_fingerprint="dataset")
            reserve.consider(
                {"epoch": 1, "model_state_dict": {"weight": torch.tensor([1.0])}},
                {"valid_exact_matches": 1, "valid_total_reward": 0.2, "valid_loss": 0.5},
            )
            reserve.consider(
                {"epoch": 2, "model_state_dict": {"weight": torch.tensor([2.0])}},
                {"valid_exact_matches": 2, "valid_total_reward": 0.1, "valid_loss": 0.6},
            )
            self.assertTrue((root / "previous.pt").is_file())
            self.assertTrue((root / "previous.json").is_file())
            previous = json.loads((root / "previous.json").read_text(encoding="utf-8"))
            self.assertEqual(previous["epoch"], 1)


if __name__ == "__main__":
    unittest.main()
