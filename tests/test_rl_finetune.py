import math
import tempfile
import unittest
from pathlib import Path

import torch

from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.model import CharTokenizer, TinyCharGRU
from src.rl_finetune import (
    compute_repeated_wrong_counts,
    compute_reward_advantages,
    reinforce_step,
    sample_rollout,
)


class ReinforceFineTuneTests(unittest.TestCase):
    def setUp(self):
        self.policy_dir = tempfile.TemporaryDirectory()
        self.policy = FeatureFreezeController(Path(self.policy_dir.name) / "freeze.json")
        self.policy.set_frozen("model.student_training", False, reason="isolated RL unit test")
        self.policy.set_frozen("model.weight_mutation", False, reason="isolated RL unit test")
        torch.manual_seed(7)
        self.rows = [
            {"prompt": "Input:", "completion": "42"},
            {"prompt": "Value:", "completion": "7"},
        ]
        self.tokenizer = CharTokenizer.from_texts([
            row["prompt"] + row["completion"] for row in self.rows
        ])
        self.model = TinyCharGRU(
            vocab_size=self.tokenizer.vocab_size,
            embedding_dim=8,
            hidden_dim=12,
        )

    def tearDown(self):
        self.policy_dir.cleanup()

    def test_repeated_wrong_count_does_not_leak_between_different_prompts(self):
        rows = [
            {"prompt": "A", "completion": "1"},
            {"prompt": "B", "completion": "2"},
            {"prompt": "A", "completion": "1"},
            {"prompt": "A", "completion": "1"},
        ]
        self.assertEqual(compute_repeated_wrong_counts(["x", "x", "x", "x"], rows), [0, 0, 1, 2])

    def test_repeated_wrong_count_resets_after_correct_answer_or_changed_error(self):
        rows = [{"prompt": "A", "completion": "1"} for _ in range(5)]
        self.assertEqual(compute_repeated_wrong_counts(["x", "x", "1", "y", "y"], rows), [0, 1, 0, 0, 1])

    def test_repeated_wrong_history_persists_per_prompt_across_training_steps(self):
        rows = [{"prompt": "A", "completion": "1"}, {"prompt": "B", "completion": "2"}]
        history = {}
        self.assertEqual(compute_repeated_wrong_counts(["x", "x"], rows, history), [0, 0])
        self.assertEqual(compute_repeated_wrong_counts(["x", "x"], rows, history), [1, 1])
        self.assertEqual(compute_repeated_wrong_counts(["1", "x"], rows, history), [0, 2])
        self.assertEqual(compute_repeated_wrong_counts(["x", "z"], rows, history), [0, 0])

    def test_repeated_wrong_count_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            compute_repeated_wrong_counts(["x"], [])

    def test_loss_progress_reward_never_turns_a_failed_answer_into_success(self):
        without_progress = compute_reward_advantages([-0.01], [False], -0.1)
        with_progress = compute_reward_advantages([-0.01], [False], -0.1, progress_rewards=[0.05])
        self.assertEqual(float(without_progress[0]), 0.0)
        self.assertEqual(float(with_progress[0]), 0.0)

    def test_loss_progress_reward_increases_reward_for_successful_answers(self):
        without_progress = compute_reward_advantages([1.0], [True], 0.0)
        with_progress = compute_reward_advantages([1.0], [True], 0.0, progress_rewards=[0.05])
        self.assertAlmostEqual(float(with_progress[0] - without_progress[0]), 0.05, places=6)

    def test_progress_reward_list_is_an_explicit_nonnegative_input(self):
        advantages = compute_reward_advantages([-0.02], [False], -0.1, progress_rewards=[0.03])
        self.assertEqual(float(advantages[0]), 0.0)

    def test_progress_advantage_rejects_negative_or_mismatched_values(self):
        with self.assertRaises(ValueError):
            compute_reward_advantages([-0.1], [False], 0.0, progress_rewards=[-0.1])
        with self.assertRaises(ValueError):
            reinforce_step(self.model, torch.optim.AdamW(self.model.parameters()), self.rows,
                           self.tokenizer, progress_rewards=[1.0, 0.0])
        with self.assertRaises(ValueError):
            compute_reward_advantages([-0.1], [False], 0.0, progress_rewards=[])

    def test_reinforce_step_is_blocked_by_default_before_optimizer_mutation(self):
        model = self.model
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        with self.assertRaises(PermissionError):
            reinforce_step(model, optimizer, self.rows, self.tokenizer, max_new_tokens=2)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_negative_baseline_never_gives_wrong_answers_positive_advantage(self):
        advantages = compute_reward_advantages([-0.1, -0.8, 1.0], [False, False, True], -0.5)
        self.assertAlmostEqual(advantages.tolist()[0], 0.0)
        self.assertAlmostEqual(advantages.tolist()[1], -0.3)
        self.assertAlmostEqual(advantages.tolist()[2], 1.0)
        self.assertEqual(sum(value > 0 for value in advantages[:2].tolist()), 0)

    def test_reward_advantage_rejects_non_finite_and_empty_inputs(self):
        with self.assertRaises(ValueError):
            compute_reward_advantages([], [], 0.0)
        with self.assertRaises(ValueError):
            compute_reward_advantages([float("nan")], [False], 0.0)

    def test_sampled_rollout_keeps_differentiable_log_probabilities(self):
        text, log_probs, entropies = sample_rollout(
            self.model, self.rows[0]["prompt"], self.tokenizer,
            max_new_tokens=3, temperature=1.0,
        )
        self.assertIsInstance(text, str)
        self.assertEqual(log_probs.ndim, 1)
        self.assertEqual(entropies.ndim, 1)
        self.assertGreaterEqual(log_probs.numel(), 1)
        self.assertTrue(log_probs.requires_grad)
        self.assertTrue(bool(torch.isfinite(log_probs).all().item()))
        self.assertTrue(bool(torch.isfinite(entropies).all().item()))

    def test_reinforce_step_returns_finite_metrics_and_updates_baseline(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        before = {name: value.detach().clone() for name, value in self.model.state_dict().items()}
        result = reinforce_step(
            self.model,
            optimizer,
            self.rows,
            self.tokenizer,
            reward_baseline=0.0,
            max_new_tokens=3,
            freeze_policy=self.policy,
        )
        self.assertEqual(result["rollouts"], 2)
        self.assertTrue(math.isfinite(result["policy_loss"]))
        self.assertTrue(math.isfinite(result["entropy"]))
        self.assertTrue(math.isfinite(result["reward_baseline"]))
        self.assertIn("predictions", result)
        self.assertEqual(len(result["predictions"]), 2)
        after = self.model.state_dict()
        self.assertTrue(any(not torch.equal(before[name], after[name]) for name in before))


    def test_verified_attainment_progress_and_regression_apply_to_non_exact_rollouts(self):
        advantages = compute_reward_advantages(
            [-0.1, -0.1], [False, False], -0.1,
            attainment_adjustments=[0.05, -0.05],
        )
        self.assertAlmostEqual(float(advantages[0]), 0.05)
        self.assertAlmostEqual(float(advantages[1]), -0.05)

    def test_terminal_attainment_reward_is_not_lost_to_string_exact_match(self):
        from src.reward_control import RewardCurveController

        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            completed = controller.observe_attainment(
                1.0, key="task", observation_id="complete", evaluator_id="host-eval"
            )
            advantages = compute_reward_advantages(
                [-0.1], [False], -0.1,
                attainment_adjustments=[completed["net_reward_adjustment"]],
            )
            self.assertAlmostEqual(float(advantages[0]), 0.05)

    def test_attainment_adjustments_reject_non_finite_out_of_range_and_double_counting(self):
        with self.assertRaises(ValueError):
            compute_reward_advantages([-0.1], [False], 0.0, attainment_adjustments=[float("nan")])
        with self.assertRaises(ValueError):
            compute_reward_advantages([-0.1], [False], 0.0, attainment_adjustments=[-0.6])
        with self.assertRaises(ValueError):
            compute_reward_advantages([-0.1], [False], 0.0, progress_rewards=[0.01],
                                      attainment_adjustments=[-0.01])

    def test_reinforce_step_accepts_signed_attainment_adjustments(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        result = reinforce_step(
            self.model, optimizer, self.rows, self.tokenizer,
            attainment_adjustments=[-0.03, 0.02], max_new_tokens=2,
            freeze_policy=self.policy,
        )
        self.assertTrue(math.isfinite(result["mean_attainment_adjustment"]))
        self.assertGreaterEqual(result["mean_attainment_penalty"], 0.0)

if __name__ == "__main__":
    unittest.main()
