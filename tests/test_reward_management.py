import tempfile
import unittest
from pathlib import Path

from src.reward_management import (
    RewardManagementController,
    conservative_checkpoint_decision,
)


class RewardManagementTests(unittest.TestCase):
    def test_reward_curve_smoothing_limits_spike_and_scales_learning_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = RewardManagementController(Path(tmp) / "state.json", scope="dataset-a")
            manager.observe_validation(0.4)
            stable = manager.observe_validation(1.0)
            self.assertLess(stable["stable_reward"], 1.0)
            self.assertTrue(stable["abnormal_reward_change"])
            self.assertLess(stable["learning_rate_scale"], 1.0)
            self.assertGreaterEqual(stable["learning_rate_scale"], 0.25)

    def test_reward_curve_and_rollout_baseline_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            first = RewardManagementController(path, scope="dataset-a")
            first.observe_validation(0.2)
            first.observe_validation(0.6)
            first.update_rollout_baseline(-0.15)
            restored = RewardManagementController(path, scope="dataset-a")
            self.assertEqual(restored.snapshot()["observations"], 2)
            self.assertAlmostEqual(restored.rollout_baseline, -0.15)
            self.assertAlmostEqual(restored.snapshot()["reward_ema"], 0.28)

    def test_progress_reward_is_a_non_decreasing_high_water_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = RewardManagementController(Path(tmp) / "state.json", scope="dataset-a")
            first = manager.observe_validation(0.2, progress_key="validation", potential=0.3)
            lower = manager.observe_validation(0.1, progress_key="validation", potential=0.2)
            higher = manager.observe_validation(0.3, progress_key="validation", potential=0.6)
            same = manager.observe_validation(0.3, progress_key="validation", potential=0.4)
            self.assertEqual(first["progress_credit"], 0.3)
            self.assertEqual(lower["progress_credit"], 0.3)
            self.assertAlmostEqual(lower["progress_reward"], first["progress_reward"])
            self.assertEqual(lower["progress_reward_delta"], 0.0)
            self.assertEqual(higher["progress_credit"], 0.6)
            self.assertAlmostEqual(higher["progress_reward"], 0.03)
            self.assertAlmostEqual(higher["progress_reward_delta"], 0.015)
            self.assertEqual(same["progress_credit"], 0.6)
            self.assertAlmostEqual(same["progress_reward"], higher["progress_reward"])
            self.assertEqual(same["progress_reward_delta"], 0.0)
            self.assertGreaterEqual(lower["progress_credit"], 0.0)
            self.assertTrue(all(item["progress_reward_monotonic"] for item in (first, lower, higher, same)))

    def test_progress_reserve_capacity_never_evicts_earned_balances(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = RewardManagementController(Path(tmp) / "state.json", scope="dataset-a", max_progress_keys=2)
            first = manager.observe_validation(0.2, progress_key="first", potential=0.4)
            manager.observe_validation(0.2, progress_key="second", potential=0.6)
            with self.assertRaisesRegex(ValueError, "capacity reached"):
                manager.observe_validation(0.2, progress_key="third", potential=0.8)
            lower = manager.observe_validation(0.1, progress_key="first", potential=0.1)
            self.assertEqual(set(manager.snapshot()["progress_reserves"]), {"first", "second"})
            self.assertEqual(lower["progress_reward"], first["progress_reward"])

    def test_progress_key_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = RewardManagementController(Path(tmp) / "state.json", scope="dataset-a")
            with self.assertRaisesRegex(ValueError, "progress_key"):
                manager.observe_validation(0.2, progress_key="x" * 257, potential=0.4)

    def test_progress_reserve_is_scoped_to_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            first = RewardManagementController(path, scope="dataset-a")
            first.observe_validation(0.5, progress_key="loss", potential=0.8)
            second = RewardManagementController(path, scope="dataset-b")
            self.assertEqual(second.snapshot()["progress_reserves"], {})
            self.assertEqual(second.snapshot()["observations"], 0)

    def test_invalid_progress_potential_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = RewardManagementController(Path(tmp) / "state.json", scope="dataset-a")
            for value in (-0.01, 1.01, float("nan")):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    manager.observe_validation(0.0, progress_key="x", potential=value)

    def test_conservative_checkpoint_gate_rejects_fractional_exact_count(self):
        reference = {"valid_exact_matches": 3, "stable_reward": 0.5, "valid_loss": 0.2}
        for exact in (True, 1.5, -1):
            with self.subTest(exact=exact), self.assertRaises(ValueError):
                conservative_checkpoint_decision(
                    {"valid_exact_matches": exact, "stable_reward": 0.6, "valid_loss": 0.1},
                    reference,
                )

    def test_conservative_checkpoint_gate_rejects_regressions_and_accepts_improvements(self):
        reference = {
            "valid_exact_matches": 17,
            "stable_reward": 0.75,
            "valid_loss": 0.14,
        }
        accepted, reason = conservative_checkpoint_decision({
            "valid_exact_matches": 16, "stable_reward": 0.9, "valid_loss": 0.10,
        }, reference)
        self.assertFalse(accepted)
        self.assertEqual(reason, "exact_success_regression")

        accepted, reason = conservative_checkpoint_decision({
            "valid_exact_matches": 17, "stable_reward": 0.76, "valid_loss": 0.15,
        }, reference)
        self.assertTrue(accepted)
        self.assertEqual(reason, "conservative_improvement")

    def test_conservative_checkpoint_gate_requires_improvement(self):
        reference = {"valid_exact_matches": 17, "stable_reward": 0.75, "valid_loss": 0.14}
        accepted, reason = conservative_checkpoint_decision(dict(reference), reference)
        self.assertFalse(accepted)
        self.assertEqual(reason, "no_confirmed_improvement")


if __name__ == "__main__":
    unittest.main()
