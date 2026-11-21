import tempfile
import unittest
from pathlib import Path

from src.foundations.execution.curve_policy import objective_progress_delta
from src.reward_control import RewardCurveController


class AttainmentFeedbackTests(unittest.TestCase):
    def test_full_completion_is_paid_once_not_zero_to_zero(self):
        completion = objective_progress_delta(0.95, 1.0)
        self.assertTrue(completion["terminal_success"])
        self.assertEqual(completion["progress_reward"], 0.0)
        self.assertGreater(completion["terminal_success_reward"], 0.0)

        stable_goal = objective_progress_delta(1.0, 1.0, stagnation_count=0)
        self.assertFalse(stable_goal["terminal_success"])
        self.assertEqual(stable_goal["terminal_success_reward"], 0.0)
        self.assertGreater(stable_goal["stagnation_count"], 0)

    def test_plateau_decay_accelerates_with_consecutive_stagnation(self):
        first = objective_progress_delta(0.5, 0.5, stagnation_count=0)
        second = objective_progress_delta(0.5, 0.5, stagnation_count=1)
        self.assertLess(second["stagnation_multiplier"], first["stagnation_multiplier"])
        self.assertGreater(first["stagnation_count"], 0)

    def test_regression_penalty_is_nonzero_and_convex(self):
        small = objective_progress_delta(0.8, 0.7)["regression_penalty"]
        large = objective_progress_delta(0.8, 0.3)["regression_penalty"]
        self.assertGreater(small, 0.0)
        self.assertGreater(large, small)

    def test_stateful_controller_decays_stasis_and_penalizes_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            controller = RewardCurveController(path, dataset_fingerprint="dataset")
            baseline = controller.observe_attainment(0.2, observation_id="e0")
            self.assertTrue(baseline["baseline_established"])
            self.assertEqual(baseline["progress_reward"], 0.0)
            first = controller.observe_attainment(0.5, observation_id="e1")
            duplicate = controller.observe_attainment(0.5, observation_id="e1")
            self.assertGreater(first["progress_reward"], 0.0)
            self.assertTrue(duplicate["duplicate"])
            self.assertEqual(duplicate["reward_delta"], first["reward_delta"])

            plateau = controller.observe_attainment(0.5, observation_id="e2")
            plateau_again = controller.observe_attainment(0.5, observation_id="e3")
            self.assertGreater(plateau["stagnation_decay"], 0.0)
            self.assertGreater(plateau_again["stagnation_count"], plateau["stagnation_count"])
            self.assertLess(plateau_again["reward_balance"], plateau["reward_balance"])

            regression = controller.observe_attainment(0.3, observation_id="e4")
            self.assertGreater(regression["regression_penalty"], 0.0)
            self.assertLess(regression["reward_delta"], 0.0)

    def test_first_observation_can_establish_full_success_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            completed = controller.observe_attainment(1.0, observation_id="perfect-first")
            self.assertTrue(completed["baseline_established"])
            self.assertTrue(completed["terminal_success"])
            self.assertGreater(completed["terminal_success_reward"], 0.0)
            again = controller.observe_attainment(1.0, observation_id="perfect-second")
            self.assertFalse(again["terminal_success"])
            self.assertEqual(again["terminal_success_reward"], 0.0)

    def test_terminal_success_is_nonzero_once_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "curve.json"
            first = RewardCurveController(path, dataset_fingerprint="dataset")
            first.observe_attainment(0.95, observation_id="e1")
            completed = first.observe_attainment(1.0, observation_id="e2")
            self.assertTrue(completed["terminal_success"])
            self.assertGreater(completed["reward_delta"], 0.0)

            restored = RewardCurveController(path, dataset_fingerprint="dataset")
            stable = restored.observe_attainment(1.0, observation_id="e3")
            self.assertFalse(stable["terminal_success"])
            self.assertEqual(stable["terminal_success_reward"], 0.0)
            self.assertGreater(stable["stagnation_decay"], 0.0)

    def test_high_water_progress_reserve_is_not_erased_by_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            controller = RewardCurveController(Path(tmp) / "curve.json", dataset_fingerprint="dataset")
            controller.observe_progress(0.8, key="validation")
            controller.observe_attainment(0.8, key="validation")
            controller.observe_attainment(0.4, key="validation", observation_id="down")
            reserve = controller.state["progress_reserves"]["validation"]
            self.assertEqual(reserve["potential_high_water"], 0.8)


if __name__ == "__main__":
    unittest.main()
