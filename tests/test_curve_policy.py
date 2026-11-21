import unittest

from src.foundations.execution.curve_policy import (
    convex_pressure, duration_pressure, objective_progress_delta,
    pressure_penalty, resolve_occupancy,
)


class CurvePolicyTests(unittest.TestCase):
    def test_pressure_is_convex_and_quiet_below_soft_start(self):
        self.assertEqual(convex_pressure(0.2), 0.0)
        self.assertLess(convex_pressure(0.5), convex_pressure(0.8))
        self.assertLess(convex_pressure(0.8) - convex_pressure(0.5),
                        convex_pressure(0.95) - convex_pressure(0.8))
        self.assertEqual(convex_pressure(1.0), 1.0)

    def test_high_pressure_accumulates_duration_cost_faster(self):
        low = duration_pressure(0.2, 30)
        high = duration_pressure(0.9, 30)
        self.assertLess(low["duration_cost"], high["duration_cost"])
        self.assertGreater(low["time_constant_seconds"], high["time_constant_seconds"])

    def test_duration_cost_saturates_and_never_exceeds_one(self):
        result = duration_pressure(1.0, 10**9)
        self.assertAlmostEqual(result["duration_cost"], 1.0)
        self.assertLessEqual(result["duration_cost"], 1.0)

    def test_goal_progress_and_regression_are_separate_and_goal_is_zero_zero(self):
        progress = objective_progress_delta(0.4, 0.8)
        regression = objective_progress_delta(0.8, 0.4)
        settled = objective_progress_delta(1.0, 1.0)
        self.assertGreater(progress["progress_reward"], 0)
        self.assertEqual(progress["regression_penalty"], 0)
        self.assertEqual(regression["progress_reward"], 0)
        self.assertGreater(regression["regression_penalty"], 0)
        self.assertEqual(settled["progress_reward"], 0)
        self.assertEqual(settled["regression_penalty"], 0)
        near_goal = objective_progress_delta(0.8, 0.9)
        far_from_goal = objective_progress_delta(0.4, 0.5)
        self.assertGreater(near_goal["progress_reward"], far_from_goal["progress_reward"])
        self.assertEqual(objective_progress_delta(0.9, 1.0)["progress_reward"], 0.0)
        self.assertEqual(objective_progress_delta(0.9, 1.0)["regression_penalty"], 0.0)

    def test_full_goal_has_no_repeated_reward_or_penalty(self):
        self.assertEqual(objective_progress_delta(1.0, 1.0)["progress_reward"], 0.0)
        self.assertEqual(objective_progress_delta(1.0, 1.0)["regression_penalty"], 0.0)

    def test_occupancy_stays_inside_assigned_slice_without_emergency(self):
        result = resolve_occupancy(0.95, (0.2, 0.7), hard_ceiling=1.0,
                                   emergency_ceiling=0.9, emergency=False)
        self.assertEqual(result["applied"], 0.7)
        self.assertFalse(result["emergency_override"])

    def test_emergency_may_raise_or_lower_only_the_upper_bound(self):
        raised = resolve_occupancy(0.95, (0.2, 0.7), hard_ceiling=1.0,
                                   emergency_ceiling=0.9, emergency=True)
        lowered = resolve_occupancy(0.95, (0.2, 0.7), hard_ceiling=1.0,
                                    emergency_ceiling=0.4, emergency=True)
        self.assertEqual(raised["applied"], 0.9)
        self.assertEqual(lowered["applied"], 0.4)
        self.assertEqual(lowered["assigned_minimum"], 0.2)
        self.assertTrue(raised["emergency_override"])
        self.assertTrue(lowered["emergency_override"])

    def test_pressure_penalty_grows_with_both_load_and_duration(self):
        light = pressure_penalty(0.45, 10)
        heavier = pressure_penalty(0.9, 10)
        longer = pressure_penalty(0.9, 60)
        self.assertLess(light["penalty"], heavier["penalty"])
        self.assertLess(heavier["penalty"], longer["penalty"])

    def test_invalid_ranges_are_rejected(self):
        with self.assertRaises(ValueError):
            resolve_occupancy(0.5, (0.8, 0.2))
        with self.assertRaises(ValueError):
            objective_progress_delta(1.1, 0.5)
        with self.assertRaises(ValueError):
            pressure_penalty(0.5, -1)


if __name__ == "__main__":
    unittest.main()
