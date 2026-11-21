from __future__ import annotations

import unittest

from src.foundations.execution.resource_feedback import ResourceFeedbackController


class ResourceFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.controller = ResourceFeedbackController()

    def test_unverified_output_never_receives_quality_or_efficiency_reward(self):
        result = self.controller.evaluate(
            task_id="t1", quality_verified=False, quality_reward=1.0,
            usage={"cpu": 0.1, "memory": 0.2}, budgets={"cpu": 1.0, "memory": 1.0},
            execution_success=True,
        )
        self.assertEqual(result["quality_reward"], 0.0)
        self.assertEqual(result["efficiency_bonus"], 0.0)
        self.assertEqual(result["verification_status"], "unverified")

    def test_verified_quality_reward_is_reduced_by_resource_cost(self):
        low = self.controller.evaluate(
            task_id="low", quality_verified=True, quality_reward=1.0,
            usage={"cpu": 0.1, "memory": 0.1}, budgets={"cpu": 1.0, "memory": 1.0},
            execution_success=True,
        )
        high = self.controller.evaluate(
            task_id="high", quality_verified=True, quality_reward=1.0,
            usage={"cpu": 0.9, "memory": 0.9}, budgets={"cpu": 1.0, "memory": 1.0},
            execution_success=True,
        )
        self.assertGreater(low["net_reward"], high["net_reward"])
        self.assertGreater(low["quality_reward"], 0)

    def test_over_budget_and_failure_penalties_are_separate(self):
        result = self.controller.evaluate(
            task_id="over", quality_verified=False, quality_reward=0,
            usage={"cpu": 1.5, "memory": 2.0}, budgets={"cpu": 1.0, "memory": 1.0},
            execution_success=False, failure_kind="timeout", policy_violation=True,
        )
        self.assertGreater(result["constraint_penalty"], 0)
        self.assertGreater(result["failure_penalty"], 0)
        self.assertGreater(result["policy_violation_penalty"], 0)
        self.assertLess(result["net_reward"], 0)

    def test_unknown_metrics_are_not_fabricated_as_zero_usage(self):
        result = self.controller.evaluate(
            task_id="unknown", quality_verified=True, quality_reward=0.8,
            usage={"cpu": None, "memory": 0.25, "gpu": None},
            budgets={"cpu": 1.0, "memory": 1.0, "gpu": 1.0},
            execution_success=True,
        )
        self.assertEqual(result["observed_metrics"], ["memory"])
        self.assertEqual(result["unavailable_metrics"], ["cpu", "gpu"])
        self.assertEqual(result["resource_cost_index"], 0.0)

    def test_efficiency_bonus_requires_verified_baseline_and_quality(self):
        result = self.controller.evaluate(
            task_id="improved", quality_verified=True, quality_reward=0.8,
            usage={"cpu": 0.2}, budgets={"cpu": 1.0},
            baseline_usage={"cpu": 0.5}, execution_success=True,
        )
        self.assertGreater(result["efficiency_bonus"], 0)
        unverified = self.controller.evaluate(
            task_id="unverified", quality_verified=False, quality_reward=0.8,
            usage={"cpu": 0.2}, budgets={"cpu": 1.0},
            baseline_usage={"cpu": 0.5}, execution_success=True,
        )
        self.assertEqual(unverified["efficiency_bonus"], 0.0)


    def test_sustained_high_occupancy_costs_more_than_a_short_burst(self):
        short = self.controller.evaluate(
            task_id="short", quality_verified=True, quality_reward=1.0,
            usage={"cpu": 0.9}, budgets={"cpu": 1.0},
            execution_success=True, duration_seconds=5.0,
        )
        sustained = self.controller.evaluate(
            task_id="sustained", quality_verified=True, quality_reward=1.0,
            usage={"cpu": 0.9}, budgets={"cpu": 1.0},
            execution_success=True, duration_seconds=120.0,
        )
        self.assertGreater(sustained["resource_cost_index"], short["resource_cost_index"])
        self.assertGreater(sustained["resource_cost_penalty"], short["resource_cost_penalty"])

    def test_short_low_pressure_does_not_trigger_large_penalty(self):
        low = self.controller.evaluate(
            task_id="low-pressure", quality_verified=True, quality_reward=1.0,
            usage={"cpu": 0.4}, budgets={"cpu": 1.0},
            execution_success=True, duration_seconds=1.0,
        )
        self.assertLess(low["resource_cost_penalty"], 0.01)
        self.assertEqual(low["constraint_penalty"], 0.0)

    def test_duration_must_be_finite_and_non_negative(self):
        for duration in (-1, float("nan"), float("inf"), True):
            with self.subTest(duration=duration), self.assertRaises((TypeError, ValueError)):
                self.controller.evaluate(
                    task_id="invalid-duration", quality_verified=False, quality_reward=0.0,
                    usage={}, budgets={}, execution_success=True,
                    duration_seconds=duration,
                )


if __name__ == "__main__":
    unittest.main()
