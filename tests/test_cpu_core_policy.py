from __future__ import annotations

import unittest
from unittest.mock import patch

from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy
from src.foundations.execution.cpu_thread_budget import CPUThreadBudget


class CPUCorePolicyTests(unittest.TestCase):
    def test_one_core_equivalent_can_be_spread_across_three_allowed_cores(self):
        plan = plan_cpu_core_policy(
            allowed_cpus=(0, 1, 4, 5),
            allocation_ratio=0.25,
            distribution_ratio=0.75,
            max_worker_slots=4,
        )
        self.assertEqual(plan["allocation_core_equivalents"], 1.0)
        self.assertEqual(plan["active_slots"], 1)
        self.assertEqual(plan["distribution_cpus"], (0, 4, 5))
        self.assertEqual(plan["distribution_cores"], 3)
        self.assertEqual(plan["allocation_ratio"], 0.25)
        self.assertEqual(plan["distribution_ratio"], 0.75)

    def test_allocation_and_distribution_are_independent(self):
        narrow = plan_cpu_core_policy(
            allowed_cpus=(0, 1, 2, 3),
            allocation_ratio=0.5,
            distribution_ratio=0.25,
        )
        wide = plan_cpu_core_policy(
            allowed_cpus=(0, 1, 2, 3),
            allocation_ratio=0.5,
            distribution_ratio=1.0,
        )
        self.assertEqual(narrow["active_slots"], wide["active_slots"])
        self.assertEqual(narrow["distribution_cores"], 1)
        self.assertEqual(wide["distribution_cores"], 4)

    def test_rejects_invalid_ratios_and_empty_cpu_sets(self):
        for kwargs in (
            {"allowed_cpus": (), "allocation_ratio": 1.0, "distribution_ratio": 1.0},
            {"allowed_cpus": (0,), "allocation_ratio": 0.0, "distribution_ratio": 1.0},
            {"allowed_cpus": (0,), "allocation_ratio": 1.0, "distribution_ratio": 1.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_cpu_core_policy(**kwargs)

    def test_budget_applies_and_restores_thread_affinity(self):
        budget = CPUThreadBudget(max_threads=1)
        with patch("src.foundations.execution.cpu_thread_budget.os.sched_getaffinity", return_value={0, 1, 4, 5}):
            budget.set_affinity_cpus((0, 4, 5))
        with patch("src.foundations.execution.cpu_thread_budget.os.sched_getaffinity", return_value={0, 1, 4, 5}), \
             patch("src.foundations.execution.cpu_thread_budget.os.sched_setaffinity") as set_affinity:
            with budget.slot():
                self.assertEqual(budget.active_slots, 1)
            self.assertEqual(set_affinity.call_args_list[0].args, (0, {0, 4, 5}))
            self.assertEqual(set_affinity.call_args_list[1].args, (0, {0, 1, 4, 5}))


if __name__ == "__main__":
    unittest.main()
