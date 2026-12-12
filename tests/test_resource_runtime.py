from __future__ import annotations

import unittest
from unittest.mock import patch

from src.foundations.execution.cpu_thread_budget import CPUThreadBudget
from src.foundations.execution.resource_runtime import ResourceAwareExecutionController


class ResourceAwareExecutionControllerTests(unittest.TestCase):
    def test_live_thermal_snapshot_reduces_future_inference_admission(self):
        budget = CPUThreadBudget(max_threads=4)
        controller = ResourceAwareExecutionController(
            ".", max_worker_slots=4, budget=budget,
            snapshot_reader=lambda _root: {
                "compute_utilization_pct": {"cpu": 30.0, "gpu": None, "npu": None},
                "temperature_by_domain_c": {"device": 44.0},
            },
            clock=lambda: 1.0,
        )
        with patch("src.foundations.execution.cpu_core_policy.os.sched_getaffinity", return_value={0, 1, 2, 3}), \
             controller.execution_slot() as result:
            self.assertEqual(result["recommended_worker_slots"], 3)
            self.assertTrue(result["admission_limit_applied"])
            self.assertEqual(budget.max_threads, 3)
            self.assertEqual(budget.active_slots, 1)
        self.assertEqual(budget.active_slots, 0)

    def test_core_allocation_and_distribution_ratios_are_independent(self):
        budget = CPUThreadBudget(max_threads=4)
        controller = ResourceAwareExecutionController(
            ".", max_worker_slots=4,
            core_allocation_ratio=0.25,
            core_distribution_ratio=0.75,
            budget=budget,
            snapshot_reader=lambda _root: {
                "compute_utilization_pct": {"cpu": 20.0, "gpu": None, "npu": None},
                "temperature_by_domain_c": {"battery": 35.0},
            },
            clock=lambda: 1.0,
        )
        with patch("src.foundations.execution.cpu_core_policy.os.sched_getaffinity", return_value={0, 1, 2, 3}), \
             controller.execution_slot() as result:
            self.assertEqual(result["recommended_cpu_core_equivalents"], 1.0)
            self.assertEqual(result["recommended_worker_slots"], 1)
            self.assertEqual(result["recommended_cpu_distribution_cores"], 3)
            self.assertEqual(result["recommended_cpu_allocation_ratio"], 0.25)
            self.assertEqual(result["recommended_cpu_distribution_ratio"], 0.75)
            self.assertEqual(
                tuple(result["recommended_cpu_affinity"]),
                budget.affinity_cpus,
            )
            self.assertEqual(budget.max_threads, 1)

    def test_android_thermal_headroom_reduces_cpu_allocation(self):
        budget = CPUThreadBudget(max_threads=4)
        controller = ResourceAwareExecutionController(
            ".", max_worker_slots=4, budget=budget,
            snapshot_reader=lambda _root: {
                "compute_utilization_pct": {"cpu": None, "gpu": None, "npu": None},
                "temperature_by_domain_c": {},
                "android_thermal": {
                    "thermal_status": 2,
                    "thermal_status_name": "moderate",
                    "thermal_headroom_30s": 0.96,
                },
            },
            clock=lambda: 1.0,
        )
        with patch("src.foundations.execution.cpu_core_policy.os.sched_getaffinity", return_value={0, 1, 2, 3}), \
             controller.execution_slot() as result:
            self.assertEqual(result["android_thermal_scale"], 0.5)
            self.assertEqual(result["recommended_worker_slots"], 2)
            self.assertEqual(result["android_thermal_status"], 2)
            self.assertEqual(result["android_thermal_headroom_30s"], 0.96)

    def test_missing_all_telemetry_preserves_admission_without_fabricating_idle(self):
        budget = CPUThreadBudget(max_threads=3)
        controller = ResourceAwareExecutionController(
            ".", max_worker_slots=3, budget=budget,
            snapshot_reader=lambda _root: {
                "compute_utilization_pct": {"cpu": None, "gpu": None, "npu": None},
                "temperature_by_domain_c": {},
            },
            clock=lambda: 1.0,
        )
        with controller.execution_slot() as result:
            self.assertEqual(result["telemetry_status"], "no_usable_resource_signals")
            self.assertFalse(result["admission_limit_applied"])
            self.assertEqual(result["unknown_backends"], ["cpu", "gpu", "npu"])
            self.assertEqual(budget.max_threads, 3)

    def test_sampling_error_does_not_break_inference_or_reset_admission(self):
        budget = CPUThreadBudget(max_threads=2)
        controller = ResourceAwareExecutionController(
            ".", max_worker_slots=2, budget=budget,
            snapshot_reader=lambda _root: (_ for _ in ()).throw(PermissionError("sysfs denied")),
            clock=lambda: 1.0,
        )
        with controller.execution_slot() as result:
            self.assertEqual(result["telemetry_status"], "sampling_error")
            self.assertIn("PermissionError", result["telemetry_error"])
            self.assertEqual(result["recommended_worker_slots"], 2)
            self.assertEqual(budget.max_threads, 2)


if __name__ == "__main__":
    unittest.main()
