from __future__ import annotations

import unittest
from unittest.mock import Mock

from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy
from src.foundations.execution.training_load_policy import (
    TrainingSafetyStop,
    apply_training_load_policy,
    resource_guard,
)


class TrainingLoadPolicyTests(unittest.TestCase):
    def test_battery_40c_throttles_without_stopping(self):
        snapshot = {
            "pressure_level": "normal",
            "storage_free_bytes": 8 * 1024**3,
            "ram_available_bytes": 2 * 1024**3,
            "temperature_by_domain_c": {"battery": 40.0, "device": 39.0, "cpu": 44.0},
            "android_thermal": {"thermal_status": 0, "thermal_headroom_30s": 0.2},
        }
        policy = resource_guard(base_cpu_threads=4, snapshot_reader=lambda: snapshot)
        self.assertEqual(policy["thermal_throttle_scale"], 0.55)
        self.assertEqual(policy["recommended_cpu_threads"], 2)
        self.assertEqual(policy["cooldown_delay_s"], 0.45)

    def test_missing_android_thermal_data_is_a_conservative_degraded_mode(self):
        snapshot = {
            "pressure_level": "normal",
            "storage_free_bytes": 8 * 1024**3,
            "ram_available_bytes": 2 * 1024**3,
            "temperature_by_domain_c": {"battery": 36.0, "device": 42.0, "cpu": 44.0},
            "android_thermal": None,
            "android_thermal_error": "ConnectionRefusedError",
        }
        policy = resource_guard(base_cpu_threads=4, snapshot_reader=lambda: snapshot)
        self.assertEqual(policy["thermal_throttle_scale"], 0.75)
        self.assertEqual(policy["cooldown_delay_s"], 0.25)
        self.assertIn("telemetry_degraded", policy["thermal_policy_flags"])
        self.assertIsNone(policy["exterior_temperature_c"])
        self.assertFalse(policy["exterior_temperature_verified"])

    def test_dynamic_allocation_changes_without_changing_distribution_ratio(self):
        base = plan_cpu_core_policy(
            allowed_cpus=(0, 1, 2, 3),
            allocation_ratio=0.75,
            distribution_ratio=0.75,
            max_worker_slots=4,
        )
        thread_setter = Mock()
        affinity_setter = Mock(return_value=(3, None))
        applied = apply_training_load_policy(
            {"thermal_throttle_scale": 0.5, "cooldown_delay_s": 0.0},
            3,
            base_core_policy=base,
            affinity_setter=affinity_setter,
            thread_setter=thread_setter,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(applied["active_slots"], 1)
        self.assertEqual(applied["effective_allocation_ratio"], 0.375)
        self.assertEqual(applied["distribution_ratio"], 0.75)
        self.assertEqual(applied["distribution_cpus"], [0, 2, 3])
        thread_setter.assert_called_once_with(1)
        affinity_setter.assert_called_once_with((0, 2, 3))

    def test_android_shutdown_thermal_status_remains_a_hard_stop(self):
        snapshot = {
            "pressure_level": "normal",
            "storage_free_bytes": 8 * 1024**3,
            "temperature_by_domain_c": {"battery": 39.0, "cpu": 75.0},
            "android_thermal": {"thermal_status": 6},
        }
        with self.assertRaisesRegex(TrainingSafetyStop, "shutdown"):
            resource_guard(snapshot_reader=lambda: snapshot)

    def test_critical_resource_pressure_remains_a_hard_stop(self):
        snapshot = {
            "pressure_level": "critical",
            "storage_free_bytes": 8 * 1024**3,
            "temperature_by_domain_c": {"battery": 36.0},
        }
        with self.assertRaises(TrainingSafetyStop):
            resource_guard(snapshot_reader=lambda: snapshot)


if __name__ == "__main__":
    unittest.main()
