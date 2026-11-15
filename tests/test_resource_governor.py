from __future__ import annotations

import unittest

from src.foundations.execution.resource_governor import (
    ResourceGovernor,
    aggregate_compute_load,
)


class ResourceGovernorTests(unittest.TestCase):
    def test_aggregate_uses_known_backends_and_reports_missing_coverage(self):
        result = aggregate_compute_load({"cpu": 40, "gpu": 60, "npu": None})
        self.assertEqual(result["aggregate_load_pct"], 50.0)
        self.assertEqual(result["peak_load_pct"], 60.0)
        self.assertAlmostEqual(result["coverage"], 2 / 3, places=6)
        self.assertEqual(result["unknown_backends"], ["npu"])

    def test_low_cpu_gpu_split_is_not_penalized(self):
        governor = ResourceGovernor()
        result = governor.update(
            {"cpu": 40, "gpu": 60, "npu": None},
            {"device": 39.0, "battery": 39.0, "cpu": 55.0, "gpu": 50.0},
            now=0.0,
        )
        self.assertEqual(result["occupancy_penalty"], 0.0)
        self.assertEqual(result["thermal_penalty"], 0.0)
        self.assertFalse(result["fallback_required"])

    def test_brief_ninety_percent_spike_is_allowed(self):
        governor = ResourceGovernor()
        first = governor.update({"cpu": 92, "gpu": 10, "npu": None}, {}, now=0.0)
        second = governor.update({"cpu": 20, "gpu": 20, "npu": None}, {}, now=1.0)
        self.assertEqual(first["occupancy_penalty"], 0.0)
        self.assertEqual(second["occupancy_penalty"], 0.0)
        self.assertFalse(second["fallback_required"])

    def test_short_drop_does_not_reset_high_occupancy_dwell(self):
        governor = ResourceGovernor()
        governor.update({"cpu": 95, "gpu": 10, "npu": None}, {}, now=0.0)
        governor.update({"cpu": 70, "gpu": 10, "npu": None}, {}, now=2.0)
        result = governor.update({"cpu": 94, "gpu": 10, "npu": None}, {}, now=6.0)
        self.assertGreater(result["high_occupancy_duration_s"], 5.0)
        self.assertGreater(result["occupancy_penalty"], 0.0)
        self.assertTrue(result["fallback_required"])

    def test_sustained_high_aggregate_load_is_penalized(self):
        governor = ResourceGovernor()
        governor.update({"cpu": 82, "gpu": 82, "npu": None}, {}, now=0.0)
        result = governor.update({"cpu": 82, "gpu": 82, "npu": None}, {}, now=7.0)
        self.assertGreater(result["occupancy_penalty"], 0.0)
        self.assertLess(result["reward_penalty"], 0.0)

    def test_temperature_reduces_allowance_and_requests_fallback(self):
        governor = ResourceGovernor()
        cool = governor.update({"cpu": 30, "gpu": 20, "npu": None}, {"device": 39.0}, now=0.0)
        warm = governor.update({"cpu": 30, "gpu": 20, "npu": None}, {"device": 45.0}, now=1.0)
        self.assertEqual(cool["worker_scale"], 1.0)
        self.assertLess(warm["worker_scale"], cool["worker_scale"])
        self.assertTrue(warm["fallback_required"])
        self.assertLess(warm["reward_penalty"], 0.0)

    def test_unknown_thermal_and_utilization_are_not_zero_filled(self):
        result = ResourceGovernor().update(
            {"cpu": None, "gpu": None, "npu": None}, {}, now=0.0
        )
        self.assertIsNone(result["aggregate_load_pct"])
        self.assertEqual(result["coverage"], 0.0)
        self.assertIsNone(result["max_temperature_c"])
        self.assertEqual(result["thermal_penalty"], 0.0)

    def test_shared_soc_heat_throttles_accelerators_without_blocking_cpu_reference(self):
        result = ResourceGovernor().update(
            {"cpu": 20.0, "gpu": None, "npu": None},
            {"device": 39.0, "soc_other": 80.0, "cpu": 47.0},
            now=0.0,
        )
        self.assertNotIn("CPU", result["throttled_backends"])
        self.assertIn("GPU", result["throttled_backends"])
        self.assertIn("NPU", result["throttled_backends"])
        self.assertTrue(result["fallback_required"])

    def test_governor_accepts_resource_pressure_snapshot_without_losing_unknown_backends(self):
        governor = ResourceGovernor()
        result = governor.update_from_snapshot({
            "compute_utilization_pct": {"cpu": 22.0, "gpu": None, "npu": None},
            "temperature_by_domain_c": {"device": 43.0, "battery": 39.0, "cpu": 47.0,
                                         "gpu": 44.0, "soc_other": 46.0},
        }, now=0.0)
        self.assertEqual(result["observed_backends"], ["cpu"])
        self.assertEqual(result["unknown_backends"], ["gpu", "npu"])
        self.assertEqual(result["temperatures_c"]["soc_other"], 46.0)

    def test_governor_snapshot_adapter_rejects_unrecognized_domains(self):
        with self.assertRaises(KeyError):
            ResourceGovernor().update_from_snapshot({
                "compute_utilization_pct": {"cpu": None, "gpu": None, "npu": None},
                "temperature_by_domain_c": {"mystery": 42.0},
            }, now=0.0)

    def test_recovery_requires_a_stable_cool_window(self):
        governor = ResourceGovernor(recovery_seconds=8.0)
        governor.update({"cpu": 95, "gpu": 10, "npu": None}, {}, now=0.0)
        governor.update({"cpu": 60, "gpu": 10, "npu": None}, {}, now=6.0)
        short_recovery = governor.update({"cpu": 60, "gpu": 10, "npu": None}, {}, now=10.0)
        self.assertGreater(short_recovery["high_occupancy_duration_s"], 0.0)
        recovered = governor.update({"cpu": 60, "gpu": 10, "npu": None}, {}, now=15.0)
        self.assertEqual(recovered["high_occupancy_duration_s"], 0.0)

    def test_invalid_percentages_and_temperatures_are_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_compute_load({"cpu": 101})
        with self.assertRaises(ValueError):
            ResourceGovernor().update({"cpu": 20}, {"device": float("nan")}, now=0.0)

    def test_current_handset_sensor_spikes_do_not_immediately_throttle_compute(self):
        result = ResourceGovernor().update(
            {"cpu": 50.0, "gpu": 40.0, "npu": None},
            {
                "device": 41.2,
                "battery": 36.8,
                "cpu": 60.8,
                "gpu": 46.9,
                "soc_other": 53.5,
            },
            now=0.0,
        )
        self.assertNotIn("CPU", result["throttled_backends"])
        self.assertNotIn("GPU", result["throttled_backends"])
        self.assertFalse(result["fallback_required"])
        self.assertAlmostEqual(result["backend_scales"]["GPU"], 0.94, places=2)

    def test_device_sensor_soft_scale_is_interpolated_not_stepwise(self):
        result = ResourceGovernor().update(
            {"cpu": None, "gpu": None, "npu": None},
            {"device": 41.0},
            now=0.0,
        )
        self.assertAlmostEqual(result["thermal_scale"], 0.95, places=3)

    def test_cpu_gpu_and_soc_thermal_trip_margin_still_triggers_fallback(self):
        result = ResourceGovernor().update(
            {"cpu": 20.0, "gpu": 20.0, "npu": None},
            {"device": 39.0, "cpu": 91.0, "gpu": 86.0, "soc_other": 91.0},
            now=0.0,
        )
        self.assertIn("CPU", result["throttled_backends"])
        self.assertIn("GPU", result["throttled_backends"])
        self.assertIn("NPU", result["throttled_backends"])
        self.assertTrue(result["fallback_required"])


if __name__ == "__main__":
    unittest.main()
