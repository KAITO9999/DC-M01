from __future__ import annotations

import unittest

from src.ai.native.effective_neuron_learning import (
    VARIANTS,
    StructuredTopologyLearner,
    calibrate_channel_thresholds,
    compare_architecture_ablations,
)


class ThresholdCalibrationTests(unittest.TestCase):
    def row(self, threshold, quality, density, latency, channel="gru.layer0"):
        return {"channel": channel, "threshold": threshold, "quality": quality,
                "active_density": density, "latency_ms": latency, "sample_count": 120}

    def test_calibration_selects_sparsest_candidate_inside_quality_guard(self):
        result = calibrate_channel_thresholds([
            self.row(0.1, 0.99, 0.8, 10.0),
            self.row(0.2, 0.985, 0.5, 8.0),
            self.row(0.3, 0.90, 0.2, 6.0),
        ], max_quality_drop=0.01)
        selected = result["channels"]["gru.layer0"]
        self.assertEqual(selected["threshold"], 0.2)
        self.assertAlmostEqual(selected["quality_drop"], 0.005)

    def test_calibration_is_per_channel_and_rejects_small_holdout(self):
        result = calibrate_channel_thresholds([
            self.row(0.1, 0.99, 0.8, 10.0, "layer0"),
            self.row(0.2, 0.99, 0.3, 8.0, "layer1"),
        ])
        self.assertEqual(set(result["channels"]), {"layer0", "layer1"})
        row = self.row(0.1, 0.99, 0.8, 10.0)
        row["sample_count"] = 10
        with self.assertRaisesRegex(ValueError, "insufficient"):
            calibrate_channel_thresholds([row])


class StructuredTopologyTests(unittest.TestCase):
    def test_rewire_prunes_low_importance_edges_and_grows_best_candidates(self):
        result = StructuredTopologyLearner.rewire(
            connections=[
                {"source": 0, "target": 1, "weight": 0.1, "importance": 0.2},
                {"source": 0, "target": 2, "weight": 0.2, "importance": 0.9},
            ],
            growth_candidates=[
                {"source": 0, "target": 3, "weight": 0.3, "importance": 0.8},
                {"source": 0, "target": 4, "weight": 0.4, "importance": 0.1},
            ],
            max_out_degree=2,
        )
        self.assertEqual([(row["source"], row["target"]) for row in result["connections"]], [(0, 2), (0, 3)])
        self.assertEqual(result["pruned_edges"], 2)
        self.assertEqual(result["grown_edges"], 1)

    def test_rewire_is_deterministic_and_rejects_conflicting_duplicate_edges(self):
        rows = [{"source": 1, "target": 2, "weight": 0.3, "importance": 0.7}]
        first = StructuredTopologyLearner.rewire(rows, [], max_out_degree=1)
        second = StructuredTopologyLearner.rewire(rows, [], max_out_degree=1)
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            StructuredTopologyLearner.rewire(rows, [dict(rows[0], weight=0.4)], max_out_degree=1)

    def test_rewire_rejects_invalid_endpoints_and_degree(self):
        with self.assertRaisesRegex(ValueError, "max_out_degree"):
            StructuredTopologyLearner.rewire([], [], max_out_degree=0)
        with self.assertRaisesRegex(ValueError, "endpoints"):
            StructuredTopologyLearner.rewire([{"source": -1, "target": 0, "weight": 1.0, "importance": 1.0}], [], max_out_degree=1)


class ArchitectureAblationTests(unittest.TestCase):
    def reports(self):
        return {
            name: {"dataset_fingerprint": "dataset-sha", "seed": 17, "update_budget": 1000,
                   "quality": quality, "active_density": density, "edge_visits": 100 + index,
                   "latency_p50_ms": 1.0 + index, "latency_p95_ms": 2.0 + index,
                   "cpu_ms": 3.0 + index, "memory_bytes": 1024 + index,
                   "energy_mj": 4.0 + index, "thermal_c": 35.0 + index}
            for index, (name, quality, density) in enumerate([
                ("dense", 0.99, 1.0), ("effective_neuron", 0.985, 0.2),
                ("moe", 0.992, 0.8), ("moe_effective_neuron", 0.98, 0.15),
            ])
        }

    def test_ablation_requires_all_variants_and_identical_lineage(self):
        report = compare_architecture_ablations(self.reports())
        self.assertEqual(set(report["metrics"]), set(VARIANTS))
        self.assertEqual(report["fastest_p95_variant"], "dense")
        self.assertFalse(report["winner_declared"])
        mismatched = self.reports()
        mismatched["moe"]["seed"] = 18
        with self.assertRaisesRegex(ValueError, "share dataset"):
            compare_architecture_ablations(mismatched)

    def test_ablation_keeps_quality_and_performance_as_separate_metrics(self):
        report = compare_architecture_ablations(self.reports())
        self.assertEqual(report["quality_leaders_within_tolerance"], ["dense", "moe"])
        self.assertEqual(report["lowest_energy_variant"], "dense")


if __name__ == "__main__":
    unittest.main()
