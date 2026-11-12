from __future__ import annotations

import unittest

from src.foundations.compute.effective_neuron_benchmark import (
    benchmark_effective_neurons,
)
from src.foundations.compute.effective_neuron_runtime import EffectiveNeuronRuntime


class EffectiveNeuronBenchmarkTests(unittest.TestCase):
    def test_benchmark_reports_wall_cpu_memory_and_parity_separately(self):
        runtime = EffectiveNeuronRuntime(32, [(i, i + 1, 0.7) for i in range(31)])
        report = benchmark_effective_neurons(runtime, {0: 1.0}, warmup=0, repeats=2)

        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["parity"], {"event": True, "dense": True, "auto": True})
        self.assertIn("system_cpu_busy_percent_overall", report)
        self.assertEqual(len(report["sample_orders"]), 2)
        for row in report["results"].values():
            self.assertGreaterEqual(row["wall_latency"]["median_ms"], 0.0)
            self.assertGreaterEqual(row["process_cpu_time"]["median_ms"], 0.0)
            self.assertGreaterEqual(row["state_reset_wall_latency"]["median_ms"], 0.0)
            self.assertGreaterEqual(row["wall_latency_including_reset"]["median_ms"], row["wall_latency"]["median_ms"])
            self.assertGreater(row["resident_array_bytes"], 0)
            self.assertFalse(row["accelerator_dispatch_verified"])
            self.assertIsNone(row["system_cpu_busy_percent_per_mode"])
            self.assertIn("mean_full_state_scans", row)
            self.assertIn("max_frontier_density", row)

    def test_benchmark_rejects_invalid_modes_and_repeat_counts(self):
        runtime = EffectiveNeuronRuntime(2)
        with self.assertRaises(ValueError):
            benchmark_effective_neurons(runtime, {}, modes=("gpu",))
        with self.assertRaises(ValueError):
            benchmark_effective_neurons(runtime, {}, repeats=0)


if __name__ == "__main__":
    unittest.main()
