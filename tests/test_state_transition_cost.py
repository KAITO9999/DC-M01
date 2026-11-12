import unittest

from src.state_transition_cost import StateTransitionCostModel


class StateTransitionCostModelTests(unittest.TestCase):
    def test_logical_memory_transition_has_zero_optimizer_penalty(self):
        model = StateTransitionCostModel()
        self.assertEqual(model.memory_transition_penalty(), 0.0)

    def test_compute_cost_penalizes_slower_backend_and_higher_load(self):
        model = StateTransitionCostModel(load_weight=1.0)
        observations = {
            "CPU": {"latency_ms": 4.0, "load": 0.0},
            "Vulkan": {"latency_ms": 1.0, "load": 0.0},
            "OpenCL": {"latency_ms": 2.0, "load": 0.75},
        }
        cpu = model.compute_penalty("CPU", observations)
        opencl = model.compute_penalty("OpenCL", observations)
        vulkan = model.compute_penalty("Vulkan", observations)
        self.assertGreater(cpu, opencl)
        self.assertGreater(opencl, vulkan)

    def test_missing_backend_or_invalid_measurements_are_rejected(self):
        model = StateTransitionCostModel()
        with self.assertRaises(KeyError):
            model.compute_penalty("Vulkan", {"CPU": {"latency_ms": 1, "load": 0}})
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(latency=bad), self.assertRaises(ValueError):
                model.compute_penalty("CPU", {"CPU": {"latency_ms": bad, "load": 0}})
        for bad in (-0.1, 1.1, float("nan")):
            with self.subTest(load=bad), self.assertRaises(ValueError):
                model.compute_penalty("CPU", {"CPU": {"latency_ms": 1, "load": bad}})

    def test_cost_report_exposes_latency_and_load_terms(self):
        model = StateTransitionCostModel(load_weight=0.5)
        report = model.compute_cost_report(
            {"CPU": {"latency_ms": 2.0, "load": 0.5}, "Vulkan": {"latency_ms": 1.0, "load": 0.0}}
        )
        self.assertEqual(report["memory_transition_penalty"], 0.0)
        self.assertEqual(report["fastest_backend"], "Vulkan")
        self.assertIn("CPU", report["compute_penalties"])
        self.assertEqual(report["cost_model"], "normalized_latency_times_load_multiplier")


if __name__ == "__main__":
    unittest.main()
