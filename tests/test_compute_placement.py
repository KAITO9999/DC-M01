from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.capability_routing import BackendCapabilityRegistry, BackendRewardRouter
from src.foundations.compute.placement import ComputePlacementPlanner


class ComputePlacementTests(unittest.TestCase):
    def test_npu_is_never_selected_without_a_real_integrated_executor(self):
        with tempfile.TemporaryDirectory() as temp:
            router = BackendRewardRouter(Path(temp) / "routes.json", Path(temp) / "audit.jsonl")
            planner = ComputePlacementPlanner(BackendCapabilityRegistry(), router)
            plan = planner.plan("model_inference", {"input_tokens": 64},
                                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "404_error",
                                                "NPU_Runtime": "OK"})
        self.assertNotEqual(plan["selected_backend"], "NPU")
        self.assertIn("npu", plan["unavailable_backends"])

    def test_cpu_handles_memory_logic_even_if_accelerators_exist(self):
        with tempfile.TemporaryDirectory() as temp:
            router = BackendRewardRouter(Path(temp) / "routes.json", Path(temp) / "audit.jsonl")
            planner = ComputePlacementPlanner(BackendCapabilityRegistry(), router)
            plan = planner.plan("memory_logic", {"working_set_bytes": 1024},
                                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"})
        self.assertEqual(plan["selected_backend"], "CPU")
        self.assertEqual(plan["reason"], "state_and_control_logic_cpu_owner")

    def test_unimplemented_visual_backends_are_reported_not_guessed(self):
        with tempfile.TemporaryDirectory() as temp:
            router = BackendRewardRouter(Path(temp) / "routes.json", Path(temp) / "audit.jsonl")
            planner = ComputePlacementPlanner(BackendCapabilityRegistry(), router)
            plan = planner.plan("scene_render_3d", {"vertices": 1000},
                                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"})
        self.assertEqual(plan["status"], "unavailable")
        self.assertEqual(plan["selected_backend"], None)


if __name__ == "__main__":
    unittest.main()
