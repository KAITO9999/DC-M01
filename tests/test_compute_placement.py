from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.capability_routing import BackendCapabilityRegistry, BackendRewardRouter
from src.foundations.compute.adaptive_scheduler import (
    WorkloadAwareScheduler,
    WorkloadPerformanceLedger,
)
from src.foundations.compute.placement import ComputePlacementPlanner
from src.foundations.compute.workload import ExecutionMeasurement, WorkloadDescriptor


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


    def _workload_scheduler(self, temp):
        workload = WorkloadDescriptor(
            operation="gru_step", task_family="model_inference", operation_type="matrix",
            operation_count=512, estimated_flops=2_000_000, input_bytes=4096,
            output_bytes=2048, temporary_bytes=1024, parallelism=8,
            dtype="fp32", shape=(32, 64), layout="contiguous",
        )
        ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
        for _ in range(3):
            ledger.observe(workload, ExecutionMeasurement(
                backend="CPU", completed=True, output_equivalent=True,
                end_to_end_ms=4.0, compute_ms=3.0, transfer_ms=0.0, sync_ms=0.0,
                cpu_time_ms=3.5, peak_host_memory_bytes=4096,
                peak_device_memory_bytes=None, bytes_transferred=0,
            ))
        registry = BackendCapabilityRegistry()
        return workload, WorkloadAwareScheduler(ledger, registry), registry

    def test_workload_planning_uses_the_verified_workload_scheduler(self):
        with tempfile.TemporaryDirectory() as temp:
            router = BackendRewardRouter(Path(temp) / "routes.json", Path(temp) / "audit.jsonl")
            workload, scheduler, registry = self._workload_scheduler(temp)
            planner = ComputePlacementPlanner(
                registry, router, workload_scheduler=scheduler,
            )
            plan = planner.plan_workload(
                workload, backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "404_error"},
            )
        self.assertEqual(plan["status"], "available")
        self.assertEqual(plan["selected_backend"], "CPU")
        self.assertEqual(plan["selection_source"], "evidence_policy")

    def test_workload_dispatch_uses_planner_scheduler_bridge(self):
        with tempfile.TemporaryDirectory() as temp:
            router = BackendRewardRouter(Path(temp) / "routes.json", Path(temp) / "audit.jsonl")
            workload, scheduler, registry = self._workload_scheduler(temp)
            planner = ComputePlacementPlanner(
                registry, router, workload_scheduler=scheduler,
            )
            result = planner.dispatch_workload(
                workload, {"CPU": lambda: 42},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "404_error"},
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["output"], 42)
        self.assertEqual(result["decision"]["selected_backend"], "CPU")


    def test_litert_npu_tensor_graph_is_selected_only_after_verified_measurements(self):
        with tempfile.TemporaryDirectory() as temp:
            workload = WorkloadDescriptor(
                operation="compiled_tensor_graph",
                task_family="compiled_tensor_graph",
                operation_type="matrix",
                operation_count=128,
                estimated_flops=4096,
                input_bytes=4096,
                output_bytes=2048,
                temporary_bytes=1024,
                parallelism=4,
                dtype="fp32",
                shape=(1, 1024),
                layout="contiguous",
                subgraph_id="masked_diffusion.decode.block0",
            )
            ledger = WorkloadPerformanceLedger(Path(temp) / "tensor-graph-ledger.json")
            for _ in range(3):
                ledger.observe(workload, ExecutionMeasurement(
                    backend="CPU", completed=True, output_equivalent=True,
                    end_to_end_ms=12.0, compute_ms=11.0, transfer_ms=0.0, sync_ms=0.0,
                    cpu_time_ms=11.0, peak_host_memory_bytes=4096,
                    peak_device_memory_bytes=0, bytes_transferred=0,
                    energy_mj=12.0, cpu_utilization_pct=90.0,
                ))
                ledger.observe(workload, ExecutionMeasurement(
                    backend="NPU", completed=True, output_equivalent=True,
                    end_to_end_ms=3.0, compute_ms=2.0, transfer_ms=0.5, sync_ms=0.5,
                    cpu_time_ms=1.0, peak_host_memory_bytes=4096,
                    peak_device_memory_bytes=2048, bytes_transferred=4096,
                    energy_mj=4.0, cpu_utilization_pct=20.0,
                ))

            class UnfrozenPolicy:
                @staticmethod
                def is_frozen(_feature):
                    return False

            scheduler = WorkloadAwareScheduler(
                ledger,
                BackendCapabilityRegistry(),
                freeze_policy=UnfrozenPolicy(),
            )
            result = scheduler.dispatch(
                workload,
                {
                    "CPU": lambda: {"next_state": [1.0, 2.0]},
                    "NPU": lambda: {"next_state": [1.0, 2.0]},
                },
                backend_status={
                    "Termux_CPU": "OK",
                    "Vulkan_GPU": "404_error",
                    "NPU_Runtime": "NOT_INTEGRATED",
                    "LiteRT_CPU": "OK",
                    "LiteRT_NPU": "OK",
                },
                output_equivalent={
                    "NPU": lambda output: output == {"next_state": [1.0, 2.0]},
                },
            )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["decision"]["selected_backend"], "NPU")
        self.assertEqual(result["decision"]["selection_source"], "evidence_policy")
        self.assertEqual(result["output"], {"next_state": [1.0, 2.0]})


if __name__ == "__main__":
    unittest.main()
