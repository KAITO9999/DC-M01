from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.capability_routing import BackendCapabilityRegistry
from src.foundations.compute.adaptive_scheduler import (
    WorkloadAwareScheduler,
    WorkloadPerformanceLedger,
)
from src.foundations.compute.workload import (
    ExecutionMeasurement,
    WorkloadDescriptor,
    measure_execution,
)


def profile(**overrides):
    values = {
        "operation": "gru_step",
        "task_family": "model_inference",
        "operation_type": "matrix",
        "operation_count": 120,
        "estimated_flops": 2_000_000,
        "input_bytes": 64_000,
        "output_bytes": 32_000,
        "temporary_bytes": 128_000,
        "dependency_depth": 4,
        "parallelism": 64,
        "dtype": "fp32",
        "shape": (32, 256),
        "layout": "contiguous",
        "sparsity": 0.0,
        "subgraph_id": "gru-block-0",
    }
    values.update(overrides)
    return WorkloadDescriptor(**values)


def measurement(backend, *, wall, compute, transfer, cpu, memory, equivalent=True, completed=True):
    return ExecutionMeasurement(
        backend=backend,
        completed=completed,
        output_equivalent=equivalent,
        end_to_end_ms=wall,
        compute_ms=compute,
        transfer_ms=transfer,
        sync_ms=0.2,
        cpu_time_ms=cpu,
        peak_host_memory_bytes=memory,
        peak_device_memory_bytes=memory * 2,
        bytes_transferred=4096,
        energy_mj=2.0,
        cpu_utilization_pct=20.0,
        device_utilization_pct=65.0,
        temperature_c=38.0,
        failure_reason=None if completed else "executor_failed",
    )


class WorkloadDescriptorTests(unittest.TestCase):
    def test_classifies_complexity_volume_and_compute_pattern(self):
        small = profile(operation_count=4, estimated_flops=128, input_bytes=32,
                        output_bytes=16, temporary_bytes=0, dependency_depth=1,
                        parallelism=1, operation_type="elementwise")
        large = profile(operation_count=2_000_000, estimated_flops=8_000_000_000,
                        input_bytes=1_000_000_000, output_bytes=100_000_000,
                        temporary_bytes=500_000_000, dependency_depth=80,
                        parallelism=4096, operation_type="matrix")
        self.assertEqual(small.complexity_class, "simple")
        self.assertEqual(small.volume_class, "small")
        self.assertEqual(large.complexity_class, "complex")
        high_flop_tiny_graph = profile(operation_count=8, estimated_flops=2_000_000_000,
                                       input_bytes=64, output_bytes=64, dependency_depth=2)
        self.assertEqual(high_flop_tiny_graph.complexity_class, "complex")
        self.assertEqual(large.volume_class, "large")
        self.assertEqual(large.compute_pattern, "memory_bound")

    def test_signature_groups_equivalent_workloads_but_separates_dtype_and_shape(self):
        base = profile()
        same_class = profile(operation="different_node_name")
        different_dtype = profile(dtype="fp16")
        different_shape = profile(shape=(32, 512))
        different_scale = profile(operation_count=240)
        self.assertEqual(base.profile_id, same_class.profile_id)
        self.assertNotEqual(base.profile_id, different_dtype.profile_id)
        self.assertNotEqual(base.profile_id, different_shape.profile_id)
        self.assertNotEqual(base.profile_id, different_scale.profile_id)

    def test_rejects_invalid_workload_facts(self):
        with self.assertRaises(ValueError):
            profile(operation_count=-1)
        with self.assertRaises(ValueError):
            profile(dtype="made_up")


class WorkloadPerformanceLedgerTests(unittest.TestCase):
    def test_only_completed_parity_verified_runs_become_positive_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            ledger.observe(workload, measurement("GPU", wall=2, compute=1, transfer=0.5,
                                                 cpu=0.4, memory=100, equivalent=None))
            ledger.observe(workload, measurement("GPU", wall=1, compute=0.5, transfer=0.2,
                                                 cpu=0.2, memory=90, equivalent=False))
            ledger.observe(workload, measurement("GPU", wall=1, compute=0.5, transfer=0.2,
                                                 cpu=0.2, memory=90, completed=False))
            status = ledger.describe(workload)["backends"]["GPU"]
            self.assertEqual(status["verified_samples"], 0)
            self.assertEqual(status["unverified_count"], 1)
            self.assertEqual(status["parity_failures"], 1)
            self.assertEqual(status["failed_count"], 1)
            self.assertEqual(status["completion_rate"], 2 / 3)
            self.assertEqual(status["failure_rate"], 1 / 3)
            self.assertEqual(status["verified_success_rate"], 0.0)
            self.assertFalse(status["eligible"])

    def test_records_all_resource_dimensions_and_survives_reload(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "workloads.json"
            workload = profile()
            ledger = WorkloadPerformanceLedger(path)
            ledger.observe(workload, measurement("CPU", wall=4, compute=2, transfer=0,
                                                 cpu=3, memory=512))
            loaded = WorkloadPerformanceLedger(path).describe(workload)["backends"]["CPU"]
            self.assertEqual(loaded["verified_samples"], 1)
            self.assertEqual(loaded["median"]["end_to_end_ms"], 4)
            self.assertEqual(loaded["median"]["cpu_time_ms"], 3)
            self.assertEqual(loaded["median"]["peak_device_memory_bytes"], 1024)
            self.assertEqual(loaded["median"]["device_utilization_pct"], 65)


    def test_measure_execution_captures_completion_load_and_requires_explicit_parity(self):
        output, measured = measure_execution(
            "CPU", lambda: [1, 2, 3],
            telemetry=lambda: {"peak_host_memory_bytes": 128, "cpu_utilization_pct": 45.0},
        )
        self.assertEqual(output, [1, 2, 3])
        self.assertTrue(measured.completed)
        self.assertIsNone(measured.output_equivalent)
        self.assertEqual(measured.transfer_ms, 0.0)
        self.assertAlmostEqual(measured.compute_ms, measured.end_to_end_ms)
        self.assertEqual(measured.transfer_ms, 0.0)
        self.assertEqual(measured.sync_ms, 0.0)
        self.assertEqual(measured.bytes_transferred, 0)
        self.assertEqual(measured.peak_host_memory_bytes, 128)
        _, gpu_measured = measure_execution("GPU", lambda: [1, 2, 3])
        self.assertIsNone(gpu_measured.compute_ms)
        self.assertIsNone(gpu_measured.transfer_ms)
        self.assertEqual(measured.cpu_utilization_pct, 45.0)

    def test_measure_execution_records_failed_completion_without_hiding_error(self):
        _, measured = measure_execution("GPU", lambda: (_ for _ in ()).throw(RuntimeError("device lost")))
        self.assertFalse(measured.completed)
        self.assertIn("device lost", measured.failure_reason)

    def test_rejects_non_finite_or_inconsistent_measurements(self):
        with self.assertRaises(ValueError):
            measurement("CPU", wall=float("nan"), compute=1, transfer=0, cpu=1, memory=10)
        with self.assertRaises(ValueError):
            ExecutionMeasurement(
                backend="CPU", completed=True, output_equivalent=True,
                end_to_end_ms=1, compute_ms=-1, transfer_ms=0, sync_ms=0,
                cpu_time_ms=1, peak_host_memory_bytes=0, peak_device_memory_bytes=0,
                bytes_transferred=0,
            )


class _AllowAccelerators:
    @staticmethod
    def is_frozen(_feature):
        return False


class WorkloadAwareSchedulerTests(unittest.TestCase):
    def _seed(self, ledger, workload):
        for _ in range(3):
            ledger.observe(workload, measurement("CPU", wall=8, compute=5, transfer=0,
                                                 cpu=7, memory=500))
            ledger.observe(workload, measurement("GPU", wall=6, compute=2, transfer=3,
                                                 cpu=2, memory=700))

    def test_balanced_policy_can_prefer_cpu_when_gpu_transfer_cost_is_high(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile(operation_count=8, estimated_flops=64, input_bytes=128,
                               output_bytes=64, temporary_bytes=0, dependency_depth=1,
                               parallelism=1, operation_type="elementwise")
            for _ in range(3):
                ledger.observe(workload, measurement("CPU", wall=1, compute=0.8, transfer=0,
                                                     cpu=0.9, memory=100))
                ledger.observe(workload, measurement("GPU", wall=5, compute=0.2, transfer=4,
                                                     cpu=0.1, memory=300))
            decision = WorkloadAwareScheduler(ledger).choose(workload, ["CPU", "GPU"])
        self.assertEqual(decision["selected_backend"], "CPU")
        self.assertIn("transfer_ms", decision["scored_dimensions"])


    def test_execute_and_observe_persists_a_verified_cpu_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            scheduler = WorkloadAwareScheduler(ledger)
            result = scheduler.execute_and_observe(
                workload, "CPU", lambda: 42, output_equivalent=lambda output: output == 42,
            )
            report = ledger.describe(workload)["backends"]["CPU"]
        self.assertEqual(result["output"], 42)
        self.assertEqual(report["verified_samples"], 1)
        self.assertTrue(report["eligible"])

    def test_model_choice_is_local_and_must_be_measured_and_eligible(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            scheduler = WorkloadAwareScheduler(ledger)
            selected = scheduler.choose(workload, ["CPU", "GPU"], model_choice="GPU")
            rejected = scheduler.choose(workload, ["CPU", "GPU"], model_choice="NPU")
        self.assertEqual(selected["selected_backend"], "GPU")
        self.assertEqual(selected["selection_source"], "model_proposal")
        self.assertEqual(rejected["selected_backend"], "GPU")
        self.assertEqual(rejected["selection_source"], "evidence_policy")
        self.assertIn("not_available_or_not_qualified", rejected["model_choice_rejection"])


    def test_low_completion_rate_cannot_be_forced_by_model_choice(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            for _ in range(3):
                ledger.observe(workload, measurement("CPU", wall=5, compute=4, transfer=0,
                                                     cpu=4, memory=200))
                ledger.observe(workload, measurement("GPU", wall=2, compute=1, transfer=.2,
                                                     cpu=1, memory=300))
            for _ in range(2):
                ledger.observe(workload, measurement("GPU", wall=2, compute=1, transfer=.2,
                                                     cpu=1, memory=300, completed=False))
            decision = WorkloadAwareScheduler(ledger).choose(
                workload, ["CPU", "GPU"], model_choice="GPU",
            )
        self.assertEqual(decision["selected_backend"], "CPU")
        self.assertIn("GPU", decision["available_backends"])
        self.assertNotIn("GPU", decision["eligible_backends"])

    def test_no_evidence_uses_cpu_reference_and_never_guesses_accelerator(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            decision = WorkloadAwareScheduler(ledger).choose(profile(), ["GPU", "CPU"])
        self.assertEqual(decision["selected_backend"], "CPU")
        self.assertEqual(decision["reason"], "no_qualified_measurements_cpu_reference")

    def test_resource_limits_remove_ineligible_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            decision = WorkloadAwareScheduler(ledger).choose(
                workload, ["CPU", "GPU"],
                resource_limits={"max_peak_device_memory_bytes": 1000},
            )
        self.assertEqual(decision["selected_backend"], "CPU")
        self.assertNotIn("GPU", decision["eligible_backends"])


    def test_resource_limit_is_not_bypassed_by_cpu_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            decision = WorkloadAwareScheduler(ledger).choose(
                workload, ["CPU", "GPU"], resource_limits={"max_peak_device_memory_bytes": 100},
            )
        self.assertIsNone(decision["selected_backend"])
        self.assertEqual(decision["status"], "unavailable")

    def test_local_workload_profiles_can_choose_different_backends(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            tiny = profile(operation_count=8, estimated_flops=64, input_bytes=128, output_bytes=64,
                           temporary_bytes=0, dependency_depth=1, parallelism=1,
                           operation_type="elementwise", subgraph_id="tiny")
            large = profile(operation_count=200_000, estimated_flops=8_000_000_000,
                            input_bytes=10_000_000, output_bytes=10_000_000,
                            temporary_bytes=1_000_000, dependency_depth=12, parallelism=1024,
                            operation_type="matrix", subgraph_id="large")
            for _ in range(3):
                ledger.observe(tiny, measurement("CPU", wall=1, compute=.8, transfer=0, cpu=.9, memory=100))
                ledger.observe(tiny, measurement("GPU", wall=5, compute=.2, transfer=4, cpu=.1, memory=300))
                ledger.observe(large, measurement("CPU", wall=12, compute=10, transfer=0, cpu=11, memory=900))
                ledger.observe(large, measurement("GPU", wall=4, compute=2, transfer=.5, cpu=1, memory=500))
            scheduler = WorkloadAwareScheduler(ledger)
            tiny_choice = scheduler.choose(tiny, ["CPU", "GPU"])["selected_backend"]
            large_choice = scheduler.choose(large, ["CPU", "GPU"])["selected_backend"]
        self.assertEqual(tiny_choice, "CPU")
        self.assertEqual(large_choice, "GPU")


    def test_dispatch_uses_resource_governor_to_block_a_thermally_limited_accelerator(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: "cpu-reference", "GPU": lambda: "gpu"},
                model_choice="GPU", output_equivalent={"GPU": lambda value: value == "gpu"},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
                resource_snapshot={
                    "compute_utilization_pct": {"cpu": 20.0, "gpu": 30.0, "npu": None},
                    "temperature_by_domain_c": {"device": 42.0, "gpu": 80.0},
                },
                resource_now=1.0,
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["output"], "cpu-reference")
        self.assertEqual(result["decision"]["selected_backend"], "CPU")
        self.assertIn("GPU", result["decision"]["resource_governor"]["throttled_backends"])
        self.assertEqual(result["decision"]["resource_governor"]["unknown_backends"], ["npu"])

    def test_dispatch_does_not_fallback_to_a_resource_throttled_cpu(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: "cpu-reference", "GPU": lambda: "wrong"},
                model_choice="GPU", output_equivalent={"GPU": lambda _value: False},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
                rollback={"GPU": lambda: None},
                resource_snapshot={
                    "compute_utilization_pct": {"cpu": 20.0, "gpu": 20.0, "npu": None},
                    "temperature_by_domain_c": {"cpu": 90.0},
                },
                resource_now=1.0,
            )
        self.assertEqual(result["status"], "rolled_back_without_cpu_fallback")
        self.assertIsNone(result["output"])
        self.assertIn("CPU", result["decision"]["resource_governor"]["throttled_backends"])

    def test_dispatch_invokes_model_selected_local_backend(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: "cpu", "GPU": lambda: "gpu"},
                model_choice="GPU", output_equivalent={"GPU": lambda output: output == "gpu"},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["output"], "gpu")
        self.assertEqual(result["decision"]["selected_backend"], "GPU")

    def test_dispatch_falls_back_to_cpu_after_accelerator_parity_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: "cpu-reference", "GPU": lambda: "wrong"},
                model_choice="GPU", output_equivalent={"GPU": lambda _output: False},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
                rollback={"GPU": lambda: None},
            )
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["output"], "cpu-reference")
        self.assertEqual(result["decision"]["selected_backend"], "CPU")
        self.assertEqual(result["attempted_accelerator"], "GPU")



    def test_dispatch_does_not_fallback_without_rollback_capability(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            calls = []
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: calls.append("CPU") or "cpu", "GPU": lambda: "wrong"},
                model_choice="GPU", output_equivalent={"GPU": lambda _output: False},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
            )
        self.assertEqual(result["status"], "fallback_deferred_without_rollback")
        self.assertIsNone(result["output"])
        self.assertEqual(calls, [])

    def test_dispatch_commits_only_after_verified_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            committed = []
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: "cpu", "GPU": lambda: "gpu"},
                model_choice="GPU", output_equivalent={"GPU": lambda _output: True},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
                commit={"GPU": committed.append},
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(committed, ["gpu"])


    def test_dispatch_rolls_back_when_commit_callback_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            rollbacks = []
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=_AllowAccelerators())
            result = scheduler.dispatch(
                workload, {"CPU": lambda: "cpu", "GPU": lambda: "gpu"},
                model_choice="GPU", output_equivalent={"GPU": lambda _output: True},
                backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
                commit={"GPU": lambda _output: (_ for _ in ()).throw(RuntimeError("commit failed"))},
                rollback={"GPU": lambda: rollbacks.append("GPU")},
            )
        self.assertEqual(result["status"], "commit_failed")
        self.assertIsNone(result["output"])
        self.assertEqual(rollbacks, ["GPU"])

    def test_dispatch_respects_explicit_accelerator_feature_freeze(self):
        from src.foundations.runtime.feature_freeze import FeatureFreezeController

        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            calls = []
            freeze = FeatureFreezeController(Path(temp) / "freeze.json")
            scheduler = WorkloadAwareScheduler(ledger, freeze_policy=freeze)
            result = scheduler.dispatch(
                workload, {"CPU": lambda: calls.append("CPU") or "cpu", "GPU": lambda: calls.append("GPU") or "gpu"},
                model_choice="GPU", backend_status={"Termux_CPU": "OK", "Vulkan_GPU": "OK"},
            )
        self.assertEqual(result["decision"]["selected_backend"], "CPU")
        self.assertEqual(calls, ["CPU"])

    def test_local_planner_respects_capability_and_feature_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = WorkloadPerformanceLedger(Path(temp) / "workloads.json")
            workload = profile()
            self._seed(ledger, workload)
            planner = WorkloadAwareScheduler(ledger, BackendCapabilityRegistry())
            decision = planner.plan_local(workload, backend_status={
                "Termux_CPU": "OK", "Vulkan_GPU": "404_error", "NPU_Runtime": "OK",
            })
        self.assertEqual(decision["selected_backend"], "CPU")
        self.assertEqual(decision["eligible_backends"], ["CPU"])


if __name__ == "__main__":
    unittest.main()
