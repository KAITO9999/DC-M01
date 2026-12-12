"""Evidence-driven placement of model and tool operations across compute backends."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

from src.capability_routing import BackendCapabilityRegistry, BackendRewardRouter
from src.foundations.compute.adaptive_scheduler import WorkloadAwareScheduler
from src.foundations.compute.workload import WorkloadDescriptor
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class ComputePlacementPlanner:
    """Keep state/control on CPU; route accelerators only for supported measured work."""

    CPU_ONLY_OPERATIONS: ClassVar[set[str]] = {
        "memory_logic", "memory_state", "state_observation", "snapshot_sampling",
        "file_tools", "command_validation", "reward_accounting", "control_logic",
    }
    OPERATION_FAMILIES: ClassVar[dict[str, str]] = {
        "model_inference": "model_inference",
        "compiled_tensor_graph": "compiled_tensor_graph",
        "text_generation": "model_inference",
        "scene_render_2d": "arithmetic_tool",
        "scene_render_3d": "video_analysis",
        "image_generation": "image_analysis",
        "video_analysis": "video_analysis",
        "gif_analysis": "gif_analysis",
        "media_decode": "video_analysis",
    }

    def __init__(self, registry: BackendCapabilityRegistry, router: BackendRewardRouter,
                 freeze_policy: FeatureFreezeController | None = None, *,
                 workload_scheduler: WorkloadAwareScheduler | None = None) -> None:
        if workload_scheduler is not None and workload_scheduler.registry is not registry:
            raise ValueError("planner and workload scheduler must share one capability registry")
        if (workload_scheduler is not None and freeze_policy is not None
                and workload_scheduler.freeze_policy is not freeze_policy):
            raise ValueError("planner and workload scheduler must share one feature-freeze policy")
        self.registry = registry
        self.router = router
        self.workload_scheduler = workload_scheduler
        self.freeze_policy = (
            workload_scheduler.freeze_policy if workload_scheduler is not None
            else freeze_policy or FeatureFreezeController()
        )


    def plan_workload(
        self,
        workload: WorkloadDescriptor,
        *,
        backend_status: Mapping[str, str] | None = None,
        model_choice: str | None = None,
        policy: str = "balanced",
        resource_limits: Mapping[str, float] | None = None,
        resource_snapshot: Mapping[str, Any] | None = None,
        resource_now: float | None = None,
    ) -> dict[str, Any]:
        """Plan one workload through the verified multidimensional scheduler."""
        if not isinstance(workload, WorkloadDescriptor):
            raise TypeError("workload must be a WorkloadDescriptor")
        if self.workload_scheduler is None:
            return {
                "status": "unavailable",
                "selected_backend": None,
                "reason": "workload_scheduler_not_configured",
                "profile_id": workload.profile_id,
                "physical_memory_moved": False,
            }
        return self.workload_scheduler.plan_local(
            workload,
            backend_status=backend_status,
            model_choice=model_choice,
            policy=policy,
            resource_limits=resource_limits,
            resource_snapshot=resource_snapshot,
            resource_now=resource_now,
        )

    def dispatch_workload(
        self,
        workload: WorkloadDescriptor,
        executors: Mapping[str, Any],
        *,
        model_choice: str | None = None,
        policy: str = "balanced",
        resource_limits: Mapping[str, float] | None = None,
        telemetry: Mapping[str, Any] | None = None,
        output_equivalent: Mapping[str, Any] | None = None,
        backend_status: Mapping[str, str] | None = None,
        commit: Mapping[str, Any] | None = None,
        rollback: Mapping[str, Any] | None = None,
        resource_snapshot: Mapping[str, Any] | None = None,
        resource_now: float | None = None,
    ) -> dict[str, Any]:
        """Dispatch a workload only through the configured evidence-gated scheduler."""
        if not isinstance(workload, WorkloadDescriptor):
            raise TypeError("workload must be a WorkloadDescriptor")
        if self.workload_scheduler is None:
            return {
                "status": "unavailable",
                "reason": "workload_scheduler_not_configured",
                "output": None,
            }
        return self.workload_scheduler.dispatch(
            workload,
            executors,
            model_choice=model_choice,
            policy=policy,
            resource_limits=resource_limits,
            telemetry=telemetry,
            output_equivalent=output_equivalent,
            backend_status=backend_status,
            commit=commit,
            rollback=rollback,
            resource_snapshot=resource_snapshot,
            resource_now=resource_now,
        )

    def _qualify_task_graph(
        self,
        tasks: Any,
        *,
        backend_status: Mapping[str, str] | None = None,
        resource_limits: Mapping[str, float] | None = None,
        resource_snapshot: Mapping[str, Any] | None = None,
        resource_now: float | None = None,
    ) -> dict[str, Any]:
        """Apply the Host capability/parity/resource gate without scheduling."""
        from src.foundations.compute.starpu_darts import TaskSpec

        if self.workload_scheduler is None:
            return {
                "status": "unavailable",
                "reason": "workload_scheduler_not_configured",
                "tasks": [],
                "allowed_backends": {},
                "host_backend_gates": {},
            }
        task_rows = list(tasks)
        task_specs = [
            task if isinstance(task, TaskSpec) else getattr(task, "spec", None)
            for task in task_rows
        ]
        if any(not isinstance(spec, TaskSpec) for spec in task_specs):
            raise TypeError("tasks must be TaskSpec values or expose a TaskSpec .spec")
        allowed: dict[str, list[str]] = {}
        host_gates: dict[str, dict[str, Any]] = {}
        effective_specs: list[TaskSpec] = []
        task_cost_evidence: dict[str, dict[str, Any]] = {}
        for spec in task_specs:
            gate = self.workload_scheduler.plan_local(
                spec.workload,
                backend_status=backend_status,
                resource_limits=resource_limits,
                resource_snapshot=resource_snapshot,
                resource_now=resource_now,
            )
            candidates = list(gate.get("eligible_backends", ()))
            selected = gate.get("selected_backend")
            if selected == "CPU" and "CPU" not in candidates:
                candidates.append("CPU")
            allowed[spec.task_id] = candidates
            host_gates[spec.task_id] = gate

            # Reuse only the ledger's verified compute medians. Directional data
            # transfer remains the DARTS TransferProfile's responsibility.
            estimates = dict(spec.estimated_compute_ms)
            evidence_rows = gate.get("evidence", {})
            cost_sources: dict[str, dict[str, Any]] = {}
            for backend in candidates:
                record = evidence_rows.get(backend, {})
                median = record.get("median", {})
                measured_compute = median.get("compute_ms") if isinstance(median, Mapping) else None
                if (isinstance(measured_compute, (int, float))
                        and not isinstance(measured_compute, bool)
                        and measured_compute > 0):
                    estimates[backend] = float(measured_compute)
                    source = "verified_workload_ledger_median"
                else:
                    source = "declared_task_estimate"
                cost_sources[backend] = {
                    "source": source,
                    "compute_ms": estimates.get(backend),
                    "verified_samples": int(record.get("verified_samples", 0)),
                }
            effective_specs.append(replace(spec, estimated_compute_ms=estimates))
            task_cost_evidence[spec.task_id] = cost_sources

        return {
            "status": "qualified",
            "tasks": task_rows,
            "task_specs": effective_specs,
            "allowed_backends": allowed,
            "host_backend_gates": host_gates,
            "task_cost_evidence": task_cost_evidence,
        }

    def plan_task_graph(
        self,
        tasks: Any,
        handles: Mapping[str, Any],
        task_scheduler: Any,
        *,
        backend_status: Mapping[str, str] | None = None,
        resource_limits: Mapping[str, float] | None = None,
        resource_snapshot: Mapping[str, Any] | None = None,
        resource_now: float | None = None,
    ) -> dict[str, Any]:
        """Plan a StarPU/DARTS-style DAG after Host backend qualification.

        WorkloadAwareScheduler remains the capability/parity/resource gate. The
        task scheduler optimizes locality only inside that approved candidate set.
        """
        from src.foundations.compute.starpu_darts import DartsTaskScheduler

        if not isinstance(task_scheduler, DartsTaskScheduler):
            raise TypeError("task_scheduler must be a DartsTaskScheduler")
        qualified = self._qualify_task_graph(
            tasks,
            backend_status=backend_status,
            resource_limits=resource_limits,
            resource_snapshot=resource_snapshot,
            resource_now=resource_now,
        )
        if qualified["status"] != "qualified":
            return {
                "status": qualified["status"],
                "reason": qualified["reason"],
                "tasks": [],
                "host_backend_gates": {},
                "physical_memory_moved": False,
            }
        result = task_scheduler.plan(
            qualified["task_specs"], handles,
            allowed_backends=qualified["allowed_backends"],
        )
        result["host_backend_gates"] = qualified["host_backend_gates"]
        result["task_cost_evidence"] = qualified["task_cost_evidence"]
        result["placement_authority"] = "host_qualified_candidates_then_darts_locality"
        return result

    def execute_task_graph(
        self,
        tasks: Any,
        handles: Mapping[str, Any],
        buffers: Mapping[str, Any],
        task_scheduler: Any,
        burn_executor: Any,
        *,
        backend_status: Mapping[str, str] | None = None,
        resource_limits: Mapping[str, float] | None = None,
        resource_snapshot: Mapping[str, Any] | None = None,
        resource_now: float | None = None,
    ) -> dict[str, Any]:
        """Execute a supported tensor DAG only after Host qualification.

        BurnDartsExecutor performs the second, backend-availability filter and
        DARTS schedule. This is an explicit matrix-DAG route, not a replacement
        for generic model/tool dispatch or a claim of upstream StarPU runtime.
        """
        from src.foundations.compute.burn_executor import BurnDartsExecutor
        from src.foundations.compute.starpu_darts import DartsTaskScheduler

        if not isinstance(task_scheduler, DartsTaskScheduler):
            raise TypeError("task_scheduler must be a DartsTaskScheduler")
        if not isinstance(burn_executor, BurnDartsExecutor):
            raise TypeError("burn_executor must be a BurnDartsExecutor")
        qualified = self._qualify_task_graph(
            tasks,
            backend_status=backend_status,
            resource_limits=resource_limits,
            resource_snapshot=resource_snapshot,
            resource_now=resource_now,
        )
        if qualified["status"] != "qualified":
            return {
                "status": qualified["status"],
                "reason": qualified["reason"],
                "plan": None,
                "buffers": {key: list(value) for key, value in buffers.items()},
                "completed_tasks": [],
                "host_backend_gates": {},
                "physical_memory_moved": False,
            }
        result = burn_executor.execute(
            qualified["tasks"], handles, buffers, task_scheduler,
            allowed_backends=qualified["allowed_backends"],
            task_specs={spec.task_id: spec for spec in qualified["task_specs"]},
        )
        result["host_backend_gates"] = qualified["host_backend_gates"]
        result["task_cost_evidence"] = qualified["task_cost_evidence"]
        result["placement_authority"] = "host_qualified_candidates_then_darts_locality"
        result["host_qualification_status"] = "qualified"
        return result

    def plan(
        self,
        operation: str,
        metadata: Mapping[str, Any] | None = None,
        *,
        backend_status: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(operation, str) or not operation:
            raise ValueError("operation must be a non-empty identifier")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError("metadata must be an object")
        facts = dict(metadata or {})
        capabilities = self.registry.describe(backend_status)
        available = {row["backend"] for row in capabilities if row["available"]}
        npu_integrated = any(row["backend"] == "NPU" and row["available"] for row in capabilities)

        if operation in self.CPU_ONLY_OPERATIONS:
            if "CPU" not in available:
                return {
                    "status": "unavailable", "operation": operation, "selected_backend": None,
                    "reason": "cpu_required_for_memory_and_control_but_unavailable",
                    "unavailable_backends": sorted({"cpu", "gpu", "npu"} - {item.lower() for item in available}),
                    "placements": {"memory_state": None, "control": None},
                }
            return {
                "status": "available", "operation": operation, "selected_backend": "CPU",
                "reason": "state_and_control_logic_cpu_owner",
                "unavailable_backends": ["npu"] if not npu_integrated else [],
                "placements": {"memory_state": "CPU", "control": "CPU", "numeric_tool": "CPU"},
                "physical_memory_moved": False,
            }

        family = self.OPERATION_FAMILIES.get(operation)
        if family is None:
            raise KeyError(f"unregistered operation: {operation}")
        compatible = self.registry.available_backends(family, backend_status)
        blocked_accelerators = []
        for backend, feature in (("GPU", "compute.gpu.execute"), ("NPU", "compute.npu.execute")):
            if backend in compatible and self.freeze_policy.is_frozen(feature):
                compatible.remove(backend)
                blocked_accelerators.append(backend)
        unavailable = sorted({"cpu", "gpu", "npu"} - {item.lower() for item in compatible})
        if not compatible:
            return {
                "status": "unavailable", "operation": operation, "selected_backend": None,
                "reason": ("all_compatible_accelerators_frozen" if blocked_accelerators
                            else "no_integrated_executor_for_operation"),
                "unavailable_backends": unavailable,
                "blocked_by_feature_freeze": blocked_accelerators,
                "placements": {"memory_state": "CPU" if "CPU" in available else None, "operation": None},
            }

        architecture = facts.get("architecture")
        runtime_version = facts.get("runtime_version")
        if operation in {"model_inference", "text_generation"} and architecture == "qwen35":
            # Gated DeltaNet execution is not inferred from a generic Vulkan GRU probe.
            compatible = ["CPU"] if "CPU" in compatible else []
            unavailable = sorted(set(unavailable + ["gpu"]))
            if not compatible:
                return {
                    "status": "unavailable", "operation": operation, "selected_backend": None,
                    "reason": "qwen35_recurrent_gpu_kernel_not_verified",
                    "runtime_version": runtime_version,
                    "unavailable_backends": unavailable,
                    "placements": {"memory_state": None, "operation": None},
                }
            return {
                "status": "available", "operation": operation, "selected_backend": "CPU",
                "reason": "qwen35_gated_delta_net_route_requires_model_specific_kernel_evidence",
                "runtime_version": runtime_version,
                "unavailable_backends": unavailable,
                "placements": {"memory_state": "CPU", "operation": "CPU", "full_attention_state": "runtime_managed"},
                "physical_memory_moved": False,
            }

        selected = self.router.choose(family, compatible, profile_id=str(facts.get("profile_id", "")))
        return {
            "status": "available", "operation": operation, "selected_backend": selected,
            "reason": "measured_runtime_policy" if self.router.eligible_measured(family, compatible, str(facts.get("profile_id", ""))) else "explore_unmeasured_supported_backend",
            "unavailable_backends": unavailable,
            "blocked_by_feature_freeze": blocked_accelerators,
            "placements": {"memory_state": "CPU", "operation": selected, "result_merge": "CPU"},
            "physical_memory_moved": False,
        }
