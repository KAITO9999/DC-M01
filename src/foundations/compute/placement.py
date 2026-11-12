"""Evidence-driven placement of model and tool operations across compute backends."""
from __future__ import annotations

from typing import Any, Mapping

from src.capability_routing import BackendCapabilityRegistry, BackendRewardRouter
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class ComputePlacementPlanner:
    """Keep state/control on CPU; route accelerators only for supported measured work."""

    CPU_ONLY_OPERATIONS = {
        "memory_logic", "memory_state", "state_observation", "snapshot_sampling",
        "file_tools", "command_validation", "reward_accounting", "control_logic",
    }
    OPERATION_FAMILIES = {
        "model_inference": "model_inference",
        "text_generation": "model_inference",
        "scene_render_2d": "arithmetic_tool",
        "scene_render_3d": "video_analysis",
        "image_generation": "image_analysis",
        "video_analysis": "video_analysis",
        "gif_analysis": "gif_analysis",
        "media_decode": "video_analysis",
    }

    def __init__(self, registry: BackendCapabilityRegistry, router: BackendRewardRouter,
                 freeze_policy: FeatureFreezeController | None = None) -> None:
        self.registry = registry
        self.router = router
        self.freeze_policy = freeze_policy or FeatureFreezeController()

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
