"""Apply resource telemetry to cooperative inference admission and core placement."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any

from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy
from src.foundations.execution.cpu_thread_budget import (
    CPUThreadBudget,
    get_cpu_thread_budget,
)
from src.foundations.execution.resource_governor import ResourceGovernor
from src.foundations.execution.resource_pressure import read_resource_pressure


def _android_thermal_scale(snapshot: Mapping[str, Any]) -> float:
    telemetry = snapshot.get("android_thermal")
    if not isinstance(telemetry, Mapping):
        return 1.0
    scale = 1.0
    status = telemetry.get("thermal_status")
    if isinstance(status, int) and not isinstance(status, bool):
        if status >= 6:
            scale = min(scale, 0.1)
        elif status >= 4:
            scale = min(scale, 0.2)
        elif status >= 3:
            scale = min(scale, 0.35)
        elif status == 2:
            scale = min(scale, 0.55)
        elif status == 1:
            scale = min(scale, 0.8)
    headroom = telemetry.get("thermal_headroom_30s")
    if isinstance(headroom, (int, float)) and not isinstance(headroom, bool) and math.isfinite(float(headroom)):
        if headroom >= 1.0:
            scale = min(scale, 0.25)
        elif headroom >= 0.95:
            scale = min(scale, 0.5)
        elif headroom >= 0.85:
            scale = min(scale, 0.75)
        elif headroom >= 0.7:
            scale = min(scale, 0.9)
    return scale



class ResourceAwareExecutionController:
    """Adapt cooperative slot count and CPU affinity from live resource telemetry.

    Allocation ratio controls concurrent core-equivalent slots. Distribution
    ratio independently controls the set of CPUs those slots may run on. This
    is cooperative admission plus affinity, not an OS CPU-time quota.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_worker_slots: int,
        core_allocation_ratio: float = 1.0,
        core_distribution_ratio: float = 1.0,
        budget: CPUThreadBudget | None = None,
        governor: ResourceGovernor | None = None,
        snapshot_reader: Callable[[str | Path], Mapping[str, Any]] = read_resource_pressure,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_worker_slots, bool) or not isinstance(max_worker_slots, int) or not 1 <= max_worker_slots <= 256:
            raise ValueError("max_worker_slots must be an integer in [1, 256]")
        for name, value in (("core_allocation_ratio", core_allocation_ratio),
                            ("core_distribution_ratio", core_distribution_ratio)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be within (0, 1]")
        self.root = Path(root)
        self.max_worker_slots = max_worker_slots
        self.core_allocation_ratio = float(core_allocation_ratio)
        self.core_distribution_ratio = float(core_distribution_ratio)
        self.budget = budget or get_cpu_thread_budget()
        self.governor = governor or ResourceGovernor()
        self.snapshot_reader = snapshot_reader
        self.clock = clock
        self.last_result: dict[str, Any] | None = None
        self.last_error: str | None = None
        self._sample_lock = Lock()

    def _sample_and_apply(self) -> dict[str, Any]:
        with self._sample_lock:
            try:
                snapshot = self.snapshot_reader(self.root)
                result = self.governor.update_from_snapshot(
                    snapshot, now=self.clock(),
                    cpu_thread_limit=self.max_worker_slots,
                )
                android_scale = _android_thermal_scale(snapshot)
                telemetry_available = bool(
                    result["observed_backends"] or result["temperatures_c"]
                    or snapshot.get("android_thermal")
                )
                if telemetry_available:
                    effective_allocation = min(
                        1.0,
                        self.core_allocation_ratio * float(result["worker_scale"]) * android_scale,
                    )
                    policy = plan_cpu_core_policy(
                        allocation_ratio=effective_allocation,
                        distribution_ratio=self.core_distribution_ratio,
                        max_worker_slots=self.max_worker_slots,
                    )
                    self.budget.set_admission_limit(policy["active_slots"])
                    self.budget.set_affinity_cpus(policy["distribution_cpus"])
                    result.update({
                        "recommended_worker_slots": policy["active_slots"],
                        "recommended_cpu_core_equivalents": policy["allocation_core_equivalents"],
                        "recommended_cpu_allocation_ratio": policy["allocation_ratio"],
                        "recommended_cpu_distribution_ratio": policy["distribution_ratio"],
                        "recommended_cpu_distribution_cores": policy["distribution_cores"],
                        "android_thermal_scale": android_scale,
                        "android_thermal_status": (
                            snapshot.get("android_thermal", {}).get("thermal_status")
                            if isinstance(snapshot.get("android_thermal"), Mapping) else None
                        ),
                        "android_thermal_headroom_30s": (
                            snapshot.get("android_thermal", {}).get("thermal_headroom_30s")
                            if isinstance(snapshot.get("android_thermal"), Mapping) else None
                        ),
                        "recommended_cpu_affinity": list(policy["distribution_cpus"]),
                        "cpu_core_policy_enforcement": policy["enforcement"],
                        "affinity_applied": self.budget.affinity_cpus == policy["distribution_cpus"],
                        "admission_limit_applied": True,
                    })
                else:
                    result["recommended_worker_slots"] = self.budget.max_threads
                    result["recommended_cpu_affinity"] = (
                        list(self.budget.affinity_cpus) if self.budget.affinity_cpus else None
                    )
                    result["admission_limit_applied"] = False
                    result["telemetry_status"] = "no_usable_resource_signals"
                self.last_error = None
                self.last_result = result
                return dict(result)
            except Exception as exc:  # noqa: BLE001 -- telemetry failure must not break inference.
                self.last_error = f"{type(exc).__name__}: {exc}"[:500]
                result = {
                    "telemetry_status": "sampling_error",
                    "telemetry_error": self.last_error,
                    "admission_limit_applied": False,
                    "recommended_worker_slots": self.budget.max_threads,
                    "recommended_cpu_affinity": (
                        list(self.budget.affinity_cpus) if self.budget.affinity_cpus else None
                    ),
                    "unknown_backends": ["cpu", "gpu", "npu"],
                }
                self.last_result = result
                return dict(result)

    @contextmanager
    def execution_slot(self) -> Iterator[dict[str, Any]]:
        """Sample once per request, update admission, then hold one cooperative slot."""
        result = self._sample_and_apply()
        with self.budget.slot():
            yield result

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "max_worker_slots": self.max_worker_slots,
            "current_admission_limit": self.budget.max_threads,
            "active_slots": self.budget.active_slots,
            "core_allocation_ratio": self.core_allocation_ratio,
            "core_distribution_ratio": self.core_distribution_ratio,
            "current_affinity_cpus": self.budget.affinity_cpus,
            "affinity_error": self.budget.last_affinity_error,
            "scope": "cooperating_worker_sections_in_this_provider_process",
            "os_cpu_quota": False,
            "native_threadpool_limit_dynamic": False,
            "telemetry_status": (
                self.last_result.get("telemetry_status", "available")
                if self.last_result else "not_sampled"
            ),
            "last_error": self.last_error,
            "last_result": dict(self.last_result) if self.last_result else None,
        }


__all__ = ["ResourceAwareExecutionController"]
