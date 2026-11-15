"""Independent CPU core-capacity and affinity-spread policy."""
from __future__ import annotations

import math
import os
from collections.abc import Iterable
from typing import Any


def _ratio(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or not 0.0 < result <= 1.0:
        raise ValueError(f"{name} must be within (0, 1]")
    return result


def _normalize_cpus(values: Iterable[int]) -> tuple[int, ...]:
    cpus = tuple(sorted(set(values)))
    if not cpus:
        raise ValueError("allowed_cpus must contain at least one CPU")
    if any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus):
        raise ValueError("allowed_cpus must contain non-negative integer CPU IDs")
    return cpus


def _spread(cpus: tuple[int, ...], count: int) -> tuple[int, ...]:
    if count >= len(cpus):
        return cpus
    if count == 1:
        return (cpus[len(cpus) // 2],)
    indices = {
        round(index * (len(cpus) - 1) / (count - 1))
        for index in range(count)
    }
    return tuple(cpus[index] for index in sorted(indices))


def plan_cpu_core_policy(
    *,
    allowed_cpus: Iterable[int] | None = None,
    allocation_ratio: float = 1.0,
    distribution_ratio: float = 1.0,
    max_worker_slots: int | None = None,
) -> dict[str, Any]:
    """Plan active core-equivalent slots separately from the affinity spread.

    Ratios are relative to the CPUs currently allowed to this process. For
    example, allocation_ratio=0.25 and distribution_ratio=0.75 on four
    allowed CPUs means one active CPU slot whose worker thread may migrate
    across three evenly-spread CPUs. Affinity spreads placement; it does not
    impose an OS CPU-time quota.
    """
    allocation = _ratio(allocation_ratio, "allocation_ratio")
    distribution = _ratio(distribution_ratio, "distribution_ratio")
    if allowed_cpus is None:
        try:
            allowed = _normalize_cpus(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            allowed = tuple(range(max(1, os.cpu_count() or 1)))
    else:
        allowed = _normalize_cpus(allowed_cpus)
    if max_worker_slots is None:
        slot_limit = len(allowed)
    elif isinstance(max_worker_slots, bool) or not isinstance(max_worker_slots, int) or max_worker_slots < 1:
        raise ValueError("max_worker_slots must be a positive integer")
    else:
        slot_limit = max_worker_slots

    allocation_core_equivalents = len(allowed) * allocation
    active_slots = min(
        slot_limit,
        max(1, math.floor(allocation_core_equivalents + 1e-9)),
    )
    distribution_cores = min(
        len(allowed),
        max(1, math.ceil(len(allowed) * distribution - 1e-9)),
    )
    distribution_cpus = _spread(allowed, distribution_cores)
    return {
        "allowed_cpus": allowed,
        "allocation_ratio": allocation,
        "distribution_ratio": distribution,
        "allocation_core_equivalents": round(allocation_core_equivalents, 6),
        "active_slots": active_slots,
        "distribution_cores": distribution_cores,
        "distribution_cpus": distribution_cpus,
        "effective_distribution_ratio": round(distribution_cores / len(allowed), 6),
        "enforcement": "cooperative_admission_plus_thread_affinity_no_os_cpu_quota",
    }


__all__ = ["plan_cpu_core_policy"]
