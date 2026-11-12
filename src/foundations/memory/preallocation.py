"""Conservative Linux/Android memory observation and opt-in preallocation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

MIB = 1024 * 1024
GIB = 1024 * MIB


@dataclass(frozen=True)
class MemoryObservation:
    free_bytes: int | None
    reclaimable_bytes: int | None
    available_bytes: int | None
    source: str
    status: str
    cached_bytes: int | None = None
    shmem_bytes: int | None = None
    sreclaimable_bytes: int | None = None
    swap_free_bytes: int | None = None
    swap_total_bytes: int | None = None


def observe_linux_memory(meminfo: str | None = None) -> MemoryObservation:
    """Read MemFree separately from reclaimable cache/slab; MemAvailable is an estimate."""
    try:
        text = Path("/proc/meminfo").read_text(encoding="ascii") if meminfo is None else meminfo
        values: dict[str, int] = {}
        for line in text.splitlines():
            name, sep, rest = line.partition(":")
            if not sep:
                continue
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[name] = int(parts[0]) * 1024  # Linux meminfo reports kB.
        free = values.get("MemFree")
        available = values.get("MemAvailable")
        cached = values.get("Cached")
        shmem = values.get("Shmem")
        sreclaimable = values.get("SReclaimable")
        # Approximate file-cache + reclaimable slab, excluding shared memory.
        # MemAvailable remains a separate OS estimate and is used as a hard cap.
        if cached is not None and sreclaimable is not None:
            reclaimable = max(0, cached - (shmem or 0)) + sreclaimable
        elif available is not None and free is not None:
            reclaimable = max(0, available - free)
        else:
            reclaimable = None
        if free is None:
            return MemoryObservation(None, reclaimable, available, "/proc/meminfo", "partial",
                                     cached, shmem, sreclaimable, values.get("SwapFree"), values.get("SwapTotal"))
        return MemoryObservation(free, reclaimable, available, "/proc/meminfo", "ok",
                                 cached, shmem, sreclaimable, values.get("SwapFree"), values.get("SwapTotal"))
    except (OSError, ValueError):
        return MemoryObservation(None, None, None, "/proc/meminfo", "unavailable")


def preallocation_candidate(observation: MemoryObservation, *, unit_bytes: int = 512 * MIB,
                           safety_reserve_bytes: int = 2 * GIB,
                           max_bytes: int = 2 * GIB,
                           free_fraction: float = 0.50,
                           reclaimable_fraction: float = 0.10,
                           minimum_bytes: int = 512 * MIB) -> dict[str, Any]:
    """Size a KV reservation without treating reclaimable cache as free RAM.

    The target is bounded by 50% of MemFree, 10% of the separately estimated
    reclaimable cache/slab, MemAvailable after reserve, and the explicit cap.
    It is rounded down to the configured unit; values below the minimum are zero.
    """
    for value, name in ((unit_bytes, "unit_bytes"),
                        (safety_reserve_bytes, "safety_reserve_bytes"),
                        (max_bytes, "max_bytes"),
                        (minimum_bytes, "minimum_bytes")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
    for value, name in ((free_fraction, "free_fraction"), (reclaimable_fraction, "reclaimable_fraction")):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number")
        if not 0.0 < float(value) <= 1.0:
            raise ValueError(f"{name} must be within (0, 1]")
    if unit_bytes <= 0 or safety_reserve_bytes < 0 or max_bytes < 0 or minimum_bytes < 0:
        raise ValueError("unit and caps must be non-negative; unit must be positive")
    free, reclaimable, available = (observation.free_bytes, observation.reclaimable_bytes,
                                    observation.available_bytes)
    if free is None or reclaimable is None or available is None:
        return {"status": "unavailable", "candidate_bytes": 0,
                "reason": "free_reclaimable_or_available_memory_unknown"}
    limits = {
        "free_fraction_limit_bytes": int(free * float(free_fraction)),
        "reclaimable_fraction_limit_bytes": int(reclaimable * float(reclaimable_fraction)),
        "available_after_reserve_bytes": max(0, available - safety_reserve_bytes),
        "configured_max_bytes": max_bytes,
    }
    safe = max(0, min(limits.values()))
    rounded = (safe // unit_bytes) * unit_bytes
    below_minimum = rounded < minimum_bytes
    candidate = 0 if below_minimum else rounded
    return {"status": "below_minimum" if below_minimum else "candidate",
            "candidate_bytes": candidate, "unrounded_candidate_bytes": safe,
            "free_bytes": free, "reclaimable_bytes": reclaimable,
            "available_bytes": available, "unit_bytes": unit_bytes,
            "free_fraction": float(free_fraction),
            "reclaimable_fraction": float(reclaimable_fraction),
            "minimum_bytes": minimum_bytes, "sizing_limits": limits,
            "safety_reserve_bytes": safety_reserve_bytes,
            "warning": "candidate_only; external model KV allocator must own the actual reservation"}


class PreallocationArena:
    """Explicit byte arena to reserve memory; caller owns lifetime and release."""
    def __init__(self, size_bytes: int) -> None:
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise ValueError("size_bytes must be a non-negative integer")
        self.size_bytes = size_bytes
        self._buffer = bytearray(size_bytes)

    @property
    def buffer(self) -> memoryview:
        return memoryview(self._buffer)

    def release(self) -> None:
        self._buffer.clear()
        self.size_bytes = 0


class StartupPreallocation:
    """Optional startup reservation with conservative sizing and fail-open behavior.

    Disabled by default at the caller. Candidate sizing never allocates; this class
    allocates only when explicitly enabled and records failure instead of aborting AI
    startup. It does not claim exact physical-page residency or replace a model allocator.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        scope: str = "same_process",
        unit_bytes: int = 512 * MIB,
        safety_reserve_bytes: int = 2 * GIB,
        max_bytes: int = 2 * GIB,
        minimum_bytes: int = 512 * MIB,
        free_fraction: float = 0.50,
        reclaimable_fraction: float = 0.10,
        observation: MemoryObservation | None = None,
        observer: Callable[[], MemoryObservation] | None = None,
        allocator: Callable[[int], Any] | None = None,
    ) -> None:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be boolean")
        if scope not in {"same_process", "external_model_process"}:
            raise ValueError("scope must be same_process or external_model_process")
        self.arena: Any | None = None
        self.report: dict[str, Any] = {
            "status": "disabled", "candidate_bytes": 0, "allocated_bytes": 0,
            "allocation_latency_ms": None, "physical_residency": "not_measured",
            "allocation_scope": scope,
        }
        if not enabled:
            return
        try:
            observed = observation if observation is not None else (observer or observe_linux_memory)()
        except Exception as exc:  # noqa: BLE001 -- fail open on an optional startup optimization.
            self.report.update({
                "status": "observation_failed",
                "reason": f"{type(exc).__name__}: {str(exc)[:160]}",
            })
            return
        candidate = preallocation_candidate(
            observed, unit_bytes=unit_bytes,
            safety_reserve_bytes=safety_reserve_bytes, max_bytes=max_bytes,
            minimum_bytes=minimum_bytes, free_fraction=free_fraction,
            reclaimable_fraction=reclaimable_fraction,
        )
        self.report = {
            **candidate,
            "status": (candidate["status"] if candidate["candidate_bytes"] == 0 else "candidate"),
            "allocation_kind": "kv_budget_candidate_not_allocated",
            "allocated_bytes": 0,
            "allocation_latency_ms": None,
            "physical_residency": "not_measured",
            "allocation_scope": scope,
        }
        if candidate["status"] == "unavailable" or candidate["candidate_bytes"] == 0:
            if candidate["status"] == "unavailable":
                self.report["status"] = "unavailable"
            return
        if scope == "external_model_process":
            self.report.update({
                "status": "planned_only",
                "allocated_bytes": 0,
                "allocation_latency_ms": 0.0,
                "reason": "Python runtime cannot allocate inside the external llama.cpp model process",
            })
            return
        started = perf_counter()
        try:
            self.arena = (allocator or PreallocationArena)(candidate["candidate_bytes"])
        except (MemoryError, OSError) as exc:
            self.report.update({
                "status": "allocation_failed", "allocation_error": f"{type(exc).__name__}: {str(exc)[:160]}",
                "allocation_latency_ms": round((perf_counter() - started) * 1000, 4),
            })
            return
        self.report.update({
            "status": "allocated", "allocated_bytes": candidate["candidate_bytes"],
            "allocation_latency_ms": round((perf_counter() - started) * 1000, 4),
            "allocation_backend": "python_bytearray_arena",
        })

    def close(self) -> None:
        if self.arena is not None:
            self.arena.release()
            self.arena = None
            self.report["allocated_bytes"] = 0
            self.report["released"] = True


def storage_preallocation_default() -> int:
    """Initial logical storage-cache reservation target (256 MiB)."""
    return 256 * MIB


__all__ = [
    "MemoryObservation",
    "PreallocationArena",
    "StartupPreallocation",
    "observe_linux_memory",
    "preallocation_candidate",
    "storage_preallocation_default",
]
