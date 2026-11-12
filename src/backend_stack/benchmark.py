"""Interleaved benchmark harness for parity-qualified backend measurements."""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .router import RouteMeasurement, _default_equivalent


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def benchmark_executors(
    executors: Mapping[str, Callable[[Any], Any]],
    payloads: Sequence[Any],
    *,
    reference_executor: Callable[[Any], Any],
    workload_fingerprint: str,
    repeats: int = 25,
    warmups: int = 3,
    equivalent: Callable[[Any, Any], bool] | None = None,
) -> dict[str, Any]:
    """Benchmark identical inputs in a rotated order and qualify only full parity.

    Timing includes the adapter call boundary and any copies it performs. Device
    transfers should therefore remain included unless a separate kernel-only
    adapter is supplied and fingerprinted as a different workload.
    """
    if not executors:
        raise ValueError("at least one executor is required")
    if not payloads:
        raise ValueError("at least one payload is required")
    if not isinstance(workload_fingerprint, str) or not workload_fingerprint:
        raise ValueError("workload_fingerprint must be non-empty")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 3:
        raise ValueError("repeats must be an integer >= 3")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be an integer >= 0")
    if any(not callable(executor) for executor in executors.values()):
        raise TypeError("every executor must be callable")

    compare = equivalent or _default_equivalent
    names = sorted(executors)
    errors: dict[str, list[str]] = {name: [] for name in names}
    latencies: dict[str, list[float]] = {name: [] for name in names}
    parity: dict[str, list[bool]] = {name: [] for name in names}

    for name in names:
        for index in range(warmups):
            try:
                executors[name](payloads[index % len(payloads)])
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                errors[name].append(f"warmup:{type(exc).__name__}:{str(exc)[:200]}")
                break

    for trial in range(repeats):
        payload = payloads[trial % len(payloads)]
        try:
            reference_output = reference_executor(payload)
        except Exception as exc:
            raise RuntimeError(
                f"trusted reference failed on trial {trial}: {type(exc).__name__}: {exc}"
            ) from exc

        rotation = trial % len(names)
        order = names[rotation:] + names[:rotation]
        for name in order:
            if errors[name]:
                continue
            started = time.perf_counter_ns()
            try:
                output = executors[name](payload)
                elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                matches = bool(compare(output, reference_output))
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                errors[name].append(f"trial:{type(exc).__name__}:{str(exc)[:200]}")
                continue
            latencies[name].append(elapsed_ms)
            parity[name].append(matches)

    results: dict[str, dict[str, Any]] = {}
    measurements: list[RouteMeasurement] = []
    for name in names:
        samples = latencies[name]
        matches = parity[name]
        success_rate = sum(matches) / repeats
        all_trials_completed = len(samples) == repeats and len(matches) == repeats
        qualified = all_trials_completed and all(matches) and not errors[name]
        report = {
            "sample_count": len(samples),
            "attempt_count": repeats,
            "p50_ms": _percentile(samples, 0.50) if samples else None,
            "p95_ms": _percentile(samples, 0.95) if samples else None,
            "p99_ms": _percentile(samples, 0.99) if samples else None,
            "mean_ms": statistics.fmean(samples) if samples else None,
            "throughput_items_per_second": (
                (len(payloads[0][0]) if isinstance(payloads[0], tuple)
                 and payloads[0] and hasattr(payloads[0][0], "__len__") else 1)
                * 1000.0 / statistics.median(samples)
            ) if samples and statistics.median(samples) > 0 else None,
            "correctness_rate": success_rate,
            "qualified": qualified,
            "errors": errors[name],
        }
        results[name] = report
        if qualified:
            measurements.append(RouteMeasurement(
                backend_id=name,
                workload_fingerprint=workload_fingerprint,
                p50_ms=float(report["p50_ms"]),
                p95_ms=float(report["p95_ms"]),
                success_rate=success_rate,
                qualified=True,
            ))

    return {
        "workload_fingerprint": workload_fingerprint,
        "schedule": "warmup_then_interleaved_round_robin",
        "repeats": repeats,
        "warmups": warmups,
        "results": results,
        "qualified_measurements": [
            {
                "backend_id": item.backend_id,
                "workload_fingerprint": item.workload_fingerprint,
                "p50_ms": item.p50_ms,
                "p95_ms": item.p95_ms,
                "success_rate": item.success_rate,
                "qualified": item.qualified,
            }
            for item in measurements
        ],
        "measurement_note": (
            "Latency covers the supplied adapter boundary. It does not represent "
            "kernel-only latency unless the supplied executor excludes transfers."
        ),
    }
