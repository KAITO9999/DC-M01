"""Comparable CPU-side benchmarks for effective-neuron execution policies."""
from __future__ import annotations

import hashlib
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.foundations.compute.effective_neuron_runtime import EffectiveNeuronRuntime


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {
            "sample_count": 0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
        }
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "sample_count": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[p95_index],
        "min_ms": ordered[0],
    }


def _system_cpu_ticks() -> tuple[int, int] | None:
    try:
        line = Path("/proc/stat").read_text(encoding="ascii").splitlines()[0]
        fields = line.split()
        if not fields or fields[0] != "cpu":
            return None
        values = [int(value) for value in fields[1:]]
        if len(values) < 4:
            return None
        total = sum(values)
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return total, idle
    except (OSError, ValueError, IndexError):
        return None


def _system_cpu_busy_percent(
    before: tuple[int, int] | None,
    after: tuple[int, int] | None,
) -> float | None:
    if before is None or after is None:
        return None
    total_delta = after[0] - before[0]
    idle_delta = after[1] - before[1]
    if total_delta <= 0:
        return None
    return max(0.0, min(100.0, 100.0 * (total_delta - idle_delta) / total_delta))


def _workload_fingerprint(
    runtime: EffectiveNeuronRuntime,
    inputs: Mapping[int, float],
    max_steps: int,
) -> str:
    digest = hashlib.sha256()
    for array in (
        runtime.edge_offsets,
        runtime.edge_targets,
        runtime.edge_weights,
        runtime.bias_array,
        runtime.threshold_array,
    ):
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    digest.update(
        repr(sorted((int(key), float(value)) for key, value in inputs.items())).encode("utf-8")
    )
    digest.update(str(max_steps).encode("ascii"))
    return digest.hexdigest()


def benchmark_effective_neurons(
    runtime: EffectiveNeuronRuntime,
    inputs: Mapping[int, float],
    *,
    modes: Sequence[str] = ("event", "dense", "auto"),
    max_steps: int = 32,
    warmup: int = 2,
    repeats: int = 7,
) -> dict[str, Any]:
    """Compare schedulers with interleaved repeats on the same host-resident graph."""
    if not isinstance(runtime, EffectiveNeuronRuntime):
        raise TypeError("runtime must be EffectiveNeuronRuntime")
    if not isinstance(inputs, Mapping):
        raise TypeError("inputs must map neuron IDs to activation values")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be an integer >= 0")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be an integer >= 1")
    selected_modes = tuple(modes)
    if not selected_modes or len(set(selected_modes)) != len(selected_modes):
        raise ValueError("modes must be a non-empty sequence of unique scheduler names")
    if any(mode not in {"event", "dense", "auto"} for mode in selected_modes):
        raise ValueError("modes may contain event, dense, or auto only")

    fingerprint = _workload_fingerprint(runtime, inputs, max_steps)
    wall_samples: dict[str, list[float]] = {mode: [] for mode in selected_modes}
    cpu_samples: dict[str, list[float]] = {mode: [] for mode in selected_modes}
    reset_wall_samples: dict[str, list[float]] = {mode: [] for mode in selected_modes}
    reset_cpu_samples: dict[str, list[float]] = {mode: [] for mode in selected_modes}
    total_wall_samples: dict[str, list[float]] = {mode: [] for mode in selected_modes}
    total_cpu_samples: dict[str, list[float]] = {mode: [] for mode in selected_modes}
    reports: dict[str, list[dict[str, Any]]] = {mode: [] for mode in selected_modes}
    final_states: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    sample_orders: list[list[str]] = []

    for _ in range(warmup):
        for mode in selected_modes:
            runtime.run(inputs, max_steps=max_steps, scheduler=mode, reset_state=True)

    system_cpu_before = _system_cpu_ticks()
    for sample_index in range(repeats):
        rotation = sample_index % len(selected_modes)
        order = selected_modes[rotation:] + selected_modes[:rotation]
        sample_orders.append(list(order))
        for mode in order:
            total_wall_started = time.perf_counter_ns()
            total_cpu_started = time.process_time_ns()
            reset_wall_started = time.perf_counter_ns()
            reset_cpu_started = time.process_time_ns()
            runtime.reset_state()
            reset_cpu_elapsed = time.process_time_ns() - reset_cpu_started
            reset_wall_elapsed = time.perf_counter_ns() - reset_wall_started
            wall_started = time.perf_counter_ns()
            cpu_started = time.process_time_ns()
            report = runtime.run(inputs, max_steps=max_steps, scheduler=mode, reset_state=False)
            cpu_elapsed = time.process_time_ns() - cpu_started
            wall_elapsed = time.perf_counter_ns() - wall_started
            total_cpu_elapsed = time.process_time_ns() - total_cpu_started
            total_wall_elapsed = time.perf_counter_ns() - total_wall_started

            wall_samples[mode].append(wall_elapsed / 1_000_000.0)
            cpu_samples[mode].append(cpu_elapsed / 1_000_000.0)
            reset_wall_samples[mode].append(reset_wall_elapsed / 1_000_000.0)
            reset_cpu_samples[mode].append(reset_cpu_elapsed / 1_000_000.0)
            total_wall_samples[mode].append(total_wall_elapsed / 1_000_000.0)
            total_cpu_samples[mode].append(total_cpu_elapsed / 1_000_000.0)
            reports[mode].append(report)
            final_states[mode] = (runtime.activations(), runtime.potentials(), runtime.states())

    measurements: dict[str, dict[str, Any]] = {}
    for mode in selected_modes:
        mode_reports = reports[mode]
        median_wall = statistics.median(wall_samples[mode])
        median_cpu = statistics.median(cpu_samples[mode])
        active_histories = [value for row in mode_reports for value in row["active_history"]]
        measurements[mode] = {
            "wall_latency": _summary(wall_samples[mode]),
            "process_cpu_time": _summary(cpu_samples[mode]),
            "state_reset_wall_latency": _summary(reset_wall_samples[mode]),
            "state_reset_process_cpu_time": _summary(reset_cpu_samples[mode]),
            "wall_latency_including_reset": _summary(total_wall_samples[mode]),
            "process_cpu_time_including_reset": _summary(total_cpu_samples[mode]),
            "process_cpu_core_equivalent_percent": (
                100.0 * median_cpu / median_wall if median_wall > 0 else None
            ),
            "system_cpu_busy_percent_per_mode": None,
            "system_cpu_busy_scope": "per-mode system CPU cannot be isolated from aggregate kernel counters",
            "active_neurons_after_run": mode_reports[-1]["pending_neuron_count"],
            "active_density_after_run": mode_reports[-1]["active_density"],
            "mean_frontier_size": statistics.fmean(active_histories) if active_histories else 0.0,
            "max_frontier_density": (
                max(active_histories) / runtime.neuron_count if active_histories else 0.0
            ),
            "mean_edge_visits": statistics.fmean(row["total_edge_visits"] for row in mode_reports),
            "mean_neuron_scans": statistics.fmean(row["total_neuron_scans"] for row in mode_reports),
            "mean_full_state_scans": statistics.fmean(row["full_state_scans"] for row in mode_reports),
            "mean_activated_neurons": statistics.fmean(
                row["total_activated_neurons"] for row in mode_reports
            ),
            "scheduler_counts_last_run": mode_reports[-1]["scheduler_counts"],
            "resident_array_bytes": runtime.resident_bytes,
            "memory_owner": runtime.MEMORY_OWNER,
            "accelerator_dispatch_verified": False,
            "status": "measured_cpu_resident_runtime",
        }

    system_cpu_after = _system_cpu_ticks()
    system_cpu_overall = _system_cpu_busy_percent(system_cpu_before, system_cpu_after)
    reference_mode = "dense" if "dense" in final_states else selected_modes[0]
    reference = final_states[reference_mode]
    parity: dict[str, bool] = {}
    for mode, state in final_states.items():
        parity[mode] = (
            np.allclose(state[0], reference[0], rtol=1e-6, atol=1e-7)
            and np.allclose(state[1], reference[1], rtol=1e-6, atol=1e-7)
            and np.array_equal(state[2], reference[2])
        )
        measurements[mode]["correctness"] = "pass" if parity[mode] else "fail"

    return {
        "schema_version": 1,
        "status": "measured" if all(parity.values()) else "parity_failed",
        "workload_fingerprint": fingerprint,
        "neuron_count": runtime.neuron_count,
        "edge_count": int(runtime.edge_targets.size),
        "input_active_count": len(inputs),
        "input_density": len(inputs) / runtime.neuron_count,
        "max_steps": max_steps,
        "warmup": warmup,
        "repeats": repeats,
        "sample_orders": sample_orders,
        "system_cpu_busy_percent_overall": system_cpu_overall,
        "system_cpu_busy_scope": (
            "system-wide /proc/stat over the complete interleaved benchmark window; "
            "includes unrelated background workload"
        ),
        "reference_mode": reference_mode,
        "parity": parity,
        "results": measurements,
        "measurement_scope": (
            "host-process CPU runtime; per-scheduler latency excludes a separately measured "
            "state reset; total latency includes reset; no GPU/NPU dispatch was attempted"
        ),
    }


__all__ = ["benchmark_effective_neurons"]
