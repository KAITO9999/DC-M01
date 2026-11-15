"""Shared adaptive resource policy for DC-M01 training processes."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy
from src.foundations.execution.resource_pressure import read_resource_pressure


class TrainingSafetyStop(RuntimeError):
    pass


def _process_thread_ids() -> list[int]:
    task_root = Path("/proc/self/task")
    try:
        return [int(entry.name) for entry in task_root.iterdir() if entry.name.isdigit()]
    except OSError:
        return [os.getpid()]


def set_process_thread_affinity(cpus: tuple[int, ...]) -> tuple[int, str | None]:
    if not hasattr(os, "sched_setaffinity"):
        return 0, "sched_setaffinity is unavailable"
    applied = 0
    try:
        for thread_id in _process_thread_ids():
            os.sched_setaffinity(thread_id, set(cpus))
            applied += 1
    except OSError as exc:
        return applied, f"{type(exc).__name__}: {exc}"[:256]
    return applied, None


def restore_process_thread_affinity(cpus: tuple[int, ...] | None) -> bool | None:
    if cpus is None:
        return None
    if not hasattr(os, "sched_setaffinity"):
        return False
    restored = True
    for thread_id in _process_thread_ids():
        try:
            os.sched_setaffinity(thread_id, set(cpus))
        except OSError:
            restored = False
    return restored


def resource_guard(*, base_cpu_threads: int = 2, snapshot_reader=read_resource_pressure) -> dict[str, Any]:
    snapshot = snapshot_reader()
    temperatures = snapshot.get("temperature_by_domain_c", {})
    battery = temperatures.get("battery")
    cpu = temperatures.get("cpu")
    pressure = snapshot.get("pressure_level")
    free = snapshot.get("storage_free_bytes")
    if pressure == "critical":
        raise TrainingSafetyStop("resource pressure became critical")
    if isinstance(free, int) and free < 4 * 1024**3:
        raise TrainingSafetyStop(f"storage free space fell below 4 GiB: {free}")

    # Battery temperature is a progressive workload signal, not a stop gate.
    # Preserve the training batch/optimizer contract while reducing CPU
    # parallelism and inserting short cooling intervals as heat accumulates.
    thermal_scale = 1.0
    thermal_policy_flags: list[str] = []
    device = temperatures.get("device")
    if device is not None:
        if device >= 55.0:
            device_scale = 0.1
        elif device >= 52.0:
            device_scale = 0.2
        elif device >= 48.0:
            device_scale = 0.4
        elif device >= 45.0:
            device_scale = 0.7
        elif device >= 42.0:
            device_scale = 0.9
        else:
            device_scale = 1.0
        thermal_scale = min(thermal_scale, device_scale)
    if battery is not None:
        if battery >= 42.0:
            battery_scale = 0.25
        elif battery >= 41.0:
            battery_scale = 0.4
        elif battery >= 40.0:
            battery_scale = 0.55
        elif battery >= 39.0:
            battery_scale = 0.7
        elif battery >= 38.0:
            battery_scale = 0.85
        else:
            battery_scale = 1.0
        thermal_scale = min(thermal_scale, battery_scale)
    if cpu is not None:
        if cpu >= 90.0:
            cpu_scale = 0.25
        elif cpu >= 85.0:
            cpu_scale = 0.4
        elif cpu >= 80.0:
            cpu_scale = 0.55
        elif cpu >= 75.0:
            cpu_scale = 0.7
        elif cpu >= 70.0:
            cpu_scale = 0.85
        else:
            cpu_scale = 1.0
        thermal_scale = min(thermal_scale, cpu_scale)
    android_thermal = snapshot.get("android_thermal")
    android_thermal_error = snapshot.get("android_thermal_error")
    if not isinstance(android_thermal, dict):
        # Missing Android thermal telemetry is not evidence of a cool device.
        # Keep training available, but cap admission until the sidecar recovers.
        thermal_scale = min(thermal_scale, 0.75)
        thermal_policy_flags.append("telemetry_degraded")
    if isinstance(android_thermal, dict):
        status = android_thermal.get("thermal_status")
        if isinstance(status, int) and not isinstance(status, bool):
            if status >= 6:
                raise TrainingSafetyStop("Android thermal status indicates shutdown")
            elif status >= 4:
                thermal_scale = min(thermal_scale, 0.2)
            elif status >= 3:
                thermal_scale = min(thermal_scale, 0.35)
            elif status == 2:
                thermal_scale = min(thermal_scale, 0.55)
            elif status == 1:
                thermal_scale = min(thermal_scale, 0.8)
        headroom = android_thermal.get("thermal_headroom_30s")
        if isinstance(headroom, (int, float)) and not isinstance(headroom, bool) and math.isfinite(float(headroom)):
            if headroom >= 1.0:
                thermal_scale = min(thermal_scale, 0.25)
            elif headroom >= 0.95:
                thermal_scale = min(thermal_scale, 0.5)
            elif headroom >= 0.85:
                thermal_scale = min(thermal_scale, 0.75)
            elif headroom >= 0.7:
                thermal_scale = min(thermal_scale, 0.9)
    recommended_threads = max(1, min(base_cpu_threads, math.floor(base_cpu_threads * thermal_scale)))
    cooldown_delay = 0.0
    if battery is not None and battery >= 38.0:
        cooldown_delay = min(1.0, 0.15 * (battery - 37.0))
    if cpu is not None and cpu >= 75.0:
        cooldown_delay = max(cooldown_delay, min(0.75, 0.05 * (cpu - 70.0)))
    if isinstance(android_thermal, dict):
        status = android_thermal.get("thermal_status")
        if isinstance(status, int) and not isinstance(status, bool) and status >= 2:
            cooldown_delay = max(cooldown_delay, min(1.0, 0.25 * (status - 1)))
    elif android_thermal_error or android_thermal is None:
        cooldown_delay = max(cooldown_delay, 0.25)
    return {
        "pressure_level": pressure,
        "ram_available_bytes": snapshot.get("ram_available_bytes"),
        "storage_free_bytes": free,
        "temperature_by_domain_c": temperatures,
        "battery_temperature_c": battery,
        "cpu_temperature_c": cpu,
        "android_thermal": android_thermal,
        "device_sensor_temperature_c": device,
        "device_sensor_semantics": "generic_device_thermal_zone_not_verified_as_exterior_temperature",
        "exterior_temperature_c": None,
        "exterior_temperature_verified": False,
        "android_thermal_error": android_thermal_error,
        "thermal_policy_flags": thermal_policy_flags,
        "recommended_cpu_threads": recommended_threads,
        "thermal_throttle_scale": round(thermal_scale, 4),
        "cooldown_delay_s": round(cooldown_delay, 3),
        "thermal_policy": "progressive_battery_device_cpu_and_android_thermal_throttle_no_battery_40c_stop",
    }


def apply_training_load_policy(
    policy: dict[str, Any],
    base_cpu_threads: int,
    *,
    base_core_policy: dict[str, Any] | None = None,
    affinity_setter=None,
    thread_setter=None,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    affinity_setter = affinity_setter or set_process_thread_affinity
    thread_setter = thread_setter or torch.set_num_threads
    if base_core_policy is not None:
        throttle = policy.get("thermal_throttle_scale", 1.0)
        if isinstance(throttle, bool) or not isinstance(throttle, (int, float)) or not math.isfinite(float(throttle)):
            throttle = 1.0
        throttle = min(1.0, max(0.1, float(throttle)))
        dynamic_core_policy = plan_cpu_core_policy(
            allowed_cpus=base_core_policy["allowed_cpus"],
            allocation_ratio=float(base_core_policy["allocation_ratio"]) * throttle,
            distribution_ratio=float(base_core_policy["distribution_ratio"]),
            max_worker_slots=base_cpu_threads,
        )
        affinity_applied_threads, affinity_error = affinity_setter(
            tuple(dynamic_core_policy["distribution_cpus"]),
        )
        effective_threads = min(base_cpu_threads, int(dynamic_core_policy["active_slots"]))
        thread_setter(max(1, effective_threads))
        applied = {
            "active_slots": effective_threads,
            "effective_allocation_ratio": dynamic_core_policy["allocation_ratio"],
            "distribution_ratio": dynamic_core_policy["distribution_ratio"],
            "distribution_cpus": list(dynamic_core_policy["distribution_cpus"]),
            "affinity_applied_threads": affinity_applied_threads,
            "affinity_error": affinity_error,
        }
    else:
        recommended = policy.get("recommended_cpu_threads", base_cpu_threads)
        if isinstance(recommended, int) and not isinstance(recommended, bool):
            effective_threads = max(1, min(base_cpu_threads, recommended))
            thread_setter(effective_threads)
            applied["active_slots"] = effective_threads
    delay = policy.get("cooldown_delay_s", 0.0)
    if (
        isinstance(delay, (int, float))
        and not isinstance(delay, bool)
        and math.isfinite(float(delay))
        and delay > 0
    ):
        sleep_fn(min(1.0, max(0.0, float(delay))))
    applied["cooldown_delay_s"] = min(1.0, max(0.0, float(delay))) if isinstance(delay, (int, float)) and not isinstance(delay, bool) and math.isfinite(float(delay)) else 0.0
    return applied

__all__ = [
    "TrainingSafetyStop",
    "apply_training_load_policy",
    "resource_guard",
    "restore_process_thread_affinity",
    "set_process_thread_affinity",
]
