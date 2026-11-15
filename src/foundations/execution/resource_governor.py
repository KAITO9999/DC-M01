"""Thermal-aware aggregate compute policy with hysteresis and bounded rewards."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

_BACKENDS = ("cpu", "gpu", "npu")
_DEVICE_THRESHOLDS = ((40.0, 1.0), (42.0, 0.9), (45.0, 0.7), (48.0, 0.4), (52.0, 0.2), (55.0, 0.1))
_BATTERY_THRESHOLDS = ((40.0, 1.0), (42.0, 0.9), (45.0, 0.65), (48.0, 0.3), (50.0, 0.1))
# The current handset exposes CPU/GPU passive trip points at 105 C and
# modem/SoC auxiliary passive trip points as low as 102 C. These are soft
# admission curves, not hardware limits; retain at least 10-15 C of margin.
_CPU_THRESHOLDS = ((70.0, 1.0), (75.0, 0.9), (80.0, 0.75), (85.0, 0.55), (90.0, 0.3), (95.0, 0.15))
_ACCELERATOR_THRESHOLDS = ((65.0, 1.0), (70.0, 0.9), (75.0, 0.75), (80.0, 0.55), (85.0, 0.3), (90.0, 0.15))
_SOC_OTHER_THRESHOLDS = ((65.0, 1.0), (70.0, 0.9), (75.0, 0.75), (80.0, 0.55), (85.0, 0.3), (90.0, 0.15))


def _finite(value: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ValueError(f"{name} must be within [{minimum}, {maximum}]")
    return result


def aggregate_compute_load(usage: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate normalized backend utilization without treating missing data as zero.

    Mean utilization summarizes the observed compute domains; peak utilization
    remains a separate safety signal so one saturated accelerator is not hidden
    by low utilization on another backend.
    """
    if not isinstance(usage, Mapping):
        raise TypeError("usage must be a mapping")
    unknown_keys = set(usage) - set(_BACKENDS)
    if unknown_keys:
        raise KeyError(f"unknown compute backends: {sorted(unknown_keys)}")
    observed: dict[str, float] = {}
    for backend in _BACKENDS:
        value = usage.get(backend)
        if value is not None:
            observed[backend] = _finite(value, f"usage.{backend}", minimum=0.0, maximum=100.0)
    values = tuple(observed.values())
    return {
        "per_backend_pct": {key: round(value, 3) for key, value in observed.items()},
        "aggregate_load_pct": round(sum(values) / len(values), 3) if values else None,
        "peak_load_pct": round(max(values), 3) if values else None,
        "coverage": round(len(values) / len(_BACKENDS), 6),
        "observed_backends": [key for key in _BACKENDS if key in observed],
        "unknown_backends": [key for key in _BACKENDS if key not in observed],
        "aggregation": "mean_known_domains_plus_independent_peak_guard",
    }


def _scale_for_temperature(value: float, thresholds: tuple[tuple[float, float], ...]) -> float:
    previous_temperature = None
    previous_scale = 1.0
    for upper, scale in thresholds:
        if value <= upper:
            if previous_temperature is None:
                return scale
            fraction = (value - previous_temperature) / (upper - previous_temperature)
            return previous_scale + fraction * (scale - previous_scale)
        previous_temperature = upper
        previous_scale = scale
    return thresholds[-1][1]


class ResourceGovernor:
    """Produce a conservative execution recommendation from trusted host telemetry."""

    def __init__(
        self,
        *,
        high_peak_pct: float = 90.0,
        high_aggregate_pct: float = 80.0,
        recovery_peak_pct: float = 75.0,
        recovery_aggregate_pct: float = 65.0,
        high_grace_seconds: float = 5.0,
        recovery_seconds: float = 8.0,
        max_sample_gap_seconds: float = 15.0,
        ema_alpha: float = 0.35,
    ) -> None:
        for name, value in (("high_peak_pct", high_peak_pct), ("high_aggregate_pct", high_aggregate_pct),
                            ("recovery_peak_pct", recovery_peak_pct), ("recovery_aggregate_pct", recovery_aggregate_pct),
                            ("ema_alpha", ema_alpha)):
            _finite(value, name, minimum=0.0, maximum=100.0 if name != "ema_alpha" else 1.0)
        for name, value in (("high_grace_seconds", high_grace_seconds),
                            ("recovery_seconds", recovery_seconds),
                            ("max_sample_gap_seconds", max_sample_gap_seconds)):
            _finite(value, name, minimum=0.1, maximum=3600.0)
        if recovery_peak_pct >= high_peak_pct or recovery_aggregate_pct >= high_aggregate_pct:
            raise ValueError("recovery thresholds must be lower than high-load thresholds")
        self.high_peak_pct = float(high_peak_pct)
        self.high_aggregate_pct = float(high_aggregate_pct)
        self.recovery_peak_pct = float(recovery_peak_pct)
        self.recovery_aggregate_pct = float(recovery_aggregate_pct)
        self.high_grace_seconds = float(high_grace_seconds)
        self.recovery_seconds = float(recovery_seconds)
        self.max_sample_gap_seconds = float(max_sample_gap_seconds)
        self.ema_alpha = float(ema_alpha)
        self._last_time: float | None = None
        self._ema_load: float | None = None
        self._high_started_at: float | None = None
        self._recovery_started_at: float | None = None

    @staticmethod
    def _temperatures(values: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(values, Mapping):
            raise TypeError("temperatures must be a mapping")
        allowed = {"device", "battery", "cpu", "gpu", "npu", "soc_other"}
        unknown = set(values) - allowed
        if unknown:
            raise KeyError(f"unknown temperature domains: {sorted(unknown)}")
        return {key: _finite(value, f"temperatures.{key}", minimum=-20.0, maximum=150.0)
                for key, value in values.items() if value is not None}

    def update_from_snapshot(
        self,
        snapshot: Mapping[str, Any],
        *,
        now: float,
        cpu_thread_limit: int | None = None,
    ) -> dict[str, Any]:
        """Adapt one `read_resource_pressure` snapshot without inventing missing data."""
        if not isinstance(snapshot, Mapping):
            raise TypeError("snapshot must be a mapping")
        usage = snapshot.get("compute_utilization_pct")
        temperatures = snapshot.get("temperature_by_domain_c", {})
        if not isinstance(usage, Mapping) or not isinstance(temperatures, Mapping):
            raise TypeError("snapshot compute utilization and temperatures must be mappings")
        return self.update(
            usage, temperatures, now=now, cpu_thread_limit=cpu_thread_limit,
        )

    def update(
        self,
        usage: Mapping[str, Any],
        temperatures: Mapping[str, Any],
        *,
        now: float,
        cpu_thread_limit: int | None = None,
    ) -> dict[str, Any]:
        timestamp = _finite(now, "now", minimum=0.0, maximum=1e15)
        if self._last_time is not None and timestamp < self._last_time:
            raise ValueError("now must be monotonic")
        load = aggregate_compute_load(usage)
        thermal = self._temperatures(temperatures)
        aggregate = load["aggregate_load_pct"]
        peak = load["peak_load_pct"]
        if aggregate is not None:
            self._ema_load = aggregate if self._ema_load is None else (
                self.ema_alpha * aggregate + (1.0 - self.ema_alpha) * self._ema_load
            )

        if self._last_time is not None and timestamp - self._last_time > self.max_sample_gap_seconds:
            self._high_started_at = None
            self._recovery_started_at = None
        high = (peak is not None and peak >= self.high_peak_pct) or (
            aggregate is not None and aggregate >= self.high_aggregate_pct
        )
        recovered_load = (peak is not None and aggregate is not None
                          and peak <= self.recovery_peak_pct
                          and aggregate <= self.recovery_aggregate_pct)
        if high:
            if self._high_started_at is None:
                self._high_started_at = timestamp
            self._recovery_started_at = None
        elif recovered_load:
            if self._recovery_started_at is None:
                self._recovery_started_at = timestamp
            elif timestamp - self._recovery_started_at >= self.recovery_seconds:
                self._high_started_at = None
                self._recovery_started_at = None
        else:
            self._recovery_started_at = None

        high_duration = (max(0.0, timestamp - self._high_started_at)
                         if self._high_started_at is not None else 0.0)
        occupancy_penalty = 0.0
        if high_duration > self.high_grace_seconds:
            occupancy_penalty = min(0.5, 0.05 + (high_duration - self.high_grace_seconds) * 0.025)

        thermal_scales: dict[str, float] = {}
        if "device" in thermal:
            thermal_scales["device"] = _scale_for_temperature(thermal["device"], _DEVICE_THRESHOLDS)
        if "soc_other" in thermal:
            thermal_scales["soc_other"] = _scale_for_temperature(thermal["soc_other"], _SOC_OTHER_THRESHOLDS)
        if "battery" in thermal:
            thermal_scales["battery"] = _scale_for_temperature(thermal["battery"], _BATTERY_THRESHOLDS)
        if "cpu" in thermal:
            thermal_scales["cpu"] = _scale_for_temperature(thermal["cpu"], _CPU_THRESHOLDS)
        for backend in ("gpu", "npu"):
            if backend in thermal:
                thermal_scales[backend] = _scale_for_temperature(thermal[backend], _ACCELERATOR_THRESHOLDS)
        thermal_scale = min(thermal_scales.values(), default=1.0)
        shared_scale = min(
            (thermal_scales[key] for key in ("device", "soc_other", "battery") if key in thermal_scales),
            default=1.0,
        )
        backend_scales = {
            # Shared SoC heat reduces accelerator admission, but does not block
            # essential CPU reference work; CPU-local heat/load can still block it.
            "cpu": thermal_scales.get("cpu", 1.0),
            "gpu": min(shared_scale, thermal_scales.get("gpu", 1.0)),
            "npu": min(shared_scale, thermal_scales.get("npu", 1.0)),
        }
        throttled_backends = [
            backend.upper() for backend in _BACKENDS
            if backend_scales[backend] < 0.85
            or (load["per_backend_pct"].get(backend) is not None
                and load["per_backend_pct"][backend] >= 95.0)
        ]
        max_temperature = max((thermal[key] for key in ("device", "battery", "soc_other") if key in thermal), default=None)
        max_sensor_temperature = max(thermal.values(), default=None)
        device_penalty = max(0.0, thermal.get("device", 40.0) - 40.0) * 0.02
        battery_penalty = max(0.0, thermal.get("battery", 40.0) - 40.0) * 0.02
        soc_other_penalty = max(0.0, thermal.get("soc_other", 65.0) - 65.0) * 0.005
        cpu_penalty = max(0.0, thermal.get("cpu", 70.0) - 70.0) * 0.005
        gpu_penalty = max(0.0, thermal.get("gpu", 65.0) - 65.0) * 0.005
        npu_penalty = max(0.0, thermal.get("npu", 65.0) - 65.0) * 0.005
        thermal_penalty = min(0.5, max(
            device_penalty, battery_penalty, soc_other_penalty,
            cpu_penalty, gpu_penalty, npu_penalty,
        ))
        worker_scale = thermal_scale
        if high_duration > self.high_grace_seconds:
            worker_scale = min(worker_scale, max(0.25, 0.75 - (high_duration - self.high_grace_seconds) * 0.025))
        fallback_required = thermal_scale < 0.85 or high_duration > self.high_grace_seconds
        recommended_threads = None
        if cpu_thread_limit is not None:
            if isinstance(cpu_thread_limit, bool) or not isinstance(cpu_thread_limit, int) or cpu_thread_limit < 1:
                raise ValueError("cpu_thread_limit must be a positive integer")
            recommended_threads = max(1, min(cpu_thread_limit, math.floor(cpu_thread_limit * worker_scale)))
        reward_penalty = -(occupancy_penalty + thermal_penalty)
        self._last_time = timestamp
        return {
            **load,
            "smoothed_aggregate_load_pct": None if self._ema_load is None else round(self._ema_load, 3),
            "temperatures_c": {key: round(value, 3) for key, value in thermal.items()},
            "max_temperature_c": None if max_temperature is None else round(max_temperature, 3),
            "max_sensor_temperature_c": None if max_sensor_temperature is None else round(max_sensor_temperature, 3),
            "thermal_scale": round(thermal_scale, 4),
            "backend_scales": {key.upper(): round(value, 4) for key, value in backend_scales.items()},
            "throttled_backends": throttled_backends,
            "worker_scale": round(worker_scale, 4),
            "recommended_cpu_threads": recommended_threads,
            "recommended_worker_slots": recommended_threads,
            "high_occupancy": high,
            "high_occupancy_duration_s": round(high_duration, 3),
            "occupancy_penalty": round(occupancy_penalty, 6),
            "thermal_penalty": round(thermal_penalty, 6),
            "reward_penalty": round(reward_penalty, 6),
            "fallback_required": fallback_required,
            "fallback_reason": ("thermal_budget" if thermal_scale < 0.85 else
                                "sustained_high_occupancy" if high_duration > self.high_grace_seconds else None),
            "policy": "compute_peak_grace_with_trip_margin_thermal_soft_scaling",
        }


__all__ = ["ResourceGovernor", "aggregate_compute_load"]
