"""Penalty model separating logical memory-state transitions from compute execution.

Logical state transitions carry zero optimizer penalty by design. This is not a
physical latency claim: memory traffic remains observable, but is not charged as
a cognitive transition penalty. CPU/Vulkan/OpenCL execution is penalized using
measured latency relative to the fastest observed backend and its current load.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


class StateTransitionCostModel:
    """Deterministic first-pass compute penalty model based on live measurements."""

    def __init__(self, *, load_weight: float = 1.0):
        if isinstance(load_weight, bool) or not isinstance(load_weight, (int, float)):
            raise TypeError("load_weight must be numeric")
        self.load_weight = float(load_weight)
        if not math.isfinite(self.load_weight) or self.load_weight < 0.0:
            raise ValueError("load_weight must be finite and non-negative")

    @staticmethod
    def memory_transition_penalty() -> float:
        """Return the intended zero penalty for logical state transitions."""
        return 0.0

    @staticmethod
    def _validate_observations(
        observations: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, dict[str, float]]:
        if not isinstance(observations, Mapping) or not observations:
            raise ValueError("observations must be a non-empty mapping")
        normalized: dict[str, dict[str, float]] = {}
        for backend, observation in observations.items():
            if not isinstance(backend, str) or not backend.strip():
                raise ValueError("backend names must be non-empty strings")
            if not isinstance(observation, Mapping):
                raise TypeError(f"observation for {backend!r} must be a mapping")
            latency, load = observation.get("latency_ms"), observation.get("load")
            if isinstance(latency, bool) or not isinstance(latency, (int, float)):
                raise TypeError(f"latency_ms for {backend!r} must be numeric")
            if isinstance(load, bool) or not isinstance(load, (int, float)):
                raise TypeError(f"load for {backend!r} must be numeric")
            latency, load = float(latency), float(load)
            if not math.isfinite(latency) or latency <= 0.0:
                raise ValueError(f"latency_ms for {backend!r} must be finite and positive")
            if not math.isfinite(load) or not 0.0 <= load <= 1.0:
                raise ValueError(f"load for {backend!r} must be finite and within [0, 1]")
            normalized[backend.strip()] = {"latency_ms": latency, "load": load}
        return normalized

    def compute_penalty(
        self,
        backend: str,
        observations: Mapping[str, Mapping[str, Any]],
    ) -> float:
        normalized = self._validate_observations(observations)
        if not isinstance(backend, str) or backend.strip() not in normalized:
            raise KeyError(f"backend {backend!r} has no measured observation")
        fastest_latency = min(item["latency_ms"] for item in normalized.values())
        selected = normalized[backend.strip()]
        relative_latency = selected["latency_ms"] / fastest_latency
        load_multiplier = 1.0 + self.load_weight * selected["load"]
        return relative_latency * load_multiplier

    def compute_cost_report(
        self,
        observations: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        normalized = self._validate_observations(observations)
        fastest_backend = min(
            normalized,
            key=lambda name: (normalized[name]["latency_ms"], name),
        )
        penalties = {
            name: self.compute_penalty(name, normalized)
            for name in sorted(normalized)
        }
        return {
            "cost_model": "normalized_latency_times_load_multiplier",
            "memory_transition_penalty": self.memory_transition_penalty(),
            "fastest_backend": fastest_backend,
            "fastest_latency_ms": normalized[fastest_backend]["latency_ms"],
            "compute_penalties": penalties,
            "measurements": normalized,
            "load_weight": self.load_weight,
            "physical_memory_cost_note": (
                "physical memory latency/bandwidth are telemetry; logical transition penalty is zero"
            ),
        }
