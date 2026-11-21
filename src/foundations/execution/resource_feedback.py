"""Vectorized resource feedback; host verification remains authoritative."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from src.foundations.execution.curve_policy import pressure_penalty

_DEFAULT_FAILURE_PENALTIES = {
    "timeout": 0.25,
    "oom": 0.40,
    "device_lost": 0.35,
    "execution_error": 0.20,
    "parity_mismatch": 0.45,
    "cancelled": 0.05,
}
_DEFAULT_WEIGHTS = {
    "cpu": 0.20,
    "memory": 0.25,
    "storage": 0.10,
    "gpu": 0.15,
    "wall_time": 0.15,
    "transfer": 0.10,
    "temperature": 0.05,
}


def _finite_non_negative(value: Any, name: str, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


class ResourceFeedbackController:
    """Score verified quality and measured resource efficiency as separate terms.

    This is an evaluation signal, not an authorization mechanism or an RL policy.
    Unknown metrics are omitted, and unverified quality never earns positive reward.
    """

    def __init__(
        self,
        *,
        decay_rate: float = 0.8,
        failure_penalties: Mapping[str, float] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        if isinstance(decay_rate, bool) or not isinstance(decay_rate, (int, float)):
            raise TypeError("decay_rate must be a finite non-negative number")
        if not math.isfinite(float(decay_rate)) or decay_rate < 0:
            raise ValueError("decay_rate must be finite and non-negative")
        self.decay_rate = float(decay_rate)
        self.failure_penalties = dict(_DEFAULT_FAILURE_PENALTIES)
        if failure_penalties is not None:
            self.failure_penalties.update(failure_penalties)
        self.weights = dict(_DEFAULT_WEIGHTS)
        if weights is not None:
            self.weights.update(weights)
        for name, value in self.failure_penalties.items():
            _finite_non_negative(value, f"failure_penalties.{name}")
            if value > 1:
                raise ValueError("failure penalties must be within [0, 1]")
        for name, value in self.weights.items():
            _finite_non_negative(value, f"weights.{name}")
        total_weight = sum(self.weights.values())
        if total_weight <= 0:
            raise ValueError("at least one positive resource weight is required")
        self.weights = {key: value / total_weight for key, value in self.weights.items()}
        self.last_result: dict[str, Any] | None = None

    def evaluate(
        self,
        *,
        task_id: str,
        quality_verified: bool,
        quality_reward: float,
        usage: Mapping[str, Any],
        budgets: Mapping[str, Any],
        execution_success: bool,
        baseline_usage: Mapping[str, Any] | None = None,
        failure_kind: str | None = None,
        policy_violation: bool = False,
        duration_seconds: float = 0.0,
    ) -> dict[str, Any]:
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 128:
            raise ValueError("task_id must be a non-empty bounded string")
        if not isinstance(quality_verified, bool) or not isinstance(execution_success, bool):
            raise TypeError("quality_verified and execution_success must be booleans")
        if not isinstance(policy_violation, bool):
            raise TypeError("policy_violation must be a boolean")
        raw_quality = _finite_non_negative(quality_reward, "quality_reward")
        elapsed = _finite_non_negative(duration_seconds, "duration_seconds")
        if raw_quality > 1:
            raise ValueError("quality_reward must be within [0, 1]")
        if quality_verified and not execution_success:
            raise ValueError("a failed execution cannot carry verified task quality")
        verified_quality = float(raw_quality) if quality_verified else 0.0
        if not isinstance(usage, Mapping) or not isinstance(budgets, Mapping):
            raise TypeError("usage and budgets must be mappings")
        if baseline_usage is not None and not isinstance(baseline_usage, Mapping):
            raise TypeError("baseline_usage must be a mapping")
        if failure_kind is not None and failure_kind not in self.failure_penalties:
            raise ValueError("failure_kind is not registered")

        ratios: dict[str, float] = {}
        unavailable: list[str] = []
        observed: list[str] = []
        # `budgets` must describe this task's assigned slice, not machine-wide
        # free RAM or filesystem capacity. Global memory/storage telemetry may
        # tighten a host emergency ceiling, but must not continuously redefine
        # normal occupancy ratios inside an already assigned interval.
        for metric, value in usage.items():
            if metric not in self.weights:
                continue
            budget = budgets.get(metric)
            actual = _finite_non_negative(value, f"usage.{metric}", allow_none=True)
            limit = _finite_non_negative(budget, f"budgets.{metric}", allow_none=True)
            if actual is None or limit is None or limit <= 0:
                unavailable.append(metric)
                continue
            ratios[metric] = actual / limit
            observed.append(metric)

        weight_sum = sum(self.weights[name] for name in observed)
        pressure_details: dict[str, dict[str, float]] = {}
        if weight_sum:
            for name in observed:
                pressure_details[name] = pressure_penalty(
                    ratios[name], elapsed, weight=self.weights[name] / weight_sum,
                )
            # This is the measured operating-cost channel. Its convex load basis
            # and duration response are applied once to the verified quality.
            cost_index = sum(item["penalty"] for item in pressure_details.values())
            cost_factor = math.exp(-self.decay_rate * cost_index)
            resource_cost_penalty = verified_quality * (1.0 - cost_factor)
            adjusted_quality = verified_quality * cost_factor
            # Hard budget overrun remains a separate constraint event. Do not
            # charge the same in-budget occupancy a second time here.
            constraint_penalty = min(
                1.0,
                sum(
                    self.weights[name] * min(1.0, 4.0 * max(0.0, ratios[name] - 1.0) ** 2)
                    for name in observed
                ) / weight_sum,
            )
        else:
            cost_index = None
            cost_factor = None
            resource_cost_penalty = 0.0
            adjusted_quality = verified_quality
            constraint_penalty = 0.0

        efficiency_bonus = 0.0
        baseline_ratios: dict[str, float] = {}
        if quality_verified and execution_success and baseline_usage is not None:
            for metric in observed:
                baseline = _finite_non_negative(
                    baseline_usage.get(metric), f"baseline_usage.{metric}", allow_none=True,
                )
                limit = _finite_non_negative(
                    budgets.get(metric), f"budgets.{metric}", allow_none=True,
                )
                if baseline is not None and limit is not None and limit > 0:
                    baseline_ratios[metric] = baseline / limit
            common = set(baseline_ratios).intersection(ratios)
            if common:
                improvement = sum(
                    max(0.0, baseline_ratios[name] - ratios[name]) * self.weights[name]
                    for name in common
                ) / sum(self.weights[name] for name in common)
                efficiency_bonus = min(0.10, verified_quality * 0.10 * improvement)

        failure_penalty = (
            self.failure_penalties.get(failure_kind, 0.0)
            if not execution_success else 0.0
        )
        if not execution_success and failure_kind is None:
            failure_penalty = self.failure_penalties["execution_error"]
        policy_violation_penalty = 0.10 if policy_violation else 0.0
        net_reward = (
            adjusted_quality + efficiency_bonus - constraint_penalty
            - failure_penalty - policy_violation_penalty
        )
        result = {
            "task_id": task_id,
            "verification_status": "verified" if quality_verified else "unverified",
            "quality_reward": round(verified_quality, 6),
            "adjusted_quality_reward": round(adjusted_quality, 6),
            "efficiency_bonus": round(efficiency_bonus, 6),
            "resource_cost_penalty": round(resource_cost_penalty, 6),
            "resource_cost_index": None if cost_index is None else round(cost_index, 6),
            "resource_cost_factor": None if cost_factor is None else round(cost_factor, 6),
            "pressure_curve_by_metric": {key: {name: round(value, 6) for name, value in item.items()} for key, item in sorted(pressure_details.items())},
            "duration_seconds": elapsed,
            "constraint_penalty": round(constraint_penalty, 6),
            "failure_penalty": round(failure_penalty, 6),
            "policy_violation_penalty": round(policy_violation_penalty, 6),
            "net_reward": round(net_reward, 6),
            "usage_ratios": {key: round(value, 6) for key, value in sorted(ratios.items())},
            "observed_metrics": sorted(observed),
            "unavailable_metrics": sorted(set(unavailable)),
            "execution_success": execution_success,
            "reward_source": "independent_host_verifier_only",
            "authorization_uses_reward": False,
        }
        self.last_result = result
        return result


__all__ = ["ResourceFeedbackController"]
