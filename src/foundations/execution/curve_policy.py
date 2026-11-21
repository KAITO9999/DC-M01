"""Bounded nonlinear pressure, duration, objective-progress and occupancy curves.

These helpers are policy primitives only. Callers must supply measurements and
budgets from the assigned workload slice, not global free RAM/storage as a
normal occupancy target. Emergency ceilings are a separate host-owned path.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def convex_pressure(value: float, *, soft_start: float = 0.35,
                    exponent: float = 1.25, cap: float = 1.0) -> float:
    """Map normalized occupancy to a convex penalty basis.

    This is a bounded queueing-congestion approximation: excess pressure grows
    like (x - soft_start) / (1 - x), so the curve steepens sharply near full
    utilization as in the M/M/1 response-time curve. Over-capacity values saturate.
    """
    x = _finite(value, "value")
    start = _finite(soft_start, "soft_start")
    power = _finite(exponent, "exponent")
    ceiling = _finite(cap, "cap")
    if not 0.0 <= x or not 0.0 <= start < 1.0 or power < 1.0 or ceiling < 1.0:
        raise ValueError("value >= 0, soft_start in [0, 1), exponent >= 1 and cap >= 1 required")
    if x >= 1.0:
        return ceiling
    normalized = max(0.0, (x - start) / (1.0 - x))
    # Normalize the queueing response into [0, 1] for reward accounting.
    return min(ceiling, (normalized / 10.0) ** power)


def duration_pressure(pressure: float, elapsed_seconds: float, *,
                      base_time_constant: float = 120.0,
                      high_pressure_acceleration: float = 7.0,
                      exponent: float = 1.15) -> dict[str, float]:
    """Accumulate pressure cost slowly at low load and faster at high load.

    The time constant shrinks quadratically with pressure. The saturating curve
    prevents unbounded cost from a long-running but steady task.
    """
    p = _finite(pressure, "pressure")
    elapsed = _finite(elapsed_seconds, "elapsed_seconds")
    tau = _finite(base_time_constant, "base_time_constant")
    acceleration = _finite(high_pressure_acceleration, "high_pressure_acceleration")
    power = _finite(exponent, "exponent")
    if p < 0.0 or elapsed < 0.0 or tau <= 0.0 or acceleration < 0.0 or power <= 0.0:
        raise ValueError("pressure/time/acceleration must be non-negative and time constant/exponent positive")
    p = min(1.0, p)
    effective_tau = tau / (1.0 + acceleration * p * p)
    fraction = -math.expm1(-elapsed / effective_tau)
    return {
        "time_constant_seconds": effective_tau,
        "duration_fraction": fraction,
        "duration_cost": fraction ** power,
    }


def objective_progress_delta(previous: float, current: float, *,
                             reward_exponent: float = 1.5,
                             penalty_exponent: float = 1.5,
                             change_tolerance: float = 0.002,
                             stagnation_count: int = 0,
                             stagnation_decay_rate: float = 0.10,
                             terminal_success_reward: float = 0.05) -> dict[str, float | bool | int]:
    """Shape independently verified objective transitions without rewarding stasis.

    The full-goal transition receives a separate, non-zero one-shot terminal
    success signal; a later 1.0 -> 1.0 observation does not repeat it. Sustained
    stasis exponentially discounts the carried shaping balance in the stateful
    controller. Regression is a separate convex penalty. This is deliberately
    not claimed to be policy-invariant PBRS.
    """
    before = _finite(previous, "previous")
    after = _finite(current, "current")
    reward_power = _finite(reward_exponent, "reward_exponent")
    penalty_power = _finite(penalty_exponent, "penalty_exponent")
    tolerance = _finite(change_tolerance, "change_tolerance")
    decay_rate = _finite(stagnation_decay_rate, "stagnation_decay_rate")
    terminal_reward = _finite(terminal_success_reward, "terminal_success_reward")
    if not 0.0 <= before <= 1.0 or not 0.0 <= after <= 1.0:
        raise ValueError("objective potentials must be in [0, 1]")
    if reward_power < 1.0 or penalty_power < 1.0:
        raise ValueError("curve exponents must be >= 1")
    if tolerance < 0.0 or decay_rate < 0.0 or terminal_reward < 0.0:
        raise ValueError("tolerance, decay rate and terminal reward must be non-negative")
    if isinstance(stagnation_count, bool) or not isinstance(stagnation_count, int) or stagnation_count < 0:
        raise ValueError("stagnation_count must be a non-negative integer")

    delta = after - before
    stagnant = abs(delta) <= tolerance
    next_stagnation_count = stagnation_count + 1 if stagnant else 0
    stagnation_multiplier = math.exp(-decay_rate * next_stagnation_count) if stagnant else 1.0
    terminal_success = after == 1.0 and before < 1.0
    closeness_gain = max(0.0, after ** reward_power - before ** reward_power)
    progress_reward = 0.0 if terminal_success else closeness_gain
    before_distance = (1.0 - before) ** penalty_power
    after_distance = (1.0 - after) ** penalty_power
    regression_penalty = max(0.0, after_distance - before_distance)
    return {
        "potential_delta": delta,
        "progress_reward": progress_reward,
        "regression_penalty": regression_penalty,
        "terminal_success_reward": terminal_reward if terminal_success else 0.0,
        "terminal_success": terminal_success,
        "stagnant": stagnant,
        "stagnation_count": next_stagnation_count,
        "stagnation_multiplier": stagnation_multiplier,
        "at_goal": after == 1.0,
        "policy_invariance_guaranteed": False,
    }


def resolve_occupancy(requested: float, assigned_interval: Sequence[float], *,
                      hard_ceiling: float = 1.0,
                      emergency_ceiling: float | None = None,
                      emergency: bool = False) -> dict[str, float | bool]:
    """Clamp normal occupancy to its assigned interval; emergency may move the upper cap.

    The normal path deliberately does not inspect global RAM, filesystem free
    space, or storage utilization. Those signals may trigger a host emergency
    cap change, but must not continuously redefine the assigned interval.
    """
    value = _finite(requested, "requested")
    hard = _finite(hard_ceiling, "hard_ceiling")
    if (not isinstance(assigned_interval, Sequence) or isinstance(assigned_interval, (str, bytes))
            or len(assigned_interval) != 2):
        raise ValueError("assigned_interval must contain [minimum, maximum]")
    lower = _finite(assigned_interval[0], "assigned_interval.minimum")
    upper = _finite(assigned_interval[1], "assigned_interval.maximum")
    if not 0.0 <= lower <= upper <= hard:
        raise ValueError("assigned interval must satisfy 0 <= minimum <= maximum <= hard ceiling")
    if emergency and emergency_ceiling is not None:
        emergency_cap = _finite(emergency_ceiling, "emergency_ceiling")
        if not lower <= emergency_cap <= hard:
            raise ValueError("emergency ceiling must be between assigned minimum and hard ceiling")
        effective_upper = emergency_cap
    else:
        effective_upper = upper
    applied = min(effective_upper, max(lower, value))
    return {
        "requested": value,
        "applied": applied,
        "assigned_minimum": lower,
        "assigned_maximum": upper,
        "effective_maximum": effective_upper,
        "emergency_override": bool(emergency and emergency_ceiling is not None),
    }


def pressure_penalty(occupancy_ratio: float, elapsed_seconds: float, *,
                     weight: float = 1.0, soft_start: float = 0.35,
                     pressure_exponent: float = 1.25,
                     base_time_constant: float = 120.0,
                     high_pressure_acceleration: float = 7.0) -> dict[str, float]:
    """Combine convex occupancy severity with load-dependent duration cost."""
    w = _finite(weight, "weight")
    if w < 0.0:
        raise ValueError("weight must be non-negative")
    basis = convex_pressure(occupancy_ratio, soft_start=soft_start, exponent=pressure_exponent)
    duration = duration_pressure(
        min(1.0, max(0.0, occupancy_ratio)), elapsed_seconds,
        base_time_constant=base_time_constant,
        high_pressure_acceleration=high_pressure_acceleration,
    )
    # A small instantaneous charge prevents short overload bursts from being free;
    # sustained pressure then ramps toward the full duration cost.
    time_multiplier = 0.10 + 0.90 * duration["duration_cost"]
    penalty = w * basis * time_multiplier
    return {
        "occupancy_pressure": basis,
        "time_constant_seconds": duration["time_constant_seconds"],
        "duration_fraction": duration["duration_fraction"],
        "duration_cost": duration["duration_cost"],
        "time_multiplier": time_multiplier,
        "penalty": penalty,
    }
