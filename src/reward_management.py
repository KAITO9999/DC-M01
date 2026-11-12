"""Persistent reward management for stable learning and future language tasks.

The controller separates terminal reward, smoothed curve state, rollout baseline,
monotonic progress credit, and conservative checkpoint decisions. It does not
assume a fixed target value or a particular output language.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")  # noqa: TRY004 -- preserve established ValueError validation API.
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def conservative_checkpoint_decision(
    candidate: dict[str, Any],
    reference: dict[str, Any] | None,
    *,
    min_reward_gain: float = 0.002,
    max_loss_regression: float = 0.03,
    max_reward_regression: float = 0.01,
) -> tuple[bool, str]:
    """Promote only a candidate that improves without erasing protected quality."""
    if not isinstance(candidate, dict):
        raise TypeError("candidate metrics must be an object")
    exact_value = candidate.get("valid_exact_matches", 0)
    if isinstance(exact_value, bool) or not isinstance(exact_value, int) or exact_value < 0:
        raise ValueError("candidate exact count must be a non-negative integer")
    reward = _finite(candidate.get("stable_reward", candidate.get("valid_total_reward", 0.0)),
                     "candidate stable_reward")
    loss = _finite(candidate.get("valid_loss", 0.0), "candidate valid_loss")
    thresholds = (min_reward_gain, max_loss_regression, max_reward_regression)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(float(value)) or value < 0.0 for value in thresholds):
        raise ValueError("checkpoint tolerances must be finite and non-negative")
    exact = exact_value
    if loss < 0:
        raise ValueError("candidate valid_loss must be non-negative")
    if reference is None:
        return True, "initial_reference"

    if not isinstance(reference, dict):
        raise TypeError("reference metrics must be an object")
    ref_exact_value = reference.get("valid_exact_matches", 0)
    if isinstance(ref_exact_value, bool) or not isinstance(ref_exact_value, int) or ref_exact_value < 0:
        raise ValueError("reference exact count must be a non-negative integer")
    ref_exact = ref_exact_value
    ref_reward = _finite(reference.get("stable_reward", reference.get("valid_total_reward", 0.0)),
                         "reference stable_reward")
    ref_loss = _finite(reference.get("valid_loss", 0.0), "reference valid_loss")
    if ref_loss < 0.0:
        raise ValueError("reference valid_loss must be non-negative")
    if exact < ref_exact:
        return False, "exact_success_regression"
    if loss > ref_loss + max_loss_regression:
        return False, "validation_loss_regression"
    if reward < ref_reward - max_reward_regression:
        return False, "stable_reward_regression"

    exact_gain = exact > ref_exact
    reward_gain = reward >= ref_reward + min_reward_gain
    loss_gain = loss < ref_loss - 1e-6
    if exact_gain or reward_gain or loss_gain:
        return True, "conservative_improvement"
    return False, "no_confirmed_improvement"


class RewardManagementController:
    """Persist reward smoothing, rollout EMA, and non-decreasing progress reserves."""

    VERSION = 1

    def __init__(
        self,
        path: str | Path,
        *,
        scope: str,
        smoothing_alpha: float = 0.20,
        variance_alpha: float = 0.20,
        baseline_alpha: float = 0.10,
        volatility_gain: float = 1.5,
        min_learning_rate_scale: float = 0.25,
        progress_weight: float = 0.05,
        max_progress_keys: int = 128,
    ):
        if not isinstance(scope, str) or not scope:
            raise ValueError("scope must be a non-empty string")
        for name, value in (
            ("smoothing_alpha", smoothing_alpha),
            ("variance_alpha", variance_alpha),
            ("baseline_alpha", baseline_alpha),
            ("volatility_gain", volatility_gain),
            ("min_learning_rate_scale", min_learning_rate_scale),
            ("progress_weight", progress_weight),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
        for name, value in (
            ("smoothing_alpha", smoothing_alpha),
            ("variance_alpha", variance_alpha),
            ("baseline_alpha", baseline_alpha),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if volatility_gain < 0.0:
            raise ValueError("volatility_gain must be finite and non-negative")
        if not 0.05 <= min_learning_rate_scale <= 1.0:
            raise ValueError("min_learning_rate_scale must be in [0.05, 1]")
        if not 0.0 <= progress_weight <= 0.25:
            raise ValueError("progress_weight must be in [0, 0.25]")
        if isinstance(max_progress_keys, bool) or not isinstance(max_progress_keys, int) or max_progress_keys < 1:
            raise ValueError("max_progress_keys must be a positive integer")

        self.path = Path(path)
        self.scope = scope
        self.smoothing_alpha = float(smoothing_alpha)
        self.variance_alpha = float(variance_alpha)
        self.baseline_alpha = float(baseline_alpha)
        self.volatility_gain = float(volatility_gain)
        self.min_learning_rate_scale = float(min_learning_rate_scale)
        self.progress_weight = float(progress_weight)
        self.max_progress_keys = int(max_progress_keys)
        self._lock = threading.RLock()
        self._state = self._load()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "scope": self.scope,
            "observations": 0,
            "reward_ema": None,
            "reward_variance": 0.0,
            "last_raw_reward": None,
            "last_stable_reward": None,
            "rollout_baseline": 0.0,
            "rollout_baseline_observations": 0,
            "progress_reserves": {},
            "progress_reward_balances": {},
            "last_observation": None,
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(state, dict) or state.get("version") != self.VERSION:
                raise ValueError("unsupported reward management state schema")
            # A different dataset/scope must not inherit another task's curve or
            # progress reserve. Rollout baseline is also scoped to this dataset.
            if state.get("scope") != self.scope:
                return self._empty()
            for key in ("observations", "rollout_baseline_observations"):
                value = state.get(key)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"invalid reward management counter: {key}")
            for key in ("reward_variance", "rollout_baseline"):
                state[key] = _finite(state.get(key), key)
            for key in ("reward_ema", "last_raw_reward", "last_stable_reward"):
                if state.get(key) is not None:
                    state[key] = _finite(state[key], key)
            reserves = state.get("progress_reserves")
            if not isinstance(reserves, dict):
                raise ValueError("progress_reserves must be an object")  # noqa: TRY004 -- preserve established ValueError validation API.
            for key, value in reserves.items():
                if not isinstance(key, str) or not key or len(key) > 256:
                    raise ValueError("progress reserve keys must be non-empty and at most 256 characters")
                parsed = _finite(value, "progress reserve")
                if not 0.0 <= parsed <= 1.0:
                    raise ValueError("progress reserve values must be in [0, 1]")
            balances = state.setdefault("progress_reward_balances", {})
            if not isinstance(balances, dict) or not set(balances).issubset(reserves):
                raise ValueError("progress reward balances must match existing reserve keys")
            # Migrate the old high-water-only schema without discarding earned credit.
            for key, high_water in reserves.items():
                balances.setdefault(key, float(high_water) * self.progress_weight)
            for key, value in balances.items():
                if not isinstance(key, str):
                    raise TypeError("progress reward balance keys must be strings")
                parsed = _finite(value, "progress reward balance")
                if not 0.0 <= parsed <= 0.25:
                    raise ValueError("progress reward balances must be in [0, 0.25]")
            if state["reward_variance"] < 0.0:
                raise ValueError("reward variance cannot be negative")
            state.setdefault("last_observation", None)
            return state
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise ValueError(f"cannot load reward management state: {exc}") from exc

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix=".reward-management-", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self._state, stream, ensure_ascii=False, indent=2,
                          sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    @property
    def rollout_baseline(self) -> float:
        with self._lock:
            return float(self._state["rollout_baseline"])

    def update_rollout_baseline(self, value: float) -> float:
        baseline = _finite(value, "rollout baseline")
        with self._lock:
            self._state["rollout_baseline"] = baseline
            self._state["rollout_baseline_observations"] += 1
            self._save()
            return baseline

    def observe_validation(
        self,
        raw_reward: float,
        *,
        progress_key: str | None = None,
        potential: float | None = None,
    ) -> dict[str, Any]:
        """Smooth validation reward and add clipped, monotonic potential progress.

        Potential is a bounded evaluator signal, not a hard-coded target value.
        The accumulated progress reserve never decreases and is always >= 0.00.
        """
        raw = _finite(raw_reward, "raw reward")
        if potential is not None:
            potential_value = _finite(potential, "potential")
            if not 0.0 <= potential_value <= 1.0:
                raise ValueError("potential must be in [0, 1]")
            if not isinstance(progress_key, str) or not progress_key:
                raise ValueError("progress_key is required when potential is supplied")
        else:
            potential_value = None

        with self._lock:
            reserves = self._state["progress_reserves"]
            if potential_value is not None:
                if not isinstance(progress_key, str) or not progress_key or len(progress_key) > 256:
                    raise ValueError("progress_key must be non-empty and at most 256 characters")
                if progress_key not in reserves and len(reserves) >= self.max_progress_keys:
                    raise ValueError(
                        "progress reserve capacity reached; existing high-water balances are retained"
                    )
            previous_ema = self._state["reward_ema"]
            previous_variance = float(self._state["reward_variance"])
            if previous_ema is None:
                ema = raw
                variance = 0.0
                stable_reward = raw
                deviation = 0.0
            else:
                previous_ema = float(previous_ema)
                deviation = raw - previous_ema
                variance = ((1.0 - self.variance_alpha) * previous_variance
                            + self.variance_alpha * deviation * deviation)
                band = max(0.025, 2.0 * math.sqrt(max(0.0, previous_variance)))
                clipped_delta = max(-band, min(band, deviation))
                curve_adjusted = previous_ema + clipped_delta
                ema = (1.0 - self.smoothing_alpha) * previous_ema + self.smoothing_alpha * raw
                # Stable reward follows the smoothed curve while retaining a
                # limited response to a verified current observation.
                stable_reward = 0.75 * ema + 0.25 * curve_adjusted

            volatility = math.sqrt(max(0.0, variance))
            learning_rate_scale = max(
                self.min_learning_rate_scale,
                min(1.0, 1.0 / (1.0 + self.volatility_gain * volatility)),
            )
            progress_previous = 0.0
            progress_credit = 0.0
            progress_delta = 0.0
            progress_reward = 0.0
            progress_reward_delta = 0.0
            if potential_value is not None:
                progress_previous = float(reserves.get(progress_key, 0.0))
                progress_credit = max(0.0, progress_previous, potential_value)
                progress_delta = max(0.0, progress_credit - progress_previous)
                progress_reward_delta = progress_delta * self.progress_weight
                balances = self._state["progress_reward_balances"]
                progress_reward = max(0.0, float(balances.get(progress_key, 0.0)) + progress_reward_delta)
                reserves[progress_key] = progress_credit
                balances[progress_key] = progress_reward

            self._state["observations"] += 1
            self._state["reward_ema"] = ema
            self._state["reward_variance"] = variance
            self._state["last_raw_reward"] = raw
            self._state["last_stable_reward"] = stable_reward
            result = {
                "raw_reward": raw,
                "smoothed_reward": ema,
                "stable_reward": stable_reward,
                "curve_adjusted_reward": (
                    stable_reward if previous_ema is None else curve_adjusted
                ),
                "reward_volatility": volatility,
                "reward_deviation": deviation,
                "abnormal_reward_change": bool(
                    previous_ema is not None and abs(deviation) > max(0.05, 2.0 * math.sqrt(previous_variance))
                ),
                "learning_rate_scale": learning_rate_scale,
                "rollout_baseline": float(self._state["rollout_baseline"]),
                "progress_key": progress_key,
                "progress_potential": potential_value,
                "progress_previous": progress_previous,
                "progress_credit": progress_credit,
                "progress_delta": progress_delta,
                "progress_reward": progress_reward,
                "progress_reward_delta": progress_reward_delta,
                "progress_reward_floor": 0.0,
                "progress_reward_monotonic": True,
            }
            self._state["last_observation"] = result
            self._save()
            return result

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state, ensure_ascii=False))
