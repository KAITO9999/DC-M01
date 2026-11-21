"""Persistent reward control: curve monitoring, EMA baseline, conservative updates and reserve checkpoints."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # Keep pure reward-state utilities importable without the training runtime.
    torch = None  # type: ignore[assignment]

from src.foundations.integrity import sha256_file
from src.foundations.execution.curve_policy import objective_progress_delta


def _validate_validation_metrics(metrics: dict[str, Any], label: str) -> None:
    if not isinstance(metrics, dict):
        raise TypeError(f"{label} metrics must be an object")
    exact = metrics.get("valid_exact_matches")
    if isinstance(exact, bool) or not isinstance(exact, int) or exact < 0:
        raise ValueError(f"{label} valid_exact_matches must be a non-negative integer")
    for key in ("valid_total_reward", "valid_loss"):
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} metric {key} must be finite")
    if float(metrics["valid_loss"]) < 0.0:
        raise ValueError(f"{label} valid_loss must be non-negative")
    if "valid_smoothed_reward" in metrics:
        value = metrics["valid_smoothed_reward"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} valid_smoothed_reward must be finite")
    if "valid_examples" in metrics:
        examples = metrics["valid_examples"]
        if isinstance(examples, bool) or not isinstance(examples, int) or examples < 1 or exact > examples:
            raise ValueError(f"{label} valid_examples must be a positive integer covering exact matches")


def progress_reward_from_potential(
    previous: float | None,
    current: float,
    *,
    gamma: float = 0.99,
    scale: float = 0.05,
) -> dict[str, float]:
    """One-sided, non-negative potential progress credit.

    Potentials are environment-provided state quality signals, not target answers.
    Negative potential deltas are floored at 0.0 by design. This clipping means
    the shaping term is PBRS-inspired, but does not retain the strict policy-
    invariance guarantee of unclipped potential-based reward shaping.
    """
    values = (current, gamma, scale)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
           for value in values):
        raise ValueError("potential, gamma and scale must be finite numbers")
    if not 0.0 <= float(current) <= 1.0:
        raise ValueError("current potential must be in [0, 1]")
    if not 0.0 <= float(gamma) <= 1.0 or not 0.0 <= float(scale) <= 0.25:
        raise ValueError("gamma must be in [0, 1] and scale must be in [0, 0.25]")
    if previous is None:
        raw_delta = 0.0
    else:
        if isinstance(previous, bool) or not isinstance(previous, (int, float)) or not math.isfinite(float(previous)):
            raise ValueError("previous potential must be finite or None")
        if not 0.0 <= float(previous) <= 1.0:
            raise ValueError("previous potential must be in [0, 1]")
        raw_delta = float(gamma) * float(current) - float(previous)
    reward = max(0.0, raw_delta) * float(scale)
    return {"raw_potential_delta": raw_delta, "progress_reward": max(0.0, reward)}


def conservative_update_decision(
    reference: dict[str, Any] | None,
    candidate: dict[str, Any],
    *,
    reward_tolerance: float = 0.02,
    loss_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Accept only verified, non-regressing candidates with a measurable gain."""
    required = ("valid_exact_matches", "valid_total_reward", "valid_loss")
    _validate_validation_metrics(candidate, "candidate")
    if reference is not None:
        _validate_validation_metrics(reference, "reference")
    if (isinstance(reward_tolerance, bool) or isinstance(loss_tolerance, bool)
            or not math.isfinite(reward_tolerance) or not math.isfinite(loss_tolerance)
            or reward_tolerance < 0.0 or loss_tolerance < 0.0):
        raise ValueError("tolerances must be finite and non-negative")
    if reference is None:
        return {"accepted": True, "reason": "no_reference_yet", "regressions": [], "improvements": ["initial_candidate"]}

    regressions: list[str] = []
    improvements: list[str] = []
    ref_exact, new_exact = int(reference["valid_exact_matches"]), int(candidate["valid_exact_matches"])
    ref_reward = float(reference.get("valid_smoothed_reward", reference["valid_total_reward"]))
    new_reward = float(candidate.get("valid_smoothed_reward", candidate["valid_total_reward"]))
    ref_loss, new_loss = float(reference["valid_loss"]), float(candidate["valid_loss"])
    if new_exact < ref_exact:
        regressions.append("exact_matches")
    elif new_exact > ref_exact:
        improvements.append("exact_matches")
    if new_reward < ref_reward - reward_tolerance:
        regressions.append("smoothed_reward")
    elif new_reward > ref_reward + 1e-9:
        improvements.append("smoothed_reward")
    if new_loss > ref_loss + loss_tolerance:
        regressions.append("validation_loss")
    elif new_loss < ref_loss - 1e-9:
        improvements.append("validation_loss")
    accepted = not regressions and bool(improvements)
    return {
        "accepted": accepted,
        "reason": "verified_non_regressing_improvement" if accepted else (
            "regression_guard" if regressions else "no_measurable_improvement"
        ),
        "regressions": regressions,
        "improvements": improvements,
        "reference": {key: reference[key] for key in required},
        "candidate": {key: candidate[key] for key in required},
    }


class RewardCurveController:
    """Persist reward EMA/variance and damp learning rate after abnormal spikes or drops."""

    VERSION = 1

    def __init__(
        self,
        path: str | Path,
        *,
        dataset_fingerprint: str,
        ema_alpha: float = 0.2,
        variance_alpha: float = 0.2,
        warmup: int = 4,
        sigma_threshold: float = 2.5,
        absolute_drop_floor: float = 0.025,
        minimum_lr_scale: float = 0.25,
        recovery_step: float = 0.05,
        max_progress_keys: int = 128,
    ):
        if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
            raise ValueError("dataset_fingerprint must be a non-empty string")
        numeric = (ema_alpha, variance_alpha, sigma_threshold, absolute_drop_floor,
                   minimum_lr_scale, recovery_step)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("curve parameters must be finite numeric values")
        if not 0.0 < ema_alpha <= 1.0 or not 0.0 < variance_alpha <= 1.0:
            raise ValueError("EMA alphas must be in (0, 1]")
        if (isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 2
                or sigma_threshold <= 0 or absolute_drop_floor < 0
                or not 0.0 < minimum_lr_scale <= 1.0 or recovery_step < 0.0):
            raise ValueError("invalid curve detector thresholds")
        self.path = Path(path)
        self.dataset_fingerprint = str(dataset_fingerprint)
        self.ema_alpha = float(ema_alpha)
        self.variance_alpha = float(variance_alpha)
        self.warmup = int(warmup)
        self.sigma_threshold = float(sigma_threshold)
        self.absolute_drop_floor = float(absolute_drop_floor)
        self.minimum_lr_scale = float(minimum_lr_scale)
        if isinstance(max_progress_keys, bool) or not isinstance(max_progress_keys, int) or max_progress_keys < 1:
            raise ValueError("max_progress_keys must be a positive integer")
        self.recovery_step = float(recovery_step)
        self.max_progress_keys = max_progress_keys
        self.state = self._load()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "dataset_fingerprint": self.dataset_fingerprint,
            "observations": 0,
            "ema_reward": None,
            "variance": 0.0,
            "recent_rewards": [],
            "lr_scale": 1.0,
            "rollout_baseline": None,
            "rollout_observations": 0,
            "progress_reserves": {},
            "attainment_tracks": {},
        }

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return self._empty()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # Never silently reset earned progress/baseline state on corruption.
            raise ValueError(f"reward curve state is unreadable; preserved at {self.path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("version") != self.VERSION:
            raise ValueError("reward curve state has an unsupported or invalid schema")
        if payload.get("dataset_fingerprint") != self.dataset_fingerprint:
            previous_fingerprint = payload.get("dataset_fingerprint")
            if isinstance(previous_fingerprint, str) and previous_fingerprint:
                archive_tag = hashlib.sha256(previous_fingerprint.encode("utf-8")).hexdigest()[:12]
                archive = self.path.with_name(
                    f"{self.path.stem}.{archive_tag}{self.path.suffix}"
                )
                if not archive.exists():
                    shutil.copy2(self.path, archive)
            return self._empty()

        observations = payload.get("observations")
        ema = payload.get("ema_reward")
        variance = payload.get("variance")
        scale = payload.get("lr_scale")
        recent = payload.get("recent_rewards")
        rollout_observations = payload.get("rollout_observations", 0)
        if (isinstance(observations, bool) or not isinstance(observations, int) or observations < 0
                or (ema is not None and (
                    isinstance(ema, bool) or not isinstance(ema, (int, float))
                    or not math.isfinite(float(ema))
                ))
                or isinstance(variance, bool) or not isinstance(variance, (int, float))
                or not math.isfinite(float(variance)) or variance < 0
                or isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(float(scale))
                or not self.minimum_lr_scale <= float(scale) <= 1.0
                or not isinstance(recent, list) or len(recent) > 32
                or isinstance(rollout_observations, bool)
                or not isinstance(rollout_observations, int) or rollout_observations < 0):
            raise ValueError("reward curve state contains invalid counters or curve values")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
            for value in recent
        ):
            raise ValueError("reward curve recent_rewards contains a non-finite value")

        baseline = payload.get("rollout_baseline")
        if baseline is not None and (
            isinstance(baseline, bool) or not isinstance(baseline, (int, float))
            or not math.isfinite(float(baseline))
        ):
            raise ValueError("reward curve rollout baseline is invalid")

        reserves = payload.setdefault("progress_reserves", {})
        if not isinstance(reserves, dict):
            raise ValueError("reward curve progress_reserves must be an object")  # noqa: TRY004 -- preserve established ValueError validation API.
        for key, reserve in reserves.items():
            if not isinstance(key, str) or not key or len(key) > 256 or not isinstance(reserve, dict):
                raise ValueError("reward curve contains an invalid progress reserve key or record")
            for field in ("potential_high_water", "progress_reward_balance"):
                value = reserve.get(field)
                upper = 1.0 if field == "potential_high_water" else 0.25
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value)) or not 0.0 <= float(value) <= upper):
                    raise ValueError(f"reward curve progress reserve field {field} is invalid")
        tracks = payload.setdefault("attainment_tracks", {})
        if not isinstance(tracks, dict):
            raise ValueError("reward curve attainment_tracks must be an object")
        for key, track in tracks.items():
            if not isinstance(key, str) or not key or len(key) > 256 or not isinstance(track, dict):
                raise ValueError("reward curve contains an invalid attainment track")
            last_rate = track.get("last_rate")
            if last_rate is not None and (
                isinstance(last_rate, bool) or not isinstance(last_rate, (int, float))
                or not math.isfinite(float(last_rate)) or not 0.0 <= float(last_rate) <= 1.0
            ):
                raise ValueError("attainment track last_rate must be within [0, 1]")
            stagnation = track.get("stagnation_count", 0)
            balance = track.get("reward_balance", 0.0)
            if (isinstance(stagnation, bool) or not isinstance(stagnation, int) or stagnation < 0
                    or isinstance(balance, bool) or not isinstance(balance, (int, float))
                    or not math.isfinite(float(balance)) or float(balance) < 0.0):
                raise ValueError("attainment track counters or reward balance are invalid")
            if not isinstance(track.get("terminal_success_awarded", False), bool):
                raise ValueError("attainment track terminal_success_awarded must be boolean")
            event_id = track.get("last_observation_id")
            if event_id is not None and (
                not isinstance(event_id, str) or not event_id or len(event_id) > 160
            ):
                raise ValueError("attainment track observation id is invalid")
            last_result = track.get("last_result")
            if last_result is not None and not isinstance(last_result, dict):
                raise ValueError("attainment track last_result must be an object")
        # Existing reserves are never evicted: a configured cap may stop
        # creation of new keys, but cannot erase an earned progress balance.
        return payload

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".reward-curve-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self.state, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise

    def preview_reward(self, reward: float) -> float:
        """Estimate the next EMA value without mutating persisted curve state."""
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise TypeError("reward must be a finite number")
        value = float(reward)
        if not math.isfinite(value):
            raise ValueError("reward must be finite")
        previous = self.state["ema_reward"]
        return value if previous is None else (
            self.ema_alpha * value + (1.0 - self.ema_alpha) * float(previous)
        )

    def observe(
        self, reward: float, *, epoch: int | None = None, sample_count: int | None = None
    ) -> dict[str, Any]:
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise TypeError("reward must be a finite number")
        value = float(reward)
        if not math.isfinite(value):
            raise ValueError("reward must be finite")
        if sample_count is not None:
            if isinstance(sample_count, bool) or not isinstance(sample_count, int):
                raise TypeError("sample_count must be an integer when provided")
            if sample_count < 1:
                raise ValueError("sample_count must be positive when provided")
        if epoch is not None:
            if isinstance(epoch, bool) or not isinstance(epoch, int):
                raise TypeError("epoch must be an integer when provided")
            if epoch < 0:
                raise ValueError("epoch must be non-negative when provided")
        old_ema = self.state["ema_reward"]
        old_variance = float(self.state["variance"])
        if old_ema is None:
            ema = value
            variance = 0.0
            anomaly = False
            anomaly_direction = "none"
            threshold = self.absolute_drop_floor
            deviation = 0.0
        else:
            deviation = value - float(old_ema)
            sample_resolution = 0.75 / sample_count if sample_count is not None and sample_count > 0 else 0.0
            threshold = max(
                self.absolute_drop_floor,
                sample_resolution,
                self.sigma_threshold * math.sqrt(max(old_variance, 0.0)),
            )
            anomaly_direction = (
                "spike" if deviation > threshold else
                "drop" if deviation < -threshold else "none"
            )
            anomaly = self.state["observations"] >= self.warmup and anomaly_direction != "none"
            ema = self.ema_alpha * value + (1.0 - self.ema_alpha) * float(old_ema)
            # Do not let points already classified as anomalous inflate the
            # variance threshold and normalize away repeated oscillations.
            variance = old_variance if anomaly else (
                self.variance_alpha * (deviation ** 2) + (1.0 - self.variance_alpha) * old_variance
            )
        if anomaly:
            self.state["lr_scale"] = max(self.minimum_lr_scale, float(self.state["lr_scale"]) * 0.5)
        else:
            self.state["lr_scale"] = min(1.0, float(self.state["lr_scale"]) + self.recovery_step)
        recent = (list(self.state["recent_rewards"]) + [value])[-32:]
        window = recent[-5:]
        self.state.update({
            "observations": int(self.state["observations"]) + 1,
            "ema_reward": ema,
            "variance": max(0.0, variance),
            "recent_rewards": recent,
        })
        slope = (sum(window[len(window)//2:]) / max(1, len(window) - len(window)//2)
                 - sum(window[:len(window)//2]) / max(1, len(window)//2)) if len(window) >= 4 else 0.0
        self._save()
        return {
            "epoch": epoch,
            "raw_reward": value,
            "smoothed_reward": ema,
            "variance": self.state["variance"],
            "deviation": deviation,
            "drop_threshold": threshold,
            "change_threshold": threshold,
            "anomaly": anomaly,
            "anomaly_direction": anomaly_direction,
            "reward_spike": bool(anomaly and anomaly_direction == "spike"),
            "reward_drop": bool(anomaly and anomaly_direction == "drop"),
            "learning_rate_scale": self.state["lr_scale"],
            "short_window_slope": slope,
            "observations": self.state["observations"],
        }

    def observe_progress(
        self,
        potential: float,
        *,
        key: str = "validation_quality",
        gamma: float = 1.0,
        scale: float = 0.05,
    ) -> dict[str, Any]:
        """Accumulate one-sided potential progress as a non-decreasing reserve.

        The evaluator supplies a bounded quality potential (for example, a
        normalized validation-loss score). The high-water value never falls;
        regression yields zero new progress reward rather than negative credit.
        """
        values = (potential, gamma, scale)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in values):
            raise ValueError("potential, gamma and scale must be finite numbers")
        if not isinstance(key, str) or not key or len(key) > 256:
            raise ValueError("progress key must be non-empty and at most 256 characters")
        potential_value, discount, reward_scale = map(float, values)
        if not 0.0 <= potential_value <= 1.0:
            raise ValueError("potential must be in [0, 1]")
        if not 0.0 <= discount <= 1.0 or not 0.0 <= reward_scale <= 0.25:
            raise ValueError("gamma must be in [0, 1] and scale must be in [0, 0.25]")

        reserves = self.state.setdefault("progress_reserves", {})
        if key not in reserves and len(reserves) >= self.max_progress_keys:
            raise ValueError(
                "progress reserve capacity reached; existing high-water balances are retained"
            )
        previous = reserves.get(key, {"potential_high_water": 0.0, "progress_reward_balance": 0.0})
        previous_high = float(previous["potential_high_water"])
        previous_balance = float(previous["progress_reward_balance"])
        high_water = max(0.0, previous_high, potential_value)
        potential_delta = discount * potential_value - previous_high
        shaped_delta = max(0.0, potential_delta) * reward_scale
        reward_delta = shaped_delta
        reward_balance = max(0.0, previous_balance + reward_delta)
        reserves[key] = {
            "potential_high_water": high_water,
            "progress_reward_balance": reward_balance,
        }
        result = {
            "key": key,
            "potential": potential_value,
            "previous_potential_high_water": previous_high,
            "potential_high_water": high_water,
            "potential_delta": potential_delta,
            "progress_reward": reward_balance,
            "progress_reward_delta": reward_delta,
            "potential_shaping_delta": shaped_delta,
            "progress_reward_floor": 0.0,
            "progress_reward_monotonic": True,
        }
        self.state["last_progress"] = result
        self._save()
        return result

    def observe_attainment(
        self,
        achievement_rate: float,
        *,
        key: str = "validation_exact_rate",
        observation_id: str | None = None,
        change_tolerance: float = 0.002,
        reward_exponent: float = 1.5,
        penalty_exponent: float = 1.5,
        progress_scale: float = 0.05,
        regression_scale: float = 0.25,
        stagnation_decay_rate: float = 0.10,
        terminal_success_reward: float = 0.05,
    ) -> dict[str, Any]:
        """Persist progress, plateau decay, regression cost and one-shot completion.

        achievement_rate must come from the independent evaluator (for SFT this
        is exact_matches / evaluated_examples). The high-water reserve remains a
        separate historical record and is never reduced by this transient reward.
        Repeating the latest observation_id is idempotent.
        """
        rate = float(achievement_rate) if not isinstance(achievement_rate, bool) and isinstance(achievement_rate, (int, float)) else math.nan
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("achievement_rate must be finite and within [0, 1]")
        if not isinstance(key, str) or not key or len(key) > 256:
            raise ValueError("attainment key must be non-empty and at most 256 characters")
        if observation_id is not None and (
            not isinstance(observation_id, str) or not observation_id or len(observation_id) > 160
        ):
            raise ValueError("observation_id must be a non-empty string of at most 160 characters")
        params = {
            "change_tolerance": change_tolerance,
            "reward_exponent": reward_exponent,
            "penalty_exponent": penalty_exponent,
            "progress_scale": progress_scale,
            "regression_scale": regression_scale,
            "stagnation_decay_rate": stagnation_decay_rate,
            "terminal_success_reward": terminal_success_reward,
        }
        for name, value in params.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if change_tolerance < 0 or reward_exponent < 1 or penalty_exponent < 1:
            raise ValueError("invalid attainment curve exponent or tolerance")
        if (progress_scale < 0 or regression_scale < 0 or stagnation_decay_rate < 0
                or terminal_success_reward < 0):
            raise ValueError("attainment reward scales must be non-negative")

        tracks = self.state.setdefault("attainment_tracks", {})
        if key not in tracks and len(tracks) >= self.max_progress_keys:
            raise ValueError("attainment track capacity reached; existing tracks are retained")
        track = tracks.get(key, {
            "last_rate": None,
            "stagnation_count": 0,
            "reward_balance": 0.0,
            "terminal_success_awarded": False,
            "last_observation_id": None,
            "last_result": None,
        })
        if observation_id is not None and observation_id == track.get("last_observation_id"):
            cached = track.get("last_result")
            if not isinstance(cached, dict) or abs(float(cached["achievement_rate"]) - rate) > 1e-12:
                raise ValueError("observation_id was reused with a different achievement_rate")
            return {**cached, "duplicate": True}

        previous_rate = track.get("last_rate")
        first_observation = previous_rate is None
        # The first measured value is a baseline, not fabricated progress from
        # zero. If that first independent evaluation is already fully successful,
        # it still receives the one-shot terminal completion reward.
        before = rate if first_observation else float(previous_rate)
        transition = objective_progress_delta(
            before, rate,
            reward_exponent=float(reward_exponent),
            penalty_exponent=float(penalty_exponent),
            change_tolerance=float(change_tolerance),
            stagnation_count=0 if first_observation else int(track.get("stagnation_count", 0)),
            stagnation_decay_rate=float(stagnation_decay_rate),
            terminal_success_reward=float(terminal_success_reward),
        )
        terminal_awarded = bool(track.get("terminal_success_awarded", False))
        terminal_transition = bool(transition["terminal_success"]) or (
            first_observation and rate == 1.0
        )
        terminal_reward = (
            float(terminal_success_reward)
            if terminal_transition and not terminal_awarded else 0.0
        )
        previous_balance = float(track.get("reward_balance", 0.0))
        progress_reward = float(transition["progress_reward"]) * float(progress_scale)
        regression_penalty = float(transition["regression_penalty"]) * float(regression_scale)
        stagnation_decay = 0.0 if first_observation else (
            previous_balance * (1.0 - float(transition["stagnation_multiplier"]))
        )
        reward_delta = progress_reward + terminal_reward - regression_penalty - stagnation_decay
        reward_balance = max(0.0, previous_balance + reward_delta)
        result = {
            "key": key,
            "observation_id": observation_id,
            "achievement_rate": rate,
            "previous_achievement_rate": previous_rate,
            "baseline_established": first_observation,
            "achievement_delta": 0.0 if first_observation else rate - before,
            "progress_reward": 0.0 if first_observation else progress_reward,
            "terminal_success": bool(terminal_reward > 0.0),
            "terminal_success_reward": terminal_reward,
            "regression_penalty": regression_penalty,
            "stagnation_count": 0 if first_observation else int(transition["stagnation_count"]),
            "stagnation_multiplier": 1.0 if first_observation else float(transition["stagnation_multiplier"]),
            "stagnation_decay": stagnation_decay,
            "reward_delta": reward_delta,
            "reward_balance_before": previous_balance,
            "reward_balance": reward_balance,
            "at_goal": rate == 1.0,
            "duplicate": False,
            "reward_sources": "independent_host_evaluator_only",
        }
        tracks[key] = {
            "last_rate": rate,
            "stagnation_count": 0 if first_observation else int(transition["stagnation_count"]),
            "reward_balance": reward_balance,
            "terminal_success_awarded": terminal_awarded or terminal_transition,
            "last_observation_id": observation_id,
            "last_result": result,
        }
        self.state["last_attainment"] = result
        self._save()
        return result

    def register_rejected_update(self) -> float:
        """Reduce the next policy step after a conservative gate rejection."""
        self.state["lr_scale"] = max(
            self.minimum_lr_scale, float(self.state["lr_scale"]) * 0.5
        )
        self.state["last_update_rejected"] = int(self.state.get("last_update_rejected", 0)) + 1
        self._save()
        return float(self.state["lr_scale"])

    def update_rollout_baseline(self, reward: float, *, alpha: float = 0.1) -> float:
        if (isinstance(reward, bool) or not isinstance(reward, (int, float))
                or isinstance(alpha, bool) or not isinstance(alpha, (int, float))):
            raise TypeError("rollout reward and alpha must be numeric")
        value = float(reward)
        alpha = float(alpha)
        if not math.isfinite(value) or not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("rollout reward must be finite and alpha in (0, 1]")
        previous = self.state["rollout_baseline"]
        baseline = value if previous is None else alpha * value + (1.0 - alpha) * float(previous)
        self.state["rollout_baseline"] = baseline
        self.state["rollout_observations"] = int(self.state["rollout_observations"]) + 1
        self._save()
        return baseline

    def rollout_baseline(self) -> float:
        value = self.state["rollout_baseline"]
        return float(value) if value is not None else 0.0


class RewardReserve:
    """Durable champion checkpoint separate from the bounded exploratory elite pool."""

    VERSION = 1

    def __init__(self, root: str | Path, *, dataset_fingerprint: str):
        if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
            raise ValueError("dataset_fingerprint must be a non-empty string")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset_fingerprint = str(dataset_fingerprint)
        self.manifest_path = self.root / "manifest.json"
        self.champion_path = self.root / "champion.pt"
        self.previous_path = self.root / "previous.pt"
        self.previous_manifest_path = self.root / "previous.json"

    @staticmethod
    def _sha256_file(path: Path) -> str:
        return sha256_file(path)

    @staticmethod
    def _rank(metrics: dict[str, Any]) -> tuple[int, float, float, float]:
        return (
            int(metrics["valid_exact_matches"]),
            float(metrics.get("valid_smoothed_reward", metrics["valid_total_reward"])),
            float(metrics["valid_total_reward"]),
            -float(metrics["valid_loss"]),
        )

    def _validated_pair(self, checkpoint_path: Path, manifest_path: Path) -> dict[str, Any] | None:
        if not checkpoint_path.is_file() or not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (not isinstance(manifest, dict) or manifest.get("version") != self.VERSION
                    or manifest.get("dataset_fingerprint") != self.dataset_fingerprint):
                return None
            digest = self._sha256_file(checkpoint_path)
            if digest != manifest.get("checkpoint_sha256"):
                return None
            evaluation = manifest.get("evaluation")
            if not isinstance(evaluation, dict):
                return None
            _validate_validation_metrics(evaluation, "reserve")
            if evaluation["valid_exact_matches"] < 1:
                return None
            return manifest
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None

    @staticmethod
    def _atomic_restore(source: Path, destination: Path) -> None:
        fd, temporary_name = tempfile.mkstemp(
            prefix=".reserve-restore-", suffix=".tmp", dir=destination.parent
        )
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            shutil.copy2(source, temporary_path)
            os.replace(temporary_path, destination)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    def summary(self) -> dict[str, Any]:
        champion = self._validated_pair(self.champion_path, self.manifest_path)
        if champion is not None:
            return {"available": True, "evaluation": champion["evaluation"], "checkpoint": str(self.champion_path)}

        # Recover the last verified checkpoint and its matching manifest as one pair.
        previous = self._validated_pair(self.previous_path, self.previous_manifest_path)
        if previous is not None:
            try:
                self._atomic_restore(self.previous_path, self.champion_path)
                self._atomic_restore(self.previous_manifest_path, self.manifest_path)
                return {
                    "available": True,
                    "evaluation": previous["evaluation"],
                    "checkpoint": str(self.champion_path),
                    "recovered_from_previous": True,
                }
            except OSError:
                pass
        return {"available": False, "evaluation": None, "checkpoint": None, "reason": "no_verified_reserve"}

    def consider(self, checkpoint: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
        required = ("valid_exact_matches", "valid_total_reward", "valid_loss")
        if not isinstance(evaluation, dict):
            raise TypeError("reserve evaluation must be an object")
        candidate_metrics = {key: evaluation[key] for key in required}
        if "valid_smoothed_reward" in evaluation:
            candidate_metrics["valid_smoothed_reward"] = evaluation["valid_smoothed_reward"]
        if "valid_examples" in evaluation:
            candidate_metrics["valid_examples"] = evaluation["valid_examples"]
        _validate_validation_metrics(candidate_metrics, "reserve")
        if candidate_metrics["valid_exact_matches"] < 1:
            return {"selected": False, "reason": "no_verified_exact_success", "evaluation": candidate_metrics}
        current = self.summary()
        if current["available"] and self._rank(candidate_metrics) <= self._rank(current["evaluation"]):
            return {"selected": False, "reason": "not_better_than_reserve", "evaluation": current["evaluation"]}
        exact = int(candidate_metrics["valid_exact_matches"])
        loss = float(candidate_metrics["valid_loss"])
        if exact < 0 or loss < 0.0:
            raise ValueError("reserve exact count and validation loss must be non-negative")
        fd, temp_name = tempfile.mkstemp(prefix=".champion-", suffix=".tmp", dir=self.root)
        os.close(fd)
        temp_path = Path(temp_name)
        manifest_tmp = self.manifest_path.with_suffix(".json.tmp")
        had_champion = self.champion_path.is_file() and self.manifest_path.is_file()
        try:
            if torch is None:
                raise RuntimeError("PyTorch is required to write a reward-reserve checkpoint")
            torch.save(checkpoint, temp_path)
            digest = self._sha256_file(temp_path)
            if had_champion:
                shutil.copy2(self.champion_path, self.previous_path)
                shutil.copy2(self.manifest_path, self.previous_manifest_path)
            manifest = {
                "version": self.VERSION,
                "dataset_fingerprint": self.dataset_fingerprint,
                "checkpoint_sha256": digest,
                "evaluation": candidate_metrics,
                "epoch": int(checkpoint.get("epoch", 0)),
            }
            with manifest_tmp.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, self.champion_path)
            os.replace(manifest_tmp, self.manifest_path)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            manifest_tmp.unlink(missing_ok=True)
            if had_champion and self.previous_path.is_file() and self.previous_manifest_path.is_file():
                shutil.copy2(self.previous_path, self.champion_path)
                shutil.copy2(self.previous_manifest_path, self.manifest_path)
            elif not had_champion:
                self.champion_path.unlink(missing_ok=True)
                self.manifest_path.unlink(missing_ok=True)
            raise
        return {"selected": True, "reason": "reserve_promoted", "evaluation": candidate_metrics}
