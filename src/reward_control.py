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

import torch

from src.foundations.integrity import sha256_file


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
            "attainment_curves": {},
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
        # Existing reserves are never evicted: a configured cap may stop
        # creation of new keys, but cannot erase an earned progress balance.
        curves = payload.setdefault("attainment_curves", {})
        if not isinstance(curves, dict):
            raise ValueError("reward curve attainment_curves must be an object")
        for key, curve in curves.items():
            required_curve_fields = {
                "evaluator_id", "last_attainment", "high_water_attainment",
                "stagnation_count", "reward_balance", "terminal_success_awarded",
                "recent_observations",
            }
            if (not isinstance(key, str) or not key or len(key) > 256
                    or not isinstance(curve, dict) or set(curve) != required_curve_fields):
                raise ValueError("reward curve contains an invalid attainment record")
            evaluator_id = curve["evaluator_id"]
            if not isinstance(evaluator_id, str) or not evaluator_id or len(evaluator_id) > 128:
                raise ValueError("reward curve attainment evaluator identity is invalid")
            last_attainment = curve["last_attainment"]
            high_water = curve["high_water_attainment"]
            balance = curve["reward_balance"]
            for name, value in (("last_attainment", last_attainment),
                                ("high_water_attainment", high_water),
                                ("reward_balance", balance)):
                upper = 0.25 if name == "reward_balance" else 1.0
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value)) or not 0.0 <= float(value) <= upper):
                    raise ValueError(f"reward curve attainment {name} is invalid")
            if float(high_water) < float(last_attainment):
                raise ValueError("reward curve attainment high-water is below its latest value")
            stagnation = curve["stagnation_count"]
            if isinstance(stagnation, bool) or not isinstance(stagnation, int) or stagnation < 0:
                raise ValueError("reward curve attainment stagnation count is invalid")
            if not isinstance(curve["terminal_success_awarded"], bool):
                raise ValueError("reward curve terminal-success flag is invalid")
            history = curve["recent_observations"]
            if not isinstance(history, list) or not 1 <= len(history) <= 32:
                raise ValueError("reward curve attainment observation history is invalid")
            seen_ids: set[str] = set()
            for item in history:
                if not isinstance(item, dict) or set(item) != {"observation_id", "attainment", "result"}:
                    raise ValueError("reward curve attainment history entry is invalid")
                observation_id = item["observation_id"]
                score = item["attainment"]
                result = item["result"]
                if (not isinstance(observation_id, str) or not observation_id or len(observation_id) > 128
                        or observation_id in seen_ids):
                    raise ValueError("reward curve attainment observation ID is invalid or duplicated")
                seen_ids.add(observation_id)
                if (isinstance(score, bool) or not isinstance(score, (int, float))
                        or not math.isfinite(float(score)) or not 0.0 <= float(score) <= 1.0):
                    raise ValueError("reward curve attainment history score is invalid")
                result_fields = {
                    "key", "evaluator_id", "observation_id", "attainment",
                    "previous_attainment", "high_water_attainment", "movement",
                    "progress_reward", "regression_penalty", "plateau_decay_penalty",
                    "terminal_success_reward", "net_reward_adjustment", "reward_balance",
                    "stagnation_count", "terminal_success_awarded",
                }
                if not isinstance(result, dict) or set(result) != result_fields:
                    raise ValueError("reward curve attainment history result is invalid")
                if (result["key"] != key or result["evaluator_id"] != evaluator_id
                        or result["observation_id"] != observation_id
                        or result["attainment"] != score
                        or result["movement"] not in {"baseline", "progress", "plateau", "regression"}
                        or not isinstance(result["terminal_success_awarded"], bool)):
                    raise ValueError("reward curve attainment history identity is inconsistent")
                previous_score = result["previous_attainment"]
                if previous_score is not None and (
                    isinstance(previous_score, bool) or not isinstance(previous_score, (int, float))
                    or not math.isfinite(float(previous_score)) or not 0.0 <= float(previous_score) <= 1.0
                ):
                    raise ValueError("reward curve previous attainment is invalid")
                numeric_result_fields = (
                    "attainment", "high_water_attainment", "progress_reward",
                    "regression_penalty", "plateau_decay_penalty",
                    "terminal_success_reward", "net_reward_adjustment", "reward_balance",
                )
                for name in numeric_result_fields:
                    value = result[name]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                        raise ValueError(f"reward curve attainment result {name} is invalid")
                if (not 0.0 <= float(result["attainment"]) <= 1.0
                        or not float(result["attainment"]) <= float(result["high_water_attainment"]) <= 1.0
                        or not 0.0 <= float(result["reward_balance"]) <= 0.25
                        or any(float(result[name]) < 0.0 for name in (
                            "progress_reward", "regression_penalty", "plateau_decay_penalty",
                            "terminal_success_reward",
                        ))
                        or isinstance(result["stagnation_count"], bool)
                        or not isinstance(result["stagnation_count"], int)
                        or result["stagnation_count"] < 0):
                    raise ValueError("reward curve attainment result values are out of range")
            latest = history[-1]["result"]
            if (float(curve["last_attainment"]) != float(latest["attainment"])
                    or float(curve["high_water_attainment"]) != float(latest["high_water_attainment"])
                    or float(curve["reward_balance"]) != float(latest["reward_balance"])
                    or curve["stagnation_count"] != latest["stagnation_count"]
                    or curve["terminal_success_awarded"] != latest["terminal_success_awarded"]):
                raise ValueError("reward curve attainment state does not match its latest observation")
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
        attainment: float,
        *,
        key: str,
        observation_id: str,
        evaluator_id: str,
        progress_power: float = 1.5,
        regression_power: float = 1.5,
        progress_scale: float = 0.05,
        regression_scale: float = 0.05,
        plateau_decay: float = 0.9,
        terminal_success_reward: float = 0.05,
        tolerance: float = 0.002,
        progress_tolerance: float = 1e-6,
        balance_cap: float = 0.25,
    ) -> dict[str, Any]:
        """Shape verified attainment with progress, plateau decay and regression.

        This channel is deliberately separate from observe_progress(): the latter
        remains a monotonic high-water reserve. This balance may decay or fall.
        The caller must supply a stable observation ID and evaluator identity.
        """
        numeric = (attainment, progress_power, regression_power, progress_scale,
                   regression_scale, plateau_decay, terminal_success_reward, tolerance,
                   progress_tolerance, balance_cap)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in numeric):
            raise ValueError("attainment and curve parameters must be finite numbers")
        score = float(attainment)
        progress_power = float(progress_power)
        regression_power = float(regression_power)
        progress_scale = float(progress_scale)
        regression_scale = float(regression_scale)
        plateau_decay = float(plateau_decay)
        terminal_success_reward = float(terminal_success_reward)
        tolerance = float(tolerance)
        progress_tolerance = float(progress_tolerance)
        balance_cap = float(balance_cap)
        if not 0.0 <= score <= 1.0:
            raise ValueError("attainment must be in [0, 1]")
        if not 0.1 <= progress_power <= 4.0 or not 0.1 <= regression_power <= 4.0:
            raise ValueError("attainment curve powers must be in [0.1, 4]")
        if not 0.0 <= progress_scale <= 0.25 or not 0.0 <= regression_scale <= 0.25:
            raise ValueError("attainment reward scales must be in [0, 0.25]")
        if not 0.0 <= plateau_decay <= 1.0 or not 0.0 <= terminal_success_reward <= 0.25:
            raise ValueError("plateau_decay must be in [0, 1] and terminal reward in [0, 0.25]")
        if (not 0.0 <= tolerance <= 0.1 or not 0.0 <= progress_tolerance <= 0.1
                or not 0.0 <= balance_cap <= 0.25):
            raise ValueError("attainment tolerance, progress tolerance or balance cap is out of range")
        if not isinstance(key, str) or not key or len(key) > 256:
            raise ValueError("attainment key must be non-empty and at most 256 characters")
        if not isinstance(observation_id, str) or not observation_id or len(observation_id) > 128:
            raise ValueError("observation_id must be non-empty and at most 128 characters")
        if not isinstance(evaluator_id, str) or not evaluator_id or len(evaluator_id) > 128:
            raise ValueError("evaluator_id must be non-empty and at most 128 characters")

        curves = self.state.setdefault("attainment_curves", {})
        curve = curves.get(key)
        if curve is None:
            if len(curves) >= self.max_progress_keys:
                raise ValueError("attainment curve capacity reached; existing state is retained")
        elif curve["evaluator_id"] != evaluator_id:
            raise ValueError("attainment evaluator identity changed; use a new key for a new evaluator")

        if curve is not None:
            for item in curve["recent_observations"]:
                if item["observation_id"] == observation_id:
                    if not math.isclose(float(item["attainment"]), score, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError("observation_id was reused with a different attainment")
                    return {**item["result"], "idempotent_replay": True}

        previous = None if curve is None else float(curve["last_attainment"])
        previous_balance = 0.0 if curve is None else float(curve["reward_balance"])
        previous_high_water = 0.0 if curve is None else float(curve["high_water_attainment"])
        previous_stagnation = 0 if curve is None else int(curve["stagnation_count"])
        terminal_awarded = False if curve is None else bool(curve["terminal_success_awarded"])
        movement = "baseline"
        progress_reward = 0.0
        regression_penalty = 0.0
        plateau_decay_penalty = 0.0
        reward_balance = previous_balance
        stagnation_count = 0
        if previous is not None:
            delta = score - previous
            # Do not let the broader noise/regression tolerance erase small but
            # genuine positive gains. A separate, much smaller threshold filters
            # only numerical jitter; otherwise gradual late-stage improvements
            # can be mislabeled as plateau and lose their reward signal.
            if delta > progress_tolerance:
                movement = "progress"
                progress_reward = max(0.0, score ** progress_power - previous ** progress_power) * progress_scale
                reward_balance = min(balance_cap, previous_balance + progress_reward)
            elif delta < -tolerance:
                movement = "regression"
                regression_penalty = max(0.0, (1.0 - score) ** regression_power
                                         - (1.0 - previous) ** regression_power) * regression_scale
                reward_balance = max(0.0, previous_balance - regression_penalty)
            else:
                movement = "plateau"
                stagnation_count = previous_stagnation + 1
                reward_balance = previous_balance * plateau_decay
                plateau_decay_penalty = previous_balance - reward_balance

        terminal_reward = 0.0
        if score >= 1.0 and not terminal_awarded:
            terminal_reward = terminal_success_reward
            reward_balance = min(balance_cap, reward_balance + terminal_reward)
            terminal_awarded = True
        high_water = max(previous_high_water, score)
        net_adjustment = progress_reward + terminal_reward - regression_penalty - plateau_decay_penalty
        result = {
            "key": key,
            "evaluator_id": evaluator_id,
            "observation_id": observation_id,
            "attainment": score,
            "previous_attainment": previous,
            "high_water_attainment": high_water,
            "movement": movement,
            "progress_reward": progress_reward,
            "regression_penalty": regression_penalty,
            "plateau_decay_penalty": plateau_decay_penalty,
            "terminal_success_reward": terminal_reward,
            "net_reward_adjustment": net_adjustment,
            "reward_balance": reward_balance,
            "stagnation_count": stagnation_count,
            "terminal_success_awarded": terminal_awarded,
        }
        history = [] if curve is None else list(curve["recent_observations"])
        history.append({"observation_id": observation_id, "attainment": score, "result": result})
        curves[key] = {
            "evaluator_id": evaluator_id,
            "last_attainment": score,
            "high_water_attainment": high_water,
            "stagnation_count": stagnation_count,
            "reward_balance": reward_balance,
            "terminal_success_awarded": terminal_awarded,
            "recent_observations": history[-32:],
        }
        self._save()
        return {**result, "idempotent_replay": False}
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
