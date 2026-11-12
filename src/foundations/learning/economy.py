"""Persistent dual-view reward ledger: per-attempt history plus terminal task economics."""
from __future__ import annotations

import json
import math
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_PATH_LOCKS: dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _shared_path_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def _file_lock(path: Path):
    """Serialize ledger updates across processes on POSIX and Windows."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        stream_context = lock_path.open("a+b")
    except PermissionError:
        # Read-only snapshots of a not-yet-created ledger need no writer lock.
        # Writes will still fail closed when the ledger itself cannot be saved.
        if not path.exists():
            yield
            return
        raise
    with stream_context as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            if stream.read(1) == b"":
                stream.seek(0)
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class LearningRewardLedger:
    VERSION = 6
    ACCURACY_EMA_ALPHA = 0.10
    REWARD_TARGET_ACCURACY = 0.99995
    REPEAT_PENALTY_STEP = 0.05
    REPEAT_PENALTY_MAX = 0.20
    MIN_LEARNING_WEIGHT = 1.0
    MAX_LEARNING_WEIGHT = 1.5
    LOSS_PRESSURE_SCALE = 0.10
    ACCURACY_PRESSURE_SCALE = 0.50

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = _shared_path_lock(self.path)
        with self._lock, _file_lock(self.path):
            self._state = self._load()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            # Compatibility view: historical reward/cost events recorded per attempt.
            "events": 0, "balance": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "reward_balance": 0.0, "total_cost": 0.0,
            "gross_reward": 0.0, "gross_reward_loss": 0.0,
            "wins": 0, "losses": 0, "last_event": None,
            "attempt_accounting_mode": "per_attempt_legacy",
            # New objective: one terminal reward/cost result per task.
            "task_events": 0, "task_count": 0, "task_correct": 0,
            "task_balance": 0.0, "task_reward_balance": 0.0, "task_total_cost": 0.0,
            "task_gross_profit": 0.0, "task_gross_loss": 0.0,
            "task_gross_reward": 0.0, "task_gross_reward_loss": 0.0,
            "task_verified_earned_credit": 0.0,
            "task_wins": 0, "task_losses": 0, "task_last_event": None,
            "motivation_score": 0.0, "correct_streak": 0, "incorrect_streak": 0,
            "best_correct_streak": 0, "best_incorrect_streak": 0,
            "accuracy_ema": 0.5, "progress_ema": 0.0,
        }

    @staticmethod
    def _finite_signed(state: dict[str, Any], key: str) -> float:
        value = state.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"invalid learning economy amount: {key}")
        return float(value)

    @staticmethod
    def _finite_nonnegative(state: dict[str, Any], key: str) -> float:
        value = LearningRewardLedger._finite_signed(state, key)
        if value < 0:
            raise ValueError(f"invalid learning economy amount: {key}")
        return value

    def _validate(self, state: dict[str, Any]) -> dict[str, Any]:
        required = {
            "version", "events", "balance", "gross_profit", "gross_loss",
            "reward_balance", "total_cost", "gross_reward", "gross_reward_loss",
            "wins", "losses", "last_event", "attempt_accounting_mode",
            "task_events", "task_count", "task_correct", "task_balance",
            "task_reward_balance", "task_total_cost", "task_gross_profit",
            "task_gross_loss", "task_gross_reward", "task_gross_reward_loss",
            "task_verified_earned_credit", "task_wins", "task_losses", "task_last_event",
            "motivation_score", "correct_streak", "incorrect_streak",
            "best_correct_streak", "best_incorrect_streak", "accuracy_ema", "progress_ema",
        }
        if not required.issubset(state) or state["version"] != self.VERSION:
            raise ValueError("learning economy state has an invalid schema")
        for key in ("events", "wins", "losses", "task_events", "task_count",
                    "task_correct", "task_wins", "task_losses", "correct_streak",
                    "incorrect_streak", "best_correct_streak", "best_incorrect_streak"):
            if isinstance(state[key], bool) or not isinstance(state[key], int) or state[key] < 0:
                raise ValueError(f"invalid learning economy counter: {key}")
        for key in ("balance", "reward_balance", "task_balance", "task_reward_balance", "motivation_score", "progress_ema"):
            self._finite_signed(state, key)
        if (isinstance(state["accuracy_ema"], bool)
                or not isinstance(state["accuracy_ema"], (int, float))
                or not math.isfinite(float(state["accuracy_ema"]))
                or not 0.0 <= float(state["accuracy_ema"]) <= 1.0
                or not -1.0 <= float(state["progress_ema"]) <= 1.0):
            raise ValueError("learning economy EMA values are outside their valid ranges")
        for key in ("gross_profit", "gross_loss", "total_cost", "gross_reward",
                    "gross_reward_loss", "task_total_cost", "task_gross_profit",
                    "task_gross_loss", "task_gross_reward", "task_gross_reward_loss",
                    "task_verified_earned_credit"):
            self._finite_nonnegative(state, key)
        if state["wins"] + state["losses"] != state["events"]:
            raise ValueError("learning economy attempt counters are inconsistent")
        if state["task_wins"] + state["task_losses"] != state["task_events"]:
            raise ValueError("learning economy task counters are inconsistent")
        if state["task_events"] != state["task_count"] or state["task_correct"] > state["task_count"]:
            raise ValueError("learning economy task counters are inconsistent")
        if not math.isclose(state["balance"], state["reward_balance"] - state["total_cost"], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("attempt balance does not match reward_balance - total_cost")
        if not math.isclose(state["gross_profit"] - state["gross_loss"], state["balance"], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("attempt balance does not match gross profit/loss")
        if not math.isclose(state["task_balance"], state["task_reward_balance"] - state["task_total_cost"], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("task balance does not match task_reward_balance - task_total_cost")
        if not math.isclose(state["task_gross_profit"] - state["task_gross_loss"], state["task_balance"], rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("task balance does not match task gross profit/loss")
        for key in ("last_event", "task_last_event"):
            if state[key] is not None and not isinstance(state[key], dict):
                raise ValueError(f"learning economy {key} must be an object or null")
        return state

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("learning economy state must be an object")  # noqa: TRY004 -- preserve established ValueError validation API.
            version = state.get("version")
            if version == 5:
                # Older records do not separate host-verified earnings from
                # other positive reward events; do not infer historical credit.
                migrated = {**self._empty(), **state}
                migrated["task_verified_earned_credit"] = 0.0
                migrated["version"] = self.VERSION
                return self._validate(migrated)
            if version == 4:
                migrated = {**self._empty(), **state}
                migrated["version"] = self.VERSION
                task_count = int(migrated.get("task_count", 0))
                migrated["accuracy_ema"] = (
                    float(migrated.get("task_correct", 0)) / task_count if task_count else 0.5
                )
                migrated["progress_ema"] = 0.0
                return self._validate(migrated)
            if version in {1, 2, 3}:
                migrated = self._empty()
                legacy_keys = ("events", "balance", "gross_profit", "gross_loss", "wins", "losses", "last_event")
                for key in legacy_keys:
                    migrated[key] = state[key]
                if version == 1:
                    # v1 had reward-only P/L; no historical operating cost can be inferred.
                    migrated["reward_balance"] = float(state["balance"])
                    migrated["gross_reward"] = float(state["gross_profit"])
                    migrated["gross_reward_loss"] = float(state["gross_loss"])
                else:
                    for key in ("reward_balance", "total_cost", "gross_reward", "gross_reward_loss"):
                        migrated[key] = state[key]
                if version == 3:
                    for key in ("task_events", "task_count", "task_correct", "task_balance",
                                "task_reward_balance", "task_total_cost", "task_gross_profit",
                                "task_gross_loss", "task_gross_reward", "task_gross_reward_loss",
                                "task_wins", "task_losses", "task_last_event"):
                        migrated[key] = state[key]
                migrated["version"] = self.VERSION
                task_count = int(migrated.get("task_count", 0))
                migrated["accuracy_ema"] = (
                    float(migrated.get("task_correct", 0)) / task_count if task_count else 0.5
                )
                migrated["progress_ema"] = 0.0
                return self._validate(migrated)
            if version != self.VERSION:
                raise ValueError("unsupported learning economy state version")
            return self._validate(state)
        except (OSError, json.JSONDecodeError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError(f"cannot load learning economy state: {exc}") from exc

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self._state, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    @staticmethod
    def _encode(reward: float) -> dict[str, Any]:
        from src.foundations.learning.memory import encode_feedback_qat
        return encode_feedback_qat(max(-1.0, min(1.0, reward)))

    def record(self, outcome: str, amount: float, *, cost: float = 0.0) -> dict[str, Any]:
        """Append a per-attempt compatibility event; it is not used for the new reward drive."""
        reward, expense = float(amount), float(cost)
        if not math.isfinite(reward) or not math.isfinite(expense) or expense < 0.0:
            raise ValueError("reward must be finite and cost must be finite and non-negative")
        if reward == 0.0 and expense == 0.0:
            raise ValueError("record must contain a non-zero reward or cost")
        if not isinstance(outcome, str) or not outcome.strip():
            raise ValueError("outcome must be non-empty")
        encoded = self._encode(reward)
        net = reward - expense
        with self._lock, _file_lock(self.path):
            self._state = self._load()
            state = self._state
            state["events"] += 1
            state["reward_balance"] += reward
            state["total_cost"] += expense
            state["balance"] = state["reward_balance"] - state["total_cost"]
            state["gross_reward"] += max(0.0, reward)
            state["gross_reward_loss"] += max(0.0, -reward)
            state["gross_profit"] += max(0.0, net)
            state["gross_loss"] += max(0.0, -net)
            if net >= 0.0:
                state["wins"] += 1
            else:
                state["losses"] += 1
            state["last_event"] = {
                "outcome": outcome.strip(), "reward_amount": reward, "cost": expense,
                "net_delta": net, "agent_reward_level": encoded["level"],
                "qat_reward_code": encoded["qat_code"],
                "quantization_error": encoded["quantization_error"],
            }
            self._save()
            return self._snapshot_unlocked()

    @classmethod
    def _performance_margin_reward(cls, accuracy_ema: float) -> float:
        margin = (float(accuracy_ema) - cls.REWARD_TARGET_ACCURACY) / (
            1.0 - cls.REWARD_TARGET_ACCURACY
        )
        return max(-1.0, min(1.0, margin))

    def record_task(self, outcome: str, amount: float, *, cost: float = 0.0,
                    correct: bool = False, progress_delta: float = 0.0,
                    same_error_count: int = 0) -> dict[str, Any]:
        """Record task telemetry and a non-monetary motivation score.

        Cost remains diagnostic telemetry. It is never subtracted from the
        motivation score or used to decide whether another task is worthwhile.
        """
        reward, expense = float(amount), float(cost)
        if not math.isfinite(reward) or not math.isfinite(expense) or expense < 0.0:
            raise ValueError("task reward must be finite and task cost non-negative")
        if not isinstance(outcome, str) or not outcome.strip() or not isinstance(correct, bool):
            raise ValueError("task outcome must be non-empty and correct must be boolean")
        if isinstance(same_error_count, bool) or not isinstance(same_error_count, int) or same_error_count < 0:
            raise ValueError("same_error_count must be a non-negative integer")
        if (isinstance(progress_delta, bool) or not isinstance(progress_delta, (int, float))
                or not math.isfinite(float(progress_delta)) or not -1.0 <= float(progress_delta) <= 1.0):
            raise ValueError("progress_delta must be finite and in [-1, 1]")
        progress_delta = float(progress_delta)
        encoded = self._encode(reward)
        net = reward - expense
        with self._lock, _file_lock(self.path):
            self._state = self._load()
            state = self._state
            if correct:
                state["correct_streak"] += 1
                state["incorrect_streak"] = 0
            else:
                state["incorrect_streak"] += 1
                state["correct_streak"] = 0
            state["best_correct_streak"] = max(state["best_correct_streak"], state["correct_streak"])
            state["best_incorrect_streak"] = max(state["best_incorrect_streak"], state["incorrect_streak"])
            state["task_events"] += 1
            state["task_count"] += 1
            state["task_correct"] += int(correct)
            accuracy = state["task_correct"] / state["task_count"]

            previous_accuracy_ema = float(state["accuracy_ema"])
            accuracy_ema = (
                self.ACCURACY_EMA_ALPHA * float(correct)
                + (1.0 - self.ACCURACY_EMA_ALPHA) * previous_accuracy_ema
            )
            state["accuracy_ema"] = accuracy_ema
            state["progress_ema"] = (
                self.ACCURACY_EMA_ALPHA * progress_delta
                + (1.0 - self.ACCURACY_EMA_ALPHA) * float(state["progress_ema"])
            )
            target = self.REWARD_TARGET_ACCURACY
            # Near-perfect accuracy is required for positive long-term reward.
            # This boundary was calibrated against stochastic 99% and 100% streams.
            performance_reward = self._performance_margin_reward(accuracy_ema)
            repeat_penalty = (
                0.0 if correct else min(
                    self.REPEAT_PENALTY_MAX, self.REPEAT_PENALTY_STEP * same_error_count
                )
            )
            # Progress is recorded as a separate auxiliary signal. It never
            # changes the terminal correctness-margin reward or masks failure.
            progress_credit = max(0.0, progress_delta) * 0.05
            accuracy_bonus = max(0.0, performance_reward)
            streak_bonus = 0.0
            streak_recovery = repeat_penalty
            motivation_reward = performance_reward - repeat_penalty
            state["motivation_score"] += motivation_reward

            state["task_reward_balance"] += reward
            state["task_total_cost"] += expense
            state["task_balance"] = state["task_reward_balance"] - state["task_total_cost"]
            state["task_gross_reward"] += max(0.0, reward)
            state["task_gross_reward_loss"] += max(0.0, -reward)
            earned_credit_delta = max(0.0, reward) if correct else 0.0
            state["task_verified_earned_credit"] += earned_credit_delta
            state["task_gross_profit"] += max(0.0, net)
            state["task_gross_loss"] += max(0.0, -net)
            if net >= 0.0:
                state["task_wins"] += 1
            else:
                state["task_losses"] += 1
            state["task_last_event"] = {
                "outcome": outcome.strip(), "reward_amount": reward, "cost": expense,
                "net_delta": net, "correct": correct,
                "verified_earned_credit_delta": earned_credit_delta,
                "motivation_reward": motivation_reward,
                "performance_margin_reward": performance_reward,
                "performance_target_accuracy": target,
                "accuracy_ema_before": previous_accuracy_ema,
                "accuracy_ema": accuracy_ema,
                "accuracy_bonus": accuracy_bonus, "streak_bonus": streak_bonus,
                "streak_recovery_penalty": streak_recovery,
                "repeat_penalty": repeat_penalty,
                "same_error_count": same_error_count,
                "progress_delta": progress_delta,
                "progress_credit_auxiliary": progress_credit,
                "progress_ema": state["progress_ema"],
                "correct_streak": state["correct_streak"],
                "incorrect_streak": state["incorrect_streak"],
                "accuracy": accuracy,
                "qat_reward_code": encoded["qat_code"],
                "quantization_error": encoded["quantization_error"],
            }
            self._save()
            return self._snapshot_unlocked()

    def _reward_drive_unlocked(self) -> float:
        """Increase learning pressure from verified accuracy and motivation signals; exclude operating cost."""
        state = self._state
        accuracy_ema = float(state["accuracy_ema"])
        accuracy_pressure = self.ACCURACY_PRESSURE_SCALE * (1.0 - accuracy_ema)
        streak_pressure = min(0.10, 0.025 * state["incorrect_streak"])
        progress_pressure = min(0.05, 0.05 * max(0.0, float(state["progress_ema"])))
        score_scale = max(10.0, math.sqrt(max(1, state["task_count"])) * 2.0)
        positive_reward_momentum = 0.10 * math.tanh(max(0.0, state["motivation_score"]) / score_scale)
        return min(self.MAX_LEARNING_WEIGHT,
                   max(self.MIN_LEARNING_WEIGHT,
                       1.0 + accuracy_pressure + streak_pressure + progress_pressure
                       + positive_reward_momentum))

    def reward_drive(self) -> float:
        with self._lock, _file_lock(self.path):
            self._state = self._load()
            return self._reward_drive_unlocked()

    def learning_weight(self) -> float:
        return self.reward_drive()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        drive = self._reward_drive_unlocked()
        accuracy = (
            self._state["task_correct"] / self._state["task_count"]
            if self._state["task_count"] else None
        )
        return {
            **self._state,
            "task_accuracy": accuracy,
            "learning_weight": drive,
            "reward_drive": drive,
            "objective": "maximize_ema_accuracy_margin_above_target",
            "reward_target_accuracy": self.REWARD_TARGET_ACCURACY,
            "accuracy_ema_alpha": self.ACCURACY_EMA_ALPHA,
            "cost_role": "diagnostic_only_not_a_reward_budget",
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock, _file_lock(self.path):
            self._state = self._load()
            return self._snapshot_unlocked()

    def verified_earned_credit(self) -> float:
        """Return credit accumulated only from host-marked correct task outcomes."""
        with self._lock, _file_lock(self.path):
            self._state = self._load()
            return float(self._state["task_verified_earned_credit"])
