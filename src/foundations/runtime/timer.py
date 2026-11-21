"""Restart-aware timers: monotonic elapsed time within a boot, wall deadlines across boots."""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return parsed


def _detect_session_id() -> str:
    """Prefer OS boot identity; fall back to process-local identity when unavailable."""
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        if value:
            return value
    except OSError:
        pass
    return f"process-{uuid.uuid4().hex}"


class TimerController:
    VERSION = 1
    MAX_TIMERS = 1024

    def __init__(
        self,
        path: str | Path,
        *,
        session_id: str | None = None,
        now_monotonic: float | None = None,
        now_wall: float | None = None,
    ) -> None:
        self.path = Path(path)
        self.session_id = session_id or _detect_session_id()
        if not isinstance(self.session_id, str) or not self.session_id or len(self.session_id) > 256:
            raise ValueError("session_id must be a non-empty bounded string")
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {"version": self.VERSION, "revision": 0, "timers": {}}
        self._now_mono = time.monotonic() if now_monotonic is None else _finite_nonnegative(now_monotonic, "now_monotonic")
        self._now_wall = time.time() if now_wall is None else _finite_nonnegative(now_wall, "now_wall")
        if self.path.is_file():
            self._state = self._load()
            self._reconcile_session()
        else:
            self._save()

    def _load(self) -> dict[str, Any]:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"timer state is unreadable; preserved at {self.path}: {exc}") from exc
        if (not isinstance(state, dict) or state.get("version") != self.VERSION
                or not isinstance(state.get("timers"), dict)
                or len(state["timers"]) > self.MAX_TIMERS
                or isinstance(state.get("revision"), bool)
                or not isinstance(state.get("revision"), int) or state["revision"] < 0):
            raise ValueError("timer state has an unsupported or invalid schema")
        for timer_id, row in state["timers"].items():
            if not isinstance(timer_id, str) or not isinstance(row, dict) or row.get("timer_id") != timer_id:
                raise ValueError("timer identity is invalid")
            if row.get("state") not in {"running", "paused", "completed", "cancelled"}:
                raise ValueError("timer state is invalid")
            for field in ("duration_seconds", "deadline_wall", "started_monotonic", "created_at_wall"):
                _finite_nonnegative(row.get(field), f"timer.{field}")
            if not isinstance(row.get("session_id"), str) or not row["session_id"]:
                raise ValueError("timer session identity is invalid")
            if not isinstance(row.get("purpose"), str):
                raise ValueError("timer purpose is invalid")
        return state

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".dc-timer-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self._state, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _reconcile_session(self) -> None:
        changed = False
        for row in self._state["timers"].values():
            if row["state"] != "running":
                continue
            if row["session_id"] == self.session_id and self._now_mono >= row["started_monotonic"]:
                continue
            # Monotonic timestamps are not comparable across reboots. Rebase
            # the remaining wall-deadline duration onto this boot's monotonic clock.
            remaining = max(0.0, row["deadline_wall"] - self._now_wall)
            if remaining <= 0.0:
                row["state"] = "completed"
                row["remaining_seconds"] = 0.0
            else:
                row["duration_seconds"] = remaining
                row["started_monotonic"] = self._now_mono
                row["session_id"] = self.session_id
                row["remaining_seconds"] = remaining
            row["reconciled_after_restart"] = True
            changed = True
        if changed:
            self._state["revision"] += 1
            self._save()

    def create(
        self, purpose: str, duration_seconds: float, *, timer_id: str | None = None,
        now_monotonic: float | None = None, now_wall: float | None = None,
    ) -> dict[str, Any]:
        duration = _finite_nonnegative(duration_seconds, "duration_seconds")
        if not isinstance(purpose, str) or not purpose.strip() or len(purpose) > 512:
            raise ValueError("purpose must be a non-empty bounded string")
        identity = timer_id or uuid.uuid4().hex
        if not isinstance(identity, str) or not identity or len(identity) > 160:
            raise ValueError("timer_id must be a non-empty bounded string")
        with self._lock:
            timers = self._state["timers"]
            if identity in timers:
                raise ValueError("timer_id already exists")
            if len(timers) >= self.MAX_TIMERS:
                raise RuntimeError("timer capacity is full")
            now_mono = time.monotonic() if now_monotonic is None else _finite_nonnegative(now_monotonic, "now_monotonic")
            now_wall_value = time.time() if now_wall is None else _finite_nonnegative(now_wall, "now_wall")
            row = {
                "timer_id": identity,
                "purpose": purpose.strip(),
                "state": "completed" if duration == 0.0 else "running",
                "duration_seconds": duration,
                "remaining_seconds": duration,
                "started_monotonic": now_mono,
                "deadline_wall": now_wall_value + duration,
                "session_id": self.session_id,
                "created_at_wall": now_wall_value,
                "reconciled_after_restart": False,
            }
            timers[identity] = row
            self._state["revision"] += 1
            self._save()
            return dict(row)

    def _remaining(self, row: dict[str, Any], now_monotonic: float, now_wall: float) -> float:
        if row["state"] == "paused":
            return float(row.get("remaining_seconds", 0.0))
        if row["state"] in {"completed", "cancelled"}:
            return 0.0
        if row["session_id"] == self.session_id and now_monotonic >= row["started_monotonic"]:
            elapsed = now_monotonic - row["started_monotonic"]
            return max(0.0, row["duration_seconds"] - elapsed)
        return max(0.0, row["deadline_wall"] - now_wall)

    def get(
        self,
        timer_id: str,
        *,
        now_monotonic: float | None = None,
        now_wall: float | None = None,
    ) -> dict[str, Any]:
        mono = time.monotonic() if now_monotonic is None else _finite_nonnegative(now_monotonic, "now_monotonic")
        wall = time.time() if now_wall is None else _finite_nonnegative(now_wall, "now_wall")
        with self._lock:
            row = self._state["timers"].get(timer_id)
            if row is None:
                raise KeyError(f"unknown timer: {timer_id}")
            result = dict(row)
            remaining = self._remaining(row, mono, wall)
            result["remaining_seconds"] = remaining
            if row["state"] == "running" and remaining <= 0.0:
                row["state"] = "completed"
                row["remaining_seconds"] = 0.0
                self._state["revision"] += 1
                self._save()
                result["state"] = "completed"
            return result

    def pause(
        self, timer_id: str, *, now_monotonic: float | None = None,
        now_wall: float | None = None,
    ) -> dict[str, Any]:
        current = self.get(timer_id, now_monotonic=now_monotonic, now_wall=now_wall)
        if current["state"] != "running":
            raise ValueError("only a running timer can be paused")
        mono = (self._now_mono if self._now_mono is not None else time.monotonic()) if now_monotonic is None else _finite_nonnegative(now_monotonic, "now_monotonic")
        wall = (self._now_wall if self._now_wall is not None else time.time()) if now_wall is None else _finite_nonnegative(now_wall, "now_wall")
        with self._lock:
            row = self._state["timers"][timer_id]
            remaining = self._remaining(row, mono, wall)
            row.update(state="paused", remaining_seconds=remaining)
            self._state["revision"] += 1
            self._save()
            return dict(row)

    def resume(
        self, timer_id: str, *, now_monotonic: float | None = None,
        now_wall: float | None = None,
    ) -> dict[str, Any]:
        mono = time.monotonic() if now_monotonic is None else _finite_nonnegative(now_monotonic, "now_monotonic")
        wall = time.time() if now_wall is None else _finite_nonnegative(now_wall, "now_wall")
        with self._lock:
            row = self._state["timers"].get(timer_id)
            if row is None:
                raise KeyError(f"unknown timer: {timer_id}")
            if row["state"] != "paused":
                raise ValueError("only a paused timer can be resumed")
            remaining = float(row["remaining_seconds"])
            if remaining <= 0.0:
                row["state"] = "completed"
            else:
                row.update(
                    state="running", duration_seconds=remaining,
                    started_monotonic=mono, deadline_wall=wall + remaining,
                    session_id=self.session_id,
                )
            self._state["revision"] += 1
            self._save()
            return dict(row)

    def cancel(self, timer_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._state["timers"].get(timer_id)
            if row is None:
                raise KeyError(f"unknown timer: {timer_id}")
            if row["state"] not in {"running", "paused"}:
                raise ValueError("only a running or paused timer can be cancelled")
            row["state"] = "cancelled"
            row["remaining_seconds"] = 0.0
            self._state["revision"] += 1
            self._save()
            return dict(row)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._state["timers"].values()]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state, ensure_ascii=False))


__all__ = ["TimerController"]
