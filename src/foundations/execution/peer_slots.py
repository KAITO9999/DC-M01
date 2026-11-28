"""Peer-slot lifecycle for one shared model runtime.

The base pool is exactly two slots: one protected reception/idle slot and one
execution slot. Additional execution slots are explicit, bounded additions.
This module owns slot metadata only; TaskTree remains the workflow lifecycle
source of truth and the host remains the resource/permission authority.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any


class PeerSlotError(RuntimeError):
    """Invalid slot transition or capacity request."""


@dataclass
class _Slot:
    slot_id: str
    role: str
    state: str
    protected: bool
    task_id: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0


class PeerSlotPool:
    """Thread-safe two-slot base pool with bounded dynamic execution capacity."""

    BASE_POOL_SIZE = 2
    RECEPTION_SLOT_ID = "reception-0001"
    BASE_EXECUTION_SLOT_ID = "execution-0001"
    STATES = frozenset({"idle", "active", "draining", "failed"})
    MAX_TASK_ID_LENGTH = 128

    def __init__(self, *, max_execution_slots: int = 3, clock=time.monotonic) -> None:
        if isinstance(max_execution_slots, bool) or not isinstance(max_execution_slots, int):
            raise TypeError("max_execution_slots must be an integer")
        if not 1 <= max_execution_slots <= 16:
            raise ValueError("max_execution_slots must be in [1, 16]")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.max_execution_slots = max_execution_slots
        self._clock = clock
        self._condition = threading.Condition(threading.RLock())
        now = float(clock())
        if not math.isfinite(now):
            raise ValueError("clock must return a finite value")
        self._slots: dict[str, _Slot] = {
            self.RECEPTION_SLOT_ID: _Slot(
                self.RECEPTION_SLOT_ID, "reception", "idle", True,
                created_at=now, updated_at=now,
            ),
            self.BASE_EXECUTION_SLOT_ID: _Slot(
                self.BASE_EXECUTION_SLOT_ID, "execution", "idle", True,
                created_at=now, updated_at=now,
            ),
        }
        self._next_execution_id = 2
        self._closed = False

    @staticmethod
    def _task_id(value: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > PeerSlotPool.MAX_TASK_ID_LENGTH:
            raise ValueError("task_id must be non-empty text up to 128 characters")
        return value.strip()

    def _now(self) -> float:
        value = float(self._clock())
        if not math.isfinite(value):
            raise ValueError("clock must return a finite value")
        return value

    def add_execution_slot(self) -> str:
        with self._condition:
            if self._closed:
                raise PeerSlotError("slot pool is closed")
            current = sum(slot.role == "execution" for slot in self._slots.values())
            if current >= self.max_execution_slots:
                raise PeerSlotError("execution slot capacity is full")
            slot_id = f"execution-{self._next_execution_id:04d}"
            self._next_execution_id += 1
            now = self._now()
            self._slots[slot_id] = _Slot(slot_id, "execution", "idle", False,
                                         created_at=now, updated_at=now)
            self._condition.notify_all()
            return slot_id

    def acquire(self, task_id: str, *, timeout: float | None = None) -> dict[str, Any] | None:
        task_id = self._task_id(task_id)
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)) or timeout < 0:
                raise ValueError("timeout must be a finite non-negative number or None")
            deadline = self._now() + float(timeout)
        else:
            deadline = None
        with self._condition:
            if any(slot.task_id == task_id for slot in self._slots.values()):
                raise PeerSlotError("task already owns an execution slot")
            while True:
                if self._closed:
                    return None
                idle = next((slot for slot in self._slots.values()
                             if slot.role == "execution" and slot.state == "idle"), None)
                if idle is not None:
                    now = self._now()
                    idle.state, idle.task_id, idle.updated_at = "active", task_id, now
                    return self._serialize(idle)
                if deadline is not None:
                    remaining = deadline - self._now()
                    if remaining <= 0:
                        return None
                    self._condition.wait(remaining)
                else:
                    self._condition.wait()

    def release(self, slot_id: str, task_id: str) -> None:
        task_id = self._task_id(task_id)
        with self._condition:
            slot = self._slots.get(slot_id)
            if slot is None or slot.role != "execution":
                raise PeerSlotError("unknown execution slot")
            if slot.state != "active" or slot.task_id != task_id:
                raise PeerSlotError("slot/task ownership mismatch")
            now = self._now()
            slot.task_id = None
            slot.updated_at = now
            if slot.state == "draining":
                self._slots.pop(slot_id)
            else:
                slot.state = "idle"
            self._condition.notify_all()

    def remove_execution_slot(self, slot_id: str) -> str:
        with self._condition:
            slot = self._slots.get(slot_id)
            if slot is None or slot.role != "execution":
                raise PeerSlotError("unknown execution slot")
            if slot.protected:
                raise PeerSlotError("base execution slot cannot be removed")
            if slot.state == "active":
                slot.state = "draining"
                slot.updated_at = self._now()
                return "draining"
            if slot.state == "draining":
                return "draining"
            self._slots.pop(slot_id)
            self._condition.notify_all()
            return "removed"

    def mark_failed(self, slot_id: str, task_id: str) -> None:
        task_id = self._task_id(task_id)
        with self._condition:
            slot = self._slots.get(slot_id)
            if slot is None or slot.role != "execution" or slot.state != "active" or slot.task_id != task_id:
                raise PeerSlotError("slot/task ownership mismatch")
            slot.state, slot.task_id, slot.updated_at = "failed", None, self._now()
            self._condition.notify_all()

    def recover_execution_slot(self, slot_id: str) -> None:
        with self._condition:
            slot = self._slots.get(slot_id)
            if slot is None or slot.role != "execution" or slot.state != "failed":
                raise PeerSlotError("only a failed execution slot can be recovered")
            slot.state, slot.updated_at = "idle", self._now()
            self._condition.notify_all()

    @staticmethod
    def _serialize(slot: _Slot) -> dict[str, Any]:
        return {
            "slot_id": slot.slot_id, "role": slot.role, "state": slot.state,
            "protected": slot.protected, "task_id": slot.task_id,
            "created_at": slot.created_at, "updated_at": slot.updated_at,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return a detached snapshot; mutating it cannot mutate the live pool."""
        with self._condition:
            slots = [self._serialize(slot) for slot in sorted(self._slots.values(), key=lambda item: item.slot_id)]
            return {
                "base_pool_size": self.BASE_POOL_SIZE,
                "base_roles": {"reception": 1, "execution": 1},
                "max_execution_slots": self.max_execution_slots,
                "slot_count": len(slots),
                "execution_slot_count": sum(slot["role"] == "execution" for slot in slots),
                "closed": self._closed,
                "slots": slots,
            }

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


__all__ = ["PeerSlotError", "PeerSlotPool"]
