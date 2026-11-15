"""Experimental self-reconfigurable workspace with a gated layout proposal."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.foundations.memory.store import MemoryStore

LAYOUTS: dict[str, list[str]] = {
    "default": ["prompt", "answer", "context", "plan", "scratch", "metadata", "history", "reserved"],
    "answer_first": ["answer", "prompt", "context", "plan", "scratch", "metadata", "history", "reserved"],
    "context_first": ["context", "prompt", "answer", "plan", "scratch", "metadata", "history", "reserved"],
    "task_packed": ["prompt", "answer", "plan", "context", "metadata", "scratch", "history", "reserved"],
}


class MemoryWorkspace:
    """Small key/value workspace whose physical slot assignment can be changed.

    The slot arrangement is a simulated, explicit memory layout, not a claim that
    Python can move PyTorch's internal tensors or OS-managed physical RAM.
    """

    def __init__(self, capacity: int = 8, layout_name: str = "default"):
        if capacity < 4:
            raise ValueError("capacity must be at least 4")
        if layout_name not in LAYOUTS:
            raise ValueError(f"unknown layout: {layout_name}")
        self.capacity = capacity
        self.layout_name = layout_name
        self.slot_order = self._slot_order(layout_name)
        self.slots: list[dict[str, Any] | None] = [None] * capacity
        self.reset_count = 0

    def _slot_order(self, layout_name: str) -> list[int]:
        names = LAYOUTS[layout_name]
        canonical = LAYOUTS["default"]
        selected = names[: self.capacity]
        return [canonical.index(name) for name in selected]

    def reconfigure(self, layout_name: str) -> None:
        if layout_name not in LAYOUTS:
            raise ValueError(f"unknown layout: {layout_name}")
        old_values = {item["key"]: item["value"] for item in self.slots if item is not None}
        self.layout_name = layout_name
        self.slot_order = self._slot_order(layout_name)
        self.slots = [None] * self.capacity
        for key, value in old_values.items():
            self.write(key, value)

    def write(self, key: str, value: Any) -> None:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        for physical_index, item in enumerate(self.slots):
            if item is not None and item["key"] == key:
                self.slots[physical_index] = {"key": key, "value": value}
                return
        preferred = self._preferred_index(key)
        candidates = [preferred] + [i for i in range(self.capacity) if i != preferred]
        for index in candidates:
            if self.slots[index] is None:
                self.slots[index] = {"key": key, "value": value}
                return
        raise MemoryError("workspace capacity exhausted")

    def _preferred_index(self, key: str) -> int:
        names = LAYOUTS[self.layout_name]
        try:
            logical_index = names.index(key)
        except ValueError:
            logical_index = len(names) - 1
        return logical_index % self.capacity

    def read(self, key: str) -> Any | None:
        for item in self.slots:
            if item is not None and item["key"] == key:
                return item["value"]
        return None

    def clear_slot(self, key: str) -> bool:
        """Clear one logical slot without resetting unrelated workspace contents."""
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        for physical_index, item in enumerate(self.slots):
            if item is not None and item["key"] == key:
                self.slots[physical_index] = None
                return True
        return False

    def reset_scratch(self) -> None:
        """Reset per-answer contents; keep layout metadata outside scratch state."""
        self.slots = [None] * self.capacity
        self.reset_count += 1

    def describe(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "layout_name": self.layout_name,
            "slot_order": self.slot_order,
            "occupied": sum(item is not None for item in self.slots),
            "reset_count": self.reset_count,
        }


@dataclass
class PromotionGate:
    required_consecutive: int = 10
    consecutive_correct: int = 0
    max_consecutive_correct: int = 0
    candidate_proposed: bool = False

    def observe(self, correct: bool, current_layout: str) -> dict[str, Any] | None:
        if correct:
            self.consecutive_correct += 1
            self.max_consecutive_correct = max(self.max_consecutive_correct, self.consecutive_correct)
        else:
            self.consecutive_correct = 0
            return None
        if self.consecutive_correct < self.required_consecutive or self.candidate_proposed:
            return None
        candidates = [name for name in LAYOUTS if name != current_layout]
        # Deterministic first proposal for auditability; never auto-apply it.
        proposal = {
            "current_layout": current_layout,
            "candidate_layout": candidates[0],
            "reason": f"{self.required_consecutive} consecutive exact numeric answers",
            "consecutive_correct": self.consecutive_correct,
            "auto_applied": False,
        }
        self.candidate_proposed = True
        return proposal


class LayoutController:
    def __init__(self, store: MemoryStore, snapshot_name: str = "self_memory_audit"):
        self.store = store
        self.snapshot_name = snapshot_name

    def record_candidate(self, candidate: dict[str, Any]) -> None:
        try:
            state = self.store.load_snapshot(self.snapshot_name)
        except FileNotFoundError:
            state = {
                "schema_version": 1,
                "candidates": [],
                "memory_reset_removal_candidate": True,
                "memory_reset_note": "Scratch memory is reset after every test; consider removing this reset after isolation/recovery tests pass.",
            }
        state.setdefault("candidates", []).append(candidate)
        state["memory_reset_removal_candidate"] = True
        self.store.save_snapshot(self.snapshot_name, state)
