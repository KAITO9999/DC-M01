"""Cognitive-memory tiers independent from OS/device memory placement.

HOT/WARM/COLD express access frequency and lifetime, never CPU/GPU/SSD identity.
The backing payload can be bytes or JSON-like values; physical residency belongs to
an execution backend and is tracked separately by its opaque handle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from time import monotonic
from typing import Any


class MemoryPayloadUnavailable(RuntimeError):
    """A logical memory record exists, but its current payload is unavailable here."""


class MemoryTier(str, Enum):
    HOT = "HOT"
    WARM = "WARM"
    COLD = "COLD"


@dataclass
class MemoryEntry:
    key: str
    value: Any
    tier: MemoryTier
    created_at: float = field(default_factory=monotonic)
    last_access: float = field(default_factory=monotonic)
    access_count: int = 0
    verified: bool = False
    payload_available: bool = True
    payload_resident: bool = True
    backend_handles: dict[str, Any] = field(default_factory=dict)
    cold_ref: str | None = None


class TieredCognitiveMemory:
    """Thread-safe logical memory with explicit promotion/demotion and no HW coupling."""

    def __init__(self, *, hot_capacity: int = 128, warm_capacity: int = 2048) -> None:
        if hot_capacity < 1 or warm_capacity < 1:
            raise ValueError("tier capacities must be positive")
        self.hot_capacity = hot_capacity
        self.warm_capacity = warm_capacity
        self._entries: dict[str, MemoryEntry] = {}
        self._lock = RLock()

    def put(self, key: str, value: Any, *, tier: MemoryTier = MemoryTier.HOT,
            verified: bool = False) -> MemoryEntry:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        tier = MemoryTier(tier)
        with self._lock:
            previous = self._entries.get(key)
            entry = MemoryEntry(key, value, tier, verified=bool(verified))
            if previous:
                entry.created_at = previous.created_at
                entry.last_access = previous.last_access
                entry.access_count = previous.access_count
                entry.backend_handles = previous.backend_handles
                entry.cold_ref = previous.cold_ref
            self._entries[key] = entry
            self._enforce_capacity(tier, exclude=key)
            return entry

    def get(self, key: str, *, promote: bool = False) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if not entry.payload_available:
                raise MemoryPayloadUnavailable(f"payload_not_resident:{key}")
            entry.last_access = monotonic()
            entry.access_count += 1
            if promote and entry.tier is not MemoryTier.HOT:
                entry.tier = MemoryTier.HOT
                self._enforce_capacity(MemoryTier.HOT, exclude=key)
            return entry.value

    def mark_payload_stale(self, key: str) -> None:
        """Keep any host backup bytes, but prevent reads as the current generation."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            entry.payload_available = False

    def payload_state(self, key: str) -> dict[str, bool]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return {"available": False, "resident": False}
            return {
                "available": entry.payload_available,
                "resident": entry.payload_resident,
            }

    def mark_payload_current(self, key: str) -> None:
        """Explicitly restore a resident host checkpoint after a controlled rollback."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            if not entry.payload_resident:
                raise RuntimeError(f"host_checkpoint_not_resident:{key}")
            entry.payload_available = True

    def move(self, key: str, tier: MemoryTier) -> MemoryEntry:
        tier = MemoryTier(tier)
        with self._lock:
            if key not in self._entries:
                raise KeyError(key)
            self._entries[key].tier = tier
            self._entries[key].last_access = monotonic()
            self._enforce_capacity(tier, exclude=key)
            return self._entries[key]

    def delete(self, key: str) -> MemoryEntry | None:
        """Remove one logical record without touching any backend-owned allocation."""
        with self._lock:
            return self._entries.pop(key, None)

    def attach_backend_handle(self, key: str, backend: str, handle: Any) -> None:
        """Associate opaque device residency without changing cognitive-memory identity."""
        if not backend:
            raise ValueError("backend must be non-empty")
        with self._lock:
            if key not in self._entries:
                raise KeyError(key)
            self._entries[key].backend_handles[backend] = handle

    def detach_backend_handle(self, key: str, backend: str) -> Any:
        with self._lock:
            if key not in self._entries:
                raise KeyError(key)
            return self._entries[key].backend_handles.pop(backend, None)

    def _enforce_capacity(self, tier: MemoryTier, *, exclude: str | None = None) -> None:
        capacity = self.hot_capacity if tier is MemoryTier.HOT else (
            self.warm_capacity if tier is MemoryTier.WARM else None
        )
        if capacity is None:
            return
        members = [e for e in self._entries.values() if e.tier is tier and e.key != exclude]
        while len(members) + int(exclude in self._entries and self._entries[exclude].tier is tier) > capacity:
            if not members:
                break
            victim = min(members, key=lambda e: (e.last_access, e.access_count, e.created_at))
            victim.tier = MemoryTier.WARM if tier is MemoryTier.HOT else MemoryTier.COLD
            members.remove(victim)

    def describe(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counts": {tier.value: sum(e.tier is tier for e in self._entries.values())
                           for tier in MemoryTier},
                "entries": [{"key": e.key, "tier": e.tier.value,
                             "access_count": e.access_count, "verified": e.verified,
                             "payload_available": e.payload_available,
                             "payload_resident": e.payload_resident,
                             "backend_residency": sorted(e.backend_handles)}
                            for e in sorted(self._entries.values(), key=lambda e: e.key)],
                "hardware_placement_managed_separately": True,
            }


__all__ = ["MemoryEntry", "MemoryPayloadUnavailable", "MemoryTier", "TieredCognitiveMemory"]
