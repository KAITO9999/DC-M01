"""Bridge logical cognitive-memory IDs to explicitly owned device buffers.

The logical memory owns identity and meaning. This registry owns backend allocations
and stores only opaque handles back into the logical record; it does not persist them.
"""
from __future__ import annotations

from collections.abc import Iterable
from threading import RLock
from typing import Any, Self

from src.foundations.memory.tiered_store import TieredCognitiveMemory


class ResidentMemoryStore:
    """Manage backend-resident vector buffers for existing logical memory records."""

    def __init__(self, executor: Any, cognitive_memory: TieredCognitiveMemory, *, backend: str = "GPU_VULKAN"):
        if not callable(getattr(executor, "create_resident_buffer", None)):
            raise TypeError("executor must expose create_resident_buffer")
        if not isinstance(cognitive_memory, TieredCognitiveMemory):
            raise TypeError("cognitive_memory must be TieredCognitiveMemory")
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError("backend must be a non-empty string")
        self.executor = executor
        self.cognitive_memory = cognitive_memory
        self.backend = backend.strip()
        self._buffers: dict[str, Any] = {}
        self._lock = RLock()

    def allocate(self, key: str, capacity_elements: int, *, data: Iterable[float] | None = None) -> Any:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        with self._lock:
            logical_records = {row["key"]: row for row in self.cognitive_memory.describe()["entries"]}
            if key not in logical_records:
                raise KeyError(f"logical memory record does not exist: {key}")
            if key not in self._buffers and self.backend in logical_records[key]["backend_residency"]:
                raise RuntimeError(f"backend handle already owned by another resident store: {key}")
            buffer = self.executor.create_resident_buffer(capacity_elements)
            try:
                if data is not None:
                    buffer.upload(data)
            except Exception:
                buffer.close()
                raise
            previous = self._buffers.get(key)
            try:
                self.cognitive_memory.attach_backend_handle(key, self.backend, buffer)
            except Exception:
                buffer.close()
                if previous is not None:
                    self._buffers.pop(key, None)
                    previous.close()
                raise
            self._buffers[key] = buffer
            if previous is not None:
                previous.close()
            return buffer

    def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._buffers:
                raise KeyError(key)
            return self._buffers[key]

    def release(self, key: str) -> bool:
        with self._lock:
            buffer = self._buffers.get(key)
            if buffer is None:
                return False
            try:
                self.cognitive_memory.detach_backend_handle(key, self.backend)
            except KeyError:
                # Logical record may already have been forgotten; device ownership still
                # requires deterministic release.
                pass
            finally:
                self._buffers.pop(key, None)
                buffer.close()
            return True

    def describe(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "resident_record_count": len(self._buffers),
                "logical_memory_owns_identity": True,
                "backend_owns_allocation": True,
                "handles_persisted": False,
                "records": sorted(self._buffers),
            }

    def close(self) -> None:
        with self._lock:
            for key in list(self._buffers):
                self.release(key)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


__all__ = ["ResidentMemoryStore"]
