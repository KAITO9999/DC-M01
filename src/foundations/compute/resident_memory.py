"""Bridge logical cognitive-memory IDs to explicitly owned device buffers.

The logical memory owns identity and meaning. This registry owns backend allocations
and stores only opaque handles back into the logical record; it does not persist them.
"""
from __future__ import annotations

from collections.abc import Iterable
from threading import RLock
from typing import Any, Self

from src.foundations.compute.placement_ledger import PlacementLedger
from src.foundations.memory.tiered_store import MemoryTier, TieredCognitiveMemory


class ResidentMemoryStore:
    """Manage backend-resident vector buffers for existing logical memory records."""

    def __init__(self, executor: Any, cognitive_memory: TieredCognitiveMemory, *, backend: str = "GPU_VULKAN",
                 placement_ledger: PlacementLedger | None = None):
        if not callable(getattr(executor, "create_resident_buffer", None)):
            raise TypeError("executor must expose create_resident_buffer")
        if not isinstance(cognitive_memory, TieredCognitiveMemory):
            raise TypeError("cognitive_memory must be TieredCognitiveMemory")
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError("backend must be a non-empty string")
        self.executor = executor
        self.cognitive_memory = cognitive_memory
        self.backend = backend.strip()
        self.placement_ledger = placement_ledger
        self._placement_backend = self._resolve_placement_backend(self.backend) if placement_ledger else None
        self._buffers: dict[str, Any] = {}
        self._quarantined: list[Any] = []
        self._lock = RLock()

    @staticmethod
    def _release_buffer(buffer: Any) -> None:
        release = getattr(buffer, "release", None)
        if callable(release):
            try:
                release()
                return
            except (RuntimeError, OSError):
                # A failed cache return must not leak the native allocation.
                buffer.close()
                return
        buffer.close()

    @staticmethod
    def _resolve_placement_backend(backend: str) -> str:
        normalized = backend.upper()
        if "NPU" in normalized or "HTP" in normalized or "QNN" in normalized:
            return "NPU"
        if any(token in normalized for token in ("GPU", "VULKAN", "WGPU", "OPENCL")):
            return "GPU"
        if "CPU" in normalized or "RUST" in normalized:
            return "CPU"
        raise ValueError(f"cannot map resident backend to placement ledger: {backend}")

    def allocate(self, key: str, capacity_elements: int, *, data: Iterable[float] | None = None,
                 element_size_bytes: int | None = None) -> Any:
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        with self._lock:
            logical_records = {row["key"]: row for row in self.cognitive_memory.describe()["entries"]}
            if key not in logical_records:
                raise KeyError(f"logical memory record does not exist: {key}")
            if key not in self._buffers and self.backend in logical_records[key]["backend_residency"]:
                raise RuntimeError(f"backend handle already owned by another resident store: {key}")
            values = list(data) if data is not None else None
            byte_length = 0
            placement_state = None
            if self.placement_ledger is not None:
                try:
                    placement_state = self.placement_ledger.describe(key)
                except KeyError:
                    placement_state = self.placement_ledger.register(key)
                if data is None and placement_state["generation"] > 0:
                    raise ValueError("replacement requires initialized data to preserve the canonical mirror")
                if data is not None:
                    if self._placement_backend == "CPU":
                        raise ValueError("resident upload ledger requires a device backend")
                    if isinstance(element_size_bytes, bool) or not isinstance(element_size_bytes, int) or element_size_bytes < 1:
                        raise ValueError("element_size_bytes is required and must be positive when ledgering uploads")
                    if len(values) != capacity_elements:
                        raise ValueError("ledgered upload must initialize the full resident buffer capacity")
                    byte_length = len(values) * element_size_bytes
            reusable_factory = getattr(self.executor, "create_reusable_resident_buffer", None)
            if values is not None and len(values) == capacity_elements and callable(reusable_factory):
                buffer = reusable_factory(capacity_elements)
            else:
                buffer = self.executor.create_resident_buffer(capacity_elements)
            sync_token = None
            try:
                if self.placement_ledger is not None and byte_length:
                    self.placement_ledger.mark_write(key, "CPU", offset=0, length=byte_length,
                                                     replace_extent=True)
                    sync_token = self.placement_ledger.begin_sync(key, self._placement_backend, direction="upload")
            except Exception:
                buffer.close()
                raise
            try:
                if values is not None:
                    buffer.upload(values)
                if sync_token is not None:
                    wait_idle = getattr(self.executor, "wait_idle", None)
                    if not callable(wait_idle):
                        raise RuntimeError("resident_backend_missing_queue_wait")
                    wait_idle()
            except Exception:
                if sync_token is not None:
                    self.placement_ledger.complete_sync(sync_token, success=False)
                buffer.close()
                raise
            previous = self._buffers.get(key)
            try:
                self.cognitive_memory.attach_backend_handle(key, self.backend, buffer)
            except Exception:
                if sync_token is not None:
                    self.placement_ledger.complete_sync(sync_token, success=False)
                buffer.close()
                if previous is not None:
                    self._buffers.pop(key, None)
                    previous.close()
                raise
            self._buffers[key] = buffer
            if sync_token is not None:
                committed = self.placement_ledger.complete_sync(
                    sync_token, success=True, bytes_transferred=byte_length,
                )
                if not committed:
                    if previous is None:
                        self._buffers.pop(key, None)
                        try:
                            self.cognitive_memory.detach_backend_handle(key, self.backend)
                        except KeyError:
                            pass
                    else:
                        self._buffers[key] = previous
                        try:
                            self.cognitive_memory.attach_backend_handle(
                                key, self.backend, previous,
                            )
                        finally:
                            self._release_buffer(buffer)
                    if previous is None:
                        self._release_buffer(buffer)
                    raise RuntimeError(f"resident_upload_stale:{key}")
            if previous is not None:
                self._release_buffer(previous)
            return buffer

    def get(self, key: str) -> Any:
        with self._lock:
            if key not in self._buffers:
                raise KeyError(key)
            if self.placement_ledger is not None:
                state = self.placement_ledger.describe(key)
                # Generation zero represents a newly allocated, empty buffer; there
                # is no canonical byte range to mirror until the first write.
                if state["generation"] > 0 and state["versions"][self._placement_backend] != state["generation"]:
                    raise RuntimeError(f"resident mirror is stale: {key}")
            return self._buffers[key]

    def release(self, key: str) -> bool:
        with self._lock:
            buffer = self._buffers.get(key)
            if buffer is None:
                return False
            if self.placement_ledger is not None:
                self.placement_ledger.drop_mirror(key, self._placement_backend)
            try:
                self.cognitive_memory.detach_backend_handle(key, self.backend)
            except KeyError:
                # Logical record may already have been forgotten; device ownership still
                # requires deterministic release.
                pass
            finally:
                self._buffers.pop(key, None)
                self._release_buffer(buffer)
            return True

    def mark_device_write(
        self, key: str, *, offset: int, length: int, replace_extent: bool = False,
    ) -> int:
        """Mark a completed device-side write as authoritative for this generation.

        Call only after the backend operation has completed successfully. This records
        ownership/version state; it does not execute a kernel or move bytes.
        """
        if self.placement_ledger is None or self._placement_backend in {None, "CPU"}:
            raise RuntimeError("device write tracking requires a device placement ledger")
        with self._lock:
            if key not in self._buffers:
                raise KeyError(key)
            return self.placement_ledger.mark_write(
                key, self._placement_backend, offset=offset, length=length,
                replace_extent=replace_extent,
            )

    def sync_to_cpu(self, key: str, *, element_size_bytes: int = 4) -> list[float]:
        """Read the authoritative device buffer back into the logical CPU snapshot."""
        if self.placement_ledger is None or self._placement_backend in {None, "CPU"}:
            raise RuntimeError("device readback requires a device placement ledger")
        if isinstance(element_size_bytes, bool) or not isinstance(element_size_bytes, int) or element_size_bytes < 1:
            raise ValueError("element_size_bytes must be a positive integer")
        with self._lock:
            if key not in self._buffers:
                raise KeyError(key)
            token = self.placement_ledger.begin_sync(
                key, self._placement_backend, direction="download",
            )
            try:
                buffer = self._buffers[key]
                read = getattr(buffer, "read", None)
                if not callable(read):
                    raise TypeError("resident buffer must expose read() for device readback")
                values = list(read())
                records = {
                    row["key"]: row for row in self.cognitive_memory.describe()["entries"]
                }
                record = records.get(key)
                if record is None:
                    raise KeyError(f"logical memory record does not exist: {key}")

                def apply_readback() -> None:
                    self.cognitive_memory.put(
                        key, values, tier=MemoryTier(record["tier"]),
                        verified=record["verified"],
                    )

                byte_count = len(values) * element_size_bytes
                if not self.placement_ledger.complete_sync(
                    token, success=True, bytes_transferred=byte_count,
                    apply=apply_readback,
                ):
                    raise RuntimeError(f"device_readback_stale:{key}")
            except Exception:
                try:
                    self.placement_ledger.complete_sync(token, success=False)
                except ValueError:
                    # The successful-sync path may already have consumed the token
                    # before an apply callback raised.
                    pass
                try:
                    self.cognitive_memory.mark_payload_stale(key)
                except (KeyError, RuntimeError, OSError):
                    pass
                raise
            return values

    def describe(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "resident_record_count": len(self._buffers),
                "quarantined_record_count": len(self._quarantined),
                "logical_memory_owns_identity": True,
                "backend_owns_allocation": True,
                "handles_persisted": False,
                "records": sorted(self._buffers),
                "placement_ledger": ({key: self.placement_ledger.describe(key) for key in sorted(self._buffers)}
                                     if self.placement_ledger is not None else None),
                "buffer_cache": (self.executor.resident_buffer_cache_metrics()
                                  if callable(getattr(self.executor, "resident_buffer_cache_metrics", None))
                                  else None),
            }

    def quarantine(self, key: str) -> bool:
        """Detach a suspect allocation without returning it to the reusable cache."""
        with self._lock:
            buffer = self._buffers.get(key)
            if buffer is None:
                return False
            if self.placement_ledger is not None:
                self.placement_ledger.drop_mirror(key, self._placement_backend)
            self._buffers.pop(key, None)
            try:
                self.cognitive_memory.detach_backend_handle(key, self.backend)
            except KeyError:
                pass
            self._quarantined.append(buffer)
            return True

    def close(self) -> None:
        with self._lock:
            for key in list(self._buffers):
                self.release(key)
            for buffer in self._quarantined:
                close = getattr(buffer, "close", None)
                if callable(close):
                    close()
                else:
                    self._release_buffer(buffer)
            self._quarantined.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


__all__ = ["ResidentMemoryStore"]
