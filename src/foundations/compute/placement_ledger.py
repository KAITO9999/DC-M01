"""Versioned canonical-owner and device-mirror synchronization ledger."""
from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Any

_BACKENDS = frozenset({"CPU", "GPU", "NPU"})


class PlacementLedger:
    """Track logical versions and dirty byte ranges; never claim to move memory."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or not key or len(key) > 256:
            raise ValueError("key must be a non-empty string up to 256 characters")

    @staticmethod
    def _validate_range(offset: int, length: int) -> None:
        for name, value in (("offset", offset), ("length", length)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if length == 0:
            raise ValueError("length must be positive")

    def register(self, key: str, *, canonical_owner: str = "CPU") -> dict[str, Any]:
        self._validate_key(key)
        if canonical_owner not in _BACKENDS:
            raise ValueError("canonical_owner must be CPU, GPU, or NPU")
        with self._lock:
            if key in self._records:
                raise KeyError(f"placement record already exists: {key}")
            self._records[key] = {
                "generation": 0,
                "byte_size": 0,
                "canonical_owner": canonical_owner,
                "versions": {backend: (0 if backend == canonical_owner else None) for backend in _BACKENDS},
                "dirty_ranges": {backend: [] for backend in _BACKENDS},
                "transfer_bytes": 0,
                "sync_count": 0,
                "failed_sync_count": 0,
                "stale_sync_count": 0,
            }
            return self.describe(key)

    def mark_write(self, key: str, backend: str, *, offset: int, length: int,
                   replace_extent: bool = False) -> int:
        self._validate_range(offset, length)
        if not isinstance(replace_extent, bool):
            raise TypeError("replace_extent must be a boolean")
        if replace_extent and offset != 0:
            raise ValueError("replace_extent requires offset zero")
        if backend not in _BACKENDS:
            raise ValueError("backend must be CPU, GPU, or NPU")
        with self._lock:
            record = self._records[key]
            record["generation"] += 1
            generation = record["generation"]
            record["byte_size"] = (length if replace_extent else max(record["byte_size"], offset + length))
            record["canonical_owner"] = backend
            record["versions"][backend] = generation
            record["dirty_ranges"][backend] = []
            for target in _BACKENDS - {backend}:
                record["dirty_ranges"][target] = self._merge_ranges(
                    record["dirty_ranges"][target] + [{"offset": offset, "length": length}]
                )
            return generation

    @staticmethod
    def _merge_ranges(ranges: list[dict[str, int]]) -> list[dict[str, int]]:
        merged: list[list[int]] = []
        for item in sorted(ranges, key=lambda row: row["offset"]):
            start, end = item["offset"], item["offset"] + item["length"]
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return [{"offset": start, "length": end - start} for start, end in merged]

    def begin_sync(self, key: str, backend: str, *, direction: str) -> dict[str, Any]:
        if backend not in _BACKENDS or direction not in {"upload", "download"}:
            raise ValueError("backend or sync direction is invalid")
        if direction == "upload" and backend == "CPU":
            raise ValueError("upload target must be a device backend")
        if direction == "download" and backend == "CPU":
            raise ValueError("download source must be a device backend")
        with self._lock:
            record = self._records[key]
            expected_owner = "CPU" if direction == "upload" else backend
            if record["canonical_owner"] != expected_owner:
                raise RuntimeError(f"{direction} requires canonical owner {expected_owner}")
            target = backend if direction == "upload" else "CPU"
            token = {
                "token_id": uuid.uuid4().hex,
                "key": key,
                "backend": backend,
                "direction": direction,
                "generation": record["generation"],
                "target": target,
                "dirty_ranges": [dict(item) for item in record["dirty_ranges"][target]],
            }
            self._pending[token["token_id"]] = token
            return {key: value for key, value in token.items() if key != "token_id"} | {"token_id": token["token_id"]}

    def complete_sync(
        self, token: dict[str, Any], *, success: bool, bytes_transferred: int = 0,
        apply: Callable[[], None] | None = None,
    ) -> bool:
        if not isinstance(success, bool):
            raise TypeError("success must be a boolean")
        if apply is not None and not callable(apply):
            raise TypeError("apply must be callable")
        if isinstance(bytes_transferred, bool) or not isinstance(bytes_transferred, int) or bytes_transferred < 0:
            raise ValueError("bytes_transferred must be a non-negative integer")
        token_id = token.get("token_id") if isinstance(token, dict) else None
        with self._lock:
            pending = self._pending.get(token_id)
            if pending is None or pending != token:
                raise ValueError("unknown or altered sync token")
            del self._pending[token_id]
            if not success:
                self._records[pending["key"]]["failed_sync_count"] += 1
                return False
            record = self._records[pending["key"]]
            if record["generation"] != pending["generation"]:
                record["stale_sync_count"] += 1
                return False
            if apply is not None:
                try:
                    apply()
                except Exception:
                    record["failed_sync_count"] += 1
                    raise
            target = pending["target"]
            record["versions"][target] = pending["generation"]
            record["dirty_ranges"][target] = []
            if pending["direction"] == "download":
                record["canonical_owner"] = "CPU"
            record["transfer_bytes"] += bytes_transferred
            record["sync_count"] += 1
            return True

    def drop_mirror(self, key: str, backend: str) -> None:
        """Invalidate a released device mirror; never discard the canonical owner."""
        if backend not in _BACKENDS:
            raise ValueError("backend must be CPU, GPU, or NPU")
        with self._lock:
            record = self._records[key]
            if record["canonical_owner"] == backend:
                raise RuntimeError("cannot release the canonical device owner before downloading it")
            record["versions"][backend] = None
            size = record["byte_size"]
            record["dirty_ranges"][backend] = ([{"offset": 0, "length": size}] if size else [])

    def describe(self, key: str) -> dict[str, Any]:
        with self._lock:
            record = self._records[key]
            return {
                "key": key,
                "generation": record["generation"],
                "byte_size": record["byte_size"],
                "canonical_owner": record["canonical_owner"],
                "versions": dict(record["versions"]),
                "dirty_ranges": {backend: [dict(item) for item in ranges]
                                 for backend, ranges in record["dirty_ranges"].items()},
                "transfer_bytes": record["transfer_bytes"],
                "sync_count": record["sync_count"],
                "failed_sync_count": record["failed_sync_count"],
                "stale_sync_count": record["stale_sync_count"],
                "physical_memory_moved_by_ledger": False,
            }

    def forget(self, key: str) -> bool:
        with self._lock:
            if key not in self._records:
                return False
            del self._records[key]
            for token_id, token in list(self._pending.items()):
                if token["key"] == key:
                    del self._pending[token_id]
            return True


__all__ = ["PlacementLedger"]
