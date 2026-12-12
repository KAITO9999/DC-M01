"""Physical storage backing for logical HOT/WARM/COLD cognitive-memory tiers."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from time import monotonic, time
from typing import Any

from src.foundations.memory.tiered_store import (
    MemoryEntry,
    MemoryPayloadUnavailable,
    MemoryTier,
    TieredCognitiveMemory,
)


class DiskBackedTieredCognitiveMemory(TieredCognitiveMemory):
    """Keep HOT/WARM payloads in RAM and COLD payloads in persistent JSON files.

    COLD reads are transient unless promoted. Disk payloads are JSON-safe values;
    backend handles remain process-local and are never serialized.
    """

    SCHEMA_VERSION = 1

    def __init__(self, root: str | Path, *, hot_capacity: int = 128, warm_capacity: int = 2048) -> None:
        super().__init__(hot_capacity=hot_capacity, warm_capacity=warm_capacity)
        self.root = Path(root).expanduser().resolve()
        self.cold_root = self.root / "cold"
        self.manifest_path = self.root / "manifest.json"
        self.cold_root.mkdir(parents=True, exist_ok=True)
        self._load_manifest()

    def _cold_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.cold_root / f"{digest}.json"

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".cold-memory-", suffix=".tmp", dir=path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    @staticmethod
    def _encode_payload(value: Any) -> bytes:
        try:
            return json.dumps(
                value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError) as exc:
            raise ValueError("COLD cognitive-memory payload must be JSON-safe") from exc

    def _cold_file(self, entry: MemoryEntry) -> Path:
        if not entry.cold_ref:
            raise RuntimeError(f"COLD entry has no storage reference: {entry.key}")
        path = (self.root / entry.cold_ref).resolve()
        if self.root not in path.parents:
            raise RuntimeError(f"COLD payload reference escapes its store: {entry.key}")
        expected = self._cold_path(entry.key).resolve()
        if path != expected:
            raise RuntimeError(f"COLD payload reference does not match its key: {entry.key}")
        return path

    def _write_cold(self, entry: MemoryEntry) -> None:
        path = self._cold_path(entry.key)
        self._atomic_write(path, self._encode_payload(entry.value))
        entry.cold_ref = str(path.relative_to(self.root))
        entry.value = None
        entry.payload_resident = False

    def _read_cold(self, entry: MemoryEntry) -> Any:
        path = self._cold_file(entry)
        if not path.is_file():
            raise RuntimeError(f"COLD payload is missing: {entry.key}")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"COLD payload is unreadable: {entry.key}") from exc

    def _load_manifest(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("cold-memory manifest is unreadable") from exc
        if not isinstance(manifest, dict) or manifest.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("cold-memory manifest schema mismatch")
        rows = manifest.get("entries")
        if not isinstance(rows, list):
            raise TypeError("cold-memory manifest entries must be a list")
        seen_keys: set[str] = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("key"), str) or not row["key"]:
                raise ValueError("cold-memory manifest entry is malformed")
            if row["key"] in seen_keys:
                raise ValueError("cold-memory manifest contains duplicate keys")
            seen_keys.add(row["key"])
            cold_ref = row.get("cold_ref")
            if not isinstance(cold_ref, str):
                raise TypeError("cold-memory manifest storage reference is invalid")
            entry = MemoryEntry(
                key=row["key"], value=None, tier=MemoryTier.COLD,
                created_at=float(row.get("created_at", time())),
                last_access=float(row.get("last_access", time())),
                access_count=int(row.get("access_count", 0)),
                verified=bool(row.get("verified", False)),
                payload_available=bool(row.get("payload_available", True)),
                payload_resident=False,
                cold_ref=cold_ref,
            )
            self._entries[entry.key] = entry

    def _persist_manifest(self) -> None:
        rows = [
            {
                "key": entry.key,
                "created_at": entry.created_at,
                "last_access": entry.last_access,
                "access_count": entry.access_count,
                "verified": entry.verified,
                "payload_available": entry.payload_available,
                "cold_ref": entry.cold_ref,
            }
            for entry in sorted(self._entries.values(), key=lambda item: item.key)
            if entry.tier is MemoryTier.COLD
        ]
        payload = json.dumps(
            {"schema_version": self.SCHEMA_VERSION, "entries": rows},
            ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
        ).encode("utf-8") + b"\n"
        self._atomic_write(self.manifest_path, payload)

    def _enforce_capacity(self, tier: MemoryTier, *, exclude: str | None = None) -> None:
        TieredCognitiveMemory._enforce_capacity(self, tier, exclude=exclude)
        if tier is MemoryTier.HOT:
            TieredCognitiveMemory._enforce_capacity(self, MemoryTier.WARM, exclude=exclude)
        for entry in self._entries.values():
            if entry.tier is MemoryTier.COLD and entry.value is not None:
                entry.last_access = time()  # durable ordering must survive monotonic-clock resets
                self._write_cold(entry)
        self._persist_manifest()

    def mark_payload_stale(self, key: str) -> None:
        with self._lock:
            super().mark_payload_stale(key)
            self._persist_manifest()

    def mark_payload_current(self, key: str) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            if entry.tier is MemoryTier.COLD and entry.cold_ref:
                entry.payload_available = True
                entry.payload_resident = False
                self._persist_manifest()
                return
        super().mark_payload_current(key)

    def put(self, key: str, value: Any, *, tier: MemoryTier = MemoryTier.HOT,
            verified: bool = False) -> MemoryEntry:
        selected = MemoryTier(tier)
        if selected is MemoryTier.COLD:
            self._encode_payload(value)  # validate before mutating the index
        with self._lock:
            previous = self._entries.get(key)
            if selected is not MemoryTier.COLD and previous is not None and previous.cold_ref:
                self._cold_file(previous)  # validate before replacing the indexed record
            entry = super().put(key, value, tier=selected, verified=verified)
            if selected is not MemoryTier.COLD and entry.cold_ref:
                self._cold_file(entry).unlink(missing_ok=True)
                entry.cold_ref = None
            if selected is MemoryTier.COLD and entry.value is not None:
                self._write_cold(entry)
            self._persist_manifest()
            return entry

    def get(self, key: str, *, promote: bool = False) -> Any:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if entry.tier is not MemoryTier.COLD:
                return super().get(key, promote=promote)
            if not entry.payload_available:
                raise MemoryPayloadUnavailable(f"payload_not_current:{key}")
            value = self._read_cold(entry)
            entry.last_access = time()
            entry.access_count += 1
            if promote:
                old_ref = entry.cold_ref
                entry.value = value
                entry.payload_available = True
                entry.payload_resident = True
                entry.cold_ref = None
                entry.tier = MemoryTier.HOT
                if old_ref:
                    self._cold_file(MemoryEntry(key, None, MemoryTier.COLD, cold_ref=old_ref)).unlink(missing_ok=True)
                self._enforce_capacity(MemoryTier.HOT, exclude=key)
            self._persist_manifest()
            return value

    def move(self, key: str, tier: MemoryTier) -> MemoryEntry:
        target = MemoryTier(tier)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                raise KeyError(key)
            if target is MemoryTier.COLD:
                if entry.tier is not MemoryTier.COLD:
                    self._write_cold(entry)
                entry.tier = MemoryTier.COLD
                entry.last_access = time()
                self._persist_manifest()
                return entry
            if entry.tier is MemoryTier.COLD:
                value = self._read_cold(entry)
                old_ref = entry.cold_ref
                entry.value = value
                entry.payload_available = True
                entry.payload_resident = True
                entry.cold_ref = None
                if old_ref:
                    self._cold_file(MemoryEntry(key, None, MemoryTier.COLD, cold_ref=old_ref)).unlink(missing_ok=True)
            entry.tier = target
            entry.last_access = monotonic()
            self._enforce_capacity(target, exclude=key)
            self._persist_manifest()
            return entry

    def delete(self, key: str) -> MemoryEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            cold_path = self._cold_file(entry) if entry is not None and entry.cold_ref else None
            entry = self._entries.pop(key, None)
            if cold_path is not None:
                cold_path.unlink(missing_ok=True)
            self._persist_manifest()
            return entry

    def search_cold(
        self,
        query: str,
        *,
        scorer: Callable[[str, str], float],
        limit: int = 4,
        max_scan: int = 512,
    ) -> list[dict[str, Any]]:
        """Bounded relevance scan over COLD records without promoting their payloads."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 32:
            raise ValueError("limit must be an integer in [1, 32]")
        if isinstance(max_scan, bool) or not isinstance(max_scan, int) or not 1 <= max_scan <= 4096:
            raise ValueError("max_scan must be an integer in [1, 4096]")
        if not callable(scorer):
            raise TypeError("scorer must be callable")
        with self._lock:
            cold = sorted(
                (entry for entry in self._entries.values() if entry.tier is MemoryTier.COLD),
                key=lambda entry: (entry.last_access, entry.created_at), reverse=True,
            )[:max_scan]
            matches = []
            for entry in cold:
                if not entry.payload_available:
                    continue
                value = self._read_cold(entry)
                text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
                score = float(scorer(text, query))
                if not 0.0 <= score <= 1.0:
                    raise ValueError("scorer must return a value in [0, 1]")
                if score > 0:
                    matches.append({"key": entry.key, "value": value, "score": score,
                                    "tier": MemoryTier.COLD.value})
            matches.sort(key=lambda row: (-row["score"], row["key"]))
            return matches[:limit]

    def describe(self) -> dict[str, Any]:
        report = super().describe()
        report["storage_tiers"] = {
            "HOT": "RAM payload",
            "WARM": "RAM payload",
            "COLD": "persistent JSON payload; lazy read",
            "cold_store_root": str(self.cold_root),
            "cold_payloads_persisted": report["counts"][MemoryTier.COLD.value],
            "device_memory_managed_separately": True,
        }
        return report
