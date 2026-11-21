"""Immutable, hash-verified composite snapshots with separately authorized restore."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def _canonical_bytes(value: Any, name: str) -> bytes:
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite JSON-compatible values") from exc


def _copy_json(value: Any, name: str) -> Any:
    return json.loads(_canonical_bytes(value, name).decode("utf-8"))


class SnapshotIntegrityError(ValueError):
    """Raised when a stored snapshot differs from its immutable content hash."""


class SnapshotRestoreRejected(RuntimeError):
    """Raised when a host-authorized restore cannot be safely applied."""


class ImmutableSnapshotStore:
    """Capture read-only state. Restoring it is an explicit, host-owned operation."""

    VERSION = 1
    MAX_SNAPSHOTS = 4096
    MAX_COMPONENTS = 128
    MAX_BYTES = 16 * 1024 * 1024

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @staticmethod
    def _snapshot_id(value: str) -> str:
        if not isinstance(value, str) or not value or len(value) > 128:
            raise ValueError("snapshot_id must be a non-empty bounded string")
        if any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in value):
            raise ValueError("snapshot_id contains unsupported path characters")
        return value

    def create(
        self,
        scope: str,
        components: Mapping[str, Any],
        *,
        component_revisions: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
        snapshot_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(scope, str) or not scope.strip() or len(scope) > 256:
            raise ValueError("scope must be a non-empty bounded string")
        if not isinstance(components, Mapping) or not components or len(components) > self.MAX_COMPONENTS:
            raise ValueError("components must be a non-empty mapping of at most 128 entries")
        if not isinstance(component_revisions, Mapping) or set(component_revisions) != set(components):
            raise ValueError("component_revisions must exactly match snapshot components")
        clean_components: dict[str, Any] = {}
        clean_revisions: dict[str, Any] = {}
        for name, state in components.items():
            if not isinstance(name, str) or not name.strip() or len(name) > 128:
                raise ValueError("component names must be non-empty bounded strings")
            clean_components[name] = _copy_json(state, f"component {name}")
            clean_revisions[name] = _copy_json(component_revisions[name], f"revision {name}")
        clean_metadata = _copy_json(dict(metadata or {}), "snapshot metadata")
        identity = self._snapshot_id(snapshot_id or uuid.uuid4().hex)
        now = time.time()
        body = {
            "version": self.VERSION,
            "snapshot_id": identity,
            "scope": scope.strip(),
            "created_at": now,
            "component_revisions": clean_revisions,
            "components": clean_components,
            "metadata": clean_metadata,
        }
        raw_body = _canonical_bytes(body, "snapshot")
        if len(raw_body) > self.MAX_BYTES:
            raise ValueError("snapshot exceeds the 16 MiB source-state limit")
        digest = hashlib.sha256(raw_body).hexdigest()
        envelope = {"snapshot": body, "sha256": digest}
        raw = json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        target = self.root / f"{identity}.json"
        with self._lock:
            if target.exists():
                raise FileExistsError(f"snapshot is immutable and already exists: {identity}")
            existing = sum(1 for p in self.root.glob("*.json") if p.is_file())
            if existing >= self.MAX_SNAPSHOTS:
                raise RuntimeError("snapshot store capacity is full")
            fd, temporary = tempfile.mkstemp(prefix=".snapshot-", suffix=".tmp", dir=self.root)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                # Hard-link creation is atomic and refuses to overwrite an existing name.
                os.link(temporary, target)
                os.unlink(temporary)
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
        return {"snapshot_id": identity, "scope": scope.strip(), "sha256": digest,
                "component_names": sorted(clean_components), "bytes": len(raw_body)}

    def read(self, snapshot_id: str) -> dict[str, Any]:
        identity = self._snapshot_id(snapshot_id)
        path = self.root / f"{identity}.json"
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise KeyError(f"unknown snapshot: {identity}") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise SnapshotIntegrityError(f"snapshot is unreadable: {identity}") from exc
        if not isinstance(envelope, dict) or not isinstance(envelope.get("snapshot"), dict):
            raise SnapshotIntegrityError("snapshot envelope is invalid")
        body = envelope["snapshot"]
        if body.get("version") != self.VERSION or body.get("snapshot_id") != identity:
            raise SnapshotIntegrityError("snapshot version or identity is invalid")
        calculated = hashlib.sha256(_canonical_bytes(body, "stored snapshot")).hexdigest()
        if not isinstance(envelope.get("sha256"), str) or calculated != envelope["sha256"]:
            raise SnapshotIntegrityError("snapshot content hash mismatch")
        return _copy_json(envelope, "snapshot envelope")

    def restore(
        self,
        snapshot_id: str,
        *,
        host_authorized: bool,
        expected_current_revision: Any,
        current_revision: Any,
        apply_compare_and_swap: Callable[[dict[str, Any], Any], bool],
    ) -> dict[str, Any]:
        """Apply a full composite state through host callback using a revision CAS.

        The callback must atomically verify expected_current_revision and apply
        the supplied components. This store never mutates live component state.
        """
        if not isinstance(host_authorized, bool) or not host_authorized:
            raise SnapshotRestoreRejected("host authorization is required for snapshot restoration")
        if _canonical_bytes(expected_current_revision, "expected current revision") != _canonical_bytes(
            current_revision, "current revision"
        ):
            raise SnapshotRestoreRejected("current state revision changed; restore was not applied")
        if not callable(apply_compare_and_swap):
            raise TypeError("apply_compare_and_swap must be a host callback")
        envelope = self.read(snapshot_id)
        snapshot = envelope["snapshot"]
        payload = _copy_json(snapshot["components"], "restore components")
        if apply_compare_and_swap(payload, _copy_json(expected_current_revision, "expected revision")) is not True:
            raise SnapshotRestoreRejected("host compare-and-swap refused snapshot restoration")
        return {
            "restored": True,
            "snapshot_id": snapshot_id,
            "scope": snapshot["scope"],
            "sha256": envelope["sha256"],
            "component_names": sorted(payload),
            "restore_authority": "host_compare_and_swap",
        }

    def list_snapshots(self) -> list[dict[str, Any]]:
        result = []
        for path in sorted(self.root.glob("*.json")):
            identity = path.stem
            try:
                envelope = self.read(identity)
            except (KeyError, SnapshotIntegrityError):
                result.append({"snapshot_id": identity, "integrity": "invalid"})
                continue
            body = envelope["snapshot"]
            result.append({
                "snapshot_id": identity,
                "scope": body["scope"],
                "created_at": body["created_at"],
                "sha256": envelope["sha256"],
                "integrity": "verified",
                "component_names": sorted(body["components"]),
            })
        return result


__all__ = [
    "ImmutableSnapshotStore",
    "SnapshotIntegrityError",
    "SnapshotRestoreRejected",
]
