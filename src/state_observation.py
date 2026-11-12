"""Independent state-response and snapshot-acquisition interfaces.

The acquisition route accepts a producer callback but is not connected to any
video/GIF/image decoder; those adapters are a future, separate layer.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.rust_core import RustControlCore

_RUST_CORE = RustControlCore()

class SnapshotPolicy:
    MIN_COUNT, MAX_COUNT, SCHEMA_VERSION = 12, 120, 1
    def __init__(self, path: str | Path | None = None, *, default_count: int = 24):
        self.path = Path(path) if path is not None else None
        self._count = self._validate_count(default_count)
        if self.path is not None and self.path.is_file():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError("invalid snapshot policy schema")
            self._count = self._validate_count(payload.get("count"))
    @classmethod
    def _validate_count(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("snapshot count must be an integer")  # noqa: TRY004 -- preserve established ValueError validation API.
        if not _RUST_CORE.snapshot_count_valid(value):
            raise ValueError(f"snapshot count must be between {cls.MIN_COUNT} and {cls.MAX_COUNT}")
        return value
    @property
    def count(self) -> int: return self._count
    def set_count(self, count: int) -> int:
        count = self._validate_count(count)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=".snapshot-policy-", suffix=".tmp", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(json.dumps({"schema_version": self.SCHEMA_VERSION, "count": count}, indent=2) + chr(10))
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise
        self._count = count
        return count
    def describe(self) -> dict[str, int]:
        return {"min_count": self.MIN_COUNT, "max_count": self.MAX_COUNT, "count": self.count,
                "validation_core": _RUST_CORE.implementation}

class SnapshotAcquisitionRoute:
    """Capture a bounded sample series without connecting media decoders."""

    DEFAULT_MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024
    DEFAULT_MAX_TOTAL_BYTES = 32 * 1024 * 1024
    HARD_MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024
    HARD_MAX_TOTAL_BYTES = 64 * 1024 * 1024

    @classmethod
    def _estimated_size(cls, value: Any, seen: set[int] | None = None) -> int:
        if value is None:
            return 0
        if isinstance(value, bool):
            return 1
        if isinstance(value, int):
            return max(1, (value.bit_length() + 7) // 8)
        if isinstance(value, float):
            return 8
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        if isinstance(value, (bytes, bytearray, memoryview)):
            return len(value)
        if seen is None:
            seen = set()
        identity = id(value)
        if identity in seen:
            return 0
        seen.add(identity)
        try:
            if hasattr(value, "numel") and callable(value.numel) and hasattr(value, "element_size"):
                return int(value.numel()) * int(value.element_size())
            dimensions = getattr(value, "size", None)
            mode = getattr(value, "mode", None)
            if isinstance(dimensions, tuple) and len(dimensions) == 2 and all(isinstance(v, int) for v in dimensions) and mode is not None:
                channels = {"1": 1, "L": 1, "P": 1, "LA": 2, "RGB": 3, "RGBA": 4, "CMYK": 4}.get(mode, 4)
                return max(0, dimensions[0]) * max(0, dimensions[1]) * channels
            nbytes = getattr(value, "nbytes", None)
            if isinstance(nbytes, int) and nbytes >= 0:
                return nbytes
            if isinstance(value, dict):
                return sum(cls._estimated_size(k, seen) + cls._estimated_size(v, seen) for k, v in value.items())
            if isinstance(value, (tuple, list, set, frozenset)):
                return sum(cls._estimated_size(item, seen) for item in value)
            return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"snapshot value type is not safely size-estimable: {type(value).__name__}") from exc
        finally:
            seen.discard(identity)

    def capture(
        self,
        provider: Callable[[int, int], Any],
        *,
        count: int = 24,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    ) -> dict[str, Any]:
        count = SnapshotPolicy._validate_count(count)
        if not callable(provider):
            raise TypeError("snapshot provider must be callable")
        for name, value, ceiling in (
            ("max_snapshot_bytes", max_snapshot_bytes, self.HARD_MAX_SNAPSHOT_BYTES),
            ("max_total_bytes", max_total_bytes, self.HARD_MAX_TOTAL_BYTES),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ceiling:
                raise ValueError(f"{name} must be an integer from 1 through {ceiling}")
        snapshots, sizes, total_bytes = [], [], 0
        for index in range(count):
            snapshot = provider(index, count)
            estimated = self._estimated_size(snapshot)
            if estimated > max_snapshot_bytes:
                raise ValueError(f"snapshot {index} exceeds per-snapshot byte budget")
            if total_bytes + estimated > max_total_bytes:
                raise ValueError("snapshot series exceeds aggregate byte budget")
            snapshots.append(copy.deepcopy(snapshot))
            sizes.append(estimated)
            total_bytes += estimated
        return {
            "status": "captured",
            "count": count,
            "snapshots": snapshots,
            "estimated_bytes": total_bytes,
            "snapshot_sizes_bytes": sizes,
            "route": "independent_snapshot_acquisition",
            "video_detector_connected": False,
            "gif_detector_connected": False,
        }

class StateResponseService:
    """Produce a read-only JSON-safe view of current model and runtime state."""
    def __init__(self, canonical_store: Any | None = None, *, snapshot_policy: SnapshotPolicy | None = None,
                 capabilities_provider: Callable[[], Any] | None = None, runtime_provider: Callable[[], Any] | None = None):
        self.canonical_store = canonical_store
        self.snapshot_policy = snapshot_policy or SnapshotPolicy()
        self.capabilities_provider, self.runtime_provider = capabilities_provider, runtime_provider
    def respond(self) -> dict[str, Any]:
        model_state = self.canonical_store.inspect() if self.canonical_store is not None else {
            "model_id": None, "revision": None, "fingerprint": None, "source_of_truth": "not_attached"}
        return {"schema_version": 1, "status": "ok",
                "runtime": self.runtime_provider() if self.runtime_provider else {"platform": platform.system(), "python": platform.python_version()},
                "model": model_state,
                "snapshot_acquisition": {**self.snapshot_policy.describe(), "route": "independent_snapshot_acquisition",
                                         "capture_performed": False, "connected_to_state_response": False,
                                         "connected_to_video": False, "connected_to_gif": False},
                "capabilities": self.capabilities_provider() if self.capabilities_provider else []}
