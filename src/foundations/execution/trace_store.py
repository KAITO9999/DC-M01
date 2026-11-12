"""Append-only execution traces; only explicitly verified actions become training data."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import uuid
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.foundations.execution.actions import SafeAgentActionGateway


class TraceCorruptionError(ValueError):
    pass


class VerifiedToolTraceStore:
    SCHEMA_VERSION = 1
    MAX_RECORD_BYTES = 64 * 1024
    RESOURCE_FIELDS = frozenset({"wall_ms", "cpu_ms", "sync_ms", "memory_bytes", "transfer_bytes"})

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.parent.is_dir():
            raise FileNotFoundError(self.path.parent)

    @staticmethod
    def _json_copy(value: Any, name: str) -> Any:
        try:
            return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite JSON data") from exc

    @classmethod
    def _normalize(cls, row: Mapping[str, Any]) -> dict[str, Any]:
        fields = {"schema_version", "trace_id", "created_at", "request", "proposal", "host_decision", "verification", "resource"}
        if not isinstance(row, Mapping) or set(row) != fields:
            raise ValueError("trace record fields are invalid")
        version = row["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int) or version != cls.SCHEMA_VERSION:
            raise ValueError("unsupported trace schema version")
        trace_id, created_at, request = row["trace_id"], row["created_at"], row["request"]
        if not isinstance(trace_id, str) or not trace_id or len(trace_id) > 64:
            raise ValueError("trace_id is invalid")
        if not isinstance(created_at, str) or not created_at or len(created_at) > 64:
            raise ValueError("created_at is invalid")
        if not isinstance(request, str) or not request.strip() or len(request) > 8192:
            raise ValueError("request must be non-empty text up to 8192 characters")
        proposal = SafeAgentActionGateway.validate_proposal(row["proposal"])
        host = row["host_decision"]
        if not isinstance(host, Mapping) or set(host) != {"status", "executed", "result"}:
            raise ValueError("host_decision fields are invalid")
        status, executed = host["status"], host["executed"]
        if status not in {"accepted", "rejected", "pending"} or not isinstance(executed, bool):
            raise ValueError("host_decision status/executed is invalid")
        if status != "accepted" and executed:
            raise ValueError("rejected or pending actions cannot be executed")
        result = cls._json_copy(host["result"], "host result")
        if not isinstance(result, Mapping) or len(json.dumps(result).encode("utf-8")) > 16 * 1024:
            raise ValueError("host result must be an object within 16 KiB")
        verification = row["verification"]
        if not isinstance(verification, Mapping) or set(verification) != {"status", "verifier", "evidence"}:
            raise ValueError("verification fields are invalid")
        verdict, verifier, evidence = verification["status"], verification["verifier"], verification["evidence"]
        if verdict not in {"PASS", "FAIL", "UNVERIFIED"}:
            raise ValueError("verification status is invalid")
        if not isinstance(verifier, str) or not verifier.strip() or len(verifier) > 128:
            raise ValueError("verification verifier is invalid")
        if (not isinstance(evidence, list) or len(evidence) > 8
                or any(not isinstance(item, str) or not item.strip() or len(item) > 1024 for item in evidence)):
            raise ValueError("verification evidence is invalid")
        if verdict == "PASS" and (status != "accepted" or not executed or not evidence):
            raise ValueError("PASS requires an accepted, executed action and evidence")
        resource = row["resource"]
        if not isinstance(resource, Mapping) or any(key not in cls.RESOURCE_FIELDS for key in resource):
            raise ValueError("resource fields are invalid")
        normalized_resource = {}
        for key, value in resource.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"resource metric {key} must be finite and non-negative")
            if key.endswith("_bytes") and not isinstance(value, int):
                raise ValueError(f"resource metric {key} must be an integer")
            normalized_resource[key] = value
        return {
            "schema_version": cls.SCHEMA_VERSION, "trace_id": trace_id, "created_at": created_at,
            "request": request, "proposal": proposal,
            "host_decision": {"status": status, "executed": executed, "result": dict(result)},
            "verification": {"status": verdict, "verifier": verifier.strip(), "evidence": list(evidence)},
            "resource": normalized_resource,
        }

    def record(
        self, *, request: str, proposal: Mapping[str, Any], host_decision: Mapping[str, Any],
        verification: Mapping[str, Any], resource: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if resource is not None and not isinstance(resource, Mapping):
            raise TypeError("resource must be a mapping or None")
        row = self._normalize({
            "schema_version": self.SCHEMA_VERSION, "trace_id": uuid.uuid4().hex,
            "created_at": datetime.now(UTC).isoformat(), "request": request,
            "proposal": proposal, "host_decision": host_decision,
            "verification": verification, "resource": dict(resource) if resource is not None else {},
        })
        line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(line) > self.MAX_RECORD_BYTES:
            raise ValueError("trace record exceeds 64 KiB")
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            payload = line + b"\n"
            offset = 0
            while offset < len(payload):
                size = os.write(fd, payload[offset:])
                if size <= 0:
                    raise OSError("trace append stalled")
                offset += size
            os.fsync(fd)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        return row

    def iter_records(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("rb") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            try:
                for number, line in enumerate(stream, 1):
                    try:
                        if not line.endswith(b"\n") or len(line) > self.MAX_RECORD_BYTES + 1:
                            raise ValueError("incomplete or oversized line")
                        yield self._normalize(json.loads(line))
                    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
                        raise TraceCorruptionError(f"invalid trace line {number}: {exc}") from exc
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def iter_training_samples(self) -> Iterator[dict[str, Any]]:
        for row in self.iter_records():
            if row["host_decision"]["status"] != "accepted" or not row["host_decision"]["executed"] or row["verification"]["status"] != "PASS":
                continue
            yield {
                "task_family": "tool_action", "prompt": row["request"],
                "completion": json.dumps(row["proposal"], ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                "source": "verified_tool_trace", "trace_id": row["trace_id"],
                "evidence": list(row["verification"]["evidence"]),
            }

    def export_training_jsonl(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        target = Path(path).expanduser().resolve()
        if target == self.path:
            raise ValueError("training export cannot overwrite trace source")
        if not target.parent.is_dir():
            raise FileNotFoundError(target.parent)
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        digest, count = hashlib.sha256(), 0
        try:
            with os.fdopen(fd, "wb") as stream:
                for sample in self.iter_training_samples():
                    if count:
                        digest.update(b"\n")
                    line = json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    stream.write(line + b"\n")
                    digest.update(line)
                    count += 1
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return {"path": str(target), "sample_count": count, "sha256": digest.hexdigest(), "atomic_replace": True}


__all__ = ["TraceCorruptionError", "VerifiedToolTraceStore"]
