"""Verified demonstration snapshots with deduplication and utility-based retention."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.foundations.execution.trace_store import VerifiedToolTraceStore


class DemoSnapshotStore:
    SCHEMA_VERSION = 1
    MAX_SNAPSHOT_BYTES = 32 * 1024

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.parent.is_dir():
            raise FileNotFoundError(self.path.parent)

    @staticmethod
    def _canonical_hash(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def _content_payload(cls, payload: Mapping[str, Any]) -> dict[str, Any]:
        action = dict(payload["action"])
        action.pop("proposal_id", None)
        return {"goal": payload["goal"], "action": action,
                "observation": payload["observation"], "result": payload["result"],
                "evidence": payload["evidence"], "state_delta": payload["state_delta"]}

    @classmethod
    def _normalize(cls, row: Mapping[str, Any]) -> dict[str, Any]:
        fields = {"schema_version", "snapshot_id", "content_hash", "trace_id", "goal",
                  "action", "observation", "result", "evidence", "state_delta"}
        if not isinstance(row, Mapping) or set(row) != fields:
            raise ValueError("demo snapshot fields are invalid")
        if isinstance(row["schema_version"], bool) or row["schema_version"] != cls.SCHEMA_VERSION:
            raise ValueError("unsupported demo snapshot schema")
        for key in ("snapshot_id", "content_hash", "trace_id", "goal"):
            if not isinstance(row[key], str) or not row[key].strip() or len(row[key]) > 256:
                raise ValueError(f"demo snapshot {key} is invalid")
        for key in ("action", "observation", "result", "state_delta"):
            if not isinstance(row[key], Mapping):
                raise TypeError(f"demo snapshot {key} must be an object")
        evidence = row["evidence"]
        if not isinstance(evidence, list) or not evidence or len(evidence) > 8:
            raise ValueError("demo snapshot requires 1..8 evidence items")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 1024 for item in evidence):
            raise ValueError("demo snapshot evidence entries are invalid")
        normalized = {key: row[key] for key in fields}
        payload = cls._content_payload(normalized)
        if cls._canonical_hash(payload) != row["content_hash"]:
            raise ValueError("demo snapshot content hash mismatch")
        encoded = json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(encoded) > cls.MAX_SNAPSHOT_BYTES:
            raise ValueError("demo snapshot exceeds 32 KiB")
        return normalized

    def iter_snapshots(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open("rb") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            try:
                for number, line in enumerate(stream, 1):
                    try:
                        if not line.endswith(b"\n") or len(line) > self.MAX_SNAPSHOT_BYTES + 1:
                            raise ValueError("incomplete or oversized record")
                        rows.append(self._normalize(json.loads(line)))
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        raise ValueError(f"invalid demo snapshot line {number}: {exc}") from exc
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        return rows

    def capture_from_trace(self, trace_store: VerifiedToolTraceStore, trace_id: str) -> dict[str, Any]:
        if not isinstance(trace_store, VerifiedToolTraceStore):
            raise TypeError("trace_store must be a VerifiedToolTraceStore")
        if not isinstance(trace_id, str) or not trace_id:
            raise ValueError("trace_id must be non-empty text")
        matches = [row for row in trace_store.iter_records() if row["trace_id"] == trace_id]
        if len(matches) != 1:
            raise KeyError("verified trace was not found uniquely")
        trace = matches[0]
        if (trace["host_decision"]["status"] != "accepted" or not trace["host_decision"]["executed"]
                or trace["verification"]["status"] != "PASS" or not trace["verification"]["evidence"]):
            raise PermissionError("only accepted, executed and evidence-backed PASS traces can be captured")
        result = dict(trace["host_decision"]["result"])
        payload = {
            "trace_id": trace["trace_id"], "goal": trace["request"],
            "action": dict(trace["proposal"]), "observation": result,
            "result": {"verification": "PASS", "resource": dict(trace["resource"])},
            "evidence": list(trace["verification"]["evidence"]),
            "state_delta": result.get("state_delta", {}),
        }
        content_hash = self._canonical_hash(self._content_payload(payload))
        snapshot = {"schema_version": self.SCHEMA_VERSION, "snapshot_id": hashlib.sha256(
            content_hash.encode("utf-8")).hexdigest()[:32],
            "content_hash": content_hash, **payload}
        normalized = self._normalize(snapshot)
        line = json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with os.fdopen(fd, "r+b", closefd=False) as stream:
                for number, existing_line in enumerate(stream, 1):
                    try:
                        existing = self._normalize(json.loads(existing_line))
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        raise ValueError(f"invalid demo snapshot line {number}: {exc}") from exc
                    if existing["content_hash"] == content_hash:
                        return {"status": "deduplicated", "snapshot_id": existing["snapshot_id"],
                                "content_hash": content_hash}
                stream.seek(0, os.SEEK_END)
                stream.write(line)
                stream.flush()
                os.fsync(fd)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        return {"status": "captured", "snapshot_id": normalized["snapshot_id"],
                "content_hash": content_hash}

    @staticmethod
    def utility_reward(*, quality_delta: float, snapshot_count: int, target_count: int,
                       redundancy: float, storage_cost: float, decay_lambda: float = 0.25,
                       beta: float = 0.1, gamma: float = 0.1) -> float:
        values = {"quality_delta": quality_delta, "redundancy": redundancy,
                  "storage_cost": storage_cost, "decay_lambda": decay_lambda,
                  "beta": beta, "gamma": gamma}
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if any(values[name] < 0 for name in ("redundancy", "storage_cost", "decay_lambda", "beta", "gamma")):
            raise ValueError("cost and decay parameters must be non-negative")
        if isinstance(snapshot_count, bool) or not isinstance(snapshot_count, int) or snapshot_count < 0:
            raise ValueError("snapshot_count must be a non-negative integer")
        if isinstance(target_count, bool) or not isinstance(target_count, int) or target_count < 0:
            raise ValueError("target_count must be a non-negative integer")
        quality = float(quality_delta)
        over_budget = max(0, snapshot_count - target_count)
        return quality * math.exp(-float(decay_lambda) * over_budget) - float(beta) * float(redundancy) - float(gamma) * float(storage_cost)

    @staticmethod
    def evaluate_retention(windows: Sequence[Mapping[str, Any]], *, required_windows: int = 3,
                           minimum_samples: int = 20, success_threshold: float = 0.95,
                           reproduction_threshold: float = 0.90,
                           regression_ceiling: float = 0.05) -> dict[str, Any]:
        if isinstance(required_windows, bool) or not isinstance(required_windows, int) or required_windows < 2:
            raise ValueError("required_windows must be an integer >= 2")
        if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 1:
            raise ValueError("minimum_samples must be an integer >= 1")
        if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)):
            raise TypeError("windows must be a sequence")
        checked = []
        ids, datasets = set(), set()
        for index, row in enumerate(windows):
            fields = {"window_id", "dataset_id", "sample_count", "success_rate", "reproduction_rate", "regression_rate"}
            if not isinstance(row, Mapping) or set(row) not in {frozenset(fields), frozenset(fields | {"passed"})}:
                raise ValueError(f"retention window {index} fields are invalid")
            for key in ("window_id", "dataset_id"):
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError(f"retention window {index} {key} is invalid")
            if row["window_id"] in ids or row["dataset_id"] in datasets:
                raise ValueError("retention windows must use independent IDs and datasets")
            ids.add(row["window_id"])
            datasets.add(row["dataset_id"])
            samples = row["sample_count"]
            if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
                raise ValueError("sample_count must be a non-negative integer")
            metrics = {}
            for key in ("success_rate", "reproduction_rate", "regression_rate"):
                value = row[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
                    raise ValueError(f"{key} must be within [0, 1]")
                metrics[key] = float(value)
            passed = (samples >= minimum_samples and metrics["success_rate"] >= success_threshold
                      and metrics["reproduction_rate"] >= reproduction_threshold
                      and metrics["regression_rate"] <= regression_ceiling)
            checked.append({key: row[key] for key in fields} | {"passed": passed})
        stable = len(checked) >= required_windows and all(row["passed"] for row in checked[-required_windows:])
        return {"status": "stable" if stable else "provisional", "stable": stable,
                "required_windows": required_windows, "evaluated_windows": len(checked),
                "minimum_samples": minimum_samples, "thresholds": {
                    "success_rate": success_threshold, "reproduction_rate": reproduction_threshold,
                    "regression_rate_max": regression_ceiling}, "windows": checked,
                "retention_decision": "eligible_for_consolidation" if stable else "retain_as_provisional"}

    def write_consolidation_manifest(self, path: str | os.PathLike[str], *,
                                     retention_reports: Mapping[str, Mapping[str, Any]],
                                     utility_scores: Mapping[str, float], max_keep: int = 16) -> dict[str, Any]:
        if isinstance(max_keep, bool) or not isinstance(max_keep, int) or max_keep < 1:
            raise ValueError("max_keep must be an integer >= 1")
        snapshots = {row["snapshot_id"]: row for row in self.iter_snapshots()}
        eligible = []
        for snapshot_id, report in retention_reports.items():
            if snapshot_id not in snapshots or not isinstance(report, Mapping):
                continue
            thresholds = report.get("thresholds")
            windows = report.get("windows")
            if not isinstance(thresholds, Mapping) or not isinstance(windows, Sequence):
                continue
            verified_report = self.evaluate_retention(
                windows, required_windows=report.get("required_windows", 3),
                minimum_samples=report.get("minimum_samples", 20),
                success_threshold=thresholds.get("success_rate", 0.95),
                reproduction_threshold=thresholds.get("reproduction_rate", 0.90),
                regression_ceiling=thresholds.get("regression_rate_max", 0.05),
            )
            if verified_report["stable"] is not True or report.get("stable") is not True:
                continue
            score = utility_scores.get(snapshot_id)
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError("eligible snapshots require finite utility scores")
            eligible.append({"snapshot_id": snapshot_id, "content_hash": snapshots[snapshot_id]["content_hash"],
                             "utility_score": float(score)})
        eligible.sort(key=lambda row: (-row["utility_score"], row["snapshot_id"]))
        kept = eligible[:max_keep]
        manifest = {"schema_version": 1, "source_snapshot_count": len(snapshots),
                    "stable_candidate_count": len(eligible), "max_keep": max_keep,
                    "kept": kept, "discarded_from_manifest_only": [row["snapshot_id"] for row in eligible[max_keep:]],
                    "source_snapshots_deleted": False}
        target = Path(path).expanduser().resolve()
        if not target.parent.is_dir():
            raise FileNotFoundError(target.parent)
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return manifest


__all__ = ["DemoSnapshotStore"]
