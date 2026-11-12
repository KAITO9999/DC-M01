"""Evidence ledger for verified model-state delta progression.

A delta is only a promotion candidate after repeated verified success across
distinct execution conditions. This module records evidence; it never mutates
weights, compresses tensors, or quantizes a model by itself.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class DeltaProgressionLedger:
    """Append-only evidence ledger with conservative promotion gates."""

    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._records = self._load_records()

    @staticmethod
    def _required_text(name: str, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return value.strip()

    @staticmethod
    def _normalize_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
        if metrics is None:
            return {}
        if not isinstance(metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        normalized: dict[str, float] = {}
        for name, value in metrics.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("metric names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"metric {name!r} must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"metric {name!r} must be finite")
            normalized[name.strip()] = number
        return normalized

    @staticmethod
    def _assert_delta_identity(
        record: Mapping[str, Any],
        identities: Mapping[str, tuple[str, str]],
    ) -> None:
        delta_id = record["delta_id"]
        identity = (record["base_fingerprint"], record["target_fingerprint"])
        existing = identities.get(delta_id)
        if existing is not None and existing != identity:
            raise ValueError(
                f"delta_id {delta_id!r} has conflicting base/target fingerprints"
            )

    def _load_records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"corrupt evidence ledger at line {line_number}") from exc
                if not isinstance(record, dict) or record.get("schema_version") != self.SCHEMA_VERSION:
                    raise ValueError(f"unsupported evidence record at line {line_number}")
                self._validate_record(record)
                records.append(record)

        seen: dict[str, dict[str, Any]] = {}
        identities: dict[str, tuple[str, str]] = {}
        for record in records:
            self._assert_delta_identity(record, identities)
            identities[record["delta_id"]] = (
                record["base_fingerprint"],
                record["target_fingerprint"],
            )
            evidence_id = record["evidence_id"]
            if evidence_id in seen and seen[evidence_id] != record:
                raise ValueError(f"conflicting evidence_id {evidence_id!r} in ledger")
            seen[evidence_id] = record
        return records

    @classmethod
    def _validate_record(cls, record: Mapping[str, Any]) -> None:
        for key in (
            "delta_id",
            "base_fingerprint",
            "target_fingerprint",
            "condition_fingerprint",
            "evidence_id",
        ):
            cls._required_text(key, record.get(key))
        if not isinstance(record.get("success"), bool):
            raise ValueError("success must be a boolean")  # noqa: TRY004 -- preserve established ValueError validation API.
        if not isinstance(record.get("metrics", {}), dict):
            raise ValueError("metrics must be an object")  # noqa: TRY004 -- preserve established ValueError validation API.
        if isinstance(record.get("created_at_ns"), bool) or not isinstance(record.get("created_at_ns"), int):
            raise ValueError("created_at_ns must be an integer")  # noqa: TRY004 -- preserve established ValueError validation API.

    def record(
        self,
        *,
        delta_id: str,
        base_fingerprint: str,
        target_fingerprint: str,
        condition_fingerprint: str,
        success: bool,
        metrics: Mapping[str, Any] | None = None,
        evidence_id: str | None = None,
    ) -> dict[str, Any]:
        """Record one observed application/evaluation of a delta.

        condition_fingerprint should encode relevant execution conditions:
        task/input family, backend, state schema, precision, and evaluator
        revision. It must not be a vague label when cross-condition evidence
        is intended. A delta_id is permanently bound to one base/target pair.
        """
        values = {
            "delta_id": self._required_text("delta_id", delta_id),
            "base_fingerprint": self._required_text("base_fingerprint", base_fingerprint),
            "target_fingerprint": self._required_text("target_fingerprint", target_fingerprint),
            "condition_fingerprint": self._required_text("condition_fingerprint", condition_fingerprint),
        }
        if not isinstance(success, bool):
            raise ValueError("success must be a boolean")  # noqa: TRY004 -- preserve established ValueError validation API.
        if evidence_id is None:
            evidence_id = f"evidence-{time.time_ns()}"
        values["evidence_id"] = self._required_text("evidence_id", evidence_id)
        normalized_metrics = self._normalize_metrics(metrics)

        with self._lock:
            identities = {
                record["delta_id"]: (
                    record["base_fingerprint"],
                    record["target_fingerprint"],
                )
                for record in self._records
            }
            self._assert_delta_identity(values, identities)
            for existing in self._records:
                if existing["evidence_id"] == values["evidence_id"]:
                    proposed = {
                        "schema_version": self.SCHEMA_VERSION,
                        **values,
                        "success": success,
                        "metrics": normalized_metrics,
                        "created_at_ns": existing["created_at_ns"],
                    }
                    if existing != proposed:
                        raise ValueError("evidence_id already exists with different evidence")
                    return dict(existing)

            record = {
                "schema_version": self.SCHEMA_VERSION,
                **values,
                "success": success,
                "metrics": normalized_metrics,
                "created_at_ns": time.time_ns(),
            }
            self._validate_record(record)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._records.append(record)
            return dict(record)

    def promotion_status(
        self,
        delta_id: str,
        *,
        min_successes: int = 3,
        min_distinct_conditions: int = 2,
        max_failure_rate: float = 0.2,
    ) -> dict[str, Any]:
        """Return whether accumulated evidence permits a compaction trial.

        Eligibility is a gate, not a claim that compression/quantization is
        lossless. Candidate artifacts still require a separate evaluator and
        rollback-capable promotion transaction.
        """
        delta_id = self._required_text("delta_id", delta_id)
        if isinstance(min_successes, bool) or not isinstance(min_successes, int) or min_successes < 1:
            raise ValueError("min_successes must be a positive integer")
        if (
            isinstance(min_distinct_conditions, bool)
            or not isinstance(min_distinct_conditions, int)
            or min_distinct_conditions < 1
        ):
            raise ValueError("min_distinct_conditions must be a positive integer")
        if (
            isinstance(max_failure_rate, bool)
            or not isinstance(max_failure_rate, (int, float))
            or not math.isfinite(float(max_failure_rate))
            or not 0.0 <= float(max_failure_rate) <= 1.0
        ):
            raise ValueError("max_failure_rate must be finite and within [0, 1]")

        with self._lock:
            selected = [record for record in self._records if record["delta_id"] == delta_id]
        successes = [record for record in selected if record["success"]]
        failures = [record for record in selected if not record["success"]]
        conditions = {
            record["condition_fingerprint"]
            for record in successes
            if not record["condition_fingerprint"].startswith("incomplete:")
        }
        incomplete_condition_observations = sum(
            record["condition_fingerprint"].startswith("incomplete:") for record in successes
        )
        observation_count = len(selected)
        failure_rate = len(failures) / observation_count if observation_count else 0.0
        reasons = []
        if len(successes) < min_successes:
            reasons.append("insufficient_successes")
        if incomplete_condition_observations:
            reasons.append("condition_metadata_incomplete")
        if len(conditions) < min_distinct_conditions:
            reasons.append("insufficient_distinct_conditions")
        if failure_rate > float(max_failure_rate):
            reasons.append("failure_rate_exceeds_limit")

        return {
            "delta_id": delta_id,
            "eligible": not reasons,
            "observation_count": observation_count,
            "successful_observations": len(successes),
            "failed_observations": len(failures),
            "distinct_success_conditions": len(conditions),
            "incomplete_condition_observations": incomplete_condition_observations,
            "failure_rate": failure_rate,
            "requirements": {
                "min_successes": min_successes,
                "min_distinct_conditions": min_distinct_conditions,
                "max_failure_rate": float(max_failure_rate),
            },
            "reasons": reasons,
            "promotion_scope": "candidate_for_compaction_or_quantization_trial",
        }
