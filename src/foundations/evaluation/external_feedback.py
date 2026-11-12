"""Separate externally authored evaluation labels from model scoring."""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

WEIGHTS = {1: 1.5, 2: 1.25, 3: 1.0, 4: 0.75}
KINDS = {"evaluation", "correction"}
SOURCES = {"human_review", "external_tool", "dataset_annotation"}
OUTCOMES = {"correct", "incorrect", "partial", "unresolved", "corrected"}


def make_subject_id(row: Mapping[str, Any]) -> str:
    if not isinstance(row, Mapping):
        raise TypeError("row must be a mapping")
    explicit = row.get("external_feedback_subject_id") or row.get("sample_id")
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError("sample_id must be non-empty")
        value = explicit.strip()
        if value.startswith(("sample:", "sha256:")):
            return value
        return "sample:" + value
    prompt, completion = row.get("prompt"), row.get("completion")
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise ValueError("row needs prompt and completion strings")
    blob = json.dumps(
        {"prompt": prompt, "completion": completion},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ExternalFeedbackStore:
    """Append-only JSONL. Four levels are priority labels, never correctness scores."""

    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path, *, weight_multipliers=None):
        self.path = Path(path).expanduser()
        self.lock = threading.RLock()
        self.weights = dict(weight_multipliers or WEIGHTS)
        if set(self.weights) != {1, 2, 3, 4}:
            raise ValueError("exactly four weight levels are required")
        vals = [self.weights[i] for i in range(1, 5)]
        if (
            any(
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(v)
                or v <= 0
                for v in vals
            )
            or not vals[0] > vals[1] > vals[2] > vals[3]
        ):
            raise ValueError(
                "weight multipliers must be positive, finite and descending"
            )

    @staticmethod
    def _text(name, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty")
        return value.strip()

    def _read(self):
        if not self.path.exists():
            return []
        rows = []
        for n, line in enumerate(
            self.path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid feedback JSONL line {n}") from exc
            self._validate(row)
            rows.append(row)
        return rows

    @staticmethod
    def _validate(row):
        if not isinstance(row, dict) or row.get("schema_version") != 1:
            raise ValueError("unsupported feedback schema")
        for key in (
            "feedback_id",
            "subject_id",
            "kind",
            "source_type",
            "source_id",
            "evidence_ref",
        ):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{key} is required")
        if row["kind"] not in KINDS or row["source_type"] not in SOURCES:
            raise ValueError("feedback must come from an external source")
        if row.get("weight_level") not in (1, 2, 3, 4):
            raise ValueError("weight_level must be explicit 1..4")
        if row.get("outcome") not in OUTCOMES or not isinstance(
            row.get("verified"), bool
        ):
            raise ValueError("invalid outcome/verification")
        if row["kind"] == "correction" and not row.get("correction"):
            raise ValueError("correction text required")

    def append(
        self,
        *,
        subject_id,
        kind,
        source_type,
        source_id,
        evidence_ref,
        weight_level,
        outcome="unresolved",
        verified,
        correction=None,
        feedback_id=None,
        timestamp=None,
    ):
        subject_id = self._text("subject_id", subject_id)
        source_id = self._text("source_id", source_id)
        evidence_ref = self._text("evidence_ref", evidence_ref)
        if source_type == "model_self":
            raise ValueError(
                "external source is required; model self-evaluation is forbidden"
            )
        if source_type not in SOURCES or kind not in KINDS or outcome not in OUTCOMES:
            raise ValueError("invalid external feedback source/kind/outcome")
        if isinstance(weight_level, bool) or weight_level not in WEIGHTS:
            raise ValueError("weight_level must be explicitly 1..4")
        if not isinstance(verified, bool):
            raise ValueError("verified must be boolean")
        if kind == "correction":
            correction = self._text("correction", correction)
        elif correction is not None and not isinstance(correction, str):
            raise ValueError("correction must be text or None")
        when = float(time.time() if timestamp is None else timestamp)
        if not math.isfinite(when) or when < 0:
            raise ValueError("timestamp must be finite and non-negative")
        fid = (
            self._text("feedback_id", feedback_id)
            if feedback_id
            else hashlib.sha256(
                f"{subject_id}|{kind}|{source_id}|{evidence_ref}".encode()
            ).hexdigest()[:24]
        )
        row = {
            "schema_version": 1,
            "feedback_id": fid,
            "subject_id": subject_id,
            "kind": kind,
            "source_type": source_type,
            "source_id": source_id,
            "evidence_ref": evidence_ref,
            "weight_level": weight_level,
            "weight_multiplier": float(self.weights[weight_level]),
            "outcome": outcome,
            "verified": verified,
            "correction": correction,
            "timestamp": when,
        }
        self._validate(row)
        with self.lock:
            old = self._read()
            same_id = next((x for x in old if x["feedback_id"] == fid), None)
            if same_id:
                fields = (
                    "subject_id",
                    "kind",
                    "source_type",
                    "source_id",
                    "evidence_ref",
                    "weight_level",
                    "outcome",
                    "verified",
                    "correction",
                )
                if all(same_id[k] == row[k] for k in fields):
                    return dict(same_id)
                raise ValueError("feedback_id already exists with different content")
            same_source = next(
                (
                    x
                    for x in old
                    if x["subject_id"] == subject_id
                    and x["kind"] == kind
                    and x["source_id"] == source_id
                ),
                None,
            )
            if same_source:
                fields = (
                    "evidence_ref",
                    "weight_level",
                    "outcome",
                    "verified",
                    "correction",
                )
                if all(same_source[k] == row[k] for k in fields):
                    return dict(same_source)
                raise ValueError(
                    "feedback from this source for this subject already exists"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        row, ensure_ascii=False, sort_keys=True, allow_nan=False
                    )
                    + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())
        return dict(row)

    def apply_verified_corrections(
        self, rows: Iterable[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Apply unambiguous verified corrections to copies of matching train rows.

        Corrections are full completion targets. Unverified corrections are
        ignored. If verified sources disagree, keep the original target and
        report a conflict rather than choosing a correction by priority.
        """
        source_rows = [dict(row) for row in rows]
        subjects: dict[str, list[int]] = {}
        for index, row in enumerate(source_rows):
            subjects.setdefault(make_subject_id(row), []).append(index)

        corrections: dict[str, dict[str, dict[str, Any]]] = {}
        with self.lock:
            feedback = self._read()
        for record in feedback:
            if (
                record["kind"] != "correction"
                or not record["verified"]
                or not isinstance(record.get("correction"), str)
                or not record["correction"].strip()
            ):
                continue
            source_records = corrections.setdefault(record["subject_id"], {})
            previous = source_records.get(record["source_id"])
            if previous is None or record["timestamp"] > previous["timestamp"]:
                source_records[record["source_id"]] = record

        applied = conflicts = unmatched = 0
        for subject_id, by_source in corrections.items():
            indexes = subjects.get(subject_id)
            if not indexes:
                unmatched += 1
                continue
            targets = {record["correction"].strip() for record in by_source.values()}
            if len(targets) != 1:
                conflicts += 1
                for index in indexes:
                    source_rows[index]["external_feedback_correction_conflict"] = True
                continue
            corrected_completion = next(iter(targets))
            for index in indexes:
                source_rows[index]["completion"] = corrected_completion
                source_rows[index]["external_feedback_subject_id"] = subject_id
                applied += 1
        return source_rows, {
            "applied": applied,
            "conflicts": conflicts,
            "unmatched_subjects": unmatched,
        }

    def weight_for_subject(self, subject_id):
        with self.lock:
            rows = [r for r in self._read() if r["subject_id"] == subject_id]
        verified = [r for r in rows if r["verified"]]
        unverified = len(rows) - len(verified)
        if not verified:
            return {
                "subject_id": subject_id,
                "weight": 1.0,
                "weight_level": None,
                "verified_records": 0,
                "unverified_records": unverified,
                "source_count": 0,
                "priority_only": True,
            }
        by_source = {}
        for row in verified:
            by_source.setdefault(row["source_id"], []).append(row)
        latest = [max(v, key=lambda x: x["timestamp"]) for v in by_source.values()]
        average = sum(x["weight_multiplier"] for x in latest) / len(latest)
        nearest = min(range(1, 5), key=lambda i: abs(self.weights[i] - average))
        return {
            "subject_id": subject_id,
            "weight": average,
            "weight_level": nearest,
            "verified_records": len(verified),
            "unverified_records": unverified,
            "source_count": len(latest),
            "priority_only": True,
            "outcomes": sorted({x["outcome"] for x in verified}),
        }

    def weights_for_rows(self, rows: Iterable[Mapping[str, Any]]):
        row_list = list(rows)
        ids = [make_subject_id(row) for row in row_list]
        results = [self.weight_for_subject(i) for i in ids]
        raw = [
            1.0 if row.get("external_feedback_correction_conflict") else result["weight"]
            for row, result in zip(row_list, results)
        ]
        mean = sum(raw) / max(1, len(raw))
        return {
            "weights": [v / mean for v in raw] if mean else [1.0] * len(raw),
            "subject_ids": ids,
            "annotated_rows": sum(r["verified_records"] > 0 for r in results),
            "verified_records": sum(r["verified_records"] for r in results),
            "unverified_records": sum(r["unverified_records"] for r in results),
            "normalization_mean": mean,
            "priority_only": True,
        }
