"""Provenance-preserving teacher-data intake and explicit validation promotion.

This module stores candidate artifacts only. It does not fetch external material,
claim generated text is true, or automatically feed unreviewed records to training.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


class _TeacherHtmlParser(HTMLParser):
    """Read only explicit DC-M dataset attributes; never execute page content."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.metadata: dict[str, str] = {}
        self.rows: list[dict[str, str]] = []
        self.current: dict[str, Any] | None = None
        self.active_role: str | None = None
        self.active_role_tag: str | None = None
        self.buffers: dict[str, list[str]] = {"prompt": [], "answer": []}
        self.ignored_tags: list[str] = []

    def handle_starttag(self, tag, attrs):
        values = {key.lower(): value or "" for key, value in attrs if key}
        if tag in {"script", "style"}:
            self.ignored_tags.append(tag)
            return
        if self.ignored_tags:
            return
        if tag == "meta":
            name = values.get("name", "").strip().lower()
            content = values.get("content", "").strip()
            names = {
                "dc-m-teacher-id": "teacher_id",
                "dc-m-model-version": "model_version",
                "dc-m-source": "source",
            }
            if name in names and content:
                self.metadata[names[name]] = content
            return
        if tag == "article" and "data-dc-m-task-id" in values:
            if self.current is not None:
                self._finish_article()
            self.current = {
                "task_id": values.get("data-dc-m-task-id", ""),
                "prompt": values.get("data-dc-m-prompt", ""),
                "answer": values.get("data-dc-m-answer", ""),
            }
            self.buffers = {"prompt": [], "answer": []}
            self.active_role = None
            self.active_role_tag = None
            return
        if self.current is not None:
            role = values.get("data-dc-m-role", "").strip().lower()
            if role in {"prompt", "answer"}:
                self.active_role = role
                self.active_role_tag = tag

    def handle_data(self, data):
        if self.ignored_tags or self.current is None or self.active_role is None:
            return
        self.buffers[self.active_role].append(data)

    def handle_endtag(self, tag):
        if self.ignored_tags:
            if tag == self.ignored_tags[-1]:
                self.ignored_tags.pop()
            return
        if self.current is None:
            return
        if self.active_role_tag == tag:
            self.active_role = None
            self.active_role_tag = None
        if tag == "article":
            self._finish_article()

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def _finish_article(self):
        if self.current is None:
            return
        for field in ("prompt", "answer"):
            if not self.current.get(field):
                self.current[field] = "".join(self.buffers[field])
            self.current[field] = re.sub(r"\s+", " ", self.current[field]).strip()
        self.rows.append(self.current)
        self.current = None
        self.active_role = None
        self.active_role_tag = None

    def close(self):
        super().close()
        self._finish_article()


class TeacherDataset:
    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path, *, audit_path: str | Path | None = None) -> None:
        self.path = Path(path)
        self.audit_path = Path(audit_path) if audit_path is not None else self.path.parent.parent / "logs" / "teacher_deletions.jsonl"

    @staticmethod
    def _required_text(value: Any, field: str, max_bytes: int = 64 * 1024) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        value = value.strip()
        if len(value.encode("utf-8")) > max_bytes:
            raise ValueError(f"{field} exceeds {max_bytes} bytes")
        return value

    @contextmanager
    def _exclusive_lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def list(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid teacher dataset JSONL at line {line_number}") from exc
            if not isinstance(row, dict) or row.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError(f"unsupported teacher dataset row at line {line_number}")
            rows.append(row)
        return rows

    def _write(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows)
        fd, temp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass

    def ingest(
        self, *, prompt: str, answer: str, teacher_id: str, model_version: str,
        source: str, task_id: str, validation: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prompt = self._required_text(prompt, "prompt")
        answer = self._required_text(answer, "answer")
        provenance = {
            "teacher_id": self._required_text(teacher_id, "teacher_id", 2048),
            "model_version": self._required_text(model_version, "model_version", 2048),
            "source": self._required_text(source, "source", 4096),
            "task_id": self._required_text(task_id, "task_id", 2048),
            "captured_at_unix": time.time(),
        }
        if validation is not None and not isinstance(validation, dict):
            raise TypeError("validation must be an object")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be an object")
        digest = hashlib.sha256((prompt + "\0" + answer).encode("utf-8")).hexdigest()
        with self._exclusive_lock():
            rows = self.list()
            source_identity = {key: provenance[key] for key in ("teacher_id", "model_version", "source", "task_id")}
            if any(row.get("content_sha256") == digest and
                   {key: row.get("provenance", {}).get(key) for key in source_identity} == source_identity
                   for row in rows):
                raise ValueError("duplicate teacher artifact")
            row = {
                "schema_version": self.SCHEMA_VERSION,
                "id": uuid.uuid4().hex,
                "content_sha256": digest,
                "prompt": prompt,
                "answer": answer,
                "provenance": provenance,
                "validation": validation or {"status": "pending", "checks": []},
                "metadata": metadata or {},
                "status": "candidate",
                "created_at_unix": time.time(),
            }
            rows.append(row)
            self._write(rows)
            return row

    def import_html(self, html_text: str, *, filename: str = "uploaded.html") -> dict[str, Any]:
        """Atomically import explicit DC-M records as unapproved candidates."""
        if not isinstance(html_text, str):
            raise TypeError("HTML content must be text")
        if len(html_text.encode("utf-8")) > 1024 * 1024:
            raise ValueError("HTML upload exceeds 1 MiB")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("filename must be a non-empty string")
        parser = _TeacherHtmlParser()
        parser.feed(html_text)
        parser.close()
        if not parser.rows:
            raise ValueError("HTML contains no DC-M teacher records")
        if len(parser.rows) > 500:
            raise ValueError("HTML contains more than 500 teacher records")

        metadata_fields = {
            "teacher_id": ("dc-m-teacher-id", 2048),
            "model_version": ("dc-m-model-version", 2048),
            "source": ("dc-m-source", 4096),
        }
        provenance_base = {}
        for field, (meta_name, max_bytes) in metadata_fields.items():
            value = parser.metadata.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"HTML requires meta name='{meta_name}'")
            provenance_base[field] = self._required_text(value, field, max_bytes)
        safe_filename = Path(filename.replace("\\", "/")).name[:255]

        # Validate every row before writing any of them. A malformed final row must
        # not leave the earlier rows from this same HTML upload partially imported.
        validated_rows = []
        for index, row in enumerate(parser.rows, start=1):
            validated_rows.append({
                "task_id": self._required_text(row.get("task_id"), "task_id", 2048),
                "prompt": self._required_text(row.get("prompt"), "prompt"),
                "answer": self._required_text(row.get("answer"), "answer"),
                "record_index": index,
            })

        imported, duplicates, artifact_ids = 0, 0, []
        with self._exclusive_lock():
            rows = self.list()
            for candidate in validated_rows:
                provenance = {
                    **provenance_base,
                    "task_id": candidate["task_id"],
                    "captured_at_unix": time.time(),
                }
                prompt, answer = candidate["prompt"], candidate["answer"]
                digest = hashlib.sha256((prompt + "\0" + answer).encode("utf-8")).hexdigest()
                source_identity = {
                    key: provenance[key]
                    for key in ("teacher_id", "model_version", "source", "task_id")
                }
                if any(
                    row.get("content_sha256") == digest
                    and {
                        key: row.get("provenance", {}).get(key)
                        for key in source_identity
                    } == source_identity
                    for row in rows
                ):
                    duplicates += 1
                    continue
                artifact = {
                    "schema_version": self.SCHEMA_VERSION,
                    "id": uuid.uuid4().hex,
                    "content_sha256": digest,
                    "prompt": prompt,
                    "answer": answer,
                    "provenance": provenance,
                    "validation": {"status": "pending", "checks": []},
                    "metadata": {
                        "intake": "html",
                        "filename": safe_filename,
                        "record_index": candidate["record_index"],
                    },
                    "status": "candidate",
                    "created_at_unix": time.time(),
                }
                rows.append(artifact)
                artifact_ids.append(artifact["id"])
                imported += 1
            if imported:
                self._write(rows)

        return {
            "imported": imported,
            "duplicates": duplicates,
            "candidate_ids": artifact_ids,
            "status": "candidate",
            "approved": False,
            "training_enabled": False,
        }

    def promote(self, artifact_id: str, *, validation: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(validation, dict) or validation.get("status") != "passed":
            raise ValueError("promotion requires validation.status='passed'")
        checks = validation.get("checks")
        if not isinstance(checks, list) or not checks or any(not isinstance(x, str) or not x.strip() for x in checks):
            raise ValueError("promotion requires a non-empty list of validation checks")
        with self._exclusive_lock():
            rows = self.list()
            for row in rows:
                if row["id"] == artifact_id:
                    if row["status"] == "rejected":
                        raise ValueError("rejected artifact cannot be promoted")
                    row["validation"] = validation
                    row["status"] = "approved"
                    row["approved_at_unix"] = time.time()
                    self._write(rows)
                    return row
        raise KeyError(f"unknown teacher artifact: {artifact_id}")

    def reject(self, artifact_id: str, *, reason: str) -> dict[str, Any]:
        reason = self._required_text(reason, "reason", 4096)
        with self._exclusive_lock():
            rows = self.list()
            for row in rows:
                if row["id"] == artifact_id:
                    row["status"] = "rejected"
                    row["rejection_reason"] = reason
                    row["rejected_at_unix"] = time.time()
                    self._write(rows)
                    return row
        raise KeyError(f"unknown teacher artifact: {artifact_id}")

    def delete(self, artifact_id: str) -> dict[str, Any]:
        """Permanently remove one artifact; retain only non-content audit metadata."""
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("artifact_id must be a non-empty string")
        with self._exclusive_lock():
            rows = self.list()
            retained = []
            removed = None
            for row in rows:
                if row.get("id") == artifact_id:
                    removed = row
                else:
                    retained.append(row)
            if removed is None:
                raise KeyError(f"unknown teacher artifact: {artifact_id}")
            self._write(retained)
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit = {
                "artifact_id": removed["id"],
                "content_sha256": removed["content_sha256"],
                "deleted_at_unix": time.time(),
            }
            with self.audit_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(audit, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            return {"deleted": removed["id"], "content_sha256": removed["content_sha256"]}

    @staticmethod
    def _normalize_answer(value: str) -> str:
        return re.sub(r"\s+", " ", value.strip()).casefold()

    def aggregate_candidates(
        self, *, minimum_teachers: int = 2, agreement_ratio: float = 0.67,
    ) -> list[dict[str, Any]]:
        """Summarize independent teacher agreement without certifying correctness."""
        if isinstance(minimum_teachers, bool) or not isinstance(minimum_teachers, int) or minimum_teachers < 2:
            raise ValueError("minimum_teachers must be an integer >= 2")
        if isinstance(agreement_ratio, bool) or not isinstance(agreement_ratio, (int, float)) or not 0.5 < agreement_ratio <= 1.0:
            raise ValueError("agreement_ratio must be greater than 0.5 and at most 1.0")
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in self.list():
            provenance = row.get("provenance", {})
            teacher_id = str(provenance.get("teacher_id", ""))
            if row.get("status") == "rejected" or teacher_id.startswith("dc-m:"):
                continue
            task_id = provenance.get("task_id")
            if isinstance(task_id, str) and task_id:
                groups.setdefault((task_id, row["prompt"]), []).append(row)
        reports = []
        for (task_id, prompt), rows in sorted(groups.items()):
            by_teacher: dict[str, dict[str, Any]] = {}
            for row in rows:
                teacher_id = row["provenance"]["teacher_id"]
                current = by_teacher.get(teacher_id)
                if current is None or row.get("created_at_unix", 0) > current.get("created_at_unix", 0):
                    by_teacher[teacher_id] = row
            votes: dict[str, list[dict[str, Any]]] = {}
            for row in by_teacher.values():
                votes.setdefault(self._normalize_answer(row["answer"]), []).append(row)
            if not votes:
                continue
            _, winners = min(votes.items(), key=lambda item: (-len(item[1]), item[0]))
            teacher_count = len(by_teacher)
            ratio = len(winners) / teacher_count
            status = ("insufficient_teachers" if teacher_count < minimum_teachers else
                      "consensus_candidate" if len(winners) >= minimum_teachers and ratio >= agreement_ratio else
                      "disputed")
            reports.append({
                "task_id": task_id,
                "prompt": prompt,
                "answer": winners[0]["answer"],
                "status": status,
                "teacher_count": teacher_count,
                "agreement_count": len(winners),
                "agreement_ratio": round(ratio, 6),
                "teacher_ids": sorted(by_teacher),
                "model_versions": sorted({str(row["provenance"].get("model_version", "unknown")) for row in by_teacher.values()}),
                "source_artifact_ids": sorted(row["id"] for row in by_teacher.values()),
                "disagreement_count": teacher_count - len(winners),
            })
        return reports

    def ingest_consensus_candidates(
        self, *, minimum_teachers: int = 2, agreement_ratio: float = 0.67,
    ) -> list[dict[str, Any]]:
        """Materialize consensus proposals as ordinary candidates, never approved rows."""
        created = []
        for report in self.aggregate_candidates(
            minimum_teachers=minimum_teachers, agreement_ratio=agreement_ratio,
        ):
            if report["status"] != "consensus_candidate":
                continue
            metadata = {
                "aggregation": "exact_normalized_answer_consensus_v1",
                "aggregated_from": len(report["source_artifact_ids"]),
                "teacher_count": report["teacher_count"],
                "agreement_count": report["agreement_count"],
                "agreement_ratio": report["agreement_ratio"],
                "teacher_ids": report["teacher_ids"],
                "model_versions": report["model_versions"],
                "source_artifact_ids": report["source_artifact_ids"],
            }
            try:
                created.append(self.ingest(
                    prompt=report["prompt"], answer=report["answer"],
                    teacher_id="dc-m:consensus", model_version="consensus-v1",
                    source="dc-m:multi-teacher-consensus", task_id=report["task_id"],
                    metadata=metadata,
                    validation={"status": "pending", "checks": [], "reason": "consensus is not proof of correctness"},
                ))
            except ValueError as exc:
                if "duplicate teacher artifact" not in str(exc):
                    raise
        return created

    def evaluate(self, artifact_id: str) -> dict[str, Any]:
        """Run only the deterministic reference check explicitly attached to an artifact."""
        with self._exclusive_lock():
            rows = self.list()
            for row in rows:
                if row.get("id") != artifact_id:
                    continue
                expected = row.get("metadata", {}).get("expected_answer")
                if not isinstance(expected, str) or not expected.strip():
                    validation = {"status": "pending", "checks": [], "reason": "no deterministic expected_answer supplied"}
                elif self._normalize_answer(row["answer"]) == self._normalize_answer(expected):
                    validation = {"status": "passed", "checks": ["deterministic_reference_match"], "validator": "teacher_data.expected_answer.v1"}
                else:
                    validation = {"status": "failed", "checks": ["deterministic_reference_mismatch"], "validator": "teacher_data.expected_answer.v1"}
                validation["evaluated_at_unix"] = time.time()
                row["validation"] = validation
                self._write(rows)
                return row
        raise KeyError(f"unknown teacher artifact: {artifact_id}")

    def sync_source_reliability(self, ledger) -> dict[str, int]:
        """Replay externally validated artifact outcomes into a reliability ledger.

        Only rows with an explicit passed/failed status and validator identity
        contribute. Unreviewed rows and DC-M-generated consensus rows are skipped.
        Observation IDs are artifact IDs, so repeated syncs are idempotent.
        """
        if not callable(getattr(ledger, "observe", None)):
            raise TypeError("ledger must provide an observe() method")
        added = 0
        skipped = 0
        for row in self.list():
            validation = row.get("validation", {})
            provenance = row.get("provenance", {})
            status = validation.get("status") if isinstance(validation, dict) else None
            verifier_id = (
                validation.get("validator") or validation.get("verifier_id")
                if isinstance(validation, dict) else None
            )
            teacher_id = provenance.get("teacher_id") if isinstance(provenance, dict) else None
            model_version = provenance.get("model_version") if isinstance(provenance, dict) else None
            artifact_id = row.get("id")
            if (
                status not in {"passed", "failed"}
                or not isinstance(verifier_id, str) or not verifier_id.strip()
                or not isinstance(teacher_id, str) or not teacher_id.strip()
                or teacher_id.startswith("dc-m:")
                or not isinstance(model_version, str) or not model_version.strip()
                or not isinstance(artifact_id, str) or not artifact_id.strip()
            ):
                skipped += 1
                continue
            ledger.observe(
                f"{teacher_id.strip()}::{model_version.strip()}",
                artifact_id,
                correct=(status == "passed"),
                verifier_id=verifier_id.strip(),
            )
            added += 1
        return {"observations_synced": added, "rows_skipped": skipped}

    def approved_training_pairs(self) -> list[dict[str, Any]]:
        """Return only approved SFT pairs; H-Net/HMDLM-specific corpora are routed to their dedicated trainers."""
        pairs = []
        for row in self.list():
            if row.get("status") != "approved" or row.get("validation", {}).get("status") != "passed":
                continue
            recipes = row.get("metadata", {}).get("training_recipes")
            if isinstance(recipes, list) and not any(
                isinstance(recipe, dict) and recipe.get("track_id") == "sft"
                for recipe in recipes
            ):
                continue
            pairs.append({
                "prompt": row["prompt"],
                "completion": row["answer"],
                "teacher_artifact_id": row["id"],
                "teacher_provenance": row["provenance"],
                "validation": row["validation"],
            })
        return pairs

    def approved_track_examples(self, *, track_id: str | None = None) -> list[dict[str, Any]]:
        """Prepare approved records for their declared H-Net/HMDLM/SFT tracks.

        H-Net examples remain structural-sequence descriptors. HMDLM examples are
        prompt/completion sequence rows for the dedicated masked-diffusion trainer;
        neither track is silently converted into TinyCharGRU SFT pairs.
        """
        from src.ai.native.training_recipes import (
            build_training_recipes,
            validate_training_recipes,
        )

        if track_id is not None and track_id not in {"hnet", "hmdlm", "sft"}:
            raise ValueError("track_id is not a supported learning track")
        prepared: list[dict[str, Any]] = []
        for row in self.list():
            if row.get("status") != "approved" or row.get("validation", {}).get("status") != "passed":
                continue
            metadata = row.get("metadata", {})
            source_policy = metadata.get("source_policy", {}) if isinstance(metadata, dict) else {}
            recipes_value = metadata.get("training_recipes") if isinstance(metadata, dict) else None
            if recipes_value is None:
                recipes_value = build_training_recipes(
                    source_type=str(source_policy.get("source_type", "manual_teacher_pair")),
                    target_tracks=source_policy.get("target_tracks", ["General distillation"]),
                    target_skills=source_policy.get("target_skills", []),
                )
            recipes = validate_training_recipes(recipes_value)
            for recipe in recipes:
                current_track = recipe["track_id"]
                if track_id is not None and current_track != track_id:
                    continue
                common = {
                    "track_id": current_track,
                    "recipe": recipe,
                    "teacher_artifact_id": row["id"],
                    "teacher_provenance": row["provenance"],
                    "validation": row["validation"],
                    "source_sha256": metadata.get("source_sha256", row.get("content_sha256")),
                }
                if current_track == "sft":
                    prepared.append({
                        **common, "prompt": row["prompt"], "completion": row["answer"],
                    })
                elif current_track in {"hnet", "hmdlm"}:
                    training_text = metadata.get("training_text")
                    if not isinstance(training_text, str) or not training_text.strip():
                        training_text = row["prompt"] + "\n" + row["answer"]
                    if current_track == "hmdlm":
                        provenance = row.get("provenance", {})
                        source_family = source_policy.get("source_family") or metadata.get("source_family")
                        if not isinstance(source_family, str) or not source_family.strip():
                            continue
                        example = {
                            **common,
                            "prompt": row["prompt"],
                            "completion": row["answer"],
                            "source_family": source_family,
                        }
                        if isinstance(metadata.get("hierarchy_ids"), list):
                            example["hierarchy_ids"] = list(metadata["hierarchy_ids"])
                            example["hierarchy_labeler_id"] = str(metadata.get("hierarchy_labeler_id") or "provided")
                        prepared.append(example)
                    else:
                        prepared.append({**common, "input_text": training_text})

        return prepared


def merge_approved_teacher_rows(
    train_rows: list[dict[str, Any]], teacher_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Copy and merge approved SFT rows, deduplicating prompt/completion pairs."""
    merged = [dict(row) for row in train_rows]
    existing = {(row.get("prompt"), row.get("completion")) for row in merged}
    added = 0
    for row in teacher_rows:
        prompt, completion = row.get("prompt"), row.get("completion")
        if not isinstance(prompt, str) or not prompt or not isinstance(completion, str) or not completion:
            raise ValueError("teacher training rows require non-empty prompt/completion")
        pair = (prompt, completion)
        if pair in existing:
            continue
        merged.append(dict(row))
        existing.add(pair)
        added += 1
    return merged, added
