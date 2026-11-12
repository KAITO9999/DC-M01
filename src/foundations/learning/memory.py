"""Separated feedback ledger and raw context with selectable FP32/FP16/FP8 storage."""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from src.memory_precision import pack_float_payload, unpack_float_payload


def quantize_feedback_level(value: float) -> float:
    """Map fine-grained [-1, 1] values to ordered display levels; zero maps to -0.5."""
    score = float(value)
    if not math.isfinite(score) or not -1.0 <= score <= 1.0:
        raise ValueError("feedback score must be finite and normalized to [-1, 1]")
    if score <= -0.75:
        return -1.0
    if score <= 0.0:
        return -0.5
    if score <= 0.75:
        return 0.5
    return 1.0


def encode_feedback_qat(value: float) -> dict[str, float | int]:
    """Nearest-centroid 2-bit reward code; exact midpoint ties round downward.

    This encodes the agent-facing reward label, not model weights. The separate
    weight QAT path continues to use signed symmetric fake quantization.
    """
    level = quantize_feedback_level(value)
    code = {-1.0: 0, -0.5: 1, 0.5: 2, 1.0: 3}[level]
    return {"level": level, "qat_code": code, "quantization_error": abs(float(value) - level)}


class FeedbackHistoryStore:
    """Keep raw learning signals outside AdaptiveMemory; expose ordinalized summaries only.

    This is API/filesystem separation, not cryptographic isolation from another
    process running under the same Android/Unix user.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass
        self.path = self.root / "raw_feedback.jsonl"
        if self.path.exists():
            try:
                self.path.chmod(0o600)
            except OSError:
                pass

    @staticmethod
    def _validate_details(details: dict[str, Any] | None) -> dict[str, Any]:
        if details is None:
            return {}
        try:
            encoded = json.dumps(details, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("feedback details must be JSON-serializable") from exc
        if len(encoded.encode("utf-8")) > 32_768:
            raise ValueError("feedback details may not exceed 32 KiB")
        return details

    def record(
        self,
        event: str,
        score: float,
        *,
        details: dict[str, Any] | None = None,
        timestamp: float | None = None,
        precision: str = "auto",
    ) -> dict[str, Any]:
        raw_score = float(score)
        level = quantize_feedback_level(raw_score)
        if not isinstance(event, str) or not event.strip():
            raise ValueError("event must be a non-empty string")
        row = {
            "sequence_id": uuid.uuid4().hex,
            "event": event.strip(),
            "raw_score": raw_score,
            "display_level": level,
            "details": self._validate_details(details),
            "timestamp": float(time.time() if timestamp is None else timestamp),
        }
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        try:
            self.root.chmod(0o700)
            self.path.chmod(0o600)
        except OSError:
            pass
        return {"sequence_id": row["sequence_id"], "display_level": level}

    def _read_private_rows(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "raw_score" not in row or "display_level" not in row:
                raise ValueError("invalid private feedback record")
            rows.append(row)
        return rows

    def public_history(self, limit: int = 20) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        rows = self._read_private_rows()[-limit:] if limit else []
        return [
            {
                "sequence_id": row["sequence_id"],
                "event": row["event"],
                "level": float(row["display_level"]),
                "timestamp": float(row["timestamp"]),
            }
            for row in rows
        ]


class ContextMemoryRegion:
    """Raw-text context window with an optionally compressed state sidecar.

    The raw text remains exact for reconstruction. The model selects FP32,
    FP16, or FP8 storage for the associated GRU hidden-state representation.
    Older DCM01_TQ4_PROXY_V1 records remain readable for migration compatibility.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        capacity: int | str = "auto",
        base_penalty: float = 0.0005,
        growth_factor: float = 1.5,
        max_penalty: float = 0.01,
    ):
        if capacity != "auto" and (
            isinstance(capacity, bool) or not isinstance(capacity, int) or not 3 <= capacity <= 5
        ):
            raise ValueError("capacity must be 'auto' or an integer from 3 to 5")
        if not math.isfinite(base_penalty) or base_penalty <= 0:
            raise ValueError("base_penalty must be finite and positive")
        if not math.isfinite(growth_factor) or growth_factor <= 1:
            raise ValueError("growth_factor must be finite and greater than 1")
        if not math.isfinite(max_penalty) or max_penalty < base_penalty:
            raise ValueError("max_penalty must be at least base_penalty")
        self.root = Path(root)
        self.path = self.root / "context_records.json"
        self.capacity_setting = capacity
        self.base_penalty = float(base_penalty)
        self.growth_factor = float(growth_factor)
        self.max_penalty = float(max_penalty)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise ValueError("invalid context memory data")
        return data

    def _save(self, records: list[dict[str, Any]]) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)
        try:
            self.root.chmod(0o700)
            self.path.chmod(0o600)
        except OSError:
            pass

    def _choose_capacity(self, total_bytes: int, count: int) -> int:
        if self.capacity_setting != "auto":
            return int(self.capacity_setting)
        average = total_bytes / max(1, count)
        if average <= 512:
            return 5
        if average <= 4096:
            return 4
        return 3

    @staticmethod
    def _encode_model_context(model: Any, tokenizer: Any, raw_text: str) -> torch.Tensor:
        token_ids = tokenizer.encode(raw_text)
        if not token_ids:
            hidden_dim = int(model.gru.hidden_size)
            return torch.empty((0, hidden_dim), dtype=torch.float32)
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=model.embedding.weight.device)
        was_training = bool(model.training)
        model.eval()
        try:
            with torch.inference_mode():
                embedded = model.embedding(input_ids)
                hidden, _ = model.gru(embedded)
                return hidden[0].detach().to(dtype=torch.float32, device="cpu")
        finally:
            model.train(was_training)

    def append(
        self,
        raw_text: str,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        representation: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: float | None = None,
        precision: str = "auto",
    ) -> dict[str, Any]:
        if not isinstance(raw_text, str) or not raw_text:
            raise ValueError("raw_text must be a non-empty string")
        if (model is None) != (tokenizer is None):
            raise ValueError("model and tokenizer must be supplied together")
        if representation is not None and model is not None:
            raise ValueError("pass a representation or a model/tokenizer pair, not both")
        details = dict(metadata or {})
        if tokenizer is not None:
            from src.context_compression import token_coverage
            details["text_encoding"] = token_coverage(raw_text, tokenizer)
        try:
            encoded_metadata = json.dumps(details, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("context metadata must be JSON-serializable") from exc
        if len(encoded_metadata.encode("utf-8")) > 32_768:
            raise ValueError("context metadata may not exceed 32 KiB")
        if representation is None and model is not None:
            representation = self._encode_model_context(model, tokenizer, raw_text)
        if precision == "auto":
            if model is not None and tokenizer is not None and hasattr(model, "choose_memory_precision"):
                precision_selection = model.choose_memory_precision(raw_text, tokenizer)
            else:
                precision_selection = {
                    "precision": "fp16",
                    "normalized_entropy": None,
                    "selection_source": "safe_default",
                    "reason": "no_model_precision_signal",
                }
        else:
            from src.memory_precision import normalize_precision
            precision_selection = {
                "precision": normalize_precision(precision),
                "normalized_entropy": None,
                "selection_source": "explicit_request",
                "reason": "caller_selected_precision",
            }
        selected_precision = precision_selection["precision"]
        payload = pack_float_payload(representation, selected_precision) if representation is not None else None
        records = self._load()
        def retention_score(row: dict[str, Any], at_time: float) -> float:
            metadata = row.get("metadata", {})
            metadata = metadata if isinstance(metadata, dict) else {}
            if metadata.get("pinned") is True or metadata.get("retention_class") == "core":
                return 10.0
            importance = min(1.0, max(0.0, float(metadata.get("importance", 0.5))))
            outcome = min(1.0, max(-1.0, float(metadata.get("outcome_score", 0.0))))
            outcome_utility = 0.5 * (outcome + 1.0)
            reuse = min(1.0, math.log1p(max(0, int(row.get("access_count", 0)))) / 5.0)
            age = max(0.0, at_time - float(row.get("timestamp", at_time)))
            recency = math.exp(-math.log(2.0) * age / (30.0 * 86400.0))
            return 0.40 * importance + 0.25 * outcome_utility + 0.15 * reuse + 0.20 * recency

        def estimate_record_bytes(row: dict[str, Any]) -> int:
            raw_size = len(row.get("raw_text", "").encode("utf-8"))
            details_size = len(json.dumps(
                row.get("metadata", {}), ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"))
            precision_size = len(json.dumps(
                row.get("precision_payload") or row.get("tq4_payload") or {},
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8"))
            return raw_size + details_size + precision_size

        pending_record = {
            "raw_text": raw_text,
            "metadata": details,
            "precision_payload": payload,
        }
        total_bytes = sum(estimate_record_bytes(row) for row in records)
        total_bytes += estimate_record_bytes(pending_record)
        capacity = self._choose_capacity(total_bytes, len(records) + 1)
        record = {
            "id": uuid.uuid4().hex,
            "timestamp": float(time.time() if timestamp is None else timestamp),
            "raw_text": raw_text,
            "metadata": details,
            "capacity": capacity,
            "access_count": 0,
            "last_access_penalty": 0.0,
            "total_access_penalty": 0.0,
            "memory_precision": selected_precision,
            "precision_selection": precision_selection,
            "precision_payload": payload,
            "tq4_payload": None,
        }
        records.append(record)
        if len(records) > capacity:
            at_time = max(float(row.get("timestamp", 0.0)) for row in records)
            pinned = [
                row for row in records
                if row.get("metadata", {}).get("pinned") is True
                or row.get("metadata", {}).get("retention_class") == "core"
            ]
            if len(pinned) > capacity:
                raise MemoryError("context memory capacity is exhausted by pinned/core records")
            ranked = sorted(
                records,
                key=lambda row: (
                    retention_score(row, at_time),
                    float(row.get("timestamp", 0.0)),
                    row.get("id") == record["id"],
                ),
                reverse=True,
            )
            records = sorted(ranked[:capacity], key=lambda row: float(row.get("timestamp", 0.0)))
            if not any(row.get("id") == record["id"] for row in records):
                raise MemoryError("new context record was below the bounded retention threshold")
        for row in records:
            row["capacity"] = capacity
        self._save(records)
        return {
            "id": record["id"],
            "capacity": capacity,
            "tq4_enabled": False,
            "precision_enabled": payload is not None,
            "memory_precision": selected_precision if payload is not None else None,
        }

    def inspect(self, record_id: str) -> dict[str, Any] | None:
        for row in self._load():
            if row.get("id") == record_id:
                return row
        return None

    def read_representation(self, record_id: str) -> torch.Tensor | None:
        """Decode a stored floating-point representation without altering its record."""
        row = self.inspect(record_id)
        if row is None:
            return None
        payload = row.get("precision_payload")
        if payload is not None:
            return unpack_float_payload(payload)
        # Compatibility with records written by the former internal TQ4 proxy.
        legacy = row.get("tq4_payload")
        if legacy is not None:
            from src.qat import unpack_tq4_payload
            return unpack_tq4_payload(legacy)
        return None

    def read(self, record_id: str) -> dict[str, Any] | None:
        records = self._load()
        for row in records:
            if row.get("id") != record_id:
                continue
            row["access_count"] = int(row.get("access_count", 0)) + 1
            exponent = row["access_count"] - 1
            saturation_exponent = (
                math.log(self.max_penalty) - math.log(self.base_penalty)
            ) / math.log(self.growth_factor)
            penalty = (
                self.max_penalty
                if exponent >= saturation_exponent
                else min(self.max_penalty, self.base_penalty * (self.growth_factor ** exponent))
            )
            row["last_access_penalty"] = penalty
            row["total_access_penalty"] = min(
                self.max_penalty * 5,
                float(row.get("total_access_penalty", 0.0)) + penalty,
            )
            self._save(records)
            return {
                **row,
                "access_penalty": penalty,
                "cumulative_access_penalty": row["total_access_penalty"],
            }
        return None



    def accrue_external_access_penalty(self, record_id: str, amount: float) -> float | None:
        """Charge a task record for context records consumed while solving it."""
        cost = float(amount)
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("access penalty amount must be finite and non-negative")
        records = self._load()
        for row in records:
            if row.get("id") != record_id:
                continue
            cap = self.max_penalty * 5
            row["total_access_penalty"] = min(
                cap, float(row.get("total_access_penalty", 0.0)) + cost
            )
            self._save(records)
            return float(row["total_access_penalty"])
        return None


    def retrieve_recent(
        self,
        *,
        task_family: str | None = None,
        exclude_ids: set[str] | None = None,
        limit: int | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve by task-family, query relevance, observed value and recency.

        Reads still pass through the cost-accounted path; the cost is recorded
        separately from task quality so useful retrieval is not self-punishing.
        """
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError("limit must be a non-negative integer or None")
        from src.context_compression import query_overlap
        excluded = {str(item) for item in (exclude_ids or set())}
        rows = []
        for row in self._load():
            record_id = str(row.get("id", ""))
            if not record_id or record_id in excluded:
                continue
            metadata = row.get("metadata", {})
            metadata = metadata if isinstance(metadata, dict) else {}
            family = metadata.get("task_family")
            if task_family is not None and family != task_family:
                continue
            relevance = query_overlap(str(row.get("raw_text", "")), query or "")
            importance = min(1.0, max(0.0, float(metadata.get("importance", 0.5))))
            outcome = min(1.0, max(-1.0, float(metadata.get("outcome_score", 0.0))))
            outcome_utility = 0.5 * (outcome + 1.0)
            reuse = min(1.0, math.log1p(max(0, int(row.get("access_count", 0)))) / 5.0)
            rows.append((row, relevance, importance, outcome_utility, reuse))
        if not rows or limit == 0:
            return []
        newest = max(float(row.get("timestamp", 0.0)) for row, *_ in rows)
        ranked = []
        for row, relevance, importance, outcome, reuse in rows:
            age = max(0.0, newest - float(row.get("timestamp", newest)))
            recency = math.exp(-math.log(2.0) * age / (30.0 * 86400.0))
            score = (
                0.55 * relevance + 0.15 * importance
                + 0.15 * outcome + 0.05 * reuse + 0.10 * recency
            )
            ranked.append((score, row))
        ranked.sort(key=lambda item: (item[0], float(item[1].get("timestamp", 0.0))), reverse=True)
        selected = ranked[:limit] if limit is not None else ranked
        result = []
        for score, row in selected:
            record = self.read(str(row["id"]))
            if record is not None:
                result.append({
                    "id": str(row["id"]),
                    "raw_text": record["raw_text"],
                    "timestamp": record["timestamp"],
                    "task_family": record.get("metadata", {}).get("task_family"),
                    "retrieval_score": score,
                    "access_penalty": record["access_penalty"],
                    "cumulative_access_penalty": record["cumulative_access_penalty"],
                })
        return result


    def observe_outcome(
        self,
        record_id: str,
        task_score: float,
        *,
        feedback_store: FeedbackHistoryStore | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        score = float(task_score)
        if not math.isfinite(score) or not -1.0 <= score <= 1.0:
            raise ValueError("task_score must be finite and in [-1, 1]")
        records = self._load()
        record = next((row for row in records if row.get("id") == record_id), None)
        if record is None:
            raise KeyError(record_id)
        metadata = record.get("metadata", {})
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        previous_samples = max(0, int(metadata.get("outcome_samples", 0)))
        previous_score = float(metadata.get("outcome_score", 0.0))
        if not math.isfinite(previous_score) or not -1.0 <= previous_score <= 1.0:
            previous_score = 0.0
            previous_samples = 0
        outcome_alpha = 1.0 if previous_samples == 0 else 0.20
        outcome_ema = (outcome_alpha * score) + ((1.0 - outcome_alpha) * previous_score)
        metadata["outcome_score"] = max(-1.0, min(1.0, outcome_ema))
        metadata["outcome_samples"] = previous_samples + 1
        metadata["outcome_positive_count"] = int(metadata.get("outcome_positive_count", 0)) + int(score > 0.0)
        metadata["outcome_negative_count"] = int(metadata.get("outcome_negative_count", 0)) + int(score < 0.0)
        metadata["last_outcome_timestamp"] = time.time()
        record["metadata"] = metadata
        self._save(records)
        access_cost = float(record.get("total_access_penalty", 0.0))
        # Outcome quality must remain independent of the cost of retrieving the
        # memory. Resource-adjusted utility is diagnostic, not the learning target.
        net_score = score
        resource_adjusted_score = max(-1.0, min(1.0, score - access_cost))
        store = feedback_store or FeedbackHistoryStore(self.root.parent / "private_learning")
        event = f"context_outcome:{record_id}"
        internal_details = {
            **(details or {}),
            "task_score": score,
            "context_access_penalty": access_cost,
            "net_score": net_score,
            "resource_adjusted_score": resource_adjusted_score,
            "outcome_ema": metadata["outcome_score"],
            "outcome_samples": metadata["outcome_samples"],
            "outcome_alpha": outcome_alpha,
        }
        entry = store.record(event, net_score, details=internal_details)
        return {
            "record_id": record_id,
            "net_score": net_score,
            "resource_adjusted_score": resource_adjusted_score,
            "context_access_penalty": access_cost,
            "outcome_ema": metadata["outcome_score"],
            "outcome_samples": metadata["outcome_samples"],
            "outcome_alpha": outcome_alpha,
            "display_level": quantize_feedback_level(net_score),
            "feedback_sequence_id": entry["sequence_id"],
        }

    def list_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "id": row["id"],
                "bytes": len(row.get("raw_text", "").encode("utf-8")),
                "capacity": row.get("capacity"),
                "access_count": row.get("access_count", 0),
                "tq4_enabled": row.get("tq4_payload") is not None,
                "precision_enabled": row.get("precision_payload") is not None,
                "memory_precision": row.get("memory_precision"),
            }
            for row in self._load()
        ]
