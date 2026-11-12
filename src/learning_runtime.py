"""Runtime integration helpers for private feedback and raw-context memory."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.foundations.learning.memory import ContextMemoryRegion, FeedbackHistoryStore


class ContextFeedbackSession:
    """Own one context record and report outcome only through quantized feedback."""

    def __init__(self, root: str | Path, *, prompt: str, model: Any, tokenizer: Any,
                 metadata: dict[str, Any] | None = None):
        self.root = Path(root)
        self.region = ContextMemoryRegion(self.root / "context_region", capacity="auto")
        self.feedback = FeedbackHistoryStore(self.root / "private_learning")
        self.handle = self.region.append(
            prompt, model=model, tokenizer=tokenizer, metadata=metadata or {}
        )
        self.read_result = self.region.read(self.handle["id"])
        if self.read_result is None or self.read_result.get("raw_text") != prompt:
            raise RuntimeError("raw context memory failed read-after-write verification")

    def finish(self, *, task_score: float, details: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.region.observe_outcome(
            self.handle["id"], task_score, feedback_store=self.feedback, details=details
        )

    def summary(self) -> dict[str, Any]:
        return {
            "records": len(self.region.list_summary()),
            "capacity": self.handle["capacity"],
            "tq4_enabled": self.handle["tq4_enabled"],
            "precision_enabled": self.handle.get("precision_enabled", False),
            "memory_precision": self.handle.get("memory_precision"),
            "access_penalty": float(self.read_result["access_penalty"]),
            "context_bytes": len(self.read_result["raw_text"].encode("utf-8")),
        }


def sanitize_legacy_result_memory(memory: Any, memory_path: str | Path, private_root: str | Path) -> int:
    """Move legacy raw runtime-result details into the private vault and scrub general memory.

    The operation handles active records and compressed archives. It first persists
    compressed, checksummed chunks to the private vault and verifies the complete
    payload before atomically scrubbing general memory. Retries resume missing chunks;
    legacy single-record entries remain readable.
    """
    from src.foundations.learning.memory import quantize_feedback_level

    store = FeedbackHistoryStore(private_root)
    prior_rows = store._read_private_rows()
    migrated_fingerprints: set[tuple[str, str]] = set()
    existing_chunks: dict[tuple[str, str], dict[str, Any]] = {}

    def record_fingerprint(record: dict[str, Any]) -> str:
        material = json.dumps(
            {"value": record.get("value"), "reward": float(record.get("reward", 0.0))},
            ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(material).hexdigest()

    for row in prior_rows:
        details = row.get("details", {})
        if not isinstance(details, dict):
            continue
        key = details.get("legacy_memory_key")
        if not isinstance(key, str) or not key:
            continue
        # Compatibility with entries written by the previous single-row format.
        if "legacy_record_value" in details:
            try:
                fingerprint = record_fingerprint({
                    "value": details["legacy_record_value"],
                    "reward": details.get("legacy_record_reward", 0.0),
                })
            except (TypeError, ValueError):
                continue
            migrated_fingerprints.add((key, fingerprint))
            continue
        digest = details.get("legacy_record_payload_sha256")
        index = details.get("legacy_record_payload_chunk_index")
        count = details.get("legacy_record_payload_chunk_count")
        chunk = details.get("legacy_record_payload_chunk")
        if (details.get("legacy_record_payload_encoding") != "zlib+base64"
                or not isinstance(digest, str) or isinstance(index, bool)
                or not isinstance(index, int) or isinstance(count, bool)
                or not isinstance(count, int) or not isinstance(chunk, str)
                or count < 1 or not 0 <= index < count):
            continue
        group = existing_chunks.setdefault((key, digest), {"count": count, "chunks": {}})
        if group["count"] == count:
            group["chunks"][index] = chunk

    for (key, digest), group in existing_chunks.items():
        chunks = group["chunks"]
        if group["count"] != len(chunks) or set(chunks) != set(range(group["count"])):
            continue
        try:
            encoded = "".join(chunks[index] for index in range(group["count"]))
            raw = zlib.decompress(base64.b64decode(encoded, validate=True))
            if hashlib.sha256(raw).hexdigest() != digest:
                continue
            restored = json.loads(raw.decode("utf-8"))
            record = restored.get("record") if isinstance(restored, dict) else None
            key_fingerprint = record_fingerprint(record) if isinstance(record, dict) else None
            if key_fingerprint:
                migrated_fingerprints.add((key, key_fingerprint))
        except (ValueError, TypeError, zlib.error, json.JSONDecodeError):
            continue

    raw_fields = {"prompt", "expected", "answer", "exact_match", "reward_raw", "reward_after_latency_decay"}
    migrated = 0
    changed = False
    CHUNK_CHARS = 20_000  # Leaves generous room under FeedbackHistoryStore's 32 KiB limit.

    def persist_legacy_payload(key: str, payload: dict[str, Any], normalized_score: float) -> None:
        try:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("legacy result record is not safely serializable") from exc
        digest = hashlib.sha256(raw).hexdigest()
        record = payload.get("record")
        if not isinstance(record, dict):
            raise ValueError("legacy result payload has no record envelope")
        fingerprint = record_fingerprint(record)
        if (key, fingerprint) in migrated_fingerprints:
            return
        encoded = base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")
        pieces = [encoded[offset:offset + CHUNK_CHARS]
                  for offset in range(0, len(encoded), CHUNK_CHARS)] or [""]
        group = existing_chunks.get((key, digest), {"count": len(pieces), "chunks": {}})
        if group["count"] != len(pieces):
            group = {"count": len(pieces), "chunks": {}}
        for index, chunk in enumerate(pieces):
            if group["chunks"].get(index) == chunk:
                continue
            details = {
                "legacy_memory_key": key,
                "legacy_record_payload_version": 1,
                "legacy_record_payload_encoding": "zlib+base64",
                "legacy_record_payload_sha256": digest,
                "legacy_record_fingerprint": fingerprint,
                "legacy_record_payload_chunk_index": index,
                "legacy_record_payload_chunk_count": len(pieces),
                "legacy_record_payload_chunk": chunk,
            }
            store.record("legacy_runtime_result_chunk", normalized_score, details=details)
            group["chunks"][index] = chunk
        existing_chunks[(key, digest)] = group
        if (len(group["chunks"]) != group["count"]
                or set(group["chunks"]) != set(range(group["count"]))):
            raise RuntimeError("legacy result archive is incomplete after chunk persistence")
        restored_encoded = "".join(group["chunks"][index] for index in range(group["count"]))
        restored_raw = zlib.decompress(base64.b64decode(restored_encoded, validate=True))
        if (hashlib.sha256(restored_raw).hexdigest() != digest
                or record_fingerprint(json.loads(restored_raw.decode("utf-8")).get("record", {})) != fingerprint):
            raise RuntimeError("legacy result archive failed integrity verification")
        migrated_fingerprints.add((key, fingerprint))

    def sanitized_value(
        key: str, value: dict[str, Any], record_reward: float,
        legacy_payload: dict[str, Any],
    ) -> tuple[dict[str, Any], float] | None:
        nonlocal migrated, changed
        if not key.startswith("result:") or not raw_fields.intersection(value):
            return None
        raw_score = float(value.get("reward_raw", record_reward))
        if not math.isfinite(raw_score):
            raise ValueError("legacy result raw reward is not finite")
        normalized = max(-1.0, min(1.0, raw_score / 1.1))
        level = quantize_feedback_level(normalized)
        fingerprint = record_fingerprint(legacy_payload["record"])
        if (key, fingerprint) not in migrated_fingerprints:
            persist_legacy_payload(key, legacy_payload, normalized)
            if (key, fingerprint) not in migrated_fingerprints:
                raise RuntimeError("legacy result fingerprint was not committed to private storage")
            migrated += 1
        compact = {
            "task_profile": "legacy_runtime_result",
            "feedback_level": level,
        }
        latency = value.get("output_latency_ms", value.get("elapsed_ms"))
        if latency is not None:
            compact["output_latency_ms"] = float(latency)
        if value.get("backend") is not None:
            compact["backend"] = str(value["backend"])
        if value.get("route") is not None:
            compact["route"] = str(value["route"])
        changed = True
        return compact, level

    for key, record in list(memory._records.items()):
        if not isinstance(record.value, dict):
            continue
        result = sanitized_value(
            key, record.value, record.reward,
            {"storage": "active", "record": asdict(record)},
        )
        if result is not None:
            record.value, record.reward = result
    for key, packed in list(memory._archive.items()):
        try:
            archived = json.loads(zlib.decompress(packed).decode("utf-8"))
            archived_key = str(archived.get("key", key))
            archived_value = archived.get("value")
            if not isinstance(archived_value, dict):
                continue
            result = sanitized_value(
                archived_key, archived_value, float(archived.get("reward", 0.0)),
                {"storage": "archive", "record": archived},
            )
            if result is not None:
                archived["value"], archived["reward"] = result
                memory._archive[key] = zlib.compress(
                    json.dumps(archived, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    level=6,
                )
        except (ValueError, TypeError, KeyError, zlib.error, json.JSONDecodeError):
            continue

    if changed:
        memory.save(memory_path)
    return migrated


def append_context_from_checkpoint(
    root: str | Path,
    checkpoint_path: str | Path,
    text: str,
    *,
    task_family: str = "general",
) -> dict[str, Any]:
    """Load the active checkpoint, compute its GRU state, and persist context at model-selected precision."""
    if not isinstance(task_family, str) or not task_family.strip():
        raise ValueError("task_family must be non-empty")
    import torch

    from src.ai.native.model import CharTokenizer, TinyCharGRU

    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    region = ContextMemoryRegion(Path(root) / "context_region", capacity="auto")
    return region.append(
        text, model=model, tokenizer=tokenizer,
        metadata={"source": "runtime_cli", "task_family": task_family.strip()},
    )
