"""Problem weighting, specialist memory retrieval, virtual-MoE planning, and safe calculator input.

The router selects deterministic strategy/memory adapters. It is not a bank of
trained neural experts and does not turn TinyCharGRU into a general solver.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from src.memory_codec_benchmark import (
    pack_iq4_nl_inspired_payload,
    unpack_iq4_nl_inspired_payload,
)
from src.qat import pack_tq4_payload, unpack_tq4_payload
from src.self_reflection import _format_number, safe_calculate

EXPERTS = ("calculation", "logic", "decomposition", "memory", "verification")
_ALLOWED_CODECS = {"tq4_proxy", "iq4_nl_inspired", "fp32"}
_ALLOWED_CALCULATOR_CHARS = set("0123456789.+-*/%() \t\r\n")


def _unit_interval(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return result


def _text_sketch(text: str, dimensions: int = 96) -> list[float]:
    """Stable signed feature hashing over character n-grams and ASCII tokens."""
    normalized = " ".join(text.casefold().split())
    features: list[str] = []
    if len(normalized) <= 2:
        features.extend(normalized)
    else:
        features.extend(normalized[index:index + 2] for index in range(len(normalized) - 1))
        features.extend(normalized[index:index + 3] for index in range(len(normalized) - 2))
    features.extend(re.findall(r"[a-z0-9_]+", normalized))
    vector = [0.0] * dimensions
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(item * item for item in vector))
    return [item / norm for item in vector] if norm else vector


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    denominator = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return numerator / denominator if denominator else 0.0


def _compress_sketch(vector: list[float], codec: str) -> dict[str, Any]:
    if codec not in _ALLOWED_CODECS:
        raise ValueError(f"codec must be one of {sorted(_ALLOWED_CODECS)}")
    tensor = torch.tensor(vector, dtype=torch.float32)
    if codec == "fp32":
        return {"codec": codec, "values": vector}
    if codec == "tq4_proxy":
        return {"codec": codec, "payload": pack_tq4_payload(tensor, group_size=32)}
    return {"codec": codec, "payload": pack_iq4_nl_inspired_payload(tensor, group_size=32)}


def _decompress_sketch(value: dict[str, Any]) -> list[float]:
    codec = value.get("codec")
    if codec == "fp32":
        values = value.get("values")
        if not isinstance(values, list) or any(not math.isfinite(float(x)) for x in values):
            raise ValueError("invalid fp32 sketch")
        return [float(x) for x in values]
    if codec == "tq4_proxy":
        decoded = unpack_tq4_payload(value["payload"])
    elif codec == "iq4_nl_inspired":
        decoded = unpack_iq4_nl_inspired_payload(value["payload"])
    else:
        raise ValueError("unknown sketch codec")
    return [float(item) for item in decoded.reshape(-1).tolist()]


def _codec_quality(vector: list[float], codec: str) -> dict[str, float | int]:
    source = torch.tensor(vector, dtype=torch.float32)
    packed = _compress_sketch(vector, codec)
    restored = torch.tensor(_decompress_sketch(packed), dtype=torch.float32)
    delta = restored - source
    norm = float(torch.linalg.vector_norm(source).item())
    cosine = float(F.cosine_similarity(source.unsqueeze(0), restored.unsqueeze(0)).item())
    serialized_bytes = len(json.dumps(packed, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    return {
        "relative_l2_error": float(torch.linalg.vector_norm(delta).item()) / max(norm, 1e-12),
        "cosine_similarity": cosine,
        "serialized_bytes": serialized_bytes,
    }


def _choose_memory_codec(
    vector: list[float], *, importance: float, priority: float, verified: bool,
) -> tuple[str, str, dict[str, Any]]:
    if verified or importance >= 0.80 or priority >= 0.85:
        return "fp32", "lossless_for_verified_or_high_priority", {
            "relative_l2_error": 0.0, "cosine_similarity": 1.0,
            "serialized_bytes": len(json.dumps(vector, separators=(",", ":")).encode("utf-8")),
        }
    candidates = []
    for codec in ("tq4_proxy", "iq4_nl_inspired"):
        quality = _codec_quality(vector, codec)
        quality_ok = quality["cosine_similarity"] >= 0.97 and quality["relative_l2_error"] <= 0.18
        if quality_ok:
            score = quality["relative_l2_error"] + 0.35 * (1.0 - quality["cosine_similarity"])
            candidates.append((score, quality["serialized_bytes"], codec, quality))
    if not candidates:
        return "fp32", "lossless_quality_guard_fallback", {
            "relative_l2_error": 0.0, "cosine_similarity": 1.0,
            "serialized_bytes": len(json.dumps(vector, separators=(",", ":")).encode("utf-8")),
        }
    # Storage reduction is the first criterion after the candidate passes the
    # quality guard; reconstruction quality breaks ties/near-equivalent choices.
    _, _, codec, quality = min(candidates, key=lambda row: (row[1], row[0], row[2]))
    return codec, "compression_first_quality_guard_selected_" + codec, quality


def _token_set(text: str) -> set[str]:
    chars = " ".join(text.casefold().split())
    values = set(re.findall(r"[a-z0-9_]+", chars))
    values.update(chars[index:index + 2] for index in range(max(0, len(chars) - 1)))
    return values


def assess_problem(
    problem: str,
    *,
    consequence: float = 0.5,
    urgency: float = 0.5,
    model_uncertainty: float = 0.5,
    prior_similarity: float | None = None,
    recent_failures: int = 0,
) -> dict[str, Any]:
    """Return separate priority, effort, uncertainty, and allocation estimates.

    Consequence and urgency should be supplied by the caller when known; they
    are not inferred as objective real-world stakes from text alone.
    """
    if not isinstance(problem, str) or not problem.strip() or len(problem) > 8192:
        raise ValueError("problem must be a non-empty string of at most 8192 characters")
    consequence_value = _unit_interval("consequence", consequence)
    urgency_value = _unit_interval("urgency", urgency)
    uncertainty_value = _unit_interval("model_uncertainty", model_uncertainty)
    if prior_similarity is None:
        grams = _token_set(problem)
        diversity = min(1.0, len(grams) / max(1.0, len(problem) * 0.55))
        novelty_value = min(1.0, max(0.0, 0.55 + 0.45 * (1.0 - diversity)))
        similarity_value = None
    else:
        similarity_value = _unit_interval("prior_similarity", prior_similarity)
        novelty_value = 1.0 - similarity_value
    if isinstance(recent_failures, bool) or not isinstance(recent_failures, int) or not 0 <= recent_failures <= 100:
        raise ValueError("recent_failures must be an integer between 0 and 100")

    text = problem.strip()
    operators = len(re.findall(r"(?:\+|-|\*|/|=|≤|≥|なら|かつ|または)", text))
    clauses = len(re.findall(r"(?:ただし|一方|条件|場合|なら|さらに|しかし|and|or|if|unless)", text, re.IGNORECASE))
    length_component = min(1.0, len(text) / 600.0)
    operator_component = min(1.0, operators / 8.0)
    clause_component = min(1.0, clauses / 6.0)
    complexity = min(1.0, 0.35 * length_component + 0.35 * operator_component + 0.30 * clause_component)
    failure_component = min(1.0, recent_failures / 4.0)
    priority = (
        0.40 * consequence_value + 0.25 * urgency_value
        + 0.15 * novelty_value + 0.10 * uncertainty_value
        + 0.10 * complexity
    )
    effort = min(1.0, max(0.0,
        0.27 * complexity + 0.31 * uncertainty_value
        + 0.27 * novelty_value + 0.10 * failure_component
        + 0.05 * consequence_value,
    ))
    unknown = novelty_value >= 0.68 and uncertainty_value >= 0.55
    parallel_slots = 1 if effort < 0.30 else (2 if effort < 0.55 else (3 if effort < 0.78 else 4))
    verification_passes = 3 if consequence_value >= 0.8 or urgency_value >= 0.9 else (
        2 if uncertainty_value >= 0.65 or recent_failures >= 2 else 1
    )
    return {
        "problem": text,
        "complexity": round(complexity, 6),
        "novelty": round(novelty_value, 6),
        "prior_similarity": similarity_value,
        "model_uncertainty": uncertainty_value,
        "consequence": consequence_value,
        "urgency": urgency_value,
        "recent_failures": recent_failures,
        "priority_score": round(priority, 6),
        "effort_score": round(effort, 6),
        "unknown_problem": bool(unknown),
        "parallel_slots": parallel_slots,
        "verification_passes": verification_passes,
        "verification_level": "strict" if verification_passes >= 3 else ("enhanced" if verification_passes == 2 else "standard"),
        "allocation_reason": (
            "novel_and_uncertain" if unknown else
            "high_consequence" if consequence_value >= 0.8 else
            "complex_or_repeated_failure" if effort >= 0.55 else "normal_budget"
        ),
        "score_semantics": {
            "priority": "importance/urgency; not the same as solution difficulty",
            "effort": "estimated reasoning and verification budget; heuristic, not a model probability",
            "novelty": "inverse of supplied memory similarity, or text-sketch heuristic when similarity is unavailable",
        },
    }


class SpecialistMemoryStore:
    """Append-only cases with lossless text and a separately quantized retrieval sketch."""

    def __init__(self, path: str | Path, *, sketch_dimensions: int = 96):
        if isinstance(sketch_dimensions, bool) or not isinstance(sketch_dimensions, int) or not 16 <= sketch_dimensions <= 512:
            raise ValueError("sketch_dimensions must be between 16 and 512")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sketch_dimensions = sketch_dimensions
        self._lock = threading.RLock()

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        with self._lock:
            for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"corrupt specialist memory at line {line_number}") from exc
                if not isinstance(row, dict) or row.get("schema_version") != 1:
                    raise ValueError(f"invalid specialist memory at line {line_number}")
                rows.append(row)
        return rows

    def add(
        self,
        text: str,
        *,
        task_family: str = "general",
        specialists: list[str] | tuple[str, ...] = ("decomposition",),
        tags: list[str] | tuple[str, ...] = (),
        importance: float = 0.5,
        priority: float = 0.5,
        verified: bool = False,
        outcome_score: float | None = None,
        resolution: str | None = None,
        verification_method: str | None = None,
        codec: str = "tq4_proxy",
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip() or len(text) > 8192:
            raise ValueError("text must be non-empty and at most 8192 characters")
        if not isinstance(task_family, str) or not task_family.strip() or len(task_family) > 64:
            raise ValueError("task_family must be a non-empty string of at most 64 characters")
        if not isinstance(specialists, (list, tuple)) or not specialists or any(
            not isinstance(item, str) for item in specialists
        ):
            raise ValueError("specialists must be a non-empty list/tuple of strings")
        selected = tuple(dict.fromkeys(specialists))
        if not selected or any(item not in EXPERTS for item in selected):
            raise ValueError(f"specialists must be selected from {EXPERTS}")
        if not isinstance(tags, (list, tuple)) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError("tags must be a list/tuple of strings")
        normalized_tags = tuple(dict.fromkeys(tag.strip() for tag in tags))
        if any(not tag or len(tag) > 64 for tag in normalized_tags) or len(normalized_tags) > 32:
            raise ValueError("tags must contain at most 32 non-empty strings of at most 64 characters")
        importance_value = _unit_interval("importance", importance)
        priority_value = _unit_interval("priority", priority)
        if resolution is not None and (
            not isinstance(resolution, str) or len(resolution) > 8192
        ):
            raise ValueError("resolution must be a string of at most 8192 characters")
        if verification_method is not None and (
            not isinstance(verification_method, str) or len(verification_method) > 120
        ):
            raise ValueError("verification_method must be a string of at most 120 characters")
        requested_codec = codec
        if codec not in _ALLOWED_CODECS and codec != "auto":
            raise ValueError(f"codec must be one of {sorted(_ALLOWED_CODECS)} or 'auto'")
        if outcome_score is not None and (
            isinstance(outcome_score, bool)
            or not isinstance(outcome_score, (int, float))
            or not math.isfinite(float(outcome_score))
            or not -1 <= float(outcome_score) <= 1
        ):
            raise ValueError("outcome_score must be within [-1, 1]")
        if verified and outcome_score is None:
            outcome_score = 1.0
        sketch = _text_sketch(text, self.sketch_dimensions)
        if codec == "auto":
            codec, codec_policy, codec_quality = _choose_memory_codec(
                sketch, importance=importance_value, priority=priority_value,
                verified=verified,
            )
        else:
            codec_policy = {
                "fp32": "explicit_lossless_codec",
                "tq4_proxy": "explicit_tq4_proxy",
                "iq4_nl_inspired": "explicit_experimental_codec",
            }[codec]
            codec_quality = (
                {"relative_l2_error": 0.0, "cosine_similarity": 1.0}
                if codec == "fp32" else _codec_quality(sketch, codec)
            )
        record = {
            "schema_version": 1,
            "id": "spm-" + uuid.uuid4().hex[:16],
            "timestamp": float(time.time() if timestamp is None else timestamp),
            "text": text,
            "task_family": task_family.strip(),
            "specialists": list(selected),
            "tags": list(normalized_tags),
            "importance": importance_value,
            "priority": priority_value,
            "verified": bool(verified),
            "outcome_score": float(outcome_score) if outcome_score is not None else None,
            "resolution": resolution,
            "resolution_sha256": hashlib.sha256(resolution.encode("utf-8")).hexdigest() if resolution is not None else None,
            "verification_method": verification_method,
            "sketch_dimensions": self.sketch_dimensions,
            "sketch": _compress_sketch(sketch, codec),
            "codec_policy": codec_policy,
            "requested_codec": requested_codec,
            "codec_quality": codec_quality,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text_storage": "exact",
        }
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        summary = {key: record[key] for key in (
            "id", "task_family", "specialists", "importance", "priority",
            "verified", "codec_policy", "codec_quality", "text_sha256",
        )}
        summary["codec"] = record["sketch"]["codec"]
        return summary

    def retrieve(
        self,
        query: str,
        *,
        specialists: list[str] | tuple[str, ...] | None = None,
        task_family: str | None = None,
        tags: list[str] | tuple[str, ...] = (),
        top_k: int = 5,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip() or len(query) > 8192:
            raise ValueError("query must be a non-empty string of at most 8192 characters")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 50:
            raise ValueError("top_k must be between 0 and 50")
        requested = set(specialists or ())
        if requested - set(EXPERTS):
            raise ValueError("unknown specialist filter")
        if now is not None and (
            isinstance(now, bool) or not isinstance(now, (int, float))
            or not math.isfinite(float(now)) or now < 0.0
        ):
            raise ValueError("now must be finite and non-negative")
        query_vector = _text_sketch(query, self.sketch_dimensions)
        query_tags = set(tags)
        results = []
        for row in self._load():
            if requested and not requested.intersection(row.get("specialists", [])):
                continue
            if task_family is not None and row.get("task_family") != task_family:
                continue
            source = row.get("text", "")
            if hashlib.sha256(source.encode("utf-8")).hexdigest() != row.get("text_sha256"):
                raise ValueError(f"specialist memory integrity failure: {row.get('id')}")
            resolution = row.get("resolution")
            if resolution is not None and hashlib.sha256(resolution.encode("utf-8")).hexdigest() != row.get("resolution_sha256"):
                raise ValueError(f"specialist memory resolution integrity failure: {row.get('id')}")
            stored_vector = _decompress_sketch(row.get("sketch", {}))
            if len(stored_vector) != self.sketch_dimensions:
                raise ValueError("stored specialist sketch dimensions changed")
            cosine = _cosine(query_vector, stored_vector)
            similarity = max(0.0, min(1.0, cosine))
            row_tags = set(row.get("tags", []))
            tag_score = len(query_tags & row_tags) / max(1, len(query_tags | row_tags)) if query_tags or row_tags else 0.0
            family_score = 1.0 if task_family and row.get("task_family") == task_family else 0.0
            importance = _unit_interval("stored importance", row.get("importance", 0.5))
            priority = _unit_interval("stored priority", row.get("priority", 0.5))
            raw_outcome = row.get("outcome_score")
            outcome_score = 0.0 if raw_outcome is None else max(-1.0, min(1.0, float(raw_outcome)))
            outcome_utility = 0.5 * (outcome_score + 1.0)
            score = (
                0.60 * similarity + 0.10 * tag_score + 0.10 * family_score
                + 0.10 * importance + 0.05 * priority
                + 0.05 * outcome_utility
            )
            results.append({
                "id": row["id"],
                "timestamp": row.get("timestamp", 0.0),
                "text": source,
                "resolution": resolution,
                "verification_method": row.get("verification_method"),
                "task_family": row["task_family"],
                "specialists": row["specialists"],
                "tags": row["tags"],
                "importance": importance,
                "priority": priority,
                "verified": row["verified"],
                "outcome_score": row["outcome_score"],
                "outcome_utility": outcome_utility,
                "recency_score": None,
                "recency_weight": 0.0,
                "similarity": round(similarity, 6),
                "retrieval_score": round(score, 6),
                "raw_text_exact": True,
                "text_sha256": row["text_sha256"],
                "codec": row["sketch"]["codec"],
            })
        results.sort(key=lambda item: (item["retrieval_score"], item["importance"]), reverse=True)
        return results[:top_k]


    def list_records(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        rows = self._load()
        return [{
            "id": row["id"],
            "task_family": row["task_family"],
            "specialists": row["specialists"],
            "importance": row["importance"],
            "priority": row["priority"],
            "verified": row["verified"],
            "codec": row["sketch"]["codec"],
            "codec_policy": row.get("codec_policy"),
            "text_preview": row["text"][:160],
            "timestamp": row.get("timestamp", 0.0),
        } for row in rows[-limit:][::-1]]

    def recompress(self, identifier: str, *, codec: str = "auto") -> dict[str, Any]:
        if not isinstance(identifier, str) or not identifier or len(identifier) > 100:
            raise ValueError("identifier must be a non-empty memory id")
        if codec not in _ALLOWED_CODECS and codec != "auto":
            raise ValueError(f"codec must be one of {sorted(_ALLOWED_CODECS)} or 'auto'")
        with self._lock:
            rows = self._load()
            matches = [row for row in rows if row.get("id") == identifier]
            if len(matches) != 1:
                raise KeyError(f"specialist memory id not found or duplicated: {identifier}")
            row = matches[0]
            text = row.get("text", "")
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != row.get("text_sha256"):
                raise ValueError("problem text failed its SHA-256 integrity check")
            vector = _text_sketch(text, int(row["sketch_dimensions"]))
            requested_codec = codec
            if codec == "auto":
                codec, policy, quality = _choose_memory_codec(
                    vector, importance=float(row["importance"]),
                    priority=float(row["priority"]), verified=bool(row["verified"]),
                )
            else:
                policy = "explicit_recompression_" + codec
                quality = (
                    {"relative_l2_error": 0.0, "cosine_similarity": 1.0}
                    if codec == "fp32" else _codec_quality(vector, codec)
                )
                if codec != "fp32" and (
                    quality["cosine_similarity"] < 0.97
                    or quality["relative_l2_error"] > 0.18
                ):
                    raise ValueError("quality guard refused lossy recompression; use auto or fp32")
            previous_codec = row["sketch"]["codec"]
            if previous_codec == codec:
                return {
                    "updated": False, "id": identifier, "codec": codec,
                    "reason": "already_using_selected_codec", "codec_quality": quality,
                }
            history = list(row.get("codec_history", []))
            history.append({
                "codec": previous_codec,
                "timestamp": time.time(),
                "policy": row.get("codec_policy"),
            })
            row["codec_history"] = history[-8:]
            row["sketch"] = _compress_sketch(vector, codec)
            row["codec_policy"] = policy
            row["requested_codec"] = requested_codec
            row["codec_quality"] = quality
            row["compression_updated_at"] = time.time()
            temp = self.path.with_name(self.path.name + ".tmp")
            with temp.open("w", encoding="utf-8") as stream:
                for entry in rows:
                    stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, self.path)
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
            return {
                "updated": True, "id": identifier, "previous_codec": previous_codec,
                "codec": codec, "codec_policy": policy, "codec_quality": quality,
                "raw_text_sha256_unchanged": hashlib.sha256(text.encode("utf-8")).hexdigest() == row["text_sha256"],
            }



def _specialist_analysis(
    expert: str, problem: str, assessment: dict[str, Any],
) -> dict[str, Any]:
    """Run a bounded, deterministic first-pass strategy adapter."""
    if expert == "calculation":
        try:
            result = CalculatorCharacterReader().execute(problem)
            return {
                "status": "candidate_calculated",
                "expression": result["expression"],
                "calculator_input": result["calculator_input"],
                "result": result["result"],
                "character_trace": result["trace"],
                "requires_external_verification": True,
            }
        except ValueError as exc:
            return {"status": "not_applicable_or_ambiguous", "reason": str(exc)}
    if expert == "logic":
        markers = {
            "condition": re.findall(r"条件.{0,24}", problem),
            "implication": re.findall(r"(?:なら|の場合|if|unless).{0,32}", problem, re.IGNORECASE),
            "negation_or_exception": re.findall(r"(?:ない|ではない|除く|ただし|unless|not).{0,24}", problem, re.IGNORECASE),
            "counterexample": re.findall(r"(?:反例|例外|矛盾|counterexample)", problem, re.IGNORECASE),
        }
        return {
            "status": "logic_structure_extracted",
            "markers": markers,
            "requires_condition_check": bool(markers["condition"] or markers["implication"]),
            "requires_counterexample_search": bool(markers["counterexample"] or markers["negation_or_exception"]),
        }
    if expert == "decomposition":
        separators = r"(?:。|\n+|;|さらに|また|次に|一方で|and then|then)"
        parts = re.split(separators, problem)
        pieces = [part.strip(" \t\r\n・、,;") for part in parts if part.strip(" \t\r\n・、,;")]
        if len(pieces) <= 1:
            parts = re.split(r"(?:かつ|および| and | while )", problem, flags=re.IGNORECASE)
            pieces = [part.strip() for part in parts if part.strip()]
        return {
            "status": "subproblems_prepared" if len(pieces) > 1 else "single_problem_unit",
            "subproblem_count": len(pieces),
            "subproblems": pieces[:12],
            "overflow_count": max(0, len(pieces) - 12),
        }
    if expert == "memory":
        return {
            "status": "specialist_memory_search",
            "search_mode": "hashed_character_ngram_baseline",
            "top_k": 4,
        }
    if expert == "verification":
        checks = ["premises_and_assumptions", "boundary_conditions", "independent_recalculation_or_recheck"]
        if assessment.get("model_uncertainty", 0.0) >= 0.55:
            checks.append("alternative_hypothesis")
        if assessment.get("unknown_problem"):
            checks.extend(["counterexample_search", "held_out_or_external_evidence"])
        if assessment.get("consequence", 0.0) >= 0.8:
            checks.append("independent_second_pass")
        return {
            "status": "verification_plan_prepared",
            "checks": list(dict.fromkeys(checks)),
            "required_passes": assessment.get("verification_passes", 1),
        }
    raise KeyError(expert)


class VirtualMoERouter:
    """Dynamic Top-K routing over strategy/memory adapters, with verified reward updates."""

    _PATTERNS: ClassVar[dict[str, re.Pattern[str]]] = {
        "calculation": re.compile(r"[0-9]|[+*/%]|計算|数値|算出|式"),
        "logic": re.compile(r"条件|なら|論理|矛盾|反例|証明|if\b|unless\b", re.IGNORECASE),
        "decomposition": re.compile(r"分解|複合|手順|複数|整理|構成|比較|first|then", re.IGNORECASE),
        "memory": re.compile(r"過去|以前|類似|記憶|再利用|覚え|既知|history", re.IGNORECASE),
        "verification": re.compile(r"検証|確認|証明|比較|精度|根拠|確かめ|verify", re.IGNORECASE),
    }

    def __init__(self, *, state_path: str | Path | None = None, learning_rate: float = 0.15):
        if isinstance(learning_rate, bool) or not math.isfinite(float(learning_rate)) or not 0.001 <= learning_rate <= 1:
            raise ValueError("learning_rate must be within [0.001, 1]")
        self.state_path = Path(state_path) if state_path else None
        self.learning_rate = float(learning_rate)
        self._scores: dict[tuple[str, str], float] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise ValueError("invalid virtual MoE state")
        for key, value in data.get("scores", {}).items():
            context, expert = key.split("|", 1)
            if expert not in EXPERTS or not math.isfinite(float(value)) or not -2 <= float(value) <= 2:
                raise ValueError("invalid virtual MoE score")
            self._scores[(context, expert)] = float(value)

    def _save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": 1,
            "scores": {f"{context}|{expert}": value for (context, expert), value in self._scores.items()},
        }
        temp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, self.state_path)

    def score(self, expert: str, context: str = "general") -> float:
        if expert not in EXPERTS:
            raise KeyError(expert)
        return float(self._scores.get((str(context), expert), 0.0))

    def route(
        self, problem: str, assessment: dict[str, Any], *, task_family: str | None = "general",
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("problem must be non-empty")
        if not isinstance(assessment, dict):
            raise TypeError("assessment must be an object from assess_problem")
        requested = top_k if top_k is not None else int(assessment.get("parallel_slots", 1))
        if isinstance(requested, bool) or not isinstance(requested, int) or not 1 <= requested <= len(EXPERTS):
            raise ValueError(f"top_k must be between 1 and {len(EXPERTS)}")
        candidates = []
        for order, expert in enumerate(EXPERTS):
            pattern_match = bool(self._PATTERNS[expert].search(problem))
            base = 0.18 + (0.62 if pattern_match else 0.0)
            if expert == "calculation" and re.search(r"\d+\s*[+\-*/%]\s*\d+", problem):
                base += 0.16
            if expert == "verification":
                base += 0.10 * float(assessment.get("model_uncertainty", 0.5))
            if expert == "decomposition":
                base += 0.12 * float(assessment.get("complexity", 0.0))
            if expert == "memory":
                base += 0.10 * float(assessment.get("novelty", 0.5))
            learned = self.score(expert, task_family or "general")
            score = base + 0.20 * learned
            candidates.append({"expert": expert, "score": round(score, 6),
                               "base_score": round(base, 6), "learned_adjustment": round(0.20 * learned, 6),
                               "matched_problem_pattern": pattern_match, "order": order})
        candidates.sort(key=lambda item: (item["score"], -item["order"]), reverse=True)
        return candidates[:requested]

    def observe(self, expert: str, *, reward: float, context: str = "general", verified: bool) -> dict[str, Any]:
        if expert not in EXPERTS:
            raise KeyError(expert)
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(float(reward)) or not -1 <= reward <= 1:
            raise ValueError("reward must be finite and within [-1, 1]")
        if not verified:
            return {"updated": False, "reason": "unverified_outcome", "score": self.score(expert, context)}
        with self._lock:
            key = (str(context), expert)
            old = self._scores.get(key, 0.0)
            self._scores[key] = max(-2.0, min(2.0, old + self.learning_rate * (float(reward) - old)))
            self._save()
            return {"updated": True, "score": self._scores[key], "previous_score": old}

    def prepare_parallel(
        self, problem: str, assessment: dict[str, Any], store: SpecialistMemoryStore, *,
        max_workers: int = 4, task_family: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or not 1 <= max_workers <= 4:
            raise ValueError("max_workers must be between 1 and 4")
        selected = self.route(problem, assessment, task_family=task_family)
        worker_count = min(max_workers, len(selected))
        def retrieve(expert: str) -> dict[str, Any]:
            # Share one process-wide CPU budget with other concurrent worker pools.
            from src.foundations.execution.cpu_thread_budget import (
                get_cpu_thread_budget,
            )
            with get_cpu_thread_budget().slot():
                memories = store.retrieve(problem, specialists=[expert], task_family=None, top_k=4)
                analysis = _specialist_analysis(expert, problem, assessment)
            return {
                "expert": expert,
                "memories": memories,
                "analysis": analysis,
                "execution": "independent_specialist_adapter",
                "neural_model_inference": False,
            }
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="dcm01-specialist") as pool:
            futures = {expert["expert"]: pool.submit(retrieve, expert["expert"]) for expert in selected}
            rows = [futures[item["expert"]].result() for item in selected]
        return {
            "selected_experts": [item["expert"] for item in selected],
            "expert_scores": selected,
            "retrievals": rows,
            "max_workers": worker_count,
            "execution": "parallel_independent_specialist_analysis_and_memory_retrieval",
            "model_inference_parallelized": False,
            "specialist_analysis_mode": "deterministic_runtime_adapters",
            "neural_expert_weights": False,
        }


class CalculatorCharacterReader:
    """Deterministic character-copy bridge from visible text to safe calculator."""

    _CANDIDATE = re.compile(r"(?<![A-Za-z0-9_])\(*\s*[-+]?\d[\d\s.+\-*/%()]*")

    def __init__(self, *, max_source_chars: int = 2048):
        if isinstance(max_source_chars, bool) or not isinstance(max_source_chars, int) or not 1 <= max_source_chars <= 8192:
            raise ValueError("max_source_chars must be between 1 and 8192")
        self.max_source_chars = max_source_chars

    def _extract_match(self, source_text: str) -> re.Match[str]:
        candidates = []
        for match in self._CANDIDATE.finditer(source_text):
            expression = match.group(0).strip()
            if not expression:
                continue
            try:
                safe_calculate(expression)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            candidates.append((expression, match.start(), match.end()))
        unique = list(dict.fromkeys(item[0] for item in candidates))
        if not unique:
            raise ValueError("no valid arithmetic expression was found in visible text")
        if len(unique) != 1:
            raise ValueError("ambiguous visible text: multiple valid arithmetic expressions were found")
        expression = unique[0]
        return next(match for match in self._CANDIDATE.finditer(source_text)
                    if match.group(0).strip() == expression and self._is_valid(match.group(0).strip()))

    @staticmethod
    def _is_valid(expression: str) -> bool:
        try:
            safe_calculate(expression)
            return True
        except (ValueError, ZeroDivisionError, OverflowError):
            return False

    def execute(self, visible_text: str, *, explicit_expression: str | None = None) -> dict[str, Any]:
        if not isinstance(visible_text, str) or not visible_text or len(visible_text) > self.max_source_chars:
            raise ValueError("visible_text must be non-empty and within the configured character limit")
        if explicit_expression is not None:
            if not isinstance(explicit_expression, str) or not explicit_expression.strip():
                raise ValueError("explicit_expression must be a non-empty string")
            expression = explicit_expression.strip()
            source_mode = "explicit_visible_selection"
            source_offset = 0
        else:
            match = self._extract_match(visible_text)
            raw_match = match.group(0)
            leading = len(raw_match) - len(raw_match.lstrip())
            expression = raw_match.strip()
            source_mode = "visible_text_scan"
            source_offset = match.start() + leading
        calculator_chars = []
        trace = []
        for index, character in enumerate(expression):
            if character not in _ALLOWED_CALCULATOR_CHARS:
                raise ValueError("selected expression contains a character the calculator cannot accept")
            calculator_chars.append(character)
            trace.append({
                "sequence": len(trace) + 1,
                "source_index": source_offset + index + 1,
                "character": character,
                "accepted": True,
            })
        calculator_input = "".join(calculator_chars)
        if calculator_input != expression:
            raise ValueError("character input did not reconstruct the selected expression")
        result = _format_number(safe_calculate(calculator_input))
        return {
            "source_mode": source_mode,
            "visible_text": visible_text,
            "expression": expression,
            "calculator_input": calculator_input,
            "result": result,
            "characters_entered": len(trace),
            "trace": trace,
            "safe_calculator": True,
            "execution_model": "deterministic_character_reader_scaffold",
            "model_autonomous_typing": False,
        }


class CharacterInputExperienceStore:
    """Append verified character-input traces as future action-policy training examples."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def record(self, result: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(result, dict):
            raise TypeError("calculator result must be an object")
        visible_text = result.get("visible_text")
        expression = result.get("expression")
        calculator_input = result.get("calculator_input")
        observed_result = result.get("result")
        trace = result.get("trace")
        if any(not isinstance(value, str) or not value for value in
               (visible_text, expression, calculator_input, observed_result)):
            raise ValueError("visible text, expression, calculator input and result are required")
        if result.get("safe_calculator") is not True or not isinstance(trace, list) or not trace:
            raise ValueError("safe calculator execution and a non-empty character trace are required")
        if len(visible_text) > 2048 or len(expression) > 512 or len(trace) > 512:
            raise ValueError("character input training example exceeds its size limit")
        characters = []
        target_actions = []
        for position, item in enumerate(trace, start=1):
            if not isinstance(item, dict) or item.get("sequence") != position:
                raise ValueError("character trace sequence is invalid")
            character = item.get("character")
            source_index = item.get("source_index")
            if (not isinstance(character, str) or len(character) != 1
                    or character not in _ALLOWED_CALCULATOR_CHARS
                    or item.get("accepted") is not True
                    or isinstance(source_index, bool) or not isinstance(source_index, int)
                    or not 1 <= source_index <= len(visible_text)):
                raise ValueError("character trace contains an invalid character or source position")
            if visible_text[source_index - 1] != character:
                raise ValueError("character trace source position does not match visible text")
            characters.append(character)
            target_actions.append({
                "step": position,
                "action": "TYPE_CHARACTER",
                "character": character,
                "source_index": source_index,
            })
        reconstructed = "".join(characters)
        if reconstructed != calculator_input or calculator_input != expression:
            raise ValueError("calculator input does not match the source character trace")
        verified_result = _format_number(safe_calculate(expression))
        if verified_result != observed_result:
            raise ValueError("calculator result does not match the trusted safe calculator")
        target_actions.extend([
            {"step": len(target_actions) + 1, "action": "PRESS_ENTER"},
            {"step": len(target_actions) + 2, "action": "READ_CALCULATOR_RESULT"},
        ])
        record = {
            "schema_version": 1,
            "id": "charact-" + uuid.uuid4().hex[:16],
            "created_at": time.time(),
            "visible_text": visible_text,
            "expression": expression,
            "calculator_input": calculator_input,
            "observed_result": observed_result,
            "visible_text_sha256": hashlib.sha256(visible_text.encode("utf-8")).hexdigest(),
            "input_sha256": hashlib.sha256(calculator_input.encode("utf-8")).hexdigest(),
            "source_trace": trace,
            "target_actions": target_actions,
            "tool_result_verified": True,
            "independently_cross_checked": False,
            "teacher": "CalculatorCharacterReader + safe_calculate",
            "dataset_kind": "supervised_character_action_trace",
            "training_status": "pending_action_tokenizer",
            "checkpoint_updated": False,
        }
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        return record

    def list_experiences(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if not self.path.is_file():
            return []
        records = []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt character-input experience at line {line_number}") from exc
            if not isinstance(record, dict) or record.get("schema_version") != 1:
                raise ValueError(f"invalid character-input experience at line {line_number}")
            records.append(record)
        return records[-limit:][::-1]


def random_arithmetic_cases(*, seed: int, count: int) -> list[dict[str, Any]]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")  # noqa: TRY004 -- preserve established ValueError validation API.
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 1000:
        raise ValueError("count must be between 1 and 1000")
    rng = random.Random(seed)
    rows = []
    seen = set()
    attempts = 0
    while len(rows) < count and attempts < count * 30:
        attempts += 1
        kind = rng.randrange(4)
        a, b, c, d = (rng.randint(2, 20) for _ in range(4))
        if kind == 0:
            expression = f"{a} + {b} * {c}"
        elif kind == 1:
            expression = f"({a} + {b}) * {c}"
        elif kind == 2:
            expression = f"({a} * {b}) / {b}"
        else:
            expression = f"{a} - {b} + {c} * {d}"
        if expression in seen:
            continue
        value = safe_calculate(expression)
        if expression not in seen:
            seen.add(expression)
            rows.append({
                "case_id": f"random-{len(rows) + 1:04d}",
                "expression": expression,
                "expected": _format_number(value),
                "operator_count": len(re.findall(r"[+*/-]", expression)),
                "generation_kind": ("precedence" if kind == 0 else "parenthesized" if kind == 1
                                    else "exact_division" if kind == 2 else "mixed"),
            })
    if len(rows) < count:
        raise RuntimeError("could not generate enough unique arithmetic expressions")
    return rows


def _checkpoint_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_random_arithmetic_benchmark(
    *, root: str | Path, cases: int = 24, seed: int = 17,
) -> dict[str, Any]:
    """Frozen-checkpoint trial: model candidate + visible-character calculator path."""
    root_path = Path(root)
    checkpoint_path = root_path / "checkpoints" / "dc_m01_tiny.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    before = _checkpoint_digest(checkpoint_path)
    import torch

    from src.ai.native.model import CharTokenizer, TinyCharGRU
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    reader = CalculatorCharacterReader()
    router = VirtualMoERouter(state_path=root_path / "memory" / "virtual_moe_scores.json")
    rows = []
    for item in random_arithmetic_cases(seed=seed, count=cases):
        expression = item["expression"]
        prompt = f"計算問題: {expression}"
        encoded = tokenizer.encode(prompt)
        unknown = sum(token == 3 for token in encoded)
        with torch.inference_mode():
            candidate = model.generate(prompt, tokenizer, max_new_tokens=12).strip()
        assessment = assess_problem(
            prompt, consequence=0.5, urgency=0.3,
            model_uncertainty=min(1.0, 0.55 + unknown / max(1, len(encoded))),
            prior_similarity=0.0,
        )
        selected = router.route(prompt, assessment, task_family="arithmetic")
        calculator = reader.execute(prompt)
        rows.append({
            **item,
            "prompt": prompt,
            "model_candidate": candidate,
            "direct_exact": candidate == item["expected"],
            "calculator_input": calculator["calculator_input"],
            "character_count": calculator["characters_entered"],
            "character_trace_verified": calculator["calculator_input"] == expression,
            "calculator_result": calculator["result"],
            "tool_exact": calculator["result"] == item["expected"],
            "unknown_character_count": unknown,
            "problem_priority": assessment["priority_score"],
            "problem_effort": assessment["effort_score"],
            "unknown_problem": assessment["unknown_problem"],
            "selected_specialists": [row["expert"] for row in selected],
        })
    after = _checkpoint_digest(checkpoint_path)
    direct = sum(row["direct_exact"] for row in rows)
    tool_ok = sum(row["tool_exact"] for row in rows)
    return {
        "schema_version": 1,
        "benchmark": "DC-M01 random arithmetic + visible character input",
        "seed": seed,
        "requested_cases": cases,
        "completed_cases": len(rows),
        "direct_exact": direct,
        "direct_accuracy": direct / max(1, len(rows)),
        "character_input_success": sum(row["character_trace_verified"] for row in rows),
        "tool_exact": tool_ok,
        "tool_accuracy": tool_ok / max(1, len(rows)),
        "checkpoint_sha256_before": before,
        "checkpoint_sha256_after": after,
        "checkpoint_unchanged": before == after,
        "checkpoint_mutated": False,
        "model_autonomous_tool_use": False,
        "expert_routing": "virtual_strategy_and_memory_router",
        "parallel_model_inference": False,
        "trials": rows,
        "interpretation": {
            "direct_accuracy": "Frozen TinyCharGRU exact-match before calculator correction.",
            "tool_accuracy": "Character-reader plus trusted safe calculator result; not model-alone arithmetic.",
            "input_path": "Visible problem text is scanned character-by-character and reconstructed before calculator execution.",
            "limitations": "The character reader and specialist router are deterministic runtime scaffolds. TinyCharGRU has not learned autonomous typing or general problem-solving.",
        },
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    random_parser = subparsers.add_parser("random-benchmark")
    random_parser.add_argument("--cases", type=int, default=24)
    random_parser.add_argument("--seed", type=int, default=17)
    codec_parser = subparsers.add_parser("codec-benchmark")
    codec_parser.add_argument("--records", type=int, default=32)
    codec_parser.add_argument("--dimensions", type=int, default=64)
    codec_parser.add_argument("--top-k", type=int, default=5)
    codec_parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.command == "random-benchmark":
        from src.runtime_backends import ROOT
        report = run_random_arithmetic_benchmark(root=ROOT, cases=args.cases, seed=args.seed)
        destination = ROOT / "reports" / "problem_random_benchmark_latest.json"
    else:
        from src.memory_codec_benchmark import run_memory_codec_benchmark
        from src.runtime_backends import ROOT
        report = run_memory_codec_benchmark(seed=args.seed, records=args.records,
                                            dimensions=args.dimensions, top_k=args.top_k)
        destination = ROOT / "reports" / "memory_codec_benchmark_latest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps({"status": "completed", "report_path": str(destination),
                      "summary": {key: value for key, value in report.items()
                                  if key not in {"trials", "formats"}}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
