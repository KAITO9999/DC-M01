"""Generic semantic-span provenance and answer-visibility calibration utilities."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

def build_semantic_span_sidecar(
    *,
    source_text: str,
    spans: Sequence[Mapping[str, Any]],
    segmenter_id: str,
    segmenter_version: str,
    language: str,
    family_id: str,
    split: str,
) -> dict[str, Any]:
    """Validate externally segmented spans and build a versioned UTF-8 sidecar.

    Segmentation is deliberately injected by a declared segmenter or curated source;
    this function never guesses Japanese word boundaries by splitting whitespace.
    """
    if not isinstance(source_text, str) or not source_text:
        raise ValueError("source_text must be non-empty text")
    metadata = {
        "segmenter_id": segmenter_id,
        "segmenter_version": segmenter_version,
        "language": language,
        "family_id": family_id,
        "split": split,
    }
    if any(not isinstance(value, str) or not value.strip() or len(value) > 256
           for value in metadata.values()):
        raise ValueError("segmenter and source-family metadata must be bounded non-empty strings")
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be train, valid or test")
    if not isinstance(spans, Sequence) or isinstance(spans, (str, bytes)) or not spans or len(spans) > 100_000:
        raise ValueError("spans must be a non-empty bounded sequence")

    try:
        source_bytes = source_text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("source_text must be valid UTF-8 text") from exc
    if len(source_bytes) > 10 * 1024 * 1024:
        raise ValueError("source_text exceeds the 10 MiB sidecar limit")
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    decoded_boundaries = {0, len(source_bytes)}
    cursor = 0
    for char in source_text:
        cursor += len(char.encode("utf-8"))
        decoded_boundaries.add(cursor)

    normalized: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(spans):
        if not isinstance(row, Mapping):
            raise ValueError(f"span {index} must be a mapping")
        span_id = row.get("span_id")
        unit_kind = row.get("unit_kind")
        start = row.get("start_byte")
        end = row.get("end_byte")
        parent_id = row.get("parent_span_id")
        if not isinstance(span_id, str) or not span_id or len(span_id) > 256 or span_id in by_id:
            raise ValueError(f"span {index} has an invalid or duplicate span_id")
        if not isinstance(unit_kind, str) or unit_kind not in {"word", "local_span"}:
            raise ValueError(f"span {index} unit_kind must be word or local_span")
        if (isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or not 0 <= start < end <= len(source_bytes)):
            raise ValueError(f"span {index} byte offsets are invalid")
        if start not in decoded_boundaries or end not in decoded_boundaries:
            raise ValueError(f"span {index} offset is not a UTF-8 boundary")
        if parent_id is not None and (not isinstance(parent_id, str) or not parent_id or len(parent_id) > 256):
            raise ValueError(f"span {index} parent_span_id is invalid")
        try:
            text = source_bytes[start:end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"span {index} offset is not a UTF-8 boundary") from exc
        item = {
            "span_id": span_id,
            "parent_span_id": parent_id,
            "unit_kind": unit_kind,
            "start_byte": start,
            "end_byte": end,
            "text": text,
            "source_sha256": source_hash,
        }
        normalized.append(item)
        by_id[span_id] = item

    parent_by_id = {item["span_id"]: item["parent_span_id"] for item in normalized}
    for item in normalized:
        parent_id = item["parent_span_id"]
        if parent_id is not None:
            parent = by_id.get(parent_id)
            if parent is None or parent["span_id"] == item["span_id"]:
                raise ValueError("parent_span_id must reference an existing distinct span")
            if not (parent["start_byte"] <= item["start_byte"]
                    and item["end_byte"] <= parent["end_byte"]):
                raise ValueError("child span must be contained by its parent")

    # Detect cycles iteratively so deeply nested sidecars cannot hit recursion limits.
    ancestry_state: dict[str, int] = {}
    for span_id in by_id:
        current = span_id
        trail: list[str] = []
        while current is not None and ancestry_state.get(current, 0) == 0:
            ancestry_state[current] = 1
            trail.append(current)
            current = parent_by_id[current]
        if current is not None and ancestry_state.get(current) == 1:
            raise ValueError("semantic span parent hierarchy contains a cycle")
        for visited_id in trail:
            ancestry_state[visited_id] = 2

    def is_ancestor(ancestor_id: str, descendant_id: str) -> bool:
        current = parent_by_id[descendant_id]
        while current is not None:
            if current == ancestor_id:
                return True
            current = parent_by_id[current]
        return False

    for unit_kind in ("word", "local_span"):
        peers = sorted((item for item in normalized if item["unit_kind"] == unit_kind),
                       key=lambda item: (item["start_byte"], -item["end_byte"]))
        for left, right in zip(peers, peers[1:]):
            if right["start_byte"] < left["end_byte"]:
                if not (is_ancestor(left["span_id"], right["span_id"])
                        or is_ancestor(right["span_id"], left["span_id"])):
                    raise ValueError(f"{unit_kind} spans overlap without a parent-child relation")

    return {
        "format": "dc-m01-semantic-span-sidecar",
        "schema_version": 1,
        "source_sha256": source_hash,
        **metadata,
        "spans": normalized,
    }


def validate_semantic_family_splits(sidecars: Sequence[Mapping[str, Any]]) -> None:
    """Reject source or family leakage across train/valid/test sidecar collections."""
    if not isinstance(sidecars, Sequence) or isinstance(sidecars, (str, bytes)):
        raise TypeError("sidecars must be a sequence")
    source_splits: dict[str, str] = {}
    family_splits: dict[str, str] = {}
    for index, sidecar in enumerate(sidecars):
        if not isinstance(sidecar, Mapping):
            raise ValueError(f"sidecar {index} must be a mapping")
        split = sidecar.get("split")
        source_hash = sidecar.get("source_sha256")
        family_id = sidecar.get("family_id")
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"sidecar {index} has an invalid split")
        if not isinstance(source_hash, str) or len(source_hash) != 64:
            raise ValueError(f"sidecar {index} has an invalid source hash")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"sidecar {index} has an invalid family id")
        if source_hash in source_splits and source_splits[source_hash] != split:
            raise ValueError("identical source content appears in multiple splits")
        if family_id in family_splits and family_splits[family_id] != split:
            raise ValueError("source/problem/template family leaks across splits")
        source_splits[source_hash] = split
        family_splits[family_id] = split


def answer_visible_probability(
    *,
    successes: int,
    trials: int,
    min_evidence: int,
    previous_probability: float = 0.5,
    p_floor: float = 0.1,
    p_ceiling: float = 0.8,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Calculate a bounded visibility ratio from host-evaluated held-out outcomes."""
    if (isinstance(trials, bool) or not isinstance(trials, int) or trials < 0
            or isinstance(successes, bool) or not isinstance(successes, int)
            or not 0 <= successes <= trials):
        raise ValueError("successes must be an integer between zero and trials")
    if isinstance(min_evidence, bool) or not isinstance(min_evidence, int) or min_evidence < 1:
        raise ValueError("min_evidence must be a positive integer")
    for name, value in (("previous_probability", previous_probability), ("p_floor", p_floor),
                        ("p_ceiling", p_ceiling), ("gamma", gamma)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if not 0.0 <= previous_probability <= 1.0:
        raise ValueError("previous_probability must be in [0, 1]")
    if not 0.0 < p_floor < p_ceiling < 1.0:
        raise ValueError("visibility bounds must satisfy 0 < p_floor < p_ceiling < 1")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    if trials < min_evidence:
        return {
            "probability": float(previous_probability),
            "success_rate": None,
            "evidence_count": trials,
            "updated": False,
        }

    # Beta(1, 1) smoothing prevents zero/one estimates from finite samples.
    success_rate = (successes + 1.0) / (trials + 2.0)
    probability = p_floor + (p_ceiling - p_floor) * ((1.0 - success_rate) ** gamma)
    return {
        "probability": float(probability),
        "success_rate": float(success_rate),
        "evidence_count": trials,
        "updated": True,
    }


def sample_answer_visibility(
    *,
    successes: int,
    trials: int,
    min_evidence: int,
    rng: Any,
    previous_probability: float = 0.5,
    p_floor: float = 0.1,
    p_ceiling: float = 0.8,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Sample one view; the caller must keep hidden targets outside model input."""
    if not callable(getattr(rng, "random", None)):
        raise TypeError("rng must expose random()")
    estimate = answer_visible_probability(
        successes=successes, trials=trials, min_evidence=min_evidence,
        previous_probability=previous_probability, p_floor=p_floor,
        p_ceiling=p_ceiling, gamma=gamma,
    )
    return {**estimate, "answer_visible": rng.random() < estimate["probability"]}


__all__ = [
    "build_semantic_span_sidecar",
    "answer_visible_probability", "sample_answer_visibility",
    "validate_semantic_family_splits",
]
