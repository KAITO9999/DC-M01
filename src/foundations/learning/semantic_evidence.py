"""Typed semantic frames and evidence-grounded claim judgement primitives."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

JUDGEMENTS = frozenset({"supported", "refuted", "insufficient", "conflicting", "time_sensitive"})
RELATIONS = frozenset({"support", "refute"})


def validate_semantic_frame(frame: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a compact intent/constraint frame without inventing missing facts."""
    fields = {"goal", "intents", "constraints", "assumptions", "ambiguities", "unknowns", "response_plan"}
    if not isinstance(frame, Mapping) or set(frame) != fields:
        raise ValueError("semantic frame fields are invalid")
    if not isinstance(frame["goal"], str) or not frame["goal"].strip() or len(frame["goal"]) > 4096:
        raise ValueError("semantic frame goal must be non-empty text up to 4096 characters")
    normalized: dict[str, Any] = {"goal": frame["goal"].strip()}
    for key in ("intents", "constraints", "assumptions", "ambiguities", "unknowns", "response_plan"):
        value = frame[key]
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError(f"semantic frame {key} must be a sequence of strings")
        if len(value) > 64 or any(not isinstance(item, str) or not item.strip() or len(item) > 1024 for item in value):
            raise ValueError(f"semantic frame {key} contains invalid entries")
        normalized[key] = [item.strip() for item in value]
    return normalized


def judge_claim_evidence(*, claim_id: str, claim: str, evidence: Sequence[Mapping[str, Any]],
                         checked_on: date, time_sensitive: bool = False,
                         max_age_days: int = 365) -> dict[str, Any]:
    """Classify a claim only from explicit evidence relations and source lineage.

    Source tone and rhetorical certainty are deliberately not accepted as inputs.
    Independent groups, rather than URL count, determine corroboration.
    """
    if not isinstance(claim_id, str) or not claim_id.strip() or not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim_id and claim must be non-empty text")
    if not isinstance(checked_on, date):
        raise TypeError("checked_on must be a date")
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError("max_age_days must be a non-negative integer")
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
        raise TypeError("evidence must be a sequence")
    normalized: list[dict[str, str]] = []
    stale = False
    groups: dict[str, set[str]] = {"support": set(), "refute": set()}
    for index, item in enumerate(evidence):
        required = {"source_id", "independence_group", "relation", "source_type", "published_on", "basis"}
        if not isinstance(item, Mapping) or set(item) != required:
            raise ValueError(f"evidence item {index} fields are invalid")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in required):
            raise ValueError(f"evidence item {index} contains empty/non-text fields")
        if item["relation"] not in RELATIONS or item["source_type"] not in {"primary", "secondary"}:
            raise ValueError(f"evidence item {index} relation/source_type is invalid")
        try:
            published = date.fromisoformat(item["published_on"])
        except ValueError as exc:
            raise ValueError(f"evidence item {index} published_on must be ISO date") from exc
        if published > checked_on:
            raise ValueError(f"evidence item {index} cannot be published in the future")
        if (checked_on - published).days > max_age_days:
            stale = True
        groups[item["relation"]].add(item["independence_group"])
        normalized.append({key: item[key].strip() for key in required})
    if time_sensitive and stale:
        judgement = "time_sensitive"
    elif groups["support"] and groups["refute"]:
        judgement = "conflicting"
    elif len(groups["support"]) >= 2:
        judgement = "supported"
    elif len(groups["refute"]) >= 2:
        judgement = "refuted"
    else:
        judgement = "insufficient"
    total_groups = len(groups["support"] | groups["refute"])
    confidence = 0.0 if judgement == "insufficient" else min(0.95, 0.55 + 0.1 * max(0, total_groups - 1))
    if judgement in {"conflicting", "time_sensitive"}:
        confidence = min(confidence, 0.5)
    return {
        "claim_id": claim_id.strip(), "claim": claim.strip(), "judgement": judgement,
        "confidence": confidence, "evidence": normalized,
        "supporting_independence_groups": sorted(groups["support"]),
        "refuting_independence_groups": sorted(groups["refute"]),
        "checked_on": checked_on.isoformat(),
        "basis": "explicit_evidence_relation_and_source_independence",
        "tone_used_as_evidence": False,
        "requires_human_review": judgement in {"conflicting", "time_sensitive", "insufficient"},
    }


def make_semantic_sft_record(*, prompt: str, frame: Mapping[str, Any], task_family: str = "semantic_frame") -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
        raise ValueError("prompt must be non-empty text up to 8192 characters")
    if task_family not in {"semantic_frame", "utterance_plan", "ambiguity_detection"}:
        raise ValueError("unsupported semantic task family")
    import json

    target = validate_semantic_frame(frame)
    return {"task_family": task_family, "prompt": prompt.strip(),
            "completion": json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            "source": "host_validated_semantic_frame", "evaluation_only": False}


__all__ = ["JUDGEMENTS", "judge_claim_evidence", "make_semantic_sft_record", "validate_semantic_frame"]
