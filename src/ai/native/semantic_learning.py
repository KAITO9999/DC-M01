"""Separate whole-text semantic hypotheses from observed semantic targets."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

_SNAPSHOT_FIELDS = {"summary", "claims", "relations", "unknowns", "confidence", "evidence"}


def _validate_snapshot(
    value: Mapping[str, Any], *, status: str, source_text: str | None = None
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != _SNAPSHOT_FIELDS:
        raise ValueError("semantic snapshot fields are invalid")
    summary = value["summary"]
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 4096:
        raise ValueError("semantic snapshot summary must be non-empty bounded text")
    normalized: dict[str, Any] = {"summary": summary.strip()}
    for key in ("claims", "relations", "unknowns"):
        items = value[key]
        if not isinstance(items, list) or len(items) > 64:
            raise ValueError(f"semantic snapshot {key} must be a list of at most 64 strings")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 1024 for item in items):
            raise ValueError(f"semantic snapshot {key} contains invalid text")
        normalized[key] = [item.strip() for item in items]
    confidence = value["confidence"]
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0):
        raise ValueError("semantic snapshot confidence must be finite and in [0, 1]")
    normalized["confidence"] = float(confidence)

    evidence = value["evidence"]
    if not isinstance(evidence, list) or len(evidence) > 128:
        raise ValueError("semantic snapshot evidence must be a list of at most 128 entries")
    if status == "predicted":
        if evidence:
            raise ValueError("prediction evidence must be empty")
    elif status == "observed":
        if not isinstance(source_text, str):
            raise TypeError("observed semantic validation requires source_text")
        seen_claims = set()
        normalized_evidence = []
        for index, item in enumerate(evidence):
            if not isinstance(item, Mapping) or set(item) != {"claim_index", "span"}:
                raise ValueError(f"observed evidence item {index} fields are invalid")
            claim_index, span = item["claim_index"], item["span"]
            if (isinstance(claim_index, bool) or not isinstance(claim_index, int)
                    or not 0 <= claim_index < len(normalized["claims"])):
                raise ValueError(f"observed evidence item {index} has invalid claim_index")
            if not isinstance(span, str) or not span.strip() or len(span) > 1024:
                raise ValueError(f"observed evidence item {index} has invalid span")
            span = span.strip()
            if span not in source_text:
                raise ValueError(f"observed evidence span {index} is not present in the source")
            seen_claims.add(claim_index)
            normalized_evidence.append({"claim_index": claim_index, "span": span})
        if set(range(len(normalized["claims"]))) != seen_claims:
            raise ValueError("every observed claim requires at least one source span")
        normalized["evidence"] = normalized_evidence
    else:
        raise ValueError("unsupported semantic snapshot status")
    return normalized


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def make_semantic_learning_triplet(
    *,
    prefix: str,
    complete_text: str,
    prediction: Mapping[str, Any],
    observation: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Create separate prediction, observation and revision SFT candidates.

    The first prompt sees only a strict prefix. The second sees the full source
    and requires source spans. The third sees the earlier hypothesis plus the
    full source and learns to update, rather than retroactively relabel, it.
    """
    if not isinstance(prefix, str) or not isinstance(complete_text, str):
        raise TypeError("prefix and complete_text must be strings")
    if not prefix.strip() or not complete_text.strip() or not complete_text.startswith(prefix) or len(prefix) >= len(complete_text):
        raise ValueError("prefix must be a non-empty strict prefix of complete_text")
    predicted = _validate_snapshot(prediction, status="predicted")
    observed = _validate_snapshot(observation, status="observed", source_text=complete_text)
    source_hash = hashlib.sha256(complete_text.encode("utf-8")).hexdigest()

    prediction_prompt = (
        "[TASK: WHOLE_TEXT_MEANING_PREDICTION]\n"
        "Predict the likely meaning of the complete text from this partial prefix. "
        "Mark uncertain content as a hypothesis; do not claim it is observed.\n\n"
        "[PARTIAL TEXT]\n" + prefix
    )
    observation_prompt = (
        "[TASK: OBSERVED_SEMANTIC_UNDERSTANDING]\n"
        "Extract only what the complete source states. Every claim must be grounded "
        "by an exact source span; preserve unknowns.\n\n[COMPLETE SOURCE]\n" + complete_text
    )
    revision_prompt = (
        "[TASK: UPDATE_WHOLE_TEXT_MEANING_PREDICTION]\n"
        "Compare the earlier provisional prediction with the newly complete source. "
        "Correct it using the source; do not preserve unsupported hypotheses as facts.\n\n"
        "[EARLIER PREDICTION]\n" + _json(predicted) +
        "\n\n[COMPLETE SOURCE]\n" + complete_text
    )
    return [
        {
            "task_family": "whole_text_prediction",
            "epistemic_status": "predicted",
            "prompt": prediction_prompt,
            "completion": _json({"epistemic_status": "predicted", "snapshot": predicted}),
            "source_sha256": source_hash,
            "candidate_only": True,
        },
        {
            "task_family": "observed_semantics",
            "epistemic_status": "observed",
            "prompt": observation_prompt,
            "completion": _json({"epistemic_status": "observed", "snapshot": observed}),
            "source_sha256": source_hash,
            "candidate_only": True,
        },
        {
            "task_family": "prediction_revision",
            "epistemic_status": "revision_target",
            "prompt": revision_prompt,
            "completion": _json({
                "epistemic_status": "observed",
                "prior_prediction_status": "predicted",
                "updated_snapshot": observed,
            }),
            "source_sha256": source_hash,
            "candidate_only": True,
        },
    ]


__all__ = ["make_semantic_learning_triplet"]
