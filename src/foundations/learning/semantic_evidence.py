"""Typed semantic frames and evidence-grounded claim judgement primitives."""
from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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


def make_semantic_sft_record(
    *, prompt: str, frame: Mapping[str, Any], task_family: str = "semantic_frame",
    problem_id: str | None = None, template_family: str | None = None,
    source: str | None = None, source_url: str | None = None,
    license_id: str | None = None, content_sha256: str | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
        raise ValueError("prompt must be non-empty text up to 8192 characters")
    if task_family not in {"semantic_frame", "utterance_plan", "ambiguity_detection"}:
        raise ValueError("unsupported semantic task family")

    target = validate_semantic_frame(frame)
    record = {
        "task_family": task_family,
        "prompt": prompt.strip(),
        "completion": json.dumps(target, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        "source": "host_validated_semantic_frame",
        "evaluation_only": False,
    }
    provenance = (problem_id, template_family, source, source_url, license_id, content_sha256, split)
    if all(value is None for value in provenance):
        return record
    if any(value is None for value in provenance):
        raise ValueError("semantic dataset lineage requires problem_id, template_family, source, source_url, license_id, content_sha256 and split")
    for name, value, limit in (
        ("problem_id", problem_id, 256), ("template_family", template_family, 256),
        ("source", source, 128), ("license_id", license_id, 128),
    ):
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"{name} must be bounded non-empty text")
    if not isinstance(source_url, str):
        raise TypeError("source_url must be text")
    parsed = urlparse(source_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("source_url must be an absolute HTTPS URL")
    if not isinstance(content_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", content_sha256) is None:
        raise ValueError("content_sha256 must be a 64-character SHA-256 hex digest")
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be train, valid or test")
    source_metadata = {
        "source": source.strip(), "source_url": source_url,
        "license_id": license_id.strip(), "content_sha256": content_sha256.lower(),
    }
    record.update({
        "problem_id": problem_id.strip(), "template_family": template_family.strip(),
        "split": split, "source_metadata": source_metadata,
        "evaluation_metadata": {"target_frame": target, "problem_id": problem_id.strip(),
                                "template_family": template_family.strip(), "split": split},
    })
    return record


def write_semantic_splits(records: Sequence[Mapping[str, Any]], output_directory: str | os.PathLike[str]) -> dict[str, Any]:
    """Write train-compatible semantic rows and isolated evaluator sidecars."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("semantic records must be a non-empty sequence")
    target = Path(output_directory).expanduser().resolve()
    if not target.is_dir():
        raise FileNotFoundError(target)
    problem_splits: dict[str, str] = {}
    template_splits: dict[str, str] = {}
    grouped: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    sidecars: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise TypeError(f"semantic record {index} must be a mapping")
        split = raw.get("split")
        if split not in grouped:
            raise ValueError(f"semantic record {index} has an invalid split")
        problem_id, template = raw.get("problem_id"), raw.get("template_family")
        if not isinstance(problem_id, str) or not problem_id.strip() or not isinstance(template, str) or not template.strip():
            raise ValueError(f"semantic record {index} requires problem_id and template_family")
        for key, value, registry in (("problem_id", problem_id, problem_splits),
                                     ("template_family", template, template_splits)):
            previous = registry.setdefault(value, split)
            if previous != split:
                raise ValueError(f"{key} {value!r} appears in more than one split")
        if raw.get("evaluation_only") is not False:
            raise ValueError(f"semantic record {index} is not an approved SFT row")
        prompt, completion = raw.get("prompt"), raw.get("completion")
        if raw.get("task_family") not in {"semantic_frame", "utterance_plan", "ambiguity_detection"}:
            raise ValueError(f"semantic record {index} task family is invalid")
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(completion, str) or not completion.strip():
            raise ValueError(f"semantic record {index} prompt/completion is invalid")
        source_metadata = raw.get("source_metadata")
        evaluation = raw.get("evaluation_metadata")
        if not isinstance(source_metadata, Mapping) or set(source_metadata) != {
            "source", "source_url", "license_id", "content_sha256"
        }:
            raise ValueError(f"semantic record {index} source metadata is invalid")
        if any(not isinstance(source_metadata[key], str) or not source_metadata[key].strip()
               for key in ("source", "license_id")):
            raise ValueError(f"semantic record {index} source/license metadata is invalid")
        if not isinstance(evaluation, Mapping) or set(evaluation) != {
            "target_frame", "problem_id", "template_family", "split"
        }:
            raise ValueError(f"semantic record {index} evaluation metadata is invalid")
        frame = validate_semantic_frame(evaluation["target_frame"])
        if json.loads(completion) != frame or evaluation["problem_id"] != problem_id or evaluation["template_family"] != template or evaluation["split"] != split:
            raise ValueError(f"semantic record {index} target/lineage does not match its evaluator metadata")
        if any(not isinstance(source_metadata[key], str) or not source_metadata[key].strip()
               for key in ("source", "license_id", "source_url")):
            raise ValueError(f"semantic record {index} source metadata is invalid")
        url = urlparse(source_metadata["source_url"])
        if url.scheme != "https" or not url.netloc:
            raise ValueError(f"semantic record {index} source URL must use HTTPS")
        digest = source_metadata["content_sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"semantic record {index} source hash is invalid")
        grouped[split].append({"task_family": raw.get("task_family"), "prompt": prompt.strip(),
                               "completion": completion, "source": "host_validated_semantic_frame"})
        sidecars[split].append({"problem_id": problem_id, "template_family": template,
                                "source_metadata": dict(source_metadata), "target_frame": frame})
    temporary_paths: list[tuple[str, str]] = []
    try:
        for split in ("train", "valid", "test"):
            for suffix, rows in (("", grouped[split]), (".eval", sidecars[split])):
                name = f"{split}{suffix}.jsonl"
                fd, temporary = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=target)
                temporary_paths.append((temporary, str(target / name)))
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        for temporary, destination in temporary_paths:
            os.replace(temporary, destination)
    except BaseException:
        for temporary, _ in temporary_paths:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        raise
    return {"status": "written", "output_directory": str(target),
            "counts": {split: len(rows) for split, rows in grouped.items()},
            "sidecars": [f"{split}.eval.jsonl" for split in grouped],
            "training_rows_contain_targets": False}


__all__ = ["JUDGEMENTS", "judge_claim_evidence", "make_semantic_sft_record", "validate_semantic_frame", "write_semantic_splits"]
