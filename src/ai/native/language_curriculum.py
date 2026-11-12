"""Staged multilingual code curriculum with label withholding and provenance."""
from __future__ import annotations

import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

CURRICULUM_STAGES: dict[str, dict[str, Any]] = {
    "stage_a_mixed": {
        "languages": ["Python", "Java", "Rust"],
        "exposed_labels": ["Python", "Java", "Rust", "unknown"],
        "description": "Train Python, Java and Rust concurrently with explicit labels and mixture proportions.",
    },
    "stage_b_c_generalization": {
        "languages": ["Python", "Java", "Rust", "C", "C++"],
        "exposed_labels": ["Python", "Java", "Rust", "C", "unknown"],
        "description": "Add C and C++; expose C label only and map C++ to unknown during blind generalization.",
    },
    "stage_c_cpp_label": {
        "languages": ["Python", "Java", "Rust", "C", "C++"],
        "exposed_labels": ["Python", "Java", "Rust", "C", "C++", "unknown"],
        "description": "Add C++ label only after the C++ holdout generalization gate passes.",
    },
}
_LANGUAGE_ALIASES = {
    "c": "C", "c++": "C++", "cpp": "C++", "rust": "Rust",
    "python": "Python", "java": "Java", "javascript": "JavaScript",
    "js": "JavaScript", "typescript": "TypeScript", "ts": "TypeScript",
    "shell": "Shell", "bash": "Shell", "sh": "Shell",
    "webgpu": "WebGPU/WGSL", "wgsl": "WebGPU/WGSL", "mcaddon": "mcaddon",
}


def _canonical_language(language: str) -> str:
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be non-empty text")
    normalized = _LANGUAGE_ALIASES.get(language.strip().lower())
    if normalized is None:
        raise ValueError(f"unsupported language: {language}")
    return normalized


def map_training_label(language: str, stage: str) -> str:
    if stage not in CURRICULUM_STAGES:
        raise ValueError(f"unknown curriculum stage: {stage}")
    canonical = _canonical_language(language)
    return canonical if canonical in CURRICULUM_STAGES[stage]["exposed_labels"] else "unknown"


def language_proportions(fragments: list[dict[str, str]], stage: str) -> dict[str, float]:
    """Measure mixture proportions by UTF-8 byte length, not fragment count."""
    if stage not in CURRICULUM_STAGES:
        raise ValueError(f"unknown curriculum stage: {stage}")
    if not isinstance(fragments, list) or not fragments:
        raise ValueError("fragments must be a non-empty list")
    counts: dict[str, int] = defaultdict(int)
    total = 0
    for fragment in fragments:
        if not isinstance(fragment, dict) or not isinstance(fragment.get("text"), str):
            raise TypeError("each fragment must contain text")
        text = fragment["text"]
        if not text:
            continue
        label = map_training_label(fragment.get("language"), stage)
        size = len(text.encode("utf-8"))
        counts[label] += size
        total += size
    if total == 0:
        raise ValueError("language proportions require non-empty fragment text")
    return {
        label: round(counts.get(label, 0) / total, 8)
        for label in CURRICULUM_STAGES[stage]["exposed_labels"]
    }


def _render_distribution(proportions: dict[str, float]) -> str:
    return ", ".join(
        f"{label}={proportions[label]:.4f}"
        for label in proportions
        if proportions[label] > 0
    )


def make_curriculum_record(
    *, prompt: str, completion: str, fragments: list[dict[str, str]], stage: str,
    source: str, source_url: str, license_id: str, content_sha256: str,
    split: str, task_family: str,
) -> dict[str, Any]:
    """Build a train_sft-compatible pair and keep hidden truth out of SFT fields."""
    if stage not in CURRICULUM_STAGES:
        raise ValueError(f"unknown curriculum stage: {stage}")
    for name, value, limit in (
        ("prompt", prompt, 8192), ("completion", completion, 16384),
        ("source", source, 256), ("license_id", license_id, 128),
        ("task_family", task_family, 128),
    ):
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"{name} must be bounded non-empty text")
    parsed = urlparse(source_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("source_url must be an absolute HTTPS URL")
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be train, valid or test")
    if not isinstance(content_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", content_sha256) is None:
        raise ValueError("content_sha256 must be a 64-character SHA-256 hex digest")

    normalized_fragments: list[dict[str, str]] = []
    ground_truth: list[str] = []
    training_labels: list[str] = []
    prompt_fragments: list[str] = []
    for index, fragment in enumerate(fragments, start=1):
        if not isinstance(fragment, dict) or not isinstance(fragment.get("text"), str) or not fragment["text"]:
            raise ValueError("each fragment requires non-empty text")
        actual = _canonical_language(fragment.get("language"))
        label = map_training_label(actual, stage)
        ground_truth.append(actual)
        training_labels.append(label)
        normalized_fragments.append({"language": label, "text": fragment["text"]})
        # Do not print ground-truth language names alongside fragments; labels are
        # predicted from source code rather than exposed as part of the input.
        prompt_fragments.append(f"[Code fragment {index}]\n{fragment['text']}")
    if not normalized_fragments:
        raise ValueError("at least one code fragment is required")

    proportions = language_proportions(fragments, stage)
    sft_prompt = (
        prompt.rstrip()
        + "\n\nCode fragments:\n"
        + "\n\n".join(prompt_fragments)
        + "\n\nSolve the coding task. Identify the visible language labels and estimate "
        "their UTF-8 byte proportions. Use 'unknown' when a language has no exposed label."
    )
    sft_completion = (
        completion.rstrip()
        + "\n\nDetected language proportions (UTF-8 bytes): "
        + _render_distribution(proportions)
    )
    return {
        "schema_version": 1,
        "task_family": task_family,
        "prompt": sft_prompt,
        "completion": sft_completion,
        "task_prompt": prompt,
        "task_completion": completion,
        "curriculum_stage": stage,
        "language_labels": training_labels,
        "language_proportions": proportions,
        "fragments": normalized_fragments,
        "source_metadata": {
            "source": source, "source_url": source_url,
            "license": license_id, "content_sha256": content_sha256.lower(),
        },
        "split": split,
        # Evaluator-only metadata; write_curriculum_splits keeps this separate.
        "evaluation_metadata": {
            "ground_truth_languages": ground_truth,
            "label_withholding": True,
        },
    }


def write_curriculum_splits(
    records: list[dict[str, Any]], output_directory: str | os.PathLike[str],
) -> dict[str, Any]:
    """Write train_sft-compatible splits and separate evaluator-only sidecars."""
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    for row in records:
        if not isinstance(row, dict):
            raise TypeError("each curriculum record must be an object")
        if row.get("split") not in {"train", "valid", "test"}:
            raise ValueError("each curriculum record must have a valid split")
    target = Path(output_directory).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    evaluation_directory = target / "evaluation"
    evaluation_directory.mkdir(exist_ok=True)
    results: dict[str, Any] = {}

    for split in ("train", "valid", "test"):
        selected = [row for row in records if row.get("split") == split]
        train_rows: list[dict[str, Any]] = []
        evaluation_rows: list[dict[str, Any]] = []
        for row in selected:
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
                raise TypeError("each curriculum record must include prompt and completion")
            metadata = row.get("evaluation_metadata")
            if not isinstance(metadata, dict):
                raise TypeError("evaluation_metadata is required and must be an object")
            train_rows.append({
                key: value for key, value in row.items()
                if key != "evaluation_metadata"
            })
            evaluation_rows.append({
                "source_metadata": row.get("source_metadata", {}),
                "ground_truth_languages": metadata.get("ground_truth_languages", []),
                "label_withholding": metadata.get("label_withholding") is True,
            })

        def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
            fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
                        stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            except BaseException:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
                raise

        train_path = target / f"{split}.jsonl"
        eval_path = evaluation_directory / f"{split}.jsonl"
        atomic_jsonl(train_path, train_rows)
        atomic_jsonl(eval_path, evaluation_rows)
        results[split] = {
            "dataset_path": str(train_path),
            "evaluation_path": str(eval_path),
            "record_count": len(train_rows),
            "hidden_language_truth_in_dataset": False,
        }
    return {"output_directory": str(target), "splits": results}


def evaluate_cpp_generalization(
    records: list[dict[str, Any]], *, threshold: float = 0.90, minimum_samples: int = 20,
) -> dict[str, Any]:
    """Gate exposure of the C++ label on a blind C++ holdout."""
    if not isinstance(records, list) or len(records) < minimum_samples:
        raise ValueError(f"at least {minimum_samples} blind C++ evaluation samples are required")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0.5 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be in [0.5, 1.0]")
    for row in records:
        if not isinstance(row, dict) or row.get("actual_language") != "C++":
            raise ValueError("stage-B gate accepts only blind C++ holdout records")
        if row.get("predicted_label") != "unknown":
            raise ValueError("C++ label must remain hidden throughout stage-B evaluation")
        if not isinstance(row.get("task_correct"), bool) or not isinstance(row.get("language_label_correct"), bool):
            raise TypeError("evaluation correctness fields must be boolean")
    task_accuracy = sum(row["task_correct"] for row in records) / len(records)
    unknown_accuracy = sum(row["language_label_correct"] for row in records) / len(records)
    passed = task_accuracy >= threshold and unknown_accuracy >= threshold
    return {
        "sample_count": len(records),
        "task_accuracy": round(task_accuracy, 6),
        "unknown_label_accuracy": round(unknown_accuracy, 6),
        "threshold": float(threshold),
        "cpp_label_exposed_during_eval": False,
        "promote_cpp_label": passed,
    }


__all__ = [
    "CURRICULUM_STAGES", "evaluate_cpp_generalization", "language_proportions",
    "make_curriculum_record", "map_training_label", "write_curriculum_splits",
]
