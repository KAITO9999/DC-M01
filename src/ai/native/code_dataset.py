"""Prepare code-only SFT splits from curriculum rows without mutating source data."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def build_code_only_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Use the original task pair, not the curriculum's augmented multi-task pair."""
    if not isinstance(row, Mapping):
        raise TypeError("dataset row must be a mapping")
    prompt = row.get("task_prompt")
    completion = row.get("task_completion")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("task_prompt must be a non-empty string")
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError("task_completion must be a non-empty string")
    result = dict(row)
    result["prompt"] = prompt
    result["completion"] = completion
    result["target_mode"] = "code_only"
    return result


def _deduplicate(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    removed = 0
    for source in rows:
        row = build_code_only_row(source)
        pair = (row["prompt"], row["completion"])
        if pair in seen:
            removed += 1
            continue
        seen.add(pair)
        kept.append(row)
    return kept, removed


def prepare_code_only_splits(
    train_rows: Sequence[Mapping[str, Any]],
    valid_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Deduplicate each split and give validation precedence on exact pair overlap."""
    train, train_duplicates = _deduplicate(train_rows)
    valid, valid_duplicates = _deduplicate(valid_rows)
    valid_pairs = {(row["prompt"], row["completion"]) for row in valid}
    filtered_train = [row for row in train if (row["prompt"], row["completion"]) not in valid_pairs]
    return filtered_train, valid, {
        "train_duplicates_removed": train_duplicates,
        "valid_duplicates_removed": valid_duplicates,
        "train_cross_split_removed": len(train) - len(filtered_train),
    }


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows).encode("utf-8")


def _length_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    prompt_lengths = [len(row["prompt"].encode("utf-8")) for row in rows]
    completion_lengths = [len(row["completion"].encode("utf-8")) for row in rows]
    return {
        "rows": len(rows),
        "mean_prompt_utf8_bytes": round(sum(prompt_lengths) / max(1, len(prompt_lengths)), 2),
        "mean_completion_utf8_bytes": round(sum(completion_lengths) / max(1, len(completion_lengths)), 2),
        "total_prompt_utf8_bytes": sum(prompt_lengths),
        "total_completion_utf8_bytes": sum(completion_lengths),
    }


def write_code_only_dataset(train_rows, valid_rows, output_dir, *, source_label: str) -> dict[str, Any]:
    """Write a new derived dataset; existing destinations are never overwritten."""
    if not isinstance(source_label, str) or not source_label.strip():
        raise ValueError("source_label must be a non-empty string")
    destination = Path(output_dir).expanduser()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {destination}")
    train, valid, dedup = prepare_code_only_splits(train_rows, valid_rows)
    train_bytes, valid_bytes = _jsonl_bytes(train), _jsonl_bytes(valid)
    manifest = {
        "schema_version": 1,
        "dataset": "stage_a_code_only_sft",
        "source": source_label,
        "target_mode": "code_only",
        "selection": "task_prompt + task_completion; augmented language-target suffix excluded",
        "deduplication": {"policy": "exact prompt+completion pairs; validation split takes precedence", **dedup},
        "train": _length_stats(train),
        "valid": _length_stats(valid),
        "sha256": {
            "train.jsonl": hashlib.sha256(train_bytes).hexdigest(),
            "valid.jsonl": hashlib.sha256(valid_bytes).hexdigest(),
        },
    }
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "train.jsonl").write_bytes(train_bytes)
    (destination / "valid.jsonl").write_bytes(valid_bytes)
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"dataset row at {path}:{line_number} must be an object")
        rows.append(row)
    return rows


__all__ = ["build_code_only_row", "load_jsonl", "prepare_code_only_splits", "write_code_only_dataset"]
