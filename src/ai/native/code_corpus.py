"""Repository-isolated raw-code curriculum construction for DC-M01."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.ai.native.language_curriculum import (
    make_curriculum_record,
    write_curriculum_splits,
)

LANGUAGE_EXTENSIONS = {"Python": ".py", "Java": ".java", "Rust": ".rs"}
DATASET_NAME = "KoalaAI/GitHub-CC0"
DATASET_URL = "https://huggingface.co/datasets/KoalaAI/GitHub-CC0"
DATASET_LICENSE_CLAIM = "CC0-1.0 OR Unlicense (as stated by dataset publisher)"


def split_repositories(repo_names: Iterable[str], *, language: str, seed: int = 20261113) -> dict[str, list[str]]:
    names = set(repo_names)
    if language not in LANGUAGE_EXTENSIONS:
        raise ValueError(f"unsupported code language: {language}")
    if len(names) < 3 or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("at least three non-empty repository names are required")
    ordered = sorted(names, key=lambda name: hashlib.sha256(f"{seed}:{language}:{name}".encode()).hexdigest())
    train_count = max(1, int(len(ordered) * 0.6))
    valid_count = max(1, int(len(ordered) * 0.2))
    if train_count + valid_count >= len(ordered):
        train_count = len(ordered) - 2
        valid_count = 1
    return {
        "train": ordered[:train_count],
        "valid": ordered[train_count:train_count + valid_count],
        "test": ordered[train_count + valid_count:],
    }


def sample_repo_balanced(
    rows: Iterable[dict[str, Any]], *, count: int, max_per_repo: int, seed: int,
) -> list[dict[str, Any]]:
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if isinstance(max_per_repo, bool) or not isinstance(max_per_repo, int) or max_per_repo < 1:
        raise ValueError("max_per_repo must be a positive integer")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        repo = row.get("repo_name")
        problem_id = row.get("problem_id")
        if not isinstance(repo, str) or not repo or not isinstance(problem_id, str) or not problem_id:
            raise ValueError("each code row requires repo_name and problem_id")
        grouped[repo].append(row)
    repo_order = sorted(grouped, key=lambda repo: hashlib.sha256(f"{seed}:{repo}".encode()).hexdigest())
    queues = {
        repo: iter(sorted(grouped[repo], key=lambda row: hashlib.sha256(
            f"{seed}:{repo}:{row['problem_id']}".encode()
        ).hexdigest())[:max_per_repo])
        for repo in repo_order
    }
    capacity = sum(min(len(grouped[repo]), max_per_repo) for repo in repo_order)
    if capacity < count:
        raise ValueError(f"requested {count} examples but only {capacity} are available after per-repository caps")
    selected: list[dict[str, Any]] = []
    while len(selected) < count:
        progressed = False
        for repo in repo_order:
            try:
                selected.append(next(queues[repo]))
                progressed = True
            except StopIteration:
                continue
            if len(selected) == count:
                break
        if not progressed:
            break
    return selected


def sample_repo_balanced_unique(
    rows: Iterable[dict[str, Any]], *, count: int, max_per_repo: int, seed: int,
    key_fn: Callable[[dict[str, Any]], Any], seen_keys: set[Any],
) -> tuple[list[dict[str, Any]], int]:
    """Sample unique task pairs while preserving per-repository balance.

    ``seen_keys`` is shared across splits. Build holdouts first so exact task-pair
    duplicates are retained in test/validation rather than leaking into training.
    The per-repository cap applies to accepted unique rows, not rejected duplicates.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if isinstance(max_per_repo, bool) or not isinstance(max_per_repo, int) or max_per_repo < 1:
        raise ValueError("max_per_repo must be a positive integer")
    if not callable(key_fn) or not isinstance(seen_keys, set):
        raise TypeError("key_fn must be callable and seen_keys must be a set")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        repo = row.get("repo_name")
        problem_id = row.get("problem_id")
        if not isinstance(repo, str) or not repo or not isinstance(problem_id, str) or not problem_id:
            raise ValueError("each code row requires repo_name and problem_id")
        grouped[repo].append(row)
    repo_order = sorted(
        grouped,
        key=lambda repo: hashlib.sha256(f"{seed}:{repo}".encode()).hexdigest(),
    )
    queues = {
        repo: sorted(
            grouped[repo],
            key=lambda row: hashlib.sha256(
                f"{seed}:{repo}:{row['problem_id']}".encode()
            ).hexdigest(),
        )
        for repo in repo_order
    }
    positions = {repo: 0 for repo in repo_order}
    accepted_per_repo = {repo: 0 for repo in repo_order}
    selected: list[dict[str, Any]] = []
    duplicates_skipped = 0
    while len(selected) < count:
        progressed = False
        for repo in repo_order:
            if accepted_per_repo[repo] >= max_per_repo:
                continue
            queue = queues[repo]
            while positions[repo] < len(queue):
                row = queue[positions[repo]]
                positions[repo] += 1
                key = key_fn(row)
                if key in seen_keys:
                    duplicates_skipped += 1
                    continue
                seen_keys.add(key)
                selected.append(row)
                accepted_per_repo[repo] += 1
                progressed = True
                break
            if len(selected) == count:
                break
        if not progressed:
            break
    if len(selected) < count:
        raise ValueError(
            f"requested {count} unique examples but only {len(selected)} are available "
            f"after duplicate removal and per-repository caps; duplicates skipped: {duplicates_skipped}"
        )
    return selected, duplicates_skipped


def audit_task_pair_splits(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Audit exact prompt/completion duplicates within and across data splits."""
    hashes: dict[str, set[str]] = {}
    within_duplicates: dict[str, int] = {}
    for split, rows in splits.items():
        current: set[str] = set()
        duplicate_count = 0
        for row in rows:
            prompt, completion = row.get("prompt"), row.get("completion")
            if not isinstance(prompt, str) or not isinstance(completion, str):
                raise ValueError(f"{split} rows require prompt and completion text")
            digest = hashlib.sha256((prompt + "\0" + completion).encode("utf-8")).hexdigest()
            if digest in current:
                duplicate_count += 1
            current.add(digest)
        hashes[split] = current
        within_duplicates[split] = duplicate_count
    cross_split: dict[str, int] = {}
    names = list(hashes)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            cross_split[f"{left}:{right}"] = len(hashes[left] & hashes[right])
    return {
        "within_split_duplicate_rows": within_duplicates,
        "cross_split_exact_pair_overlaps": cross_split,
        "total_within_split_duplicates": sum(within_duplicates.values()),
        "total_cross_split_overlaps": sum(cross_split.values()),
        "pair_definition": "sha256(prompt + NUL + completion)",
    }


def split_utf8_code(
    code: str, *, prefix_bytes: int = 256, completion_bytes: int = 256, min_each: int = 32,
) -> tuple[str, str]:
    if not isinstance(code, str):
        raise TypeError("code must be text")
    raw = code.encode("utf-8")
    if len(raw) < min_each * 2:
        raise ValueError("code sample is too short to split")
    split_at = min(prefix_bytes, max(min_each, len(raw) // 2))
    while split_at >= min_each:
        try:
            prefix = raw[:split_at].decode("utf-8")
            break
        except UnicodeDecodeError:
            split_at -= 1
    else:
        raise ValueError("could not find a valid UTF-8 prefix boundary")
    end_at = min(len(raw), split_at + completion_bytes)
    while end_at > split_at + min_each:
        try:
            completion = raw[split_at:end_at].decode("utf-8")
            break
        except UnicodeDecodeError:
            end_at -= 1
    else:
        raise ValueError("could not find a valid UTF-8 completion boundary")
    if len(prefix.encode("utf-8")) < min_each or len(completion.encode("utf-8")) < min_each:
        raise ValueError("code prefix and completion must both meet min_each")
    return prefix, completion


def select_stage_a_smoke_rows(
    train_rows: list[dict[str, Any]],
    valid_rows: list[dict[str, Any]],
    valid_evaluation_rows: list[dict[str, Any]],
    *,
    train_per_language: int = 10,
    valid_per_language: int = 5,
) -> dict[str, Any]:
    """Select a small balanced smoke set while keeping evaluator rows aligned."""
    if len(valid_rows) != len(valid_evaluation_rows):
        raise ValueError("validation SFT rows and evaluator sidecars must have equal length")
    if train_per_language < 1 or valid_per_language < 1:
        raise ValueError("smoke sample counts must be positive")
    selected_train: list[dict[str, Any]] = []
    selected_indices: list[int] = []
    counts: dict[str, dict[str, int]] = {}
    for language in LANGUAGE_EXTENSIONS:
        language_train = [row for row in train_rows if row.get("language_labels", [None])[0] == language]
        language_valid_indices = [
            index for index, row in enumerate(valid_rows)
            if row.get("language_labels", [None])[0] == language
        ]
        if len(language_train) < train_per_language or len(language_valid_indices) < valid_per_language:
            raise ValueError(f"insufficient Stage-A rows for {language} smoke subset")
        selected_train.extend(language_train[:train_per_language])
        chosen_valid_indices = language_valid_indices[:valid_per_language]
        for index in chosen_valid_indices:
            actual = valid_evaluation_rows[index].get("ground_truth_languages", [None])[0]
            if actual != language:
                raise ValueError("validation evaluator sidecar language does not match its SFT row")
        selected_indices.extend(chosen_valid_indices)
        counts[language] = {"train": train_per_language, "valid": valid_per_language}
    selected_valid = [valid_rows[index] for index in selected_indices]
    selected_evaluation = [valid_evaluation_rows[index] for index in selected_indices]
    return {"train": selected_train, "valid": selected_valid,
            "valid_evaluation": selected_evaluation, "counts": counts}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_jsonl(path: Path):
    if path.suffix == ".zst":
        process = subprocess.Popen(
            ["zstd", "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        assert process.stdout is not None
        try:
            for line_number, line in enumerate(process.stdout, start=1):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON in {path}:{line_number}") from error
        finally:
            process.stdout.close()
        return_code = process.wait()
        if return_code != 0:
            stderr = process.stderr.read() if process.stderr is not None else ""
            raise RuntimeError(f"zstd failed for {path}: {stderr[-1000:]}")
    else:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON in {path}:{line_number}") from error


def build_stage_a_code_dataset(
    shard_paths: Iterable[str | os.PathLike[str]],
    output_directory: str | os.PathLike[str],
    *,
    train_per_language: int = 200,
    holdout_per_language: int = 100,
    max_per_repo: int = 20,
    seed: int = 20261113,
    min_code_bytes: int = 160,
    max_code_bytes: int = 16384,
    prefix_bytes: int = 256,
    completion_bytes: int = 256,
) -> dict[str, Any]:
    paths = [Path(path).expanduser().resolve() for path in shard_paths]
    if not paths or any(not path.is_file() for path in paths):
        raise FileNotFoundError("all source shard paths must exist")
    if train_per_language < 1 or holdout_per_language < 1 or max_per_repo < 1:
        raise ValueError("sample counts and max_per_repo must be positive")

    rows_by_language: dict[str, list[dict[str, Any]]] = {language: [] for language in LANGUAGE_EXTENSIONS}
    seen_hashes: dict[str, str] = {}
    ambiguous_hashes: set[str] = set()
    source_row_count = 0
    for path in paths:
        for raw in _iter_jsonl(path):
            source_row_count += 1
            if not isinstance(raw, dict) or not isinstance(raw.get("meta"), dict):
                continue
            metadata = raw["meta"]
            language = metadata.get("repo_language")
            if language not in LANGUAGE_EXTENSIONS:
                continue
            filename = metadata.get("file_name")
            repo_name = metadata.get("repo_name")
            code = raw.get("text")
            if not isinstance(filename, str) or not filename.lower().endswith(LANGUAGE_EXTENSIONS[language]):
                continue
            if not isinstance(repo_name, str) or "/" not in repo_name or not isinstance(code, str):
                continue
            encoded = code.encode("utf-8")
            if not min_code_bytes <= len(encoded) <= max_code_bytes:
                continue
            digest = hashlib.sha256(encoded).hexdigest()
            if digest in seen_hashes:
                if seen_hashes[digest] != language:
                    ambiguous_hashes.add(digest)
                continue
            seen_hashes[digest] = language
            rows_by_language[language].append({
                "repo_name": repo_name, "file_name": filename, "code": code,
                "content_sha256": digest,
                "problem_id": f"{repo_name}:{filename}:{digest[:16]}",
            })

    if ambiguous_hashes:
        for language, language_rows in rows_by_language.items():
            rows_by_language[language] = [
                row for row in language_rows
                if row["content_sha256"] not in ambiguous_hashes
            ]

    curriculum_records: list[dict[str, Any]] = []
    split_report: dict[str, Any] = {}
    seen_task_pairs: set[tuple[str, str]] = set()
    duplicate_skips: dict[str, dict[str, int]] = {}
    split_priority = ("test", "valid", "train")
    for language, language_rows in rows_by_language.items():
        repo_splits = split_repositories((row["repo_name"] for row in language_rows), language=language, seed=seed)
        split_report[language] = {}
        duplicate_skips[language] = {}
        for split in split_priority:
            repositories = repo_splits[split]
            repository_set = set(repositories)
            available = [row for row in language_rows if row["repo_name"] in repository_set]
            desired = train_per_language if split == "train" else holdout_per_language

            def task_pair_key(source_row: dict[str, Any]) -> tuple[str, str]:
                prefix, suffix = split_utf8_code(
                    source_row["code"], prefix_bytes=prefix_bytes,
                    completion_bytes=completion_bytes,
                )
                prompt = (
                    f"次の{language}コードの続きを出力せよ。既存コードの構文を保ち、"
                    f"説明やMarkdownを付けず、コードだけを出力する。\n\n{prefix}"
                )
                return prompt, suffix

            selected, skipped = sample_repo_balanced_unique(
                available, count=desired, max_per_repo=max_per_repo, seed=seed,
                key_fn=task_pair_key, seen_keys=seen_task_pairs,
            )
            duplicate_skips[language][split] = skipped
            split_report[language][split] = {
                "selected_count": len(selected),
                "repository_count": len({row["repo_name"] for row in selected}),
                "repositories": sorted({row["repo_name"] for row in selected}),
                "duplicate_task_pairs_skipped": skipped,
            }
            for row in selected:
                prefix, completion = split_utf8_code(
                    row["code"], prefix_bytes=prefix_bytes, completion_bytes=completion_bytes,
                )
                curriculum_records.append(make_curriculum_record(
                    prompt=(f"次の{language}コードの続きを出力せよ。既存コードの構文を保ち、説明やMarkdownを付けず、コードだけを出力する。\n\n{prefix}"),
                    completion=completion,
                    fragments=[{"language": language, "text": prefix}],
                    stage="stage_a_mixed", source=DATASET_NAME,
                    source_url=f"https://github.com/{row['repo_name']}",
                    license_id="CC0-1.0 OR Unlicense",
                    content_sha256=row["content_sha256"],
                    problem_id=row["problem_id"], template_family=row["repo_name"],
                    split=split, task_family="code_next_token", difficulty_band="foundational",
                ))

    records_by_split = {
        split: [row for row in curriculum_records if row["split"] == split]
        for split in ("train", "valid", "test")
    }
    pair_integrity = audit_task_pair_splits(records_by_split)
    if pair_integrity["total_within_split_duplicates"] or pair_integrity["total_cross_split_overlaps"]:
        raise RuntimeError("Stage-A builder produced duplicate prompt/completion pairs; refusing to write dataset")

    output = Path(output_directory).expanduser().resolve()
    split_result = write_curriculum_splits(curriculum_records, output)
    counts = {split: sum(1 for row in curriculum_records if row["split"] == split)
              for split in ("train", "valid", "test")}
    manifest = {
        "schema_version": 1, "dataset": DATASET_NAME, "dataset_url": DATASET_URL,
        "dataset_license_claim": DATASET_LICENSE_CLAIM,
        "source_shards": [{"path": str(path), "sha256": _file_sha256(path),
                           "size_bytes": path.stat().st_size} for path in paths],
        "source_rows_scanned": source_row_count,
        "selected_counts_by_language": {language: sum(
            split_report[language][split]["selected_count"] for split in ("train", "valid", "test")
        ) for language in LANGUAGE_EXTENSIONS},
        "splits": split_report, "counts": counts,
        "deduplication": {
            "policy": "exact prompt+completion pairs across all splits",
            "precedence": ["test", "valid", "train"],
            "duplicate_candidates_skipped": duplicate_skips,
            "integrity_audit": pair_integrity,
        },
        "parameters": {"seed": seed, "train_per_language": train_per_language,
                       "holdout_per_language": holdout_per_language, "max_per_repo": max_per_repo,
                       "min_code_bytes": min_code_bytes, "max_code_bytes": max_code_bytes,
                       "prefix_bytes": prefix_bytes, "completion_bytes": completion_bytes},
        "holdout_policy": "repository-disjoint train/valid/test; valid and test are independent holdout windows",
        "training_rows_contain_hidden_language_truth": False,
    }
    manifest_path = output / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return {"status": "built", "output_directory": str(output), "counts": counts,
            "split_result": split_result, "manifest_path": str(manifest_path), "languages": split_report}


__all__ = ["DATASET_NAME", "DATASET_URL", "LANGUAGE_EXTENSIONS", "audit_task_pair_splits",
           "build_stage_a_code_dataset", "sample_repo_balanced", "sample_repo_balanced_unique",
           "select_stage_a_smoke_rows", "split_repositories", "split_utf8_code"]
