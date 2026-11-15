"""Prepare a provenance-preserving code-intent SFT candidate from CodeXGLUE JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SOURCE_NAME = "microsoft/CodeXGLUE:Code-Text/code-to-text"
SOURCE_URL = "https://github.com/microsoft/CodeXGLUE/tree/main/Code-Text/code-to-text"
DATASET_LICENSE = "C-UDA"
MAX_REPEAT_COUNT = 3
CONTROL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(if|else|for|while|try|except|catch|switch|case|match|return|yield|await|async)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
FINAL_ABSTRACTIVE_INSTRUCTION = (
    "Final synthesis: express the inferred purpose abstractively and concisely; "
    "remove redundant detail while preserving behavior-critical conditions, "
    "side effects, error cases, constraints, and uncertainty. Do not copy code line by line."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_hash(code: str) -> str:
    normalized = chr(10).join(line.rstrip() for line in code.splitlines()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _difficulty(code: str) -> tuple[str, dict[str, int]]:
    lines = [line for line in code.splitlines() if line.strip()]
    controls = len(CONTROL_RE.findall(code))
    indent_depth = max(
        ((len(line) - len(line.lstrip(" ")) + 3) // 4 for line in lines),
        default=0,
    )
    brace_depth = 0
    max_brace_depth = 0
    for char in code:
        if char == "{":
            brace_depth += 1
            max_brace_depth = max(max_brace_depth, brace_depth)
        elif char == "}":
            brace_depth = max(0, brace_depth - 1)
    depth = max(indent_depth, max_brace_depth)
    score = len(lines) + controls * 2 + depth * 3
    band = "foundational" if score < 12 else "intermediate" if score < 24 else "advanced"
    return band, {
        "nonempty_lines": len(lines),
        "control_flow_markers": controls,
        "nesting_depth_estimate": depth,
        "complexity_score": score,
    }


def _field(row: dict[str, Any], *names: str) -> str:
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _convert(
    row: dict[str, Any],
    split: str,
    row_index: int,
    *,
    max_code_bytes: int,
    max_docstring_bytes: int,
    max_total_bytes: int,
) -> tuple[dict[str, Any] | None, str]:
    code = _field(row, "code", "func_code_string", "func_code")
    docstring = _field(row, "docstring", "func_documentation_string", "comment")
    repo = _field(row, "repo", "repository_name", "repository")
    path = _field(row, "path", "func_path_in_repository", "file_path")
    function_name = _field(row, "func_name", "function_name", "name")
    language = _field(row, "language", "lang") or "unknown"
    url = _field(row, "url", "func_code_url", "source_url")
    if not code or not docstring:
        return None, "missing_code_or_documentation"
    if len(code.encode("utf-8")) > max_code_bytes:
        return None, "code_too_long"
    if len(docstring.encode("utf-8")) > max_docstring_bytes:
        return None, "documentation_too_long"
    if len([line for line in code.splitlines() if line.strip()]) < 3:
        return None, "code_too_short"
    if len(docstring.split()) < 3:
        return None, "documentation_too_short"
    if function_name and "test" in function_name.casefold():
        return None, "test_function"

    code_digest = _code_hash(code)
    band, complexity = _difficulty(code)
    prompt = (
        "Infer the intended purpose and observable behavior of the following "
        f"{language} code. Separate behavior directly supported by the code "
        "from inferred purpose. Do not invent external effects or guarantees; "
        "state uncertainty when the implementation is insufficient. Give a "
        "concise, useful explanation."
        + chr(10) + chr(10)
        + f"Language: {language}"
        + chr(10)
        + "Source code:"
        + chr(10)
        + code
        + chr(10) + chr(10)
        + FINAL_ABSTRACTIVE_INSTRUCTION
    )
    if len(prompt.encode("utf-8")) + len(docstring.encode("utf-8")) + 1 > max_total_bytes:
        return None, "sequence_too_long"
    sample_id = hashlib.sha256(
        f"{split}:{repo}:{path}:{code_digest}".encode()
    ).hexdigest()[:24]
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "task_family": "code_intent_inference",
        "target_mode": "source_docstring_weak_supervision",
        "difficulty_band": band,
        "prompt": prompt,
        "completion": docstring,
        "source_metadata": {
            "dataset": SOURCE_NAME,
            "dataset_url": SOURCE_URL,
            "dataset_license": DATASET_LICENSE,
            "target_reliability": "unverified_source_docstring_weak_label",
            "license_scope": "computational_use_only",
            "repo": repo,
            "path": path,
            "function_name": function_name,
            "source_url": url,
            "source_split": split,
            "source_row": row_index,
            "code_sha256": code_digest,
        },
        "complexity": complexity,
        "split": split,
    }, "accepted"


def _read_reservoir(
    path: Path,
    split: str,
    *,
    rng: random.Random,
    max_samples: int,
    max_code_bytes: int,
    max_docstring_bytes: int,
    max_total_bytes: int,
    repo_splits: dict[str, str],
    seen_code_hashes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    reservoirs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_by_band: Counter[str] = Counter()
    stats: Counter[str] = Counter()
    per_band_cap = max(1, math.ceil(max_samples / 3))
    with path.open("r", encoding="utf-8") as stream:
        for row_index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            stats["rows_seen"] += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid_json"] += 1
                continue
            if not isinstance(row, dict):
                stats["non_object_rows"] += 1
                continue
            repo = _field(row, "repo", "repository_name", "repository")
            if repo:
                previous = repo_splits.setdefault(repo, split)
                if previous != split:
                    raise ValueError(
                        f"repository split leakage: {repo} appears in {previous} and {split}"
                    )
            converted, reason = _convert(
                row,
                split,
                row_index,
                max_code_bytes=max_code_bytes,
                max_docstring_bytes=max_docstring_bytes,
                max_total_bytes=max_total_bytes,
            )
            stats[reason] += 1
            if converted is None:
                continue
            code_hash = converted["source_metadata"]["code_sha256"]
            if code_hash in seen_code_hashes:
                stats["duplicate_code_skipped"] += 1
                continue
            seen_code_hashes.add(code_hash)
            band = converted["difficulty_band"]
            seen_by_band[band] += 1
            bucket = reservoirs[band]
            if len(bucket) < per_band_cap:
                bucket.append(converted)
            else:
                replacement = rng.randrange(seen_by_band[band])
                if replacement < per_band_cap:
                    bucket[replacement] = converted

    selected = [row for bucket in reservoirs.values() for row in bucket]
    rng.shuffle(selected)
    return selected[:max_samples], dict(stats)


def prepare_dataset(
    train_path: Path,
    valid_path: Path,
    test_path: Path,
    output_dir: Path,
    *,
    seed: int = 20261115,
    max_train_samples: int = 30000,
    max_valid_samples: int = 3000,
    max_test_samples: int = 3000,
    max_code_bytes: int = 900,
    max_docstring_bytes: int = 350,
    max_total_bytes: int = 1450,
    max_repeats: int = MAX_REPEAT_COUNT,
) -> dict[str, Any]:
    if not 1 <= max_repeats <= MAX_REPEAT_COUNT:
        raise ValueError("max_repeats must be in [1, 3]")
    if min(max_train_samples, max_valid_samples, max_test_samples) < 1:
        raise ValueError("sample limits must be positive")
    if not 128 <= max_code_bytes <= 8192 or not 32 <= max_docstring_bytes <= 2048:
        raise ValueError("code/documentation byte limits are outside supported bounds")
    if not 128 <= max_total_bytes <= 8192:
        raise ValueError("max_total_bytes must be within [128, 8192]")
    for path in (train_path, valid_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty candidate directory: {output_dir}")

    rng = random.Random(seed)
    repo_splits: dict[str, str] = {}
    seen_code_hashes: set[str] = set()
    selected: dict[str, list[dict[str, Any]]] = {}
    input_stats: dict[str, dict[str, int]] = {}
    limits = {
        "train": max_train_samples,
        "valid": max_valid_samples,
        "test": max_test_samples,
    }
    paths = {"train": train_path, "valid": valid_path, "test": test_path}
    for split in ("train", "valid", "test"):
        selected[split], input_stats[split] = _read_reservoir(
            paths[split],
            split,
            rng=rng,
            max_samples=limits[split],
            max_code_bytes=max_code_bytes,
            max_docstring_bytes=max_docstring_bytes,
            max_total_bytes=max_total_bytes,
            repo_splits=repo_splits,
            seen_code_hashes=seen_code_hashes,
        )

    train_rows: list[dict[str, Any]] = []
    repeat_counts: Counter[int] = Counter()
    for row in selected["train"]:
        repeat_count = rng.randint(1, max_repeats)
        repeat_counts[repeat_count] += 1
        for repeat_index in range(repeat_count):
            copy = dict(row)
            copy["repeat_index"] = repeat_index
            train_rows.append(copy)
    rng.shuffle(train_rows)
    for split in ("valid", "test"):
        rng.shuffle(selected[split])

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"train": train_rows, "valid": selected["valid"], "test": selected["test"]}
    output_hashes = {}
    for split, rows in outputs.items():
        destination = output_dir / f"{split}.jsonl"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_dir,
            prefix=f".{split}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + chr(10))
            stream.flush()
        try:
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        output_hashes[split] = _sha256(destination)

    manifest = {
        "schema_version": 1,
        "dataset": "dc-m01-code-intent-v1",
        "source": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "dataset_license": DATASET_LICENSE,
        "license_scope": "computational_use_only",
        "seed": seed,
        "max_repeats_per_training_sample": max_repeats,
        "repeat_limit_semantics": "total occurrences including original; validation/test are never repeated",
        "difficulty_method": "language-agnostic line/control-flow/nesting heuristic; not a human difficulty label",
        "target_quality_caveat": "source docstrings are weak supervision and may be incomplete or inaccurate; held-out human audit required",
        "max_total_sequence_bytes": max_total_bytes,
        "training_repeat_count_distribution": dict(repeat_counts),
        "sample_counts": {split: len(rows) for split, rows in outputs.items()},
        "unique_selected_counts": {
            "train": len(selected["train"]),
            "valid": len(selected["valid"]),
            "test": len(selected["test"]),
        },
        "difficulty_distribution": {
            split: dict(Counter(row["difficulty_band"] for row in rows))
            for split, rows in selected.items()
        },
        "input_sha256": {split: _sha256(path) for split, path in paths.items()},
        "output_sha256": output_hashes,
        "input_statistics": input_stats,
        "auto_promote": False,
        "active_training_data_modified": False,
        "redistribution_note": "C-UDA is for computational use, not an open-data license; do not redistribute this derived dataset without separate review.",
    }
    manifest_path = output_dir / "manifest.json"
    temporary_manifest = output_dir / ".manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10),
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--valid", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/curriculum/code_intent_v1"))
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--max-train-samples", type=int, default=30000)
    parser.add_argument("--max-valid-samples", type=int, default=3000)
    parser.add_argument("--max-test-samples", type=int, default=3000)
    parser.add_argument("--max-code-bytes", type=int, default=900)
    parser.add_argument("--max-docstring-bytes", type=int, default=350)
    parser.add_argument("--max-total-bytes", type=int, default=1450)
    parser.add_argument("--max-repeats", type=int, default=3)
    args = parser.parse_args()
    report = prepare_dataset(
        args.train,
        args.valid,
        args.test,
        args.output_dir,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_valid_samples=args.max_valid_samples,
        max_test_samples=args.max_test_samples,
        max_code_bytes=args.max_code_bytes,
        max_docstring_bytes=args.max_docstring_bytes,
        max_total_bytes=args.max_total_bytes,
        max_repeats=args.max_repeats,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
