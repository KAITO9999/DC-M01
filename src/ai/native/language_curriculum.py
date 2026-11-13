"""Staged multilingual code curriculum with rotating label masking and hard generalization gates."""
from __future__ import annotations

import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STAGE_B_MASKABLE_LANGUAGES = ("Python", "Java", "Rust", "C")

CURRICULUM_STAGES: dict[str, dict[str, Any]] = {
    "stage_a_mixed": {
        "languages": ["Python", "Java", "Rust"],
        "exposed_labels": ["Python", "Java", "Rust"],
        "description": "Mix Python, Java and Rust from the beginning with visible language prediction targets.",
        "default_difficulty": "foundational",
    },
    "stage_b_c_generalization": {
        "languages": ["Python", "Java", "Rust", "C", "C++"],
        "exposed_labels": ["Python", "Java", "Rust", "C", "unknown"],
        "description": (
            "Always hide C++; additionally rotate one hidden label among Python, Java, Rust and C "
            "per masking round. Hidden examples use the unknown target."
        ),
        "default_difficulty": "intermediate",
    },
    "stage_c_cpp_label": {
        "languages": ["Python", "Java", "Rust", "C", "C++"],
        "exposed_labels": ["Python", "Java", "Rust", "C", "C++"],
        "description": "Expose C++ after Stage B generalization; progress to hard tasks only after repeated high-accuracy windows.",
        "default_difficulty": "advanced",
    },
    "stage_d_unlabeled_js_ts": {
        "languages": ["Python", "Java", "Rust", "C", "C++", "JavaScript", "TypeScript"],
        "exposed_labels": [],
        "description": (
            "Remove all language annotations from inputs, add JavaScript and TypeScript, "
            "predict each fragment's language, and solve hard coding challenges."
        ),
        "default_difficulty": "hard",
    },
}
_LANGUAGE_ALIASES = {
    "c": "C", "c++": "C++", "cpp": "C++", "rust": "Rust",
    "python": "Python", "java": "Java", "javascript": "JavaScript",
    "js": "JavaScript", "typescript": "TypeScript", "ts": "TypeScript",
    "shell": "Shell", "bash": "Shell", "sh": "Shell",
    "webgpu": "WebGPU/WGSL", "wgsl": "WebGPU/WGSL", "mcaddon": "mcaddon",
}
_DIFFICULTY_BANDS = ("foundational", "intermediate", "advanced", "hard")


def _canonical_language(language: str) -> str:
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be non-empty text")
    normalized = _LANGUAGE_ALIASES.get(language.strip().lower())
    if normalized is None:
        raise ValueError(f"unsupported language: {language}")
    return normalized


def _validate_stage(stage: str) -> dict[str, Any]:
    if not isinstance(stage, str) or stage not in CURRICULUM_STAGES:
        raise ValueError(f"unknown curriculum stage: {stage}")
    return CURRICULUM_STAGES[stage]


def _validate_mask_round(mask_round: int) -> int:
    if isinstance(mask_round, bool) or not isinstance(mask_round, int) or mask_round < 0:
        raise ValueError("mask_round must be a non-negative integer")
    return mask_round


def stage_b_mask_language(mask_round: int) -> str:
    """Return the rotating Stage-B language whose label is hidden this round."""
    return STAGE_B_MASKABLE_LANGUAGES[_validate_mask_round(mask_round) % len(STAGE_B_MASKABLE_LANGUAGES)]


def map_training_label(
    language: str, stage: str, *, mask_round: int = 0,
) -> str:
    _validate_stage(stage)
    canonical = _canonical_language(language)
    if canonical not in CURRICULUM_STAGES[stage]["languages"]:
        raise ValueError(f"{canonical} is not part of {stage}")

    if stage == "stage_d_unlabeled_js_ts":
        return "unlabeled"
    if stage == "stage_b_c_generalization":
        if canonical == "C++" or canonical == stage_b_mask_language(mask_round):
            return "unknown"
        return canonical
    return canonical


def language_proportions(
    fragments: list[dict[str, str]], stage: str, *, mask_round: int = 0,
) -> dict[str, float]:
    """Measure language mixture by UTF-8 byte length.

    Stage B measures visible target classes after the rotating mask. Stage D
    measures actual language classes because language names are prediction
    targets in the completion, never annotations in the input prompt.
    """
    stage_config = _validate_stage(stage)
    _validate_mask_round(mask_round)
    if not isinstance(fragments, list) or not fragments:
        raise ValueError("fragments must be a non-empty list")

    if stage == "stage_d_unlabeled_js_ts":
        labels = stage_config["languages"]
    else:
        labels = list(stage_config["exposed_labels"])
        if stage == "stage_b_c_generalization":
            labels.append("unknown")
    counts: dict[str, int] = defaultdict(int)
    total = 0
    for fragment in fragments:
        if not isinstance(fragment, dict) or not isinstance(fragment.get("text"), str):
            raise TypeError("each fragment must contain text")
        text = fragment["text"]
        if not text:
            continue
        actual_language = _canonical_language(fragment.get("language"))
        label = (
            actual_language
            if stage == "stage_d_unlabeled_js_ts"
            else map_training_label(actual_language, stage, mask_round=mask_round)
        )
        size = len(text.encode("utf-8"))
        counts[label] += size
        total += size
    if total == 0:
        raise ValueError("language proportions require non-empty fragment text")
    return {label: round(counts.get(label, 0) / total, 8) for label in labels}


def _render_distribution(proportions: dict[str, float]) -> str:
    return ", ".join(
        f"{label}={proportions[label]:.4f}"
        for label in proportions
        if proportions[label] > 0
    )


def _render_language_targets(labels: list[str]) -> str:
    return "\n".join(
        f"fragment_{index}: {label}"
        for index, label in enumerate(labels, start=1)
    )


def validate_stage_c_hard_gate_evidence(evidence: Any) -> dict[str, Any]:
    """Reject caller-asserted Stage-C promotion without the full measured gate report."""
    if not isinstance(evidence, dict):
        raise TypeError("Stage C hard tasks require the Stage-C stability gate report")
    if evidence.get("stage") != "stage_c_cpp_label" or evidence.get("promote_to_hard") is not True:
        raise ValueError("Stage C stability gate evidence does not authorize hard tasks")
    threshold = evidence.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold < 0.95:
        raise ValueError("Stage C hard gate evidence must use at least 95% accuracy")
    minimum_samples = evidence.get("minimum_samples_per_language")
    if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 100:
        raise ValueError("Stage C hard gate evidence requires at least 100 samples per language")
    required_windows = evidence.get("required_consecutive_windows")
    evaluated_windows = evidence.get("evaluated_windows")
    if (
        isinstance(required_windows, bool) or not isinstance(required_windows, int)
        or required_windows < 3
        or isinstance(evaluated_windows, bool) or not isinstance(evaluated_windows, int)
        or evaluated_windows < required_windows
    ):
        raise ValueError("Stage C hard gate evidence requires three consecutive windows")
    windows = evidence.get("windows")
    if not isinstance(windows, list) or len(windows) < required_windows:
        raise ValueError("Stage C hard gate evidence is missing evaluated windows")

    required_languages = CURRICULUM_STAGES["stage_c_cpp_label"]["languages"]
    for window in windows[-required_windows:]:
        if not isinstance(window, dict) or window.get("passed") is not True:
            raise ValueError("every Stage C hard gate window must pass")
        per_language = window.get("per_language")
        if not isinstance(per_language, dict):
            raise TypeError("Stage C hard gate evidence is missing per-language metrics")
        for language in required_languages:
            metrics = per_language.get(language)
            if not isinstance(metrics, dict) or metrics.get("passed") is not True:
                raise ValueError(f"Stage C hard gate did not pass for {language}")
            if metrics.get("samples", 0) < 100:
                raise ValueError(f"Stage C hard gate needs 100 {language} examples per window")
            if metrics.get("task_accuracy", 0.0) < 0.95 or metrics.get("label_accuracy", 0.0) < 0.95:
                raise ValueError(f"Stage C hard gate accuracy is below 95% for {language}")
    return evidence


def make_curriculum_record(
    *,
    prompt: str,
    completion: str,
    fragments: list[dict[str, str]],
    stage: str,
    source: str,
    source_url: str,
    license_id: str,
    content_sha256: str,
    problem_id: str,
    template_family: str,
    split: str,
    task_family: str,
    mask_round: int = 0,
    difficulty_band: str | None = None,
    stage_c_gate_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an SFT pair while keeping hidden language truth in an eval sidecar."""
    stage_config = _validate_stage(stage)
    mask_round = _validate_mask_round(mask_round)
    is_stage_d_language_task = stage == "stage_d_unlabeled_js_ts" and task_family == "language_prediction"
    is_stage_d_challenge = stage == "stage_d_unlabeled_js_ts" and task_family == "hard_code_challenge"

    if stage == "stage_d_unlabeled_js_ts" and not (is_stage_d_language_task or is_stage_d_challenge):
        raise ValueError("Stage D task_family must be language_prediction or hard_code_challenge")
    if stage != "stage_d_unlabeled_js_ts" and task_family in {"language_prediction", "hard_code_challenge"}:
        raise ValueError("Stage D task families cannot be used before Stage D")

    if difficulty_band is None:
        difficulty_band = stage_config["default_difficulty"]
    if difficulty_band not in _DIFFICULTY_BANDS:
        raise ValueError(f"difficulty_band must be one of {_DIFFICULTY_BANDS}")
    if stage == "stage_d_unlabeled_js_ts" and difficulty_band != "hard":
        raise ValueError("Stage D requires hard difficulty")
    stage_c_hard_gate_passed = False
    if stage_c_gate_evidence is not None and stage != "stage_c_cpp_label":
        raise ValueError("stage_c_gate_evidence is only valid for Stage C")
    if stage == "stage_c_cpp_label" and difficulty_band == "hard":
        validate_stage_c_hard_gate_evidence(stage_c_gate_evidence)
        stage_c_hard_gate_passed = True
    elif stage_c_gate_evidence is not None:
        validate_stage_c_hard_gate_evidence(stage_c_gate_evidence)

    required_text = (("prompt", prompt, 8192), ("source", source, 256),
                     ("license_id", license_id, 128), ("problem_id", problem_id, 256),
        ("template_family", template_family, 256), ("task_family", task_family, 128))
    for name, value, limit in required_text:
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"{name} must be bounded non-empty text")
    if not isinstance(completion, str) or len(completion) > 16384:
        raise ValueError("completion must be text up to 16384 characters")
    if not is_stage_d_language_task and not completion.strip():
        raise ValueError("completion must be non-empty for coding challenges")

    parsed = urlparse(source_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("source_url must be an absolute HTTPS URL")
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be train, valid or test")
    if not isinstance(content_sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", content_sha256) is None:
        raise ValueError("content_sha256 must be a 64-character SHA-256 hex digest")
    if not isinstance(fragments, list) or not fragments:
        raise ValueError("at least one code fragment is required")

    ground_truth: list[str] = []
    visible_labels: list[str] = []
    prompt_fragments: list[str] = []
    for index, fragment in enumerate(fragments, start=1):
        if not isinstance(fragment, dict) or not isinstance(fragment.get("text"), str) or not fragment["text"]:
            raise ValueError("each fragment requires non-empty text")
        actual = _canonical_language(fragment.get("language"))
        if actual not in stage_config["languages"]:
            raise ValueError(f"{actual} is not part of {stage}")
        ground_truth.append(actual)
        visible = map_training_label(actual, stage, mask_round=mask_round)
        visible_labels.append(visible)
        if stage == "stage_d_unlabeled_js_ts":
            # Stage D is the first genuinely blind language-identification stage.
            prompt_fragments.append(f"[Code fragment {index}]\n{fragment['text']}")
        else:
            # Stages A-C provide language metadata; Stage B selectively replaces
            # withheld language labels with "unknown" while preserving the code.
            prompt_fragments.append(
                f"[Code fragment {index} | language_label={visible}]\n{fragment['text']}"
            )

    proportions = language_proportions(fragments, stage, mask_round=mask_round)
    code_block = "\n\n".join(prompt_fragments)

    if stage == "stage_d_unlabeled_js_ts":
        sft_prompt = (
            prompt.rstrip()
            + "\n\nUnlabeled code fragments:\n"
            + code_block
            + (
                "\n\nIdentify the programming language of every fragment and estimate "
                "the UTF-8 byte proportion for each language. Then solve this hard coding challenge."
                if is_stage_d_challenge
                else "\n\nIdentify the programming language of every fragment. Return one label per fragment "
                     "and estimate the UTF-8 byte proportion for each language."
            )
        )
        label_targets = _render_language_targets(ground_truth)
        distribution = _render_distribution(proportions)
        if is_stage_d_language_task:
            sft_completion = (
                "Language predictions:\n" + label_targets
                + "\nLanguage proportions (UTF-8 bytes): " + distribution
            )
        else:
            sft_completion = (
                completion.rstrip()
                + "\n\nLanguage predictions:\n" + label_targets
                + "\nLanguage proportions (UTF-8 bytes): " + distribution
            )
    else:
        sft_prompt = (
            prompt.rstrip()
            + "\n\nCode fragments:\n"
            + code_block
            + "\n\nSolve the coding task using the supplied language_label metadata. "
              "Preserve each label and estimate language proportions by UTF-8 byte length. "
              "A label of 'unknown' means the input language tag was intentionally withheld. "
              "During Stage B, C++ is always withheld and one additional language label rotates "
              "to 'unknown' per mask round."
        )
        label_targets = _render_language_targets(visible_labels)
        sft_completion = (
            completion.rstrip()
            + "\n\nVisible language targets:\n" + label_targets
            + "\nLanguage proportions (UTF-8 bytes): "
            + _render_distribution(proportions)
        )

    return {
        "schema_version": 2,
        "task_family": task_family,
        "prompt": sft_prompt,
        "completion": sft_completion,
        "task_prompt": prompt,
        "task_completion": completion,
        "curriculum_stage": stage,
        "difficulty_band": difficulty_band,
        "language_labels": visible_labels,
        "language_proportions": proportions,
        "fragments": [
            {"language": label, "text": fragment["text"]}
            for label, fragment in zip(visible_labels, fragments, strict=True)
        ],
        "source_metadata": {
            "source": source,
            "source_url": source_url,
            "license": license_id,
            "content_sha256": content_sha256.lower(),
            "problem_id": problem_id,
            "template_family": template_family,
        },
        "split": split,
        # This block is evaluator-only and must not be included in model SFT data.
        "evaluation_metadata": {
            "ground_truth_languages": ground_truth,
            "label_withholding": stage in {"stage_b_c_generalization", "stage_d_unlabeled_js_ts"},
            "mask_round": mask_round if stage == "stage_b_c_generalization" else None,
            "masked_language": stage_b_mask_language(mask_round) if stage == "stage_b_c_generalization" else None,
            "stage_c_hard_gate_passed": stage_c_hard_gate_passed,
            "stage_c_gate_evidence": stage_c_gate_evidence,
        },
    }


def make_language_prediction_record(
    *,
    prompt: str,
    fragments: list[dict[str, str]],
    source: str,
    source_url: str,
    license_id: str,
    content_sha256: str,
    problem_id: str,
    template_family: str,
    split: str,
) -> dict[str, Any]:
    """Create a Stage-D language-identification-only sample with unlabeled inputs."""
    return make_curriculum_record(
        prompt=prompt,
        completion="",
        fragments=fragments,
        stage="stage_d_unlabeled_js_ts",
        source=source,
        source_url=source_url,
        license_id=license_id,
        content_sha256=content_sha256,
        problem_id=problem_id,
        template_family=template_family,
        split=split,
        task_family="language_prediction",
        difficulty_band="hard",
    )


def write_curriculum_splits(
    records: list[dict[str, Any]], output_directory: str | os.PathLike[str],
) -> dict[str, Any]:
    """Write train_sft-compatible splits and separate evaluator-only sidecars."""
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    split_by_problem: dict[str, str] = {}
    split_by_template: dict[str, str] = {}
    for row in records:
        if not isinstance(row, dict):
            raise TypeError("each curriculum record must be an object")
        if row.get("split") not in {"train", "valid", "test"}:
            raise ValueError("each curriculum record must have a valid split")
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
            raise TypeError("each curriculum record must include prompt and completion")
        if not isinstance(row.get("evaluation_metadata"), dict):
            raise TypeError("evaluation_metadata is required and must be an object")
        source_metadata = row.get("source_metadata")
        if not isinstance(source_metadata, dict):
            raise TypeError("source_metadata is required and must be an object")
        problem_id = source_metadata.get("problem_id")
        template_family = source_metadata.get("template_family")
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError("problem_id is required for split isolation")
        if not isinstance(template_family, str) or not template_family:
            raise ValueError("template_family is required for split isolation")
        split = row["split"]
        prior_problem_split = split_by_problem.setdefault(problem_id, split)
        prior_template_split = split_by_template.setdefault(template_family, split)
        if prior_problem_split != split:
            raise ValueError("the same problem_id cannot cross train/valid/test splits")
        if prior_template_split != split:
            raise ValueError("the same template_family cannot cross train/valid/test splits")

    target = Path(output_directory).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    evaluation_directory = target / "evaluation"
    evaluation_directory.mkdir(exist_ok=True)
    results: dict[str, Any] = {}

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

    for split in ("train", "valid", "test"):
        selected = [row for row in records if row.get("split") == split]
        train_rows: list[dict[str, Any]] = []
        evaluation_rows: list[dict[str, Any]] = []
        for row in selected:
            metadata = row["evaluation_metadata"]
            train_rows.append({key: value for key, value in row.items() if key != "evaluation_metadata"})
            evaluation_rows.append({
                "source_metadata": row.get("source_metadata", {}),
                "ground_truth_languages": metadata.get("ground_truth_languages", []),
                "visible_language_labels": row.get("language_labels", []),
                "label_withholding": metadata.get("label_withholding") is True,
                "mask_round": metadata.get("mask_round"),
                "masked_language": metadata.get("masked_language"),
                "stage_c_hard_gate_passed": metadata.get("stage_c_hard_gate_passed") is True,
                "stage_c_gate_evidence": metadata.get("stage_c_gate_evidence"),
            })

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


def _validate_gate_threshold(threshold: float, minimum_samples: int) -> None:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.5 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0.5, 1.0]")
    if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 1:
        raise ValueError("minimum_samples_per_language must be a positive integer")


def _validate_independent_window_lineage(
    windows: list[list[dict[str, Any]]],
) -> None:
    seen_problem_ids: set[str] = set()
    seen_template_families: set[str] = set()
    for window_index, records in enumerate(windows):
        current_problem_ids: set[str] = set()
        current_template_families: set[str] = set()
        for row in records:
            if not isinstance(row, dict):
                raise TypeError("evaluation records must be objects")
            problem_id = row.get("problem_id")
            template_family = row.get("template_family")
            if not isinstance(problem_id, str) or not problem_id:
                raise ValueError("problem_id is required for independent holdout validation")
            if not isinstance(template_family, str) or not template_family:
                raise ValueError("template_family is required for independent holdout validation")
            current_problem_ids.add(problem_id)
            current_template_families.add(template_family)
        if seen_problem_ids.intersection(current_problem_ids):
            raise ValueError("problem_id overlap detected across independent evaluation windows")
        if seen_template_families.intersection(current_template_families):
            raise ValueError("template_family overlap detected across independent evaluation windows")
        seen_problem_ids.update(current_problem_ids)
        seen_template_families.update(current_template_families)


def evaluate_stage_generalization(
    windows: list[list[dict[str, Any]]],
    *,
    stage: str,
    threshold: float = 0.90,
    minimum_samples_per_language: int = 100,
    required_independent_windows: int = 2,
) -> dict[str, Any]:
    """Require repeated held-out generalization, not one lucky aggregate score.

    Each window must use a disjoint problem/template holdout supplied by the
    dataset builder. Stage B additionally requires a sufficiently large,
    correctly masked holdout for each of its four rotating hidden languages.
    """
    _validate_stage(stage)
    if stage == "stage_c_cpp_label":
        raise ValueError("Stage C promotion uses evaluate_stage_c_stability")
    _validate_gate_threshold(threshold, minimum_samples_per_language)
    if stage not in {"stage_a_mixed", "stage_b_c_generalization", "stage_d_unlabeled_js_ts"}:
        raise ValueError(f"unsupported generalization gate stage: {stage}")
    if (
        isinstance(required_independent_windows, bool)
        or not isinstance(required_independent_windows, int)
        or required_independent_windows < 2
    ):
        raise ValueError("required_independent_windows must be at least 2")
    if not isinstance(windows, list) or len(windows) < required_independent_windows:
        raise ValueError(f"at least {required_independent_windows} independent evaluation windows are required")

    selected_windows = windows[-required_independent_windows:]
    _validate_independent_window_lineage(selected_windows)
    languages = CURRICULUM_STAGES[stage]["languages"]
    window_results: list[dict[str, Any]] = []
    for window_index, records in enumerate(selected_windows, start=1):
        if not isinstance(records, list) or not records:
            raise ValueError("each evaluation window must contain records")
        totals = {language: 0 for language in languages}
        task_correct = {language: 0 for language in languages}
        label_correct = {language: 0 for language in languages}
        mask_coverage = {language: 0 for language in STAGE_B_MASKABLE_LANGUAGES}
        mask_task_correct = {language: 0 for language in STAGE_B_MASKABLE_LANGUAGES}
        mask_label_correct = {language: 0 for language in STAGE_B_MASKABLE_LANGUAGES}
        cpp_unknown_samples = 0
        cpp_unknown_correct = 0

        for row in records:
            if not isinstance(row, dict):
                raise TypeError("evaluation records must be objects")
            actual = _canonical_language(row.get("actual_language"))
            if actual not in languages:
                raise ValueError(f"unexpected language in {stage} evaluation: {actual}")
            if not isinstance(row.get("task_correct"), bool):
                raise TypeError("task_correct must be boolean")
            predicted = row.get("predicted_label")
            if not isinstance(predicted, str):
                raise TypeError("predicted_label must be a language label string")

            if stage == "stage_b_c_generalization":
                mask_round = _validate_mask_round(row.get("mask_round"))
                masked = stage_b_mask_language(mask_round)
                if row.get("masked_language") != masked:
                    raise ValueError("masked_language does not match the rotating mask schedule")
                expected_label = map_training_label(actual, stage, mask_round=mask_round)
                if actual == masked:
                    mask_coverage[masked] += 1
                    if row["task_correct"]:
                        mask_task_correct[masked] += 1
                    if predicted == "unknown":
                        mask_label_correct[masked] += 1
                if actual == "C++":
                    cpp_unknown_samples += 1
                    if predicted == "unknown":
                        cpp_unknown_correct += 1
            else:
                expected_label = actual

            if stage == "stage_d_unlabeled_js_ts" and row.get("difficulty_band") != "hard":
                raise ValueError("Stage D evaluation must use hard tasks")
            totals[actual] += 1
            task_correct[actual] += int(row["task_correct"])
            label_correct[actual] += int(predicted == expected_label)

        per_language = {}
        window_passed = True
        for language in languages:
            count = totals[language]
            task_accuracy = task_correct[language] / count if count else 0.0
            label_accuracy = label_correct[language] / count if count else 0.0
            language_passed = (
                count >= minimum_samples_per_language
                and task_accuracy >= threshold
                and label_accuracy >= threshold
            )
            window_passed = window_passed and language_passed
            per_language[language] = {
                "samples": count,
                "task_accuracy": round(task_accuracy, 6),
                "label_accuracy": round(label_accuracy, 6),
                "passed": language_passed,
            }

        if stage == "stage_b_c_generalization":
            mask_passed = all(
                mask_coverage[language] >= minimum_samples_per_language
                and mask_task_correct[language] / max(mask_coverage[language], 1) >= threshold
                and mask_label_correct[language] / max(mask_coverage[language], 1) >= threshold
                for language in STAGE_B_MASKABLE_LANGUAGES
            )
            cpp_unknown_accuracy = cpp_unknown_correct / max(cpp_unknown_samples, 1)
            cpp_unknown_passed = (
                cpp_unknown_samples >= minimum_samples_per_language
                and cpp_unknown_accuracy >= threshold
            )
            window_passed = window_passed and mask_passed and cpp_unknown_passed
        else:
            mask_passed = None
            cpp_unknown_accuracy = None
            cpp_unknown_passed = None

        window_results.append({
            "window_index": window_index,
            "per_language": per_language,
            "mask_round_coverage": mask_coverage if stage == "stage_b_c_generalization" else None,
            "mask_round_passed": mask_passed,
            "cpp_unknown_samples": cpp_unknown_samples if stage == "stage_b_c_generalization" else None,
            "cpp_unknown_accuracy": round(cpp_unknown_accuracy, 6) if cpp_unknown_accuracy is not None else None,
            "cpp_unknown_passed": cpp_unknown_passed,
            "passed": bool(window_passed),
        })

    return {
        "stage": stage,
        "threshold": float(threshold),
        "minimum_samples_per_language": minimum_samples_per_language,
        "required_independent_windows": required_independent_windows,
        "windows": window_results,
        "promote": all(window["passed"] for window in window_results),
    }


def evaluate_stage_c_stability(
    windows: list[list[dict[str, Any]]],
    *,
    threshold: float = 0.95,
    minimum_samples_per_language: int = 100,
    required_consecutive_windows: int = 3,
) -> dict[str, Any]:
    """Only promote Stage C to hard tasks after repeated high-accuracy windows."""
    _validate_gate_threshold(threshold, minimum_samples_per_language)
    if (
        isinstance(required_consecutive_windows, bool)
        or not isinstance(required_consecutive_windows, int)
        or required_consecutive_windows < 2
    ):
        raise ValueError("required_consecutive_windows must be an integer of at least 2")
    if not isinstance(windows, list) or len(windows) < required_consecutive_windows:
        raise ValueError(f"at least {required_consecutive_windows} consecutive evaluation windows are required")

    selected_windows = windows[-required_consecutive_windows:]
    _validate_independent_window_lineage(selected_windows)
    required_languages = CURRICULUM_STAGES["stage_c_cpp_label"]["languages"]
    window_results: list[dict[str, Any]] = []
    for window_index, records in enumerate(selected_windows, start=1):
        if not isinstance(records, list) or not records:
            raise ValueError("each stability window must contain evaluation records")
        totals = {language: 0 for language in required_languages}
        task_correct = {language: 0 for language in required_languages}
        label_correct = {language: 0 for language in required_languages}
        for row in records:
            if not isinstance(row, dict):
                raise TypeError("evaluation records must be objects")
            actual = _canonical_language(row.get("actual_language"))
            if actual not in required_languages:
                raise ValueError(f"unexpected Stage-C language: {actual}")
            if not isinstance(row.get("task_correct"), bool):
                raise TypeError("task_correct must be boolean")
            predicted = row.get("predicted_label")
            if not isinstance(predicted, str):
                raise TypeError("predicted_label must be a string")
            totals[actual] += 1
            task_correct[actual] += int(row["task_correct"])
            label_correct[actual] += int(predicted == actual)

        per_language = {}
        window_passed = True
        for language in required_languages:
            count = totals[language]
            task_accuracy = task_correct[language] / count if count else 0.0
            label_accuracy = label_correct[language] / count if count else 0.0
            language_passed = (
                count >= minimum_samples_per_language
                and task_accuracy >= threshold
                and label_accuracy >= threshold
            )
            window_passed = window_passed and language_passed
            per_language[language] = {
                "samples": count,
                "task_accuracy": round(task_accuracy, 6),
                "label_accuracy": round(label_accuracy, 6),
                "passed": language_passed,
            }
        window_results.append({
            "window_index": window_index,
            "per_language": per_language,
            "passed": bool(window_passed),
        })

    promote = all(window["passed"] for window in window_results)
    return {
        "stage": "stage_c_cpp_label",
        "threshold": float(threshold),
        "minimum_samples_per_language": minimum_samples_per_language,
        "required_consecutive_windows": required_consecutive_windows,
        "evaluated_windows": len(window_results),
        "windows": window_results,
        "promote_to_hard": bool(promote),
    }


__all__ = [
    "CURRICULUM_STAGES",
    "STAGE_B_MASKABLE_LANGUAGES",
    "evaluate_stage_c_stability",
    "evaluate_stage_generalization",
    "language_proportions",
    "make_curriculum_record",
    "make_language_prediction_record",
    "map_training_label",
    "stage_b_mask_language",
    "validate_stage_c_hard_gate_evidence",
    "write_curriculum_splits",
]
