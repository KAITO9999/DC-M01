"""Typed task/answer frames for code correction with numeric, non-prose decision IDs."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

TASK_FRAME_KEYS = {
    "schema_version",
    "task_id",
    "language",
    "goal",
    "constraints",
    "inputs",
    "expected_behavior",
    "acceptance_tests",
    "stop_conditions",
}
ANSWER_FRAME_KEYS = {
    "schema_version",
    "verdict_id",
    "differences",
    "patch",
    "corrected_answer",
    "verification",
}
VERDICT_IDS = {"correct": 0, "needs_correction": 1, "insufficient_information": 2}
DIFFERENCE_KIND_IDS = {
    "unknown": 0,
    "missing_operation": 1,
    "wrong_operation": 2,
    "wrong_precondition": 3,
    "wrong_branch": 4,
    "wrong_output": 5,
    "order_loss": 6,
    "off_by_one": 7,
    "non_progressing_loop": 8,
    "syntax_error": 9,
    "dependency_mismatch": 10,
}
PATCH_OPERATION_IDS = {"insert": 0, "replace": 1, "delete": 2}
SEVERITY_IDS = {"low": 0, "medium": 1, "high": 2, "critical": 3}
SPLITS = {"train", "valid", "test"}
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_.:-]{0,127}$")


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ValueError(f"{label} keys mismatch; missing={missing}, extra={extra}")


def _text(value: Any, label: str, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be a non-empty string of at most {maximum} characters")
    return value


def _string_list(value: Any, label: str, *, maximum_items: int = 32, maximum_length: int = 512) -> list[str]:
    if not isinstance(value, list) or len(value) > maximum_items:
        raise ValueError(f"{label} must be a list with at most {maximum_items} entries")
    for index, item in enumerate(value):
        _text(item, f"{label}[{index}]", maximum_length)
    return value


def _identifier_list(value: Any, label: str, *, maximum_items: int = 32) -> list[str]:
    if not isinstance(value, list) or len(value) > maximum_items:
        raise ValueError(f"{label} must be a list with at most {maximum_items} entries")
    for index, item in enumerate(value):
        if not isinstance(item, str) or _IDENTIFIER.fullmatch(item) is None:
            raise ValueError(f"{label}[{index}] must be a stable lowercase identifier")
    if len(value) != len(set(value)):
        raise ValueError(f"{label} identifiers must be unique")
    return value


def _bounded_json(value: Any, label: str, maximum_bytes: int = 4096) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} must be a finite JSON value") from exc
    if len(encoded) > maximum_bytes:
        raise ValueError(f"{label} exceeds {maximum_bytes} encoded bytes")
    return value


def _enum_id(value: Any, allowed: Mapping[str, int], label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in set(allowed.values()):
        raise ValueError(f"{label} must be a supported integer ID")
    return value


def validate_task_frame(frame: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(frame, Mapping):
        raise TypeError("task frame must be an object")
    _exact_keys(frame, TASK_FRAME_KEYS, "task frame")
    if isinstance(frame["schema_version"], bool) or not isinstance(frame["schema_version"], int) or frame["schema_version"] != 1:
        raise ValueError("task frame schema_version must be integer 1")
    _text(frame["task_id"], "task_id", 128)
    _text(frame["language"], "language", 32)
    _text(frame["goal"], "goal", 1024)
    _identifier_list(frame["constraints"], "constraints")
    _identifier_list(frame["expected_behavior"], "expected_behavior")
    _identifier_list(frame["acceptance_tests"], "acceptance_tests")
    _identifier_list(frame["stop_conditions"], "stop_conditions")
    inputs = frame["inputs"]
    if not isinstance(inputs, list) or len(inputs) > 32:
        raise ValueError("inputs must be a list with at most 32 entries")
    input_names = set()
    for index, item in enumerate(inputs):
        if not isinstance(item, Mapping):
            raise TypeError(f"inputs[{index}] must be an object")
        _exact_keys(item, {"name", "type", "required"}, f"inputs[{index}]")
        input_name = _text(item["name"], f"inputs[{index}].name", 128)
        if input_name in input_names:
            raise ValueError("task frame input names must be unique")
        input_names.add(input_name)
        _text(item["type"], f"inputs[{index}].type", 128)
        if not isinstance(item["required"], bool):
            raise TypeError(f"inputs[{index}].required must be boolean")
    _bounded_json(dict(frame), "task frame", maximum_bytes=16 * 1024)
    return dict(frame)


def validate_code_answer_frame(frame: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(frame, Mapping):
        raise TypeError("code answer frame must be an object")
    _exact_keys(frame, ANSWER_FRAME_KEYS, "code answer frame")
    if isinstance(frame["schema_version"], bool) or not isinstance(frame["schema_version"], int) or frame["schema_version"] != 1:
        raise ValueError("code answer frame schema_version must be integer 1")
    verdict_id = _enum_id(frame["verdict_id"], VERDICT_IDS, "verdict_id")

    differences = frame["differences"]
    if not isinstance(differences, list) or len(differences) > 32:
        raise ValueError("differences must contain at most 32 entries")
    difference_targets = set()
    for index, difference in enumerate(differences):
        if not isinstance(difference, Mapping):
            raise TypeError(f"differences[{index}] must be an object")
        _exact_keys(
            difference,
            {"kind_id", "target", "expected", "actual", "severity_id"},
            f"differences[{index}]",
        )
        _enum_id(difference["kind_id"], DIFFERENCE_KIND_IDS, f"differences[{index}].kind_id")
        target = _text(difference["target"], f"differences[{index}].target", 512)
        if target in difference_targets:
            raise ValueError("difference targets must be unique")
        difference_targets.add(target)
        _bounded_json(difference["expected"], f"differences[{index}].expected")
        _bounded_json(difference["actual"], f"differences[{index}].actual")
        if difference["expected"] == difference["actual"]:
            raise ValueError(f"differences[{index}] expected and actual values must differ")
        _enum_id(difference["severity_id"], SEVERITY_IDS, f"differences[{index}].severity_id")

    patches = frame["patch"]
    if not isinstance(patches, list) or len(patches) > 32:
        raise ValueError("patch must contain at most 32 operations")
    for index, patch in enumerate(patches):
        if not isinstance(patch, Mapping):
            raise TypeError(f"patch[{index}] must be an object")
        _exact_keys(patch, {"operation_id", "target", "value"}, f"patch[{index}]")
        operation_id = _enum_id(patch["operation_id"], PATCH_OPERATION_IDS, f"patch[{index}].operation_id")
        target = _text(patch["target"], f"patch[{index}].target", 512)
        if target not in difference_targets:
            raise ValueError("patch target must correspond to an evidenced difference target")
        _bounded_json(patch["value"], f"patch[{index}].value")
        if operation_id == PATCH_OPERATION_IDS["delete"] and patch["value"] is not None:
            raise ValueError("delete patch value must be null")

    corrected = frame["corrected_answer"]
    if corrected is not None:
        _text(corrected, "corrected_answer", 65536)

    verification = frame["verification"]
    if not isinstance(verification, Mapping):
        raise TypeError("verification must be an object")
    _exact_keys(verification, {"acceptance_test_ids", "expected_property_ids"}, "verification")
    _identifier_list(verification["acceptance_test_ids"], "verification.acceptance_test_ids")
    _identifier_list(verification["expected_property_ids"], "verification.expected_property_ids")

    if verdict_id == VERDICT_IDS["correct"]:
        if differences or patches or corrected is not None:
            raise ValueError("correct verdict requires no differences, no patch and no corrected_answer")
    elif verdict_id == VERDICT_IDS["needs_correction"]:
        if not differences or not patches or corrected is None:
            raise ValueError("needs_correction requires differences, patch operations and corrected_answer")
    else:
        if not differences or patches or corrected is not None:
            raise ValueError("insufficient_information requires differences but no patch or corrected_answer")

    _bounded_json(dict(frame), "code answer frame", maximum_bytes=96 * 1024)
    return dict(frame)


def make_code_comparison_record(
    *,
    task_frame: Mapping[str, Any],
    candidate_answer: str,
    reference_answer: str,
    answer_frame: Mapping[str, Any],
    sample_id: str,
    template_family: str,
    split: str,
) -> dict[str, Any]:
    task = validate_task_frame(task_frame)
    candidate = _text(candidate_answer, "candidate_answer", 65536)
    reference = _text(reference_answer, "reference_answer", 65536)
    answer = validate_code_answer_frame(answer_frame)
    _text(sample_id, "sample_id", 128)
    _text(template_family, "template_family", 128)
    if not isinstance(split, str) or split not in SPLITS:
        raise ValueError("split must be train, valid or test")
    if answer["verdict_id"] == VERDICT_IDS["needs_correction"] and answer["corrected_answer"] != reference:
        raise ValueError("corrected_answer must equal the reference answer")
    if answer["verdict_id"] == VERDICT_IDS["correct"] and candidate != reference:
        raise ValueError("correct verdict requires candidate and reference answers to match")

    output_contract = {
        "schema": "dcm_code_answer_frame_v1",
        "verdict_id_map": VERDICT_IDS,
        "difference_kind_id_map": DIFFERENCE_KIND_IDS,
        "severity_id_map": SEVERITY_IDS,
        "patch_operation_id_map": PATCH_OPERATION_IDS,
        "fields": {
            "schema_version": 1,
            "verdict_id": "integer",
            "differences": [{"kind_id": "integer", "target": "stable code-node path", "expected": "JSON", "actual": "JSON", "severity_id": "integer"}],
            "patch": [{"operation_id": "integer", "target": "difference target", "value": "JSON or null"}],
            "corrected_answer": "code string or null",
            "verification": {"acceptance_test_ids": "identifier[]", "expected_property_ids": "identifier[]"},
        },
    }
    input_envelope = {
        "schema": "dcm_code_comparison_input_v1",
        "task_frame": task,
        "candidate_answer": candidate,
        "reference_answer": reference,
        "output_contract": output_contract,
    }
    prompt = (
        "DC-M01 structured code comparison input v1\n"
        + json.dumps(input_envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\nOutput must be exactly one dcm_code_answer_frame_v1 JSON object; no prose."
    )
    completion = json.dumps(answer, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    content_hash = hashlib.sha256((prompt + "\n" + completion).encode("utf-8")).hexdigest()
    return {
        "sample_id": sample_id,
        "task_family": "code_answer_comparison",
        "template_family": template_family,
        "split": split,
        "prompt": prompt,
        "completion": completion,
        "source": {
            "source_id": "dc-m01-authored",
            "source_url": "https://example.invalid/dc-m01-authored",
            "license_id": "CC0-1.0",
            "synthetic": True,
        },
        "evaluation_metadata": {
            "task_id": task["task_id"],
            "task_frame": task,
            "candidate_answer": candidate,
            "reference_answer": reference,
            "target_frame": answer,
            "template_family": template_family,
            "split": split,
            "content_sha256": content_hash,
        },
    }


def write_code_comparison_splits(
    records: list[Mapping[str, Any]],
    destination: str | Path,
) -> dict[str, Any]:
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")
    grouped = {split: [] for split in SPLITS}
    sample_ids = set()
    families = {split: set() for split in SPLITS}
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("every dataset record must be an object")
        split = record.get("split")
        if not isinstance(split, str) or split not in SPLITS:
            raise ValueError("every record must have a valid split")
        if record.get("task_family") != "code_answer_comparison":
            raise ValueError("unexpected task_family in structured code dataset")
        sample_id = _text(record.get("sample_id"), "sample_id", 128)
        if sample_id in sample_ids:
            raise ValueError("sample_id values must be unique across all splits")
        sample_ids.add(sample_id)
        family = _text(record.get("template_family"), "template_family", 128)
        families[split].add(family)
        if not isinstance(record.get("prompt"), str) or not isinstance(record.get("completion"), str):
            raise TypeError("every record must contain prompt and completion strings")
        metadata = record.get("evaluation_metadata")
        if not isinstance(metadata, Mapping):
            raise TypeError("every record must contain evaluation_metadata")
        if metadata.get("split") != split or metadata.get("template_family") != family:
            raise ValueError("evaluation metadata split/family does not match the record")
        target_frame = validate_code_answer_frame(metadata.get("target_frame"))
        try:
            completion_frame = json.loads(record["completion"])
        except json.JSONDecodeError as exc:
            raise ValueError("completion must be a JSON code-answer frame") from exc
        if completion_frame != target_frame:
            raise ValueError("completion does not match evaluation target_frame")
        grouped[split].append(dict(record))

    if any(not grouped[split] for split in SPLITS):
        raise ValueError("train, valid and test splits must all be non-empty")
    if families["train"] & families["valid"] or families["train"] & families["test"] or families["valid"] & families["test"]:
        raise ValueError("template families must not cross train/valid/test splits")

    output = Path(destination).expanduser()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        hashes = {}
        for split in ("train", "valid", "test"):
            path = temporary / f"{split}.jsonl"
            encoded_lines = [
                json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                for row in grouped[split]
            ]
            content = "\n".join(encoded_lines) + "\n"
            path.write_text(content, encoding="utf-8")
            hashes[split] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        manifest = {
            "schema_version": 1,
            "dataset": "structured_code_answer_v1",
            "task_family": "code_answer_comparison",
            "synthetic": True,
            "license_id": "CC0-1.0",
            "rows": {split: len(grouped[split]) for split in grouped},
            "template_families": {split: sorted(families[split]) for split in grouped},
            "template_family_isolation": True,
            "split_sha256": hashes,
            "promotion_status": "candidate_data_only",
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


__all__ = [
    "DIFFERENCE_KIND_IDS",
    "PATCH_OPERATION_IDS",
    "SEVERITY_IDS",
    "VERDICT_IDS",
    "make_code_comparison_record",
    "validate_code_answer_frame",
    "validate_task_frame",
    "write_code_comparison_splits",
]
