"""Build a deterministic, held-out 1,000-example repetition-policy SFT dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DEFAULT = ROOT / "data" / "demonstrations" / "generation_policy_v1"

REPEAT_TEMPLATES = [
    ("repeat_fixture_rows", "Create exactly {count} identical fixture rows containing {payload}. The rows must be byte-for-byte identical; do not deduplicate them."),
    ("repeat_array_fill", "Build a Python array/list of length {count} where every element is the exact same sentinel value {payload}."),
    ("repeat_snapshot_lines", "Produce exactly {count} identical snapshot lines with the literal text {payload}; identical lines are required by the fixture format."),
    ("repeat_protocol_frames", "Encode {count} identical protocol frames with payload {payload}. The repeated frame bytes are part of the required test vector."),
    ("repeat_loop_trace", "Show the same trace record {count} times for a deterministic loop replay; each record must remain identical: {payload}."),
    ("repeat_golden_output", "Create a golden-output fixture containing {count} copies of {payload}; exact duplication is the expected behavior."),
    ("repeat_padding_tokens", "Fill a fixed-width code buffer with {count} copies of the required padding marker {payload}; repeated markers are intentional."),
    ("repeat_batch_inputs", "Construct {count} identical batch input records from {payload}; this test specifically checks repeatable batch handling."),
    ("repeat_recovery_steps", "Write {count} identical recovery checkpoints containing {payload}; each checkpoint must be preserved verbatim."),
    ("repeat_template_expansion", "Expand the same approved code template {count} times for isolated generated files; the generated bodies must be identical: {payload}."),
]

PROGRESS_TEMPLATES = [
    ("unique_edge_cases", "Create {count} distinct edge-case tests for {identifier}. Each case must cover a different boundary or failure mode; avoid duplicate cases."),
    ("unique_identifiers", "Generate {count} unique identifiers for {identifier}. No identifier may repeat, even if repetition would be shorter."),
    ("deduplicate_imports", "Review this import sequence for {identifier} and produce a deduplicated version. Repeated imports must be removed."),
    ("distinct_functions", "Create {count} small helper functions for {identifier}; every function must have a distinct responsibility and name."),
    ("refactor_duplication", "Refactor the repeated implementation pattern in {identifier} into one reusable helper. Prefer progress over repeating the same code."),
    ("unique_test_vectors", "Generate {count} different test vectors for {identifier}. Each vector must exercise a different input/output condition."),
    ("unique_error_paths", "List {count} distinct error-handling paths for {identifier}; do not repeat the same failure scenario."),
    ("unique_milestones", "Break {identifier} into {count} non-overlapping implementation milestones. Each milestone must add new verified progress."),
    ("unique_class_names", "Create {count} distinct class names and responsibilities for {identifier}; duplicate names or responsibilities are not allowed."),
    ("remove_duplicate_blocks", "Inspect {identifier} and remove duplicate code blocks while preserving behavior. Do not reproduce already-completed blocks."),
]


def _action(mode: str, family: str) -> str:
    repeated = mode == "allow_repetition"
    payload = {
        "actions": [{
            "action": "set_generation_policy",
            "mode": mode,
            "justification": "The task explicitly requires exact repeated output." if repeated else "The task explicitly requires distinct, non-duplicated coding progress.",
            "evidence": [f"Task family: {family}.", "The task wording specifies whether identical output is required or distinct outputs are required."],
            "expected_effect": "Permit exact repetition when required without changing token probabilities." if repeated else "Prefer new, distinct output without imposing a token-level repetition penalty.",
        }]
    }
    return "<dcm_memory_actions>" + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "</dcm_memory_actions>"


def build_records(seed: int = 20261115) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    families = [
        row
        for index in range(len(REPEAT_TEMPLATES))
        for row in (
            (*REPEAT_TEMPLATES[index], "allow_repetition"),
            (*PROGRESS_TEMPLATES[index], "prefer_progress"),
        )
    ]
    splits = {"train": [], "valid": [], "test": []}
    for family_index, (family, template, mode) in enumerate(families):
        split = "train" if family_index < 16 else "valid" if family_index < 18 else "test"
        for sample_index in range(50):
            count = 2 + ((sample_index * 7 + family_index) % 8)
            payload = f"fixture_{rng.randrange(100000, 999999)}"
            identifier = f"code_task_{rng.randrange(100000, 999999)}"
            task = template.format(count=count, payload=payload, identifier=identifier)
            prompt = (
                "You are selecting a coding-output policy for the next response. "
                "Do not solve the coding task. Read whether the requested code/output "
                "requires exact repetition or distinct progress. Return only one "
                "host action block that selects the appropriate mode.\n"
                f"Scenario: {task}"
            )
            splits[split].append({
                "task_family": family,
                "sample_id": f"{family}-{sample_index:03d}",
                "target_mode": mode,
                "prompt": prompt,
                "completion": _action(mode, family),
            })
    return splits


def write_dataset(output_directory: Path, seed: int = 20261115) -> dict:
    output_directory.mkdir(parents=True, exist_ok=True)
    splits = build_records(seed=seed)
    family_splits: dict[str, str] = {}
    hashes: dict[str, str] = {}
    counts = {}
    mode_counts = {}
    for split, rows in splits.items():
        for family in {row["task_family"] for row in rows}:
            previous = family_splits.setdefault(family, split)
            if previous != split:
                raise ValueError(f"template family leaked across splits: {family}")
        content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        target = output_directory / f"{split}.jsonl"
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=output_directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        hashes[split] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        counts[split] = len(rows)
        mode_counts[split] = {mode: sum(row["target_mode"] == mode for row in rows) for mode in ("allow_repetition", "prefer_progress")}
    manifest = {
        "schema_version": 1,
        "dataset": "generation_policy_v1",
        "source": "synthetic_controlled_coding_policy_demonstrations",
        "seed": seed,
        "total_examples": sum(counts.values()),
        "counts": counts,
        "mode_counts": mode_counts,
        "template_family_split": family_splits,
        "split_sha256": hashes,
        "no_external_source_data": True,
        "split_policy": "template_family_holdout_16_train_2_valid_2_test",
        "notes": [
            "Training teaches policy selection, not code semantics by itself.",
            "The policy changes next-turn prompt conditioning only and never changes logits.",
            "The emergency exact-cycle guard remains enabled in all modes.",
        ],
    }
    (output_directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.output, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
