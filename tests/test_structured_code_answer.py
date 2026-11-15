import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.structured_code_answer import (
    make_code_comparison_record,
    validate_code_answer_frame,
    validate_task_frame,
    write_code_comparison_splits,
)


def task_frame(task_id="sum-even-001"):
    return {
        "schema_version": 1,
        "task_id": task_id,
        "language": "python",
        "goal": "Return the sum of even integers.",
        "constraints": ["no_new_dependencies"],
        "inputs": [{"name": "values", "type": "list[int]", "required": True}],
        "expected_behavior": ["exclude_odd_values", "empty_returns_zero"],
        "acceptance_tests": ["empty_input", "mixed_parity", "all_even"],
        "stop_conditions": ["dependency_change"],
    }


def answer_frame(reference):
    return {
        "schema_version": 1,
        "verdict_id": 1,
        "differences": [{
            "kind_id": 3,
            "target": "function.sum_even.filter",
            "expected": "value % 2 == 0",
            "actual": "no parity filter",
            "severity_id": 2,
        }],
        "patch": [{
            "operation_id": 1,
            "target": "function.sum_even.filter",
            "value": "value % 2 == 0",
        }],
        "corrected_answer": reference,
        "verification": {
            "acceptance_test_ids": ["mixed_parity", "all_even"],
            "expected_property_ids": ["odd_values_excluded"],
        },
    }


class StructuredCodeAnswerTests(unittest.TestCase):
    def test_validates_typed_task_frame_and_numeric_answer_frame(self):
        task = task_frame()
        reference = "def sum_even(values):\n    return sum(v for v in values if v % 2 == 0)\n"
        frame = answer_frame(reference)
        self.assertEqual(validate_task_frame(task), task)
        self.assertEqual(validate_code_answer_frame(frame), frame)

    def test_builds_structured_comparison_prompt_and_numeric_target(self):
        task = task_frame()
        candidate = "def sum_even(values):\n    return sum(values)\n"
        reference = "def sum_even(values):\n    return sum(v for v in values if v % 2 == 0)\n"
        record = make_code_comparison_record(
            task_frame=task,
            candidate_answer=candidate,
            reference_answer=reference,
            answer_frame=answer_frame(reference),
            sample_id="codecmp-001",
            template_family="sum_even_filter",
            split="train",
        )
        self.assertEqual(record["task_family"], "code_answer_comparison")
        envelope_text = record["prompt"].split("\n", 1)[1].split("\nOutput must", 1)[0]
        envelope = json.loads(envelope_text)
        self.assertEqual(envelope["task_frame"], task)
        self.assertEqual(envelope["candidate_answer"], candidate)
        self.assertEqual(envelope["reference_answer"], reference)
        self.assertIn("difference_kind_id_map", envelope["output_contract"])
        self.assertEqual(json.loads(record["completion"])["verdict_id"], 1)
        self.assertEqual(record["evaluation_metadata"]["reference_answer"], reference)

    def test_rejects_patch_without_matching_evidence_target(self):
        reference = "fixed code"
        frame = answer_frame(reference)
        frame["patch"][0]["target"] = "unrelated.node"
        with self.assertRaisesRegex(ValueError, "must correspond"):
            validate_code_answer_frame(frame)

    def test_rejects_unstructured_or_oversized_task_fields(self):
        task = task_frame()
        task["inputs"][0]["required"] = "yes"
        with self.assertRaisesRegex(TypeError, "required"):
            validate_task_frame(task)
        task = task_frame()
        task["goal"] = "x" * 1025
        with self.assertRaisesRegex(ValueError, "goal"):
            validate_task_frame(task)

    def test_rejects_corrected_answer_that_disagrees_with_reference(self):
        with self.assertRaisesRegex(ValueError, "must equal the reference"):
            make_code_comparison_record(
                task_frame=task_frame(),
                candidate_answer="wrong",
                reference_answer="right",
                answer_frame=answer_frame("different"),
                sample_id="codecmp-002",
                template_family="sum_even_filter",
                split="train",
            )

    def test_writer_enforces_template_family_isolation_and_refuses_overwrite(self):
        records = []
        for split, family, suffix in (
            ("train", "family-a", "a"),
            ("valid", "family-b", "b"),
            ("test", "family-c", "c"),
        ):
            reference = "right"
            records.append(make_code_comparison_record(
                task_frame=task_frame(f"task-{suffix}"),
                candidate_answer="wrong",
                reference_answer=reference,
                answer_frame=answer_frame(reference),
                sample_id=f"sample-{suffix}",
                template_family=family,
                split=split,
            ))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "dataset"
            manifest = write_code_comparison_splits(records, destination)
            self.assertEqual(manifest["rows"], {"train": 1, "valid": 1, "test": 1})
            self.assertTrue((destination / "train.jsonl").is_file())
            with self.assertRaises(FileExistsError):
                write_code_comparison_splits(records, destination)


if __name__ == "__main__":
    unittest.main()
