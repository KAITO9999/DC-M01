import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.code_dataset import (
    build_code_only_row,
    prepare_code_only_splits,
    write_code_only_dataset,
)


class CodeOnlyDatasetTests(unittest.TestCase):
    def test_uses_task_prompt_and_task_completion_without_appended_language_targets(self):
        source = {
            "prompt": "code-only prompt plus language instructions",
            "completion": "code\n\nVisible language targets: Python",
            "task_prompt": "original code-only prompt",
            "task_completion": "actual code suffix",
            "language_labels": ["Python"],
            "source_metadata": {"problem_id": "sample-1"},
        }

        result = build_code_only_row(source)

        self.assertEqual(result["prompt"], "original code-only prompt")
        self.assertEqual(result["completion"], "actual code suffix")
        self.assertEqual(result["language_labels"], ["Python"])
        self.assertEqual(source["completion"], "code\n\nVisible language targets: Python")
        self.assertEqual(result["target_mode"], "code_only")

    def test_rejects_missing_or_empty_task_fields(self):
        with self.assertRaisesRegex(ValueError, "task_prompt"):
            build_code_only_row({"task_completion": "code"})
        with self.assertRaisesRegex(ValueError, "task_completion"):
            build_code_only_row({"task_prompt": "prompt", "task_completion": "  "})

    def test_deduplicates_each_split_and_removes_train_overlap_with_validation_precedence(self):
        def row(prompt, completion, problem_id):
            return {
                "task_prompt": prompt,
                "task_completion": completion,
                "source_metadata": {"problem_id": problem_id},
            }

        train = [row("shared", "answer", "train-shared"), row("train", "a", "train-1"),
                 row("train", "a", "train-duplicate")]
        valid = [row("shared", "answer", "valid-shared"), row("valid", "b", "valid-1"),
                 row("valid", "b", "valid-duplicate")]

        prepared_train, prepared_valid, stats = prepare_code_only_splits(train, valid)

        self.assertEqual([(r["prompt"], r["completion"]) for r in prepared_train], [("train", "a")])
        self.assertEqual([(r["prompt"], r["completion"]) for r in prepared_valid],
                         [("shared", "answer"), ("valid", "b")])
        self.assertEqual(stats["train_duplicates_removed"], 1)
        self.assertEqual(stats["valid_duplicates_removed"], 1)
        self.assertEqual(stats["train_cross_split_removed"], 1)

    def test_writer_creates_separate_manifest_and_refuses_overwrite(self):
        train = [{"task_prompt": "p1", "task_completion": "c1"}]
        valid = [{"task_prompt": "p2", "task_completion": "c2"}]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "derived"
            manifest = write_code_only_dataset(train, valid, destination, source_label="fixture")
            self.assertTrue((destination / "train.jsonl").is_file())
            self.assertTrue((destination / "valid.jsonl").is_file())
            self.assertTrue((destination / "manifest.json").is_file())
            self.assertEqual(manifest["train"]["rows"], 1)
            self.assertEqual(json.loads((destination / "train.jsonl").read_text()) ["prompt"], "p1")
            with self.assertRaises(FileExistsError):
                write_code_only_dataset(train, valid, destination, source_label="fixture")


if __name__ == "__main__":
    unittest.main()
