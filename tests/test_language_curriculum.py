import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.language_curriculum import (
    CURRICULUM_STAGES,
    evaluate_cpp_generalization,
    language_proportions,
    make_curriculum_record,
    map_training_label,
    write_curriculum_splits,
)


class LanguageCurriculumTests(unittest.TestCase):
    def test_initial_stage_mixes_python_java_rust_with_labels_and_proportions(self):
        fragments = [
            {"language": "Python", "text": "print('x')\n"},
            {"language": "Java", "text": "class A {}\n"},
            {"language": "Rust", "text": "fn main() {}\n"},
        ]
        proportions = language_proportions(fragments, "stage_a_mixed")
        self.assertEqual(set(proportions), {"Python", "Java", "Rust", "unknown"})
        self.assertAlmostEqual(sum(proportions.values()), 1.0)
        self.assertEqual(map_training_label("Rust", "stage_a_mixed"), "Rust")

    def test_cpp_is_unknown_during_c_generalization_stage(self):
        self.assertEqual(map_training_label("C", "stage_b_c_generalization"), "C")
        self.assertEqual(map_training_label("C++", "stage_b_c_generalization"), "unknown")
        self.assertEqual(map_training_label("C++", "stage_c_cpp_label"), "C++")

    def test_cpp_label_is_not_added_until_blind_generalization_gate_passes(self):
        records = [
            {"task_correct": True, "language_label_correct": True, "actual_language": "C++", "predicted_label": "unknown"}
        ] * 18 + [
            {"task_correct": False, "language_label_correct": True, "actual_language": "C++", "predicted_label": "unknown"}
        ] * 2
        result = evaluate_cpp_generalization(records, threshold=0.9)
        self.assertTrue(result["promote_cpp_label"])
        self.assertEqual(result["task_accuracy"], 0.9)
        self.assertEqual(result["cpp_label_exposed_during_eval"], False)

    def test_curriculum_record_preserves_split_provenance_and_hidden_cpp_truth(self):
        record = make_curriculum_record(
            prompt="Explain this translation unit",
            completion="A function definition.",
            fragments=[{"language": "C++", "text": "int main() { return 0; }"}],
            stage="stage_b_c_generalization", source="exercism-inspired-original",
            source_url="https://example.org/task", license_id="MIT",
            content_sha256="a" * 64, split="train", task_family="syntax",
        )
        self.assertEqual(record["language_labels"], ["unknown"])
        self.assertEqual(record["evaluation_metadata"]["ground_truth_languages"], ["C++"])
        self.assertNotIn("C++", record["completion"])
        self.assertIn("Detected language proportions", record["completion"])
        self.assertIn("int main()", record["prompt"])
        self.assertNotIn("language=unknown", record["prompt"])
        self.assertEqual(record["split"], "train")

    def test_cpp_hidden_truth_is_separated_from_train_sft_jsonl(self):
        record = make_curriculum_record(
            prompt="Read the translation unit",
            completion="A program entry point.",
            fragments=[{"language": "C++", "text": "int main() { return 0; }"}],
            stage="stage_b_c_generalization", source="original-derived-task",
            source_url="https://example.org/problem", license_id="MIT",
            content_sha256="b" * 64, split="train", task_family="entrypoint",
        )
        with tempfile.TemporaryDirectory() as temp:
            output = write_curriculum_splits([record], temp)
            self.assertEqual(output["splits"]["train"]["record_count"], 1)
            train_row = json.loads(Path(output["splits"]["train"]["dataset_path"]).read_text())
            eval_row = json.loads(Path(output["splits"]["train"]["evaluation_path"]).read_text())
            self.assertNotIn("evaluation_metadata", train_row)
            self.assertNotIn("ground_truth_languages", train_row)
            self.assertEqual(eval_row["ground_truth_languages"], ["C++"])
            self.assertEqual(train_row["language_labels"], ["unknown"])

    def test_split_writer_rejects_non_object_rows_and_invalid_split(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(TypeError, "object"):
                write_curriculum_splits([None], temp)
            with self.assertRaisesRegex(ValueError, "valid split"):
                write_curriculum_splits([{"split": "private"}], temp)

    def test_stage_order_is_explicit_and_does_not_drop_prior_languages(self):
        self.assertEqual(CURRICULUM_STAGES["stage_a_mixed"]["languages"], ["Python", "Java", "Rust"])
        self.assertEqual(CURRICULUM_STAGES["stage_b_c_generalization"]["languages"], ["Python", "Java", "Rust", "C", "C++"])


if __name__ == "__main__":
    unittest.main()
