import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.language_curriculum import (
    CURRICULUM_STAGES,
    evaluate_stage_c_stability,
    evaluate_stage_generalization,
    language_proportions,
    make_curriculum_record,
    make_language_prediction_record,
    map_training_label,
    stage_b_mask_language,
    write_curriculum_splits,
)


class LanguageCurriculumTests(unittest.TestCase):
    @staticmethod
    def _independent_windows(records, count):
        windows = []
        for window_index in range(count):
            window = []
            for record_index, record in enumerate(records):
                row = dict(record)
                row["problem_id"] = f"problem-window-{window_index}-{record_index}"
                row["template_family"] = f"template-window-{window_index}-{record_index}"
                window.append(row)
            windows.append(window)
        return windows

    @staticmethod
    def _stage_c_gate_evidence():
        windows = []
        languages = ["Python", "Java", "Rust", "C", "C++"]
        for window_index in range(3):
            rows = []
            for language in languages:
                rows.extend([
                    {
                        "actual_language": language,
                        "predicted_label": language,
                        "task_correct": True,
                        "problem_id": f"stage-c-hard-{window_index}-{language}-{sample_index}",
                        "template_family": f"stage-c-hard-template-{window_index}-{language}-{sample_index}",
                    }
                    for sample_index in range(100)
                ])
            windows.append(rows)
        return evaluate_stage_c_stability(windows)

    def _record(self, *, language="Python", stage="stage_a_mixed", **kwargs):
        defaults = {
            "prompt": "Solve the task.",
            "completion": "Return the correct result.",
            "fragments": [{"language": language, "text": "fn main() {}\n"}],
            "stage": stage,
            "source": "original-derived-task",
            "source_url": "https://example.org/task",
            "license_id": "CC0-1.0",
            "content_sha256": "a" * 64,
            "problem_id": "problem-main",
            "template_family": "template-main",
            "split": "train",
            "task_family": "code_challenge",
        }
        defaults.update(kwargs)
        return make_curriculum_record(**defaults)

    def test_stage_a_mixes_python_java_rust_and_byte_proportions(self):
        fragments = [
            {"language": "Python", "text": "print('x')\n"},
            {"language": "Java", "text": "class A {}\n"},
            {"language": "Rust", "text": "fn main() {}\n"},
        ]
        proportions = language_proportions(fragments, "stage_a_mixed")
        self.assertEqual(set(proportions), {"Python", "Java", "Rust"})
        self.assertAlmostEqual(sum(proportions.values()), 1.0)
        self.assertEqual(map_training_label("Rust", "stage_a_mixed"), "Rust")

    def test_stages_a_to_c_expose_language_metadata_and_stage_b_masks_selected_tags(self):
        stage_a = self._record(
            stage="stage_a_mixed",
            fragments=[{"language": "Python", "text": "print(1)"}],
        )
        self.assertIn("language_label=Python", stage_a["prompt"])

        stage_b = self._record(
            stage="stage_b_c_generalization",
            mask_round=2,
            fragments=[
                {"language": "Python", "text": "print(1)"},
                {"language": "Java", "text": "class A {}"},
                {"language": "Rust", "text": "fn main() {}"},
                {"language": "C", "text": "int main() {}"},
                {"language": "C++", "text": "int main() { return 0; }"},
            ],
        )
        labels = [
            line for line in stage_b["prompt"].splitlines()
            if "language_label=" in line
        ]
        self.assertEqual(
            labels,
            [
                "[Code fragment 1 | language_label=Python]",
                "[Code fragment 2 | language_label=Java]",
                "[Code fragment 3 | language_label=unknown]",
                "[Code fragment 4 | language_label=C]",
                "[Code fragment 5 | language_label=unknown]",
            ],
        )

        stage_c = self._record(
            stage="stage_c_cpp_label",
            fragments=[{"language": "C++", "text": "int main() { return 0; }"}],
        )
        self.assertIn("language_label=C++", stage_c["prompt"])

    def test_stage_b_rotates_unknown_mask_across_python_java_rust_and_c(self):
        expected = ["Python", "Java", "Rust", "C", "Python"]
        self.assertEqual([stage_b_mask_language(i) for i in range(5)], expected)
        for mask_round, hidden in enumerate(expected[:4]):
            for language in ("Python", "Java", "Rust", "C"):
                label = map_training_label(language, "stage_b_c_generalization", mask_round=mask_round)
                self.assertEqual(label, "unknown" if language == hidden else language)

    def test_stage_b_always_hides_cpp_and_rotates_one_other_language(self):
        for mask_round in range(4):
            self.assertEqual(
                map_training_label("C++", "stage_b_c_generalization", mask_round=mask_round),
                "unknown",
            )
        record = self._record(
            stage="stage_b_c_generalization",
            mask_round=2,
            fragments=[
                {"language": "Python", "text": "print(1)"},
                {"language": "Java", "text": "class A {}"},
                {"language": "Rust", "text": "fn main() {}"},
                {"language": "C", "text": "int main() {}"},
                {"language": "C++", "text": "int main() { return 0; }"},
            ],
        )
        self.assertEqual(
            record["language_labels"],
            ["Python", "Java", "unknown", "C", "unknown"],
        )
        self.assertEqual(record["evaluation_metadata"]["masked_language"], "Rust")
        self.assertEqual(
            record["evaluation_metadata"]["ground_truth_languages"],
            ["Python", "Java", "Rust", "C", "C++"],
        )

    def test_stage_c_reveals_cpp_after_stage_b(self):
        self.assertEqual(
            map_training_label("C++", "stage_c_cpp_label"),
            "C++",
        )
        self.assertEqual(
            CURRICULUM_STAGES["stage_c_cpp_label"]["exposed_labels"],
            ["Python", "Java", "Rust", "C", "C++"],
        )

    def test_stage_c_hard_tasks_require_measured_stability_gate_evidence(self):
        with self.assertRaisesRegex(TypeError, "stability gate report"):
            self._record(
                stage="stage_c_cpp_label",
                difficulty_band="hard",
                fragments=[{"language": "C++", "text": "int main() { return 0; }"}],
            )

        evidence = self._stage_c_gate_evidence()
        self.assertTrue(evidence["promote_to_hard"])
        record = self._record(
            stage="stage_c_cpp_label",
            difficulty_band="hard",
            stage_c_gate_evidence=evidence,
            fragments=[{"language": "C++", "text": "int main() { return 0; }"}],
        )
        self.assertEqual(record["difficulty_band"], "hard")
        self.assertTrue(record["evaluation_metadata"]["stage_c_hard_gate_passed"])

        with tempfile.TemporaryDirectory() as temp:
            output = write_curriculum_splits([record], temp)
            train_row = json.loads(Path(output["splits"]["train"]["dataset_path"]).read_text())
            eval_row = json.loads(Path(output["splits"]["train"]["evaluation_path"]).read_text())
            self.assertNotIn("stage_c_gate_evidence", train_row)
            self.assertTrue(eval_row["stage_c_gate_evidence"]["promote_to_hard"])

        corrupted = dict(evidence)
        corrupted["windows"] = [dict(window) for window in evidence["windows"]]
        corrupted["windows"][0]["per_language"] = dict(evidence["windows"][0]["per_language"])
        corrupted["windows"][0]["per_language"]["Python"] = dict(
            evidence["windows"][0]["per_language"]["Python"]
        )
        corrupted["windows"][0]["per_language"]["Python"]["task_accuracy"] = 0.94
        with self.assertRaisesRegex(ValueError, "below 95%"):
            self._record(
                stage="stage_c_cpp_label",
                difficulty_band="hard",
                stage_c_gate_evidence=corrupted,
                fragments=[{"language": "C++", "text": "int main() { return 0; }"}],
            )

    def test_stage_d_hides_all_input_labels_and_adds_js_ts_as_hard_tasks(self):
        record = self._record(
            stage="stage_d_unlabeled_js_ts",
            task_family="hard_code_challenge",
            difficulty_band="hard",
            fragments=[
                {"language": "JavaScript", "text": "const x = (a) => a + 1;"},
                {"language": "TypeScript", "text": "type Box<T> = { value: T };"},
                {"language": "Python", "text": "def f(x): return x + 1"},
            ],
        )
        self.assertNotIn("[JavaScript]", record["prompt"])
        self.assertNotIn("[TypeScript]", record["prompt"])
        self.assertNotIn("language=JavaScript", record["prompt"])
        self.assertNotIn("language_label=", record["prompt"])
        self.assertEqual(record["language_labels"], ["unlabeled", "unlabeled", "unlabeled"])
        self.assertIn("JavaScript", record["completion"])
        self.assertIn("TypeScript", record["completion"])
        self.assertIn("hard", record["prompt"].lower())

    def test_stage_d_rejects_non_hard_code_challenges(self):
        with self.assertRaisesRegex(ValueError, "hard"):
            self._record(
                stage="stage_d_unlabeled_js_ts",
                task_family="hard_code_challenge",
                difficulty_band="advanced",
                fragments=[{"language": "JavaScript", "text": "const x = 1;"}],
            )

    def test_stage_d_adds_separate_language_prediction_task(self):
        record = make_language_prediction_record(
            prompt="Identify all languages.",
            fragments=[
                {"language": "JavaScript", "text": "const x = 1;"},
                {"language": "TypeScript", "text": "const x: number = 1;"},
            ],
            source="original-language-id-task",
            source_url="https://example.org/lang-id",
            license_id="CC0-1.0",
            content_sha256="b" * 64,
            problem_id="language-id-js-ts",
            template_family="language-id-js-ts-template",
            split="train",
        )
        self.assertEqual(record["task_family"], "language_prediction")
        self.assertNotIn("JavaScript", record["prompt"])
        self.assertNotIn("TypeScript", record["prompt"])
        self.assertIn("JavaScript", record["completion"])
        self.assertIn("TypeScript", record["completion"])

    def test_stage_d_prediction_targets_use_actual_language_byte_proportions(self):
        fragments = [
            {"language": "JavaScript", "text": "const x=1;"},
            {"language": "TypeScript", "text": "const x: number=1;"},
        ]
        proportions = language_proportions(fragments, "stage_d_unlabeled_js_ts")
        self.assertGreater(proportions["TypeScript"], 0)
        self.assertGreater(proportions["JavaScript"], 0)
        self.assertAlmostEqual(sum(proportions.values()), 1.0)
        self.assertEqual(
            map_training_label("Python", "stage_d_unlabeled_js_ts"),
            "unlabeled",
        )

    def test_stage_b_proportions_use_rotating_mask_round(self):
        fragments = [
            {"language": "Python", "text": "1234"},
            {"language": "Java", "text": "5678"},
        ]
        first = language_proportions(fragments, "stage_b_c_generalization", mask_round=0)
        second = language_proportions(fragments, "stage_b_c_generalization", mask_round=1)
        self.assertEqual(first["unknown"], 0.5)
        self.assertEqual(second["unknown"], 0.5)
        self.assertNotEqual(first, second)

    def test_cpp_truth_and_rotating_mask_metadata_are_separated_from_sft(self):
        record = self._record(
            stage="stage_b_c_generalization",
            mask_round=0,
            fragments=[
                {"language": "Python", "text": "print(1)"},
                {"language": "C++", "text": "int main() { return 0; }"},
            ],
        )
        with tempfile.TemporaryDirectory() as temp:
            output = write_curriculum_splits([record], temp)
            train_row = json.loads(Path(output["splits"]["train"]["dataset_path"]).read_text())
            eval_row = json.loads(Path(output["splits"]["train"]["evaluation_path"]).read_text())
            self.assertNotIn("evaluation_metadata", train_row)
            self.assertNotIn("masked_language", train_row)
            self.assertEqual(eval_row["ground_truth_languages"], ["Python", "C++"])
            self.assertEqual(eval_row["masked_language"], "Python")
            self.assertEqual(train_row["language_labels"], ["unknown", "unknown"])

    def test_stage_d_truth_goes_only_into_prediction_completion_and_eval_sidecar(self):
        record = self._record(
            stage="stage_d_unlabeled_js_ts",
            task_family="hard_code_challenge",
            difficulty_band="hard",
            fragments=[{"language": "TypeScript", "text": "const x: number = 1;"}],
        )
        with tempfile.TemporaryDirectory() as temp:
            output = write_curriculum_splits([record], temp)
            train_row = json.loads(Path(output["splits"]["train"]["dataset_path"]).read_text())
            eval_row = json.loads(Path(output["splits"]["train"]["evaluation_path"]).read_text())
            self.assertNotIn("TypeScript", train_row["prompt"])
            self.assertIn("TypeScript", train_row["completion"])
            self.assertEqual(eval_row["ground_truth_languages"], ["TypeScript"])
            self.assertEqual(eval_row["visible_language_labels"], ["unlabeled"])

    def test_stage_generalization_gate_checks_each_language_and_rotating_masks(self):
        records = []
        languages = ["Python", "Java", "Rust", "C", "C++"]
        for mask_round in range(4):
            for language in languages:
                repeats = 2 if language == stage_b_mask_language(mask_round) else 1
                for _ in range(repeats):
                    records.append({
                        "actual_language": language,
                        "mask_round": mask_round,
                        "masked_language": stage_b_mask_language(mask_round),
                        "predicted_label": map_training_label(
                            language, "stage_b_c_generalization", mask_round=mask_round
                        ),
                        "task_correct": True,
                    })
        result = evaluate_stage_generalization(
            self._independent_windows(records, 2),
            stage="stage_b_c_generalization",
            threshold=0.9,
            minimum_samples_per_language=2,
        )
        self.assertTrue(result["promote"])
        self.assertEqual(result["windows"][0]["mask_round_coverage"], {
            "Python": 2, "Java": 2, "Rust": 2, "C": 2
        })

    def test_stage_a_gate_requires_two_independent_generalization_windows(self):
        records = [
            {"actual_language": language, "predicted_label": language, "task_correct": True}
            for language in ("Python", "Java", "Rust")
            for _ in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "independent evaluation windows"):
            evaluate_stage_generalization(
                [records], stage="stage_a_mixed", minimum_samples_per_language=2
            )
        result = evaluate_stage_generalization(
            self._independent_windows(records, 2), stage="stage_a_mixed",
            minimum_samples_per_language=2
        )
        self.assertTrue(result["promote"])

    def test_stage_d_gate_requires_hard_tasks_and_language_prediction(self):
        records = [
            {"actual_language": language, "predicted_label": language,
             "task_correct": True, "difficulty_band": "hard"}
            for language in CURRICULUM_STAGES["stage_d_unlabeled_js_ts"]["languages"]
            for _ in range(2)
        ]
        result = evaluate_stage_generalization(
            self._independent_windows(records, 2), stage="stage_d_unlabeled_js_ts",
            minimum_samples_per_language=2,
        )
        self.assertTrue(result["promote"])
        records[0]["difficulty_band"] = "advanced"
        with self.assertRaisesRegex(ValueError, "hard tasks"):
            evaluate_stage_generalization(
                self._independent_windows(records, 2), stage="stage_d_unlabeled_js_ts",
                minimum_samples_per_language=2,
            )

    def test_stage_b_gate_rejects_correct_code_when_unknown_label_is_wrong(self):
        records = []
        for mask_round in range(4):
            for language in ("Python", "Java", "Rust", "C"):
                for _ in range(2):
                    records.append({
                        "actual_language": language,
                        "mask_round": mask_round,
                        "masked_language": stage_b_mask_language(mask_round),
                        "predicted_label": map_training_label(
                            language, "stage_b_c_generalization", mask_round=mask_round
                        ),
                        "task_correct": True,
                    })
            records.append({
                "actual_language": "C++",
                "mask_round": mask_round,
                "masked_language": stage_b_mask_language(mask_round),
                "predicted_label": "C++",  # leak instead of the required unknown
                "task_correct": True,
            })
        result = evaluate_stage_generalization(
            self._independent_windows(records, 2),
            stage="stage_b_c_generalization",
            minimum_samples_per_language=2,
        )
        self.assertFalse(result["promote"])
        self.assertFalse(result["windows"][0]["cpp_unknown_passed"])

    def test_stage_c_requires_three_consecutive_strong_windows(self):
        windows = []
        languages = ["Python", "Java", "Rust", "C", "C++"]
        for window_index in range(3):
            rows = []
            for language in languages:
                rows.extend([
                    {
                        "actual_language": language,
                        "predicted_label": language,
                        "task_correct": True,
                        "problem_id": f"stage-c-{window_index}-{language}-{sample_index}",
                        "template_family": f"stage-c-template-{window_index}-{language}-{sample_index}",
                    }
                    for sample_index in range(2)
                ])
            windows.append(rows)
        result = evaluate_stage_c_stability(
            windows, threshold=0.95, minimum_samples_per_language=2,
            required_consecutive_windows=3,
        )
        self.assertTrue(result["promote_to_hard"])
        windows[-1][0]["task_correct"] = False
        result = evaluate_stage_c_stability(
            windows, threshold=0.95, minimum_samples_per_language=2,
            required_consecutive_windows=3,
        )
        self.assertFalse(result["promote_to_hard"])

    def test_split_writer_rejects_problem_or_template_family_crossing_splits(self):
        train = self._record(problem_id="shared-problem", template_family="shared-template")
        validation = self._record(
            problem_id="shared-problem",
            template_family="shared-template",
            split="valid",
        )
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(
            ValueError, "problem_id cannot cross"
        ):
            write_curriculum_splits([train, validation], temp)

    def test_stage_gate_rejects_reused_problem_and_template_between_windows(self):
        records = [
            {
                "actual_language": language,
                "predicted_label": language,
                "task_correct": True,
                "problem_id": f"problem-{language}",
                "template_family": f"template-{language}",
            }
            for language in ("Python", "Java", "Rust")
            for _ in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "overlap detected"):
            evaluate_stage_generalization(
                [records, records],
                stage="stage_a_mixed",
                minimum_samples_per_language=2,
            )

    def test_split_writer_rejects_non_object_rows_and_invalid_split(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(TypeError, "object"):
                write_curriculum_splits([None], temp)
            with self.assertRaisesRegex(ValueError, "valid split"):
                write_curriculum_splits([{"split": "private"}], temp)

    def test_stage_order_is_explicit_through_stage_d(self):
        self.assertEqual(
            list(CURRICULUM_STAGES),
            [
                "stage_a_mixed",
                "stage_b_c_generalization",
                "stage_c_cpp_label",
                "stage_d_unlabeled_js_ts",
            ],
        )


if __name__ == "__main__":
    unittest.main()
