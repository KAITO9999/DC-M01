import tempfile
import unittest
from pathlib import Path

from src.foundations.evaluation.external_feedback import (
    ExternalFeedbackStore,
    make_subject_id,
)


class ExternalFeedbackTests(unittest.TestCase):
    def test_external_priority_levels_are_explicit_and_separate_from_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            row = {"prompt": "What is 2+2?", "completion": "4"}
            subject_id = make_subject_id(row)
            record = store.append(
                subject_id=subject_id, kind="evaluation",
                source_type="human_review", source_id="reviewer-1",
                evidence_ref="review:case-17", weight_level=1,
                outcome="incorrect", verified=True,
            )
            self.assertEqual(record["weight_level"], 1)
            self.assertEqual(record["outcome"], "incorrect")
            result = store.weight_for_subject(subject_id)
            self.assertEqual(result["weight"], 1.5)
            self.assertEqual(result["weight_level"], 1)
            self.assertNotIn("model_score", result)

    def test_four_levels_have_ordered_relative_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            results = []
            for level in range(1, 5):
                subject = f"case-{level}"
                store.append(
                    subject_id=subject, kind="evaluation",
                    source_type="external_tool", source_id="tool-reviewer",
                    evidence_ref=f"eval:{level}", weight_level=level,
                    outcome="partial", verified=True,
                )
                results.append(store.weight_for_subject(subject)["weight"])
            self.assertEqual(results, [1.5, 1.25, 1.0, 0.75])

    def test_model_self_evaluation_cannot_be_written_as_external_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            with self.assertRaisesRegex(ValueError, "external source"):
                store.append(
                    subject_id="case-1", kind="evaluation",
                    source_type="model_self", source_id="dc-m",
                    evidence_ref="self:score", weight_level=1,
                    outcome="correct", verified=True,
                )

    def test_unverified_feedback_is_stored_but_never_changes_training_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            store.append(
                subject_id="case-1", kind="correction",
                source_type="human_review", source_id="reviewer-1",
                evidence_ref="review:1", weight_level=1,
                outcome="corrected", correction="correct answer",
                verified=False,
            )
            result = store.weight_for_subject("case-1")
            self.assertEqual(result["weight"], 1.0)
            self.assertEqual(result["verified_records"], 0)
            self.assertEqual(result["unverified_records"], 1)

    def test_repeated_source_cannot_multiply_a_subject_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            kwargs = dict(
                subject_id="case-1", kind="evaluation",
                source_type="human_review", source_id="reviewer-1",
                evidence_ref="review:1", weight_level=1,
                outcome="correct", verified=True,
            )
            store.append(**kwargs)
            self.assertEqual(store.append(**kwargs)["weight_level"], 1)
            with self.assertRaisesRegex(ValueError, "already exists"):
                store.append(**{**kwargs, "weight_level": 4, "evidence_ref": "review:2"})
            result = store.weight_for_subject("case-1")
            self.assertEqual(result["verified_records"], 1)
            self.assertEqual(result["weight"], 1.5)

    def test_external_correction_does_not_overwrite_the_training_target(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            record = store.append(
                subject_id="case-1", kind="correction",
                source_type="dataset_annotation", source_id="annotator-set-1",
                evidence_ref="dataset:record-9", weight_level=2,
                outcome="corrected", correction="replacement text",
                verified=True,
            )
            self.assertEqual(record["correction"], "replacement text")
            self.assertEqual(record["kind"], "correction")
            self.assertEqual(store.weight_for_subject("case-1")["weight"], 1.25)

    def test_subject_id_is_stable_and_sensitive_to_target_content(self):
        first = {"prompt": "Q", "completion": "A"}
        self.assertEqual(make_subject_id(first), make_subject_id(dict(first)))
        self.assertNotEqual(
            make_subject_id(first),
            make_subject_id({"prompt": "Q", "completion": "B"}),
        )

    def test_verified_correction_is_materialized_as_training_target(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            original = {"prompt": "Q", "completion": "wrong"}
            subject_id = make_subject_id(original)
            store.append(
                subject_id=subject_id, kind="correction",
                source_type="human_review", source_id="reviewer-1",
                evidence_ref="review:corrected-answer", weight_level=1,
                outcome="corrected", correction="right", verified=True,
            )
            corrected_rows, summary = store.apply_verified_corrections([original])
            self.assertEqual(len(corrected_rows), 1)
            self.assertEqual(corrected_rows[0]["prompt"], "Q")
            self.assertEqual(corrected_rows[0]["completion"], "right")
            self.assertEqual(
                corrected_rows[0]["external_feedback_subject_id"], subject_id
            )
            self.assertEqual(summary["applied"], 1)
            self.assertEqual(summary["conflicts"], 0)

    def test_conflicting_verified_corrections_are_not_arbitrarily_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExternalFeedbackStore(Path(directory) / "feedback.jsonl")
            original = {"prompt": "Q", "completion": "wrong"}
            subject_id = make_subject_id(original)
            for source_id, correction in (
                ("reviewer-1", "answer A"),
                ("reviewer-2", "answer B"),
            ):
                store.append(
                    subject_id=subject_id, kind="correction",
                    source_type="human_review", source_id=source_id,
                    evidence_ref=f"review:{source_id}", weight_level=1,
                    outcome="corrected", correction=correction, verified=True,
                )
            other = {"prompt": "other", "completion": "okay"}
            corrected_rows, summary = store.apply_verified_corrections([original, other])
            self.assertEqual(corrected_rows[0]["completion"], "wrong")
            self.assertEqual(summary["applied"], 0)
            self.assertEqual(summary["conflicts"], 1)
            self.assertEqual(store.weights_for_rows(corrected_rows)["weights"], [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
