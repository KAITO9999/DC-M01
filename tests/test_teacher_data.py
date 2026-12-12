import tempfile
import unittest
from pathlib import Path

from src.ai.native.teacher_data import TeacherDataset, merge_approved_teacher_rows


class TeacherDatasetTests(unittest.TestCase):
    def test_ingest_preserves_teacher_provenance_as_unverified_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            row = dataset.ingest(
                prompt="Explain memory state", answer="A persisted representation.",
                teacher_id="teacher-x", model_version="v1", source="authorized-api",
                task_id="task-42", validation={"status": "pending"},
            )
            self.assertEqual(row["status"], "candidate")
            self.assertEqual(row["provenance"]["teacher_id"], "teacher-x")
            self.assertEqual(dataset.list()[0]["id"], row["id"])

    def test_duplicate_candidate_with_same_source_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            kwargs = {"prompt": "p", "answer": "a", "teacher_id": "t", "model_version": "1", "source": "s", "task_id": "q"}
            dataset.ingest(**kwargs)
            with self.assertRaises(ValueError):
                dataset.ingest(**kwargs)

    def test_invalid_or_missing_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            with self.assertRaises(ValueError):
                dataset.ingest(prompt="p", answer="a", teacher_id="", model_version="v", source="s", task_id="t")

    def test_merge_adds_approved_pairs_once_and_keeps_provenance(self):
        base = [{"prompt": "p", "completion": "existing"}]
        candidates = [
            {"prompt": "p", "completion": "existing", "teacher_artifact_id": "x"},
            {"prompt": "new", "completion": "answer", "teacher_artifact_id": "y", "teacher_provenance": {"teacher_id": "T"}},
        ]
        merged, added = merge_approved_teacher_rows(base, candidates)
        self.assertEqual(added, 1)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[-1]["teacher_provenance"]["teacher_id"], "T")
        self.assertEqual(len(base), 1)

    def test_retired_semantic_triplet_track_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            with self.assertRaisesRegex(ValueError, "supported learning track"):
                dataset.approved_track_examples(track_id="semantic_triplet")

    def test_approved_track_examples_route_hnet_and_hmdlm_away_from_generic_sft(self):
        from src.ai.native.training_recipes import build_training_recipes

        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            metadata = {
                "source_policy": {
                    "source_type": "raw_text_corpus",
                    "target_tracks": ["H-Net", "HMDLM masked-diffusion candidate"],
                    "target_skills": ["Japanese continuous text"],
                    "source_family": "local-import-family",
                },
                "training_recipes": build_training_recipes(
                    source_type="raw_text_corpus",
                    target_tracks=["H-Net", "HMDLM masked-diffusion candidate"],
                    target_skills=["Japanese continuous text"],
                ),
            }
            row = dataset.ingest(
                prompt="source prefix", answer="source continuation",
                teacher_id="dataset:demo", model_version="v1", source="local-import",
                task_id="raw-1", metadata=metadata,
            )
            dataset.promote(row["id"], validation={"status": "passed", "checks": ["source-reviewed"]})
            tracks = dataset.approved_track_examples()
            self.assertEqual({item["track_id"] for item in tracks}, {"hnet", "hmdlm"})
            hmdlm_rows = [item for item in tracks if item["track_id"] == "hmdlm"]
            self.assertTrue(all(item["input_text"] == "source prefix\nsource continuation" for item in tracks if item["track_id"] == "hnet"))
            self.assertEqual(len(hmdlm_rows), 1)
            self.assertEqual(hmdlm_rows[0]["prompt"], "source prefix")
            self.assertEqual(hmdlm_rows[0]["completion"], "source continuation")
            self.assertEqual(hmdlm_rows[0]["source_family"], "local-import-family")
            self.assertEqual(dataset.approved_training_pairs(), [])

    def test_hnet_hmdlm_composition_is_not_a_separate_recipe_yet(self):
        from src.ai.native.training_recipes import build_training_recipes

        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            recipes = build_training_recipes(
                source_type="approved_composition_corpus",
                target_tracks=["H-Net HMDLM composition"],
            )
            row = dataset.ingest(
                prompt="observed prefix", answer="target continuation",
                teacher_id="dataset:hnet-hmdlm", model_version="v1", source="local-import",
                task_id="hnet-hmdlm-1", metadata={"training_recipes": recipes},
            )
            dataset.promote(row["id"], validation={"status": "passed", "checks": ["reviewed"]})
            self.assertEqual(recipes, [])
            examples = dataset.approved_track_examples()
            self.assertEqual(examples, [])
            self.assertEqual(dataset.approved_training_pairs(), [])

    def test_approved_sft_recipe_remains_available_to_tinychar_sft(self):
        from src.ai.native.training_recipes import build_training_recipes

        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            recipes = build_training_recipes(
                source_type="model_generated_instruction_dataset",
                target_tracks=["General distillation"],
            )
            row = dataset.ingest(
                prompt="answer this", answer="answer",
                teacher_id="dataset:sft", model_version="v1", source="local-import",
                task_id="sft-1", metadata={"training_recipes": recipes},
            )
            dataset.promote(row["id"], validation={"status": "passed", "checks": ["reviewed"]})
            self.assertEqual(len(dataset.approved_training_pairs()), 1)
            self.assertEqual(dataset.approved_track_examples(track_id="sft")[0]["completion"], "answer")

    def test_training_export_includes_only_approved_rows_with_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            row = dataset.ingest(prompt="p", answer="a", teacher_id="teacher-z", model_version="2", source="src", task_id="job")
            self.assertEqual(dataset.approved_training_pairs(), [])
            dataset.promote(row["id"], validation={"status": "passed", "checks": ["human-reviewed"]})
            pairs = dataset.approved_training_pairs()
            self.assertEqual(pairs[0]["prompt"], "p")
            self.assertEqual(pairs[0]["completion"], "a")
            self.assertEqual(pairs[0]["teacher_provenance"]["teacher_id"], "teacher-z")

    def test_approval_requires_passed_validation_and_preserves_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            row = dataset.ingest(prompt="p", answer="a", teacher_id="t", model_version="1", source="s", task_id="q")
            with self.assertRaises(ValueError):
                dataset.promote(row["id"], validation={"status": "pending"})
            promoted = dataset.promote(row["id"], validation={"status": "passed", "checks": ["reviewed"]})
            self.assertEqual(promoted["status"], "approved")

    def test_delete_removes_raw_artifact_and_audits_only_non_content_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher.jsonl"
            audit = Path(tmp) / "deletions.jsonl"
            dataset = TeacherDataset(path, audit_path=audit)
            row = dataset.ingest(
                prompt="private prompt", answer="private answer",
                teacher_id="teacher-a", model_version="1", source="api", task_id="t1",
            )
            deleted = dataset.delete(row["id"])
            self.assertEqual(deleted["deleted"], row["id"])
            self.assertEqual(dataset.list(), [])
            audit_text = audit.read_text(encoding="utf-8")
            self.assertIn(row["content_sha256"], audit_text)
            self.assertNotIn("private prompt", audit_text)
            self.assertNotIn("private answer", audit_text)

    def test_multi_teacher_consensus_is_reported_but_not_auto_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            for teacher_id, answer in [
                ("teacher-a", "The answer is 42."),
                ("teacher-b", "The answer is 42."),
                ("teacher-c", "The answer is 43."),
            ]:
                dataset.ingest(
                    prompt="What is the answer?", answer=answer,
                    teacher_id=teacher_id, model_version="v1",
                    source="authorized-api", task_id="question-42",
                )
            report = dataset.aggregate_candidates(minimum_teachers=2, agreement_ratio=0.66)
            self.assertEqual(len(report), 1)
            self.assertEqual(report[0]["status"], "consensus_candidate")
            self.assertEqual(report[0]["teacher_count"], 3)
            self.assertEqual(report[0]["agreement_count"], 2)
            self.assertEqual(report[0]["answer"], "The answer is 42.")
            self.assertTrue(all(row["status"] == "candidate" for row in dataset.list()))

    def test_consensus_candidate_is_ingested_with_all_teacher_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            for teacher_id in ("teacher-a", "teacher-b"):
                dataset.ingest(
                    prompt="Compute 6 times 7", answer="42",
                    teacher_id=teacher_id, model_version="v2",
                    source="local-teacher", task_id="multiply-6-7",
                )
            created = dataset.ingest_consensus_candidates()
            self.assertEqual(len(created), 1)
            consensus = created[0]
            self.assertEqual(consensus["status"], "candidate")
            self.assertEqual(consensus["metadata"]["teacher_count"], 2)
            self.assertEqual(consensus["metadata"]["aggregated_from"], 2)
            self.assertEqual(len(dataset.approved_training_pairs()), 0)

    def test_verified_teacher_outcomes_sync_to_source_reliability_idempotently(self):
        from src.foundations.learning.evidence_weighting import SourceReliabilityLedger

        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            passed = dataset.ingest(
                prompt="q1", answer="a1", teacher_id="teacher-a",
                model_version="v1", source="external", task_id="task-1",
                metadata={"expected_answer": "a1"},
            )
            failed = dataset.ingest(
                prompt="q2", answer="wrong", teacher_id="teacher-a",
                model_version="v1", source="external", task_id="task-2",
                metadata={"expected_answer": "correct"},
            )
            unverified = dataset.ingest(
                prompt="q3", answer="a3", teacher_id="teacher-a",
                model_version="v1", source="external", task_id="task-3",
            )
            consensus = dataset.ingest(
                prompt="q4", answer="a4", teacher_id="dc-m:consensus",
                model_version="v1", source="dc-m:consensus", task_id="task-4",
            )
            dataset.evaluate(passed["id"])
            dataset.evaluate(failed["id"])
            dataset.promote(
                unverified["id"],
                validation={"status": "passed", "checks": ["human-reviewed"]},
            )
            dataset.promote(
                consensus["id"],
                validation={
                    "status": "passed", "checks": ["reviewed"],
                    "validator": "human-reviewer",
                },
            )
            ledger = SourceReliabilityLedger()
            first = dataset.sync_source_reliability(ledger)
            second = dataset.sync_source_reliability(ledger)
            snapshot = ledger.snapshot("teacher-a::v1")
            self.assertEqual(first, {"observations_synced": 2, "rows_skipped": 2})
            self.assertEqual(second, first)
            self.assertEqual(snapshot["observations"], 2)
            self.assertAlmostEqual(snapshot["probability_correct"], 0.5)

    def test_reference_evaluation_only_passes_with_explicit_expected_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = TeacherDataset(Path(tmp) / "teacher.jsonl")
            row = dataset.ingest(
                prompt="Compute 6 times 7", answer="42",
                teacher_id="teacher-a", model_version="v1", source="test",
                task_id="multiply-6-7", metadata={"expected_answer": "42"},
            )
            evaluated = dataset.evaluate(row["id"])
            self.assertEqual(evaluated["validation"]["status"], "passed")
            self.assertNotEqual(evaluated["status"], "approved")
            promoted = dataset.promote(row["id"], validation=evaluated["validation"])
            self.assertEqual(promoted["status"], "approved")


if __name__ == "__main__":
    unittest.main()
