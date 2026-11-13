from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.foundations.execution.trace_store import VerifiedToolTraceStore
from src.foundations.learning.demo_snapshots import DemoSnapshotStore
from src.foundations.learning.semantic_evidence import (
    judge_claim_evidence,
    make_semantic_sft_record,
    validate_semantic_frame,
    write_semantic_splits,
)


class SemanticEvidenceTests(unittest.TestCase):
    def frame(self):
        return {
            "goal": "Compare the two proposed approaches",
            "intents": ["compare"],
            "constraints": ["preserve compatibility"],
            "assumptions": [],
            "ambiguities": ["target hardware is unspecified"],
            "unknowns": ["actual accelerator availability"],
            "response_plan": ["compare measured behavior", "state remaining uncertainty"],
        }

    def evidence(self, source_id, group, relation="support", published="2026-11-01"):
        return {"source_id": source_id, "independence_group": group, "relation": relation,
                "source_type": "primary", "published_on": published, "basis": "measured result"}

    def test_semantic_frame_is_strict_and_preserves_unknowns(self):
        normalized = validate_semantic_frame(self.frame())
        self.assertEqual(normalized["unknowns"], ["actual accelerator availability"])
        record = make_semantic_sft_record(prompt="Compare A and B", frame=normalized)
        self.assertEqual(record["task_family"], "semantic_frame")
        self.assertEqual(json.loads(record["completion"])["ambiguities"], normalized["ambiguities"])

    def test_semantic_dataset_writer_separates_targets_and_rejects_split_leakage(self):
        records = []
        for split in ("train", "valid", "test"):
            records.append(make_semantic_sft_record(
                prompt=f"Interpret request {split}", frame=self.frame(),
                problem_id=f"problem-{split}", template_family=f"template-{split}",
                source="dc-m-authored", source_url="https://example.invalid/dc-m-authored",
                license_id="CC0-1.0", content_sha256=("a" if split == "train" else "b" if split == "valid" else "c") * 64,
                split=split,
            ))
        with tempfile.TemporaryDirectory() as directory:
            result = write_semantic_splits(records, directory)
            train_rows = [json.loads(line) for line in (Path(directory) / "train.jsonl").read_text().splitlines()]
            eval_rows = [json.loads(line) for line in (Path(directory) / "train.eval.jsonl").read_text().splitlines()]
            self.assertEqual(result["counts"], {"train": 1, "valid": 1, "test": 1})
            self.assertNotIn("target_frame", train_rows[0])
            self.assertIn("target_frame", eval_rows[0])
        leaked = [dict(row) for row in records]
        leaked[1]["problem_id"] = leaked[0]["problem_id"]
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "problem_id.*split"):
            write_semantic_splits(leaked, directory)

    def test_evidence_requires_independent_groups_not_duplicate_urls(self):
        result = judge_claim_evidence(
            claim_id="c1", claim="The measured route is faster",
            evidence=[self.evidence("s1", "same-publisher"), self.evidence("s2", "same-publisher")],
            checked_on=date(2026, 11, 13),
        )
        self.assertEqual(result["judgement"], "insufficient")
        self.assertFalse(result["tone_used_as_evidence"])

    def test_two_independent_supporting_sources_support_a_claim(self):
        result = judge_claim_evidence(
            claim_id="c1", claim="A measured claim",
            evidence=[self.evidence("s1", "publisher-a"), self.evidence("s2", "publisher-b")],
            checked_on=date(2026, 11, 13),
        )
        self.assertEqual(result["judgement"], "supported")
        self.assertEqual(result["supporting_independence_groups"], ["publisher-a", "publisher-b"])

    def test_conflicting_and_stale_evidence_are_not_forced_into_true_false(self):
        conflict = judge_claim_evidence(
            claim_id="c2", claim="A disputed claim",
            evidence=[self.evidence("s1", "publisher-a"), self.evidence("s2", "publisher-b", "refute")],
            checked_on=date(2026, 11, 13),
        )
        stale = judge_claim_evidence(
            claim_id="c3", claim="A current claim",
            evidence=[self.evidence("s1", "publisher-a", published="2020-01-01"),
                      self.evidence("s2", "publisher-b", published="2020-02-01")],
            checked_on=date(2026, 11, 13), time_sensitive=True, max_age_days=30,
        )
        self.assertEqual(conflict["judgement"], "conflicting")
        self.assertEqual(stale["judgement"], "time_sensitive")
        self.assertTrue(conflict["requires_human_review"])
        self.assertTrue(stale["requires_human_review"])

    def test_evidence_rejects_future_and_malformed_sources(self):
        with self.assertRaisesRegex(ValueError, "future"):
            judge_claim_evidence(claim_id="x", claim="x",
                                 evidence=[self.evidence("s", "g", published="2027-01-01")],
                                 checked_on=date(2026, 11, 13))
        with self.assertRaisesRegex(ValueError, "fields"):
            judge_claim_evidence(claim_id="x", claim="x", evidence=[{"source_id": "x"}],
                                 checked_on=date(2026, 11, 13))


class DemoSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.trace_store = VerifiedToolTraceStore(root / "traces.jsonl")
        self.snapshot_store = DemoSnapshotStore(root / "snapshots.jsonl")

    def record(self, *, verified=True, trace_id="trace-1"):
        return self.trace_store.record(
            request="Inspect runtime state", proposal={
                "schema_version": 1, "proposal_id": trace_id, "action": "state.inspect",
                "arguments": {}, "justification": "Inspect before action", "evidence": ["request"],
            },
            host_decision={"status": "accepted", "executed": True, "result": {"status": "ok", "state_delta": {"x": 1}}},
            verification={"status": "PASS" if verified else "UNVERIFIED", "verifier": "test",
                          "evidence": ["observed state matches expected"] if verified else []},
        )

    def test_only_verified_executed_trace_can_be_captured(self):
        row = self.record(verified=False)
        with self.assertRaisesRegex(PermissionError, "only accepted"):
            self.snapshot_store.capture_from_trace(self.trace_store, row["trace_id"])

    def test_snapshot_capture_is_event_based_and_content_deduplicated(self):
        first = self.record(trace_id="trace-1")
        captured = self.snapshot_store.capture_from_trace(self.trace_store, first["trace_id"])
        second = self.record(trace_id="trace-2")
        dedup = self.snapshot_store.capture_from_trace(self.trace_store, second["trace_id"])
        self.assertEqual(captured["status"], "captured")
        self.assertEqual(dedup["status"], "deduplicated")
        self.assertEqual(len(self.snapshot_store.iter_snapshots()), 1)
        self.assertEqual(self.snapshot_store.iter_snapshots()[0]["state_delta"], {"x": 1})

    def test_reward_penalizes_redundancy_storage_and_negative_quality(self):
        good = self.snapshot_store.utility_reward(quality_delta=0.8, snapshot_count=3, target_count=2,
                                                  redundancy=0.2, storage_cost=0.1)
        bad = self.snapshot_store.utility_reward(quality_delta=-0.2, snapshot_count=3, target_count=2,
                                                  redundancy=0.2, storage_cost=0.1)
        self.assertGreater(good, 0)
        self.assertLess(bad, 0)

    def test_retention_requires_three_independent_successful_holdout_windows(self):
        windows = [{"window_id": f"w{i}", "dataset_id": f"d{i}", "sample_count": 20,
                    "success_rate": 0.96, "reproduction_rate": 0.92, "regression_rate": 0.02}
                   for i in range(3)]
        report = self.snapshot_store.evaluate_retention(windows)
        self.assertTrue(report["stable"])
        windows[2]["regression_rate"] = 0.2
        self.assertFalse(self.snapshot_store.evaluate_retention(windows)["stable"])

    def test_consolidation_rejects_forged_stable_boolean_without_window_evidence(self):
        row = self.record()
        self.snapshot_store.capture_from_trace(self.trace_store, row["trace_id"])
        snapshot_id = self.snapshot_store.iter_snapshots()[0]["snapshot_id"]
        path = Path(self.tmp.name) / "forged.json"
        manifest = self.snapshot_store.write_consolidation_manifest(
            path, retention_reports={snapshot_id: {"stable": True}},
            utility_scores={snapshot_id: 1.0}, max_keep=1,
        )
        self.assertEqual(manifest["kept"], [])

    def test_retention_rejects_reused_holdout_lineage(self):
        windows = [{"window_id": "w1", "dataset_id": "same", "sample_count": 20,
                    "success_rate": 1.0, "reproduction_rate": 1.0, "regression_rate": 0.0},
                   {"window_id": "w2", "dataset_id": "same", "sample_count": 20,
                    "success_rate": 1.0, "reproduction_rate": 1.0, "regression_rate": 0.0}]
        with self.assertRaisesRegex(ValueError, "independent"):
            self.snapshot_store.evaluate_retention(windows)

    def test_consolidation_manifest_keeps_only_stable_high_utility_snapshots(self):
        row = self.record()
        self.snapshot_store.capture_from_trace(self.trace_store, row["trace_id"])
        snapshot_id = self.snapshot_store.iter_snapshots()[0]["snapshot_id"]
        path = Path(self.tmp.name) / "retention.json"
        windows = [{"window_id": f"w{i}", "dataset_id": f"d{i}", "sample_count": 20,
                    "success_rate": 0.96, "reproduction_rate": 0.92, "regression_rate": 0.02}
                   for i in range(3)]
        report = self.snapshot_store.evaluate_retention(windows)
        manifest = self.snapshot_store.write_consolidation_manifest(
            path, retention_reports={snapshot_id: report},
            utility_scores={snapshot_id: 0.75}, max_keep=1,
        )
        self.assertEqual(manifest["kept"][0]["snapshot_id"], snapshot_id)
        self.assertFalse(manifest["source_snapshots_deleted"])
        self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
