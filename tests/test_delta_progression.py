import tempfile
import unittest
from pathlib import Path

from src.delta_progression import DeltaProgressionLedger


class DeltaProgressionLedgerTests(unittest.TestCase):
    def test_promotes_only_after_repeated_success_across_distinct_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeltaProgressionLedger(Path(tmp) / "evidence.jsonl")
            for i, condition in enumerate(("condition-a", "condition-b", "condition-a")):
                ledger.record(
                    delta_id="delta-1",
                    base_fingerprint="base",
                    target_fingerprint="target",
                    condition_fingerprint=condition,
                    success=True,
                    evidence_id=f"evidence-{i}",
                    metrics={"exact_match": 1.0},
                )

            status = ledger.promotion_status("delta-1", min_successes=3, min_distinct_conditions=2)
            self.assertTrue(status["eligible"])
            self.assertEqual(status["successful_observations"], 3)
            self.assertEqual(status["distinct_success_conditions"], 2)

    def test_repeated_success_in_one_condition_does_not_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeltaProgressionLedger(Path(tmp) / "evidence.jsonl")
            for i in range(3):
                ledger.record(
                    delta_id="delta-1",
                    base_fingerprint="base",
                    target_fingerprint="target",
                    condition_fingerprint="same-condition",
                    success=True,
                    evidence_id=f"evidence-{i}",
                )
            status = ledger.promotion_status("delta-1", min_successes=3, min_distinct_conditions=2)
            self.assertFalse(status["eligible"])
            self.assertIn("insufficient_distinct_conditions", status["reasons"])

    def test_failure_evidence_blocks_promotion_at_failure_rate_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeltaProgressionLedger(Path(tmp) / "evidence.jsonl")
            for i, (condition, success) in enumerate((
                ("a", True), ("b", True), ("c", True), ("d", False),
            )):
                ledger.record(
                    delta_id="delta-1",
                    base_fingerprint="base",
                    target_fingerprint="target",
                    condition_fingerprint=condition,
                    success=success,
                    evidence_id=f"evidence-{i}",
                )
            status = ledger.promotion_status(
                "delta-1", min_successes=3, min_distinct_conditions=2, max_failure_rate=0.2
            )
            self.assertFalse(status["eligible"])
            self.assertIn("failure_rate_exceeds_limit", status["reasons"])

    def test_duplicate_evidence_id_is_idempotent_and_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeltaProgressionLedger(Path(tmp) / "evidence.jsonl")
            record = {
                "delta_id": "delta-1",
                "base_fingerprint": "base",
                "target_fingerprint": "target",
                "condition_fingerprint": "a",
                "success": True,
                "evidence_id": "same-id",
            }
            first = ledger.record(**record)
            repeated = ledger.record(**record)
            self.assertEqual(first, repeated)
            self.assertEqual(ledger.promotion_status("delta-1")["observation_count"], 1)
            with self.assertRaisesRegex(ValueError, "evidence_id"):
                ledger.record(**{**record, "success": False})

    def test_ledger_reloads_persisted_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.jsonl"
            ledger = DeltaProgressionLedger(path)
            ledger.record(
                delta_id="delta-2",
                base_fingerprint="base",
                target_fingerprint="target",
                condition_fingerprint="a",
                success=True,
                evidence_id="evidence-1",
            )
            reloaded = DeltaProgressionLedger(path)
            self.assertEqual(reloaded.promotion_status("delta-2")["successful_observations"], 1)

    def test_delta_id_cannot_mix_different_base_or_target_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DeltaProgressionLedger(Path(tmp) / "evidence.jsonl")
            ledger.record(
                delta_id="same-delta-id",
                base_fingerprint="base-a",
                target_fingerprint="target-a",
                condition_fingerprint="condition-a",
                success=True,
                evidence_id="evidence-a",
            )
            with self.assertRaisesRegex(ValueError, "delta_id.*fingerprint"):
                ledger.record(
                    delta_id="same-delta-id",
                    base_fingerprint="base-b",
                    target_fingerprint="target-b",
                    condition_fingerprint="condition-b",
                    success=True,
                    evidence_id="evidence-b",
                )

    def test_ledger_rejects_persisted_delta_id_fingerprint_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.jsonl"
            ledger = DeltaProgressionLedger(path)
            ledger.record(
                delta_id="same-delta-id",
                base_fingerprint="base-a",
                target_fingerprint="target-a",
                condition_fingerprint="condition-a",
                success=True,
                evidence_id="evidence-a",
            )
            with path.open("a", encoding="utf-8") as stream:
                stream.write(
                    '{"schema_version":1,"delta_id":"same-delta-id",'
                    '"base_fingerprint":"base-b","target_fingerprint":"target-b",'
                    '"condition_fingerprint":"condition-b","success":true,'
                    '"metrics":{},"evidence_id":"evidence-b","created_at_ns":1}\n'
                )
            with self.assertRaisesRegex(ValueError, "delta_id.*fingerprint"):
                DeltaProgressionLedger(path)


if __name__ == "__main__":
    unittest.main()
