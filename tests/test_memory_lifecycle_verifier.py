from __future__ import annotations

import unittest
from datetime import date

from src.foundations.memory.lifecycle_verifier import (
    detect_memory_conflicts,
    verify_memory_correction,
    verify_memory_freshness,
    verify_memory_identity,
)
from src.foundations.memory.workbench import MemoryWorkbench


class MemoryLifecycleVerifierTests(unittest.TestCase):
    def test_identity_verifier_requires_exact_id_and_payload(self):
        workbench = MemoryWorkbench()
        first = workbench.put({"topic": "deadline", "value": "2026-12-01"}, kind="FACT")
        second = workbench.put({"topic": "deadline", "value": "2026-12-01"}, kind="FACT")
        good = verify_memory_identity(workbench, first["id"], {"topic": "deadline", "value": "2026-12-01"})
        wrong_id = verify_memory_identity(workbench, "W99999999", {"topic": "deadline", "value": "2026-12-01"})
        wrong_payload = verify_memory_identity(workbench, second["id"], {"topic": "deadline", "value": "2026-12-02"})
        self.assertEqual(good["status"], "PASS")
        self.assertEqual(good["placement_id"], first["id"])
        self.assertEqual(wrong_id["status"], "FAIL")
        self.assertEqual(wrong_payload["status"], "FAIL")
        self.assertEqual(workbench.list_placements()[1]["id"], second["id"])

    def test_freshness_verifier_marks_expired_records_stale_without_mutating_them(self):
        workbench = MemoryWorkbench()
        record = workbench.put(
            {"topic": "release status", "value": "planned"}, kind="FACT",
            reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
            source={"kind": "official_notice", "valid_until": "2026-11-01"},
        )
        result = verify_memory_freshness(record, as_of=date(2026, 11, 15))
        self.assertEqual(result["status"], "STALE")
        self.assertFalse(result["usable_as_current"])
        self.assertEqual(workbench.read(record["id"])["verification"], "CONFIRMED")

    def test_freshness_verifier_does_not_invent_expiry_when_none_is_recorded(self):
        workbench = MemoryWorkbench()
        record = workbench.put("stable note", kind="FACT", verification="CONFIRMED")
        result = verify_memory_freshness(record, as_of=date(2026, 11, 15))
        self.assertEqual(result["status"], "UNKNOWN")
        self.assertFalse(result["usable_as_current"])

    def test_conflict_verifier_does_not_choose_between_contradictory_facts(self):
        workbench = MemoryWorkbench()
        workbench.put({"topic": "owner", "value": "team-a"}, kind="FACT",
                      reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
                      source={"kind": "source", "id": "a"})
        workbench.put({"topic": "owner", "value": "team-b"}, kind="FACT",
                      reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
                      source={"kind": "source", "id": "b"})
        result = detect_memory_conflicts(workbench, topic="owner")
        self.assertEqual(result["status"], "CONFLICT")
        self.assertEqual(len(result["candidate_ids"]), 2)
        self.assertIsNone(result["selected_id"])

    def test_conflict_verifier_ignores_hypotheses_and_unverified_candidates(self):
        workbench = MemoryWorkbench()
        workbench.put({"topic": "owner", "value": "team-a"}, kind="FACT",
                      reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED")
        workbench.put({"topic": "owner", "value": "team-b"}, kind="FACT",
                      reality="HYPOTHETICAL", interpretation="PREDICTED", verification="UNVERIFIED")
        result = detect_memory_conflicts(workbench, topic="owner")
        self.assertEqual(result["status"], "NO_CONFLICT")
        self.assertEqual(len(result["candidate_ids"]), 1)

    def test_correction_verifier_requires_refuted_old_fact_and_independent_supported_replacement(self):
        workbench = MemoryWorkbench()
        old = workbench.put({"topic": "deadline", "value": "2026-11-20"}, kind="FACT",
                            reality="FACT", interpretation="ORIGINAL", verification="REFUTED",
                            source={"kind": "official", "id": "notice-old"})
        new = workbench.put({"topic": "deadline", "value": "2026-12-01"}, kind="FACT",
                            reality="FACT", interpretation="ORIGINAL", verification="SUPPORTED",
                            source={"kind": "official", "id": "notice-new"})
        result = verify_memory_correction(workbench, old["id"], new["id"])
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["independent_sources"])

    def test_correction_verifier_rejects_same_source_or_unverified_replacement(self):
        workbench = MemoryWorkbench()
        old = workbench.put({"topic": "deadline", "value": "old"}, kind="FACT",
                            reality="FACT", interpretation="ORIGINAL", verification="REFUTED",
                            source={"kind": "official", "id": "same"})
        new = workbench.put({"topic": "deadline", "value": "new"}, kind="FACT",
                            reality="FACT", interpretation="ORIGINAL", verification="UNVERIFIED",
                            source={"kind": "official", "id": "same"})
        result = verify_memory_correction(workbench, old["id"], new["id"])
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["independent_sources"])


if __name__ == "__main__":
    unittest.main()
