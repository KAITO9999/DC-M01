from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.foundations.memory.store import MemoryStore
from src.foundations.memory.workbench import MemoryWorkbench, WorkspaceEconomics


class MemoryWorkbenchTests(unittest.TestCase):
    def test_default_dynamic_placement_separates_reality_and_interpretation(self):
        workbench = MemoryWorkbench()
        original = workbench.put(
            {"temperature_c": 25.0}, kind="OBSERVATION",
            reality="FACT", interpretation="ORIGINAL",
            verification="CONFIRMED", source={"kind": "sensor", "id": "s1"},
        )
        prediction = workbench.put(
            {"temperature_c": 27.0}, kind="FORECAST",
            reality="HYPOTHETICAL", interpretation="PREDICTED",
            confidence=0.62,
        )
        self.assertEqual(original["address"]["desk"], "DYNAMIC")
        self.assertEqual(original["reality"], "FACT")
        self.assertEqual(original["interpretation"], "ORIGINAL")
        self.assertEqual(prediction["reality"], "HYPOTHETICAL")
        self.assertEqual(prediction["interpretation"], "PREDICTED")
        self.assertEqual(prediction["payload"]["temperature_c"], 27.0)
        self.assertNotEqual(original["id"], prediction["id"])

    def test_placement_is_language_independent_and_links_are_typed(self):
        workbench = MemoryWorkbench()
        source = workbench.put({"op": 4, "value": 12}, kind="NUMERIC_STATE",
                               reality="FACT", interpretation="ORIGINAL",
                               verification="CONFIRMED")
        target = workbench.put([1, 2, 3], kind="VECTOR",
                               reality="INTENT", interpretation="ORIGINAL",
                               links=[{"relation": "derived_from", "target": source["id"]}])
        self.assertEqual(target["links"][0]["target"], source["id"])
        self.assertEqual(target["address"]["bucket"], "VECTOR")
        with self.assertRaises(ValueError):
            workbench.put({"x": float("nan")}, kind="STATE")

    def test_stage_pipeline_and_checklist_require_ordered_completion(self):
        workbench = MemoryWorkbench()
        task = workbench.create_task(
            "verify state transition",
            steps=[
                {"action": {"op": "read", "target": "state"}, "success_criteria": {"equal": True}},
                {"action": {"op": "write", "target": "state"}, "success_criteria": {"changed": True}},
            ],
        )
        with self.assertRaises(ValueError):
            workbench.complete_stage(task["id"], "CLASSIFY")
        workbench.complete_stage(task["id"], "INGEST")
        workbench.complete_stage(task["id"], "CLASSIFY")
        checklist_id = task["checklist"]["items"][0]
        workbench.update_checklist_item(checklist_id, "ACTIVE")
        updated = workbench.update_checklist_item(
            checklist_id, "COMPLETED", evidence={"test_id": "t1", "passed": True}
        )
        self.assertEqual(updated["payload"]["status"], "COMPLETED")
        self.assertEqual(updated["payload"]["evidence"]["test_id"], "t1")
        self.assertEqual(workbench.read(task["id"])["payload"]["stages"][1]["status"], "COMPLETED")

    def test_invalid_task_does_not_leave_partial_checklist_placements(self):
        workbench = MemoryWorkbench()
        before = workbench.list_placements()
        with self.assertRaises(ValueError):
            workbench.create_task("invalid", steps=[
                {"action": {"op": "ok"}, "success_criteria": {"ok": True}},
                {"action": {"op": "bad"}, "success_criteria": {"ok": True}, "stage": "UNKNOWN"},
            ])
        self.assertEqual(workbench.list_placements(), before)

    def test_dynamic_record_with_transient_links_cannot_be_promoted(self):
        workbench = MemoryWorkbench()
        target = workbench.put("temporary", kind="SCRATCH")
        source = workbench.put("derived", kind="KNOWLEDGE", reusable=True,
                               links=[{"relation": "derived_from", "target": target["id"]}])
        workbench.update_verification(source["id"], "CONFIRMED", expected_sha256=workbench.fingerprint(source["id"]), evidence={"kind": "deterministic_check", "check": "unit_test_fixture"})
        workbench.mark_reused(source["id"])
        workbench.mark_reused(source["id"])
        with self.assertRaises(PermissionError):
            workbench.move(source["id"], "STATIC")

    def test_task_stages_preserve_the_canonical_order(self):
        workbench = MemoryWorkbench()
        with self.assertRaises(ValueError):
            workbench.create_task("reordered", stages=["EXECUTE", "INGEST"])

    def test_static_memory_cannot_reference_turn_scoped_dynamic_items(self):
        workbench = MemoryWorkbench()
        dynamic = workbench.put("turn", kind="FACT", reality="FACT", interpretation="ORIGINAL")
        workbench.put("reference", kind="REFERENCE", desk="STATIC",
                      reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
                      links=[{"relation": "cites", "target": dynamic["id"]}])
        with self.assertRaises(RuntimeError):
            workbench.clear_dynamic()

    def test_stage_cannot_complete_until_its_checklist_items_have_evidence(self):
        workbench = MemoryWorkbench()
        task = workbench.create_task("proof", steps=[
            {"action": {"op": "verify"}, "success_criteria": {"ok": True}, "stage": "EXECUTE"},
        ])
        workbench.complete_stage(task["id"], "INGEST")
        workbench.complete_stage(task["id"], "CLASSIFY")
        workbench.complete_stage(task["id"], "DECOMPOSE")
        with self.assertRaises(ValueError):
            workbench.complete_stage(task["id"], "EXECUTE")
        item_id = task["checklist"]["items"][0]
        workbench.update_checklist_item(item_id, "COMPLETED", evidence={"test": "passed"})
        workbench.complete_stage(task["id"], "EXECUTE")
        self.assertEqual(workbench.read(task["id"])["payload"]["checklist"]["status"], "COMPLETED")

    def test_completed_checklist_item_requires_evidence(self):
        workbench = MemoryWorkbench()
        task = workbench.create_task("evidence", steps=[
            {"action": {"op": "verify"}, "success_criteria": {"ok": True}},
        ])
        with self.assertRaises(ValueError):
            workbench.update_checklist_item(task["checklist"]["items"][0], "COMPLETED")

    def test_skipped_stage_requires_reason_and_evidence_and_unblocks_next_stage(self):
        workbench = MemoryWorkbench()
        task = workbench.create_task("single step")
        workbench.complete_stage(task["id"], "INGEST")
        workbench.complete_stage(task["id"], "CLASSIFY")
        with self.assertRaises(ValueError):
            workbench.skip_stage(task["id"], "DECOMPOSE", reason="", evidence={"simple": True})
        skipped = workbench.skip_stage(task["id"], "DECOMPOSE",
                                       reason="single step", evidence={"simple": True})
        self.assertEqual(skipped["stages"][2]["status"], "SKIPPED")
        workbench.complete_stage(task["id"], "EXECUTE", evidence={"generated": True})

    def test_dynamic_desk_has_no_storage_penalty_inside_host_budget(self):
        workbench = MemoryWorkbench(dynamic_budget_bytes=4096)
        workbench.put("temporary", kind="SCRATCH")
        costs = workbench.desk_costs()
        self.assertEqual(costs["dynamic_storage_cost"], 0.0)
        self.assertEqual(costs["static_occupancy"], 0.0)

    def test_dynamic_desk_fails_at_hard_host_cap_without_silent_truncation(self):
        workbench = MemoryWorkbench(dynamic_budget_bytes=128)
        with self.assertRaises(MemoryError):
            workbench.put("x" * 2048, kind="SCRATCH")
        self.assertEqual(workbench.list_placements(), [])

    def test_static_desk_cost_increases_and_reward_decays_with_occupancy(self):
        workbench = MemoryWorkbench(static_budget_bytes=1200)
        workbench.put("x" * 160, kind="REFERENCE", desk="STATIC",
                      reality="FACT", interpretation="ORIGINAL",
                      verification="CONFIRMED")
        low = workbench.desk_costs()
        workbench.put("y" * 620, kind="REFERENCE", desk="STATIC",
                      reality="FACT", interpretation="ORIGINAL",
                      verification="CONFIRMED")
        high = workbench.desk_costs()
        self.assertGreater(high["static_storage_cost"], low["static_storage_cost"])
        self.assertLess(high["static_reward_multiplier"], low["static_reward_multiplier"])

    def test_unverified_dynamic_record_cannot_be_promoted(self):
        workbench = MemoryWorkbench()
        record = workbench.put("speculative", kind="KNOWLEDGE", reusable=True)
        result = workbench.promotion_candidate(record["id"])
        self.assertFalse(result["eligible"])
        workbench.update_verification(record["id"], "CONFIRMED", expected_sha256=workbench.fingerprint(record["id"]), evidence={"kind": "deterministic_check", "check": "unit_test_fixture"})
        workbench.mark_reused(record["id"])
        workbench.mark_reused(record["id"])
        result = workbench.promotion_candidate(record["id"])
        self.assertTrue(result["eligible"])
        promoted = workbench.move(record["id"], "STATIC")
        self.assertEqual(promoted["address"]["desk"], "STATIC")

    def test_static_memory_persists_without_persisting_dynamic_scratch(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory")
            first = MemoryWorkbench(store=store)
            persistent = first.put("validated", kind="KNOWLEDGE", desk="STATIC",
                                   reality="FACT", interpretation="ORIGINAL",
                                   verification="CONFIRMED")
            first.put("temporary", kind="SCRATCH")
            first.save_static()
            restored = MemoryWorkbench(store=store)
            self.assertEqual(restored.read(persistent["id"])["payload"], "validated")
            self.assertEqual(restored.list_placements(desk="DYNAMIC"), [])

    def test_mark_reused_persists_static_metadata_and_history(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory")
            workbench = MemoryWorkbench(store=store)
            record = workbench.put(
                "validated reusable knowledge", kind="KNOWLEDGE", desk="STATIC",
                reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
            )
            workbench.save_static()
            workbench.mark_reused(record["id"])

            restored = MemoryWorkbench(store=store)
            self.assertEqual(restored.read(record["id"])["reuse_count"], 1)
            events = restored.history(placement_id=record["id"], limit=10)
            self.assertEqual(events[-1]["operation"], "mark_reused")

    def test_resource_reward_penalizes_consumption_without_progress(self):
        idle = WorkspaceEconomics.score(
            usefulness=0.9, work_product_units=10, resource_units=5,
            progress_units=0, state_changes=0, elapsed_seconds=8,
        )
        useful = WorkspaceEconomics.score(
            usefulness=0.9, work_product_units=10, resource_units=5,
            progress_units=4, state_changes=2, elapsed_seconds=8,
        )
        self.assertLess(idle["reward"], useful["reward"])
        self.assertGreater(idle["idle_cost"], 0)
        self.assertEqual(useful["idle_cost"], 0.0)

    def test_faster_lower_resource_completion_gets_higher_efficiency_reward(self):
        fast = WorkspaceEconomics.score(
            usefulness=0.8, work_product_units=20, resource_units=1,
            progress_units=8, state_changes=2, elapsed_seconds=1,
        )
        slow = WorkspaceEconomics.score(
            usefulness=0.8, work_product_units=20, resource_units=5,
            progress_units=8, state_changes=2, elapsed_seconds=20,
        )
        self.assertGreater(fast["efficiency_reward"], slow["efficiency_reward"])
        self.assertGreater(fast["reward"], slow["reward"])

    def test_static_occupancy_reduces_reward_and_adds_storage_cost(self):
        low = WorkspaceEconomics.score(
            usefulness=1.0, work_product_units=20, resource_units=1,
            progress_units=5, state_changes=1, elapsed_seconds=1,
            static_occupancy=0.1,
        )
        high = WorkspaceEconomics.score(
            usefulness=1.0, work_product_units=20, resource_units=1,
            progress_units=5, state_changes=1, elapsed_seconds=1,
            static_occupancy=0.8,
        )
        self.assertLess(high["reward"], low["reward"])
        self.assertGreater(high["static_storage_cost"], low["static_storage_cost"])
        self.assertLess(high["static_reward_multiplier"], low["static_reward_multiplier"])

    def test_model_context_exposes_event_local_reward_semantics_and_task_state(self):
        workbench = MemoryWorkbench()
        task = workbench.create_task("test task", steps=[{
            "title": "first", "action": {"op": "check"},
            "success_criteria": {"verified": True}, "stage": "EXECUTE",
        }])
        context = workbench.model_context()
        self.assertGreater(context["drives"]["completion_drive"], 0.0)
        self.assertTrue(context["drive_semantics"]["reward_is_event_local_not_a_cumulative_balance"])
        self.assertTrue(context["drive_semantics"]["previous_reward_never_reduces_future_costs"])
        self.assertTrue(context["drive_semantics"]["static_storage_cost_is_always_a_cost"])
        self.assertTrue(context["policy"]["unverified_prediction_is_not_actionable"])
        self.assertEqual(context["current_task"]["id"], task["id"])

    def test_scoring_has_no_reward_balance_input_or_cost_privilege(self):
        workbench = MemoryWorkbench()
        base = workbench.score_activity(
            usefulness=0.0, work_product_units=0, resource_units=4,
            progress_units=0, state_changes=0, elapsed_seconds=2,
        )
        repeated = workbench.score_activity(
            usefulness=0.0, work_product_units=0, resource_units=4,
            progress_units=0, state_changes=0, elapsed_seconds=2,
        )
        self.assertEqual(base["reward"], 0.0)
        self.assertEqual(base["cost"], repeated["cost"])
        self.assertEqual(base["resource_cost"], repeated["resource_cost"])
        self.assertEqual(base["idle_cost"], repeated["idle_cost"])
        self.assertFalse(base["reward_accumulated"])
        self.assertFalse(base["reward_offsets_future_costs"])
        with self.assertRaises(TypeError):
            WorkspaceEconomics.score(
                usefulness=0.0, work_product_units=0, resource_units=4,
                progress_units=0, state_changes=0, elapsed_seconds=2,
                earned_reward_balance=100.0,
            )

    def test_score_activity_accepts_credit_only_from_a_host_ledger(self):
        from src.foundations.learning.economy import LearningRewardLedger
        with tempfile.TemporaryDirectory() as directory:
            ledger = LearningRewardLedger(Path(directory) / "ledger.json")
            ledger.record_task("verified", 4.0, correct=True)
            workbench = MemoryWorkbench()
            with self.assertRaisesRegex(TypeError, "host reward ledger"):
                workbench.score_activity(
                    usefulness=0.0, work_product_units=0, resource_units=0,
                    progress_units=0, state_changes=0, elapsed_seconds=0,
                    verified_earned_credit=400.0,
                )
            scored = workbench.score_activity(
                usefulness=0.0, work_product_units=0, resource_units=0,
                progress_units=0, state_changes=0, elapsed_seconds=0,
                non_resource_penalty=2.0, reward_ledger=ledger,
            )
            self.assertEqual(scored["verified_earned_credit"], 4.0)
            self.assertEqual(scored["penalty_relief"], 0.04)

    def test_earned_credit_reduces_only_bounded_non_resource_penalty(self):
        no_credit = WorkspaceEconomics.score(
            usefulness=0.0, work_product_units=0, resource_units=4,
            progress_units=0, state_changes=0, elapsed_seconds=5,
            non_resource_penalty=3.0, verified_earned_credit=0.0,
        )
        credited = WorkspaceEconomics.score(
            usefulness=0.0, work_product_units=0, resource_units=4,
            progress_units=0, state_changes=0, elapsed_seconds=5,
            non_resource_penalty=3.0, verified_earned_credit=1000.0,
        )
        self.assertGreater(credited["penalty_relief"], 0.0)
        self.assertLessEqual(credited["penalty_relief"], 0.6)
        self.assertEqual(credited["resource_cost"], no_credit["resource_cost"])
        self.assertEqual(credited["idle_cost"], no_credit["idle_cost"])
        self.assertEqual(credited["static_storage_cost"], no_credit["static_storage_cost"])
        self.assertEqual(credited["non_resource_penalty_cost"], 2.4)
        self.assertFalse(credited["reward_offsets_resource_costs"])

    def test_earned_credit_cannot_reduce_resource_cost_or_future_cost(self):
        base = WorkspaceEconomics.score(
            usefulness=0.0, work_product_units=0, resource_units=40,
            progress_units=0, state_changes=0, elapsed_seconds=10,
            verified_earned_credit=100000.0,
        )
        self.assertEqual(base["resource_cost"], 1.0)
        self.assertEqual(base["penalty_relief"], 0.0)
        self.assertEqual(base["resource_cost"], base["cost_breakdown"]["resource"])

    def test_penalty_relief_rejects_invalid_credit_and_penalty(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                WorkspaceEconomics.score(
                    usefulness=0.0, work_product_units=0, resource_units=0,
                    progress_units=0, state_changes=0, elapsed_seconds=0,
                    verified_earned_credit=value,
                )
            with self.assertRaises(ValueError):
                WorkspaceEconomics.score(
                    usefulness=0.0, work_product_units=0, resource_units=0,
                    progress_units=0, state_changes=0, elapsed_seconds=0,
                    non_resource_penalty=value,
                )

    def test_curiosity_and_skepticism_are_derived_from_typed_unverified_placements(self):
        workbench = MemoryWorkbench()
        workbench.put(
            "possible explanation", kind="HYPOTHESIS",
            reality="HYPOTHETICAL", interpretation="PREDICTED",
            verification="UNVERIFIED",
        )
        signals = workbench.drive_signals()
        self.assertEqual(signals["completion_drive"], 0.0)
        self.assertGreater(signals["curiosity_drive"], 0.0)
        self.assertGreater(signals["skepticism_drive"], 0.0)

        record_id = workbench.list_placements(desk="DYNAMIC")[0]["id"]
        workbench.update_verification(
            record_id, "CONFIRMED", expected_sha256=workbench.fingerprint(record_id),
            evidence={"kind": "deterministic_check", "check": "unit_test_fixture"},
        )
        # The active task remains the source of completion drive, but uncertainty drives fall.
        checked = workbench.drive_signals()
        self.assertEqual(checked["curiosity_drive"], 0.0)
        self.assertEqual(checked["skepticism_drive"], 0.0)

    def test_positive_reward_is_separate_from_resource_and_idle_cost(self):
        result = WorkspaceEconomics.score(
            usefulness=1.0, work_product_units=24, resource_units=4,
            progress_units=0, state_changes=0, elapsed_seconds=2,
            static_occupancy=0.5,
        )
        self.assertGreater(result["reward"], 0.0)
        self.assertGreater(result["cost"], 0.0)
        self.assertEqual(result["idle_cost"], min(1.0, 4 * 0.08 + 2 * 0.01))
        self.assertEqual(result["net_score"], round(result["reward"] - result["cost"], 4))

    def test_model_context_is_structured_and_does_not_duplicate_source_text(self):
        workbench = MemoryWorkbench()
        source = workbench.put(
            {"text": "long user text", "turn_id": 1}, kind="USER_INPUT",
            reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
        )
        workbench.put(
            {"text": "long user text", "source_input": source["id"]},
            kind="REQUEST_INTENT", reality="INTENT", interpretation="ORIGINAL",
            verification="SUPPORTED", links=[{"relation": "declared_by", "target": source["id"]}],
        )
        task = workbench.create_task("model plan", steps=[
            {"action": {"op": "compose"}, "success_criteria": {"ready": True}},
        ])
        context = workbench.model_context()
        self.assertIn("FACT", context["axes"]["reality"])
        self.assertEqual(context["current_task"]["id"], task["id"])
        source_context = next(row for row in context["current_turn"] if row["kind"] == "USER_INPUT")
        self.assertNotIn("text", source_context["payload"])
        self.assertEqual(source_context["payload"]["text_location"], "current_prompt")

    def test_model_proposals_are_unverified_non_executable_and_survive_turn_reset(self):
        workbench = MemoryWorkbench()
        task = workbench.create_task("plan", steps=[])
        result = workbench.add_model_proposals(
            interpretation="The user likely wants a staged implementation.",
            checklist=[{
                "title": "inspect integration boundary",
                "action": {"op": "inspect", "target": "provider"},
                "success_criteria": {"tests_pass": True},
                "stage": "EXECUTE",
            }],
            source_task_id=task["id"],
        )
        self.assertEqual(result["executed_actions"], 0)
        predicted = result["interpretation"]
        item = result["checklist"][0]
        self.assertEqual((predicted["reality"], predicted["interpretation"]),
                         ("HYPOTHETICAL", "PREDICTED"))
        self.assertFalse(predicted["payload"]["actionable"])
        self.assertEqual(item["payload"]["execution_state"], "NOT_EXECUTED")
        self.assertEqual(item["payload"]["review_status"], "PENDING_REVIEW")
        workbench.clear_dynamic()
        context = workbench.model_context()
        self.assertEqual(len(context["model_proposals"]), 2)
        reviewed = workbench.review_model_proposal(
            item["id"], "ACCEPTED", evidence={"reviewer": "host", "decision": "plan_only"}
        )
        self.assertEqual(reviewed["payload"]["execution_state"], "NOT_EXECUTED")
        workbench.clear_dynamic()
        self.assertEqual(len(workbench.model_context()["model_proposals"]), 1)

    def test_model_proposal_schema_and_pending_limit_are_enforced(self):
        workbench = MemoryWorkbench()
        with self.assertRaises(ValueError):
            workbench.add_model_proposals(checklist=[{"title": "bad", "action": "shell", "success_criteria": {}}])
        workbench.add_model_proposals(checklist=[{
            "action": {"op": "step"}, "success_criteria": {"done": True},
        }] * 8)
        with self.assertRaises(MemoryError):
            workbench.add_model_proposals(checklist=[{
                "action": {"op": "another"}, "success_criteria": {"done": True},
            }])

    def test_reward_is_optional_and_does_not_gate_memory_operations(self):
        workbench = MemoryWorkbench()
        item = workbench.put({"value": 1}, kind="STATE")
        self.assertEqual(workbench.read(item["id"])["payload"], {"value": 1})


    def test_execution_exclusivity_drives_positive_reward_towards_zero(self):
        base = {
            "usefulness": 1.0,
            "work_product_units": 32,
            "resource_units": 0.1,
            "progress_units": 1.0,
            "state_changes": 1,
            "elapsed_seconds": 0.1,
        }
        unrestricted = WorkspaceEconomics.score(**base, execution_occupancy=0.0)
        crowded = WorkspaceEconomics.score(**base, execution_occupancy=0.9)
        exclusive = WorkspaceEconomics.score(**base, execution_occupancy=1.0)
        self.assertLess(crowded["reward"], unrestricted["reward"])
        self.assertAlmostEqual(crowded["reward"], unrestricted["reward"] * 0.01, places=4)
        self.assertEqual(exclusive["reward"], 0.0)
        self.assertEqual(exclusive["execution_exclusivity_multiplier"], 0.0)
        self.assertEqual(exclusive["resource_cost"], unrestricted["resource_cost"])

    def test_execution_occupancy_rejects_out_of_range_values(self):
        with self.assertRaises(ValueError):
            WorkspaceEconomics.score(usefulness=0.5, work_product_units=1, resource_units=1,
                                     progress_units=0, state_changes=0, elapsed_seconds=1,
                                     execution_occupancy=1.01)


    def test_edit_requires_current_fingerprint_and_invalidates_prior_verification(self):
        workbench = MemoryWorkbench()
        first = workbench.put(
            {"value": "old"}, kind="FACT", reality="FACT", interpretation="ORIGINAL",
            verification="CONFIRMED", source={"kind": "sensor", "id": "s1"},
            confidence=0.99, reusable=True,
        )
        duplicate = workbench.put(
            {"value": "old"}, kind="FACT", reality="FACT", interpretation="ORIGINAL",
            verification="CONFIRMED", source={"kind": "sensor", "id": "s2"},
        )
        old_fingerprint = workbench.fingerprint(first["id"])

        edited = workbench.edit(
            first["id"], {"value": "corrected"},
            source={"kind": "user_correction", "id": "correction-1"},
            expected_sha256=old_fingerprint,
        )

        self.assertEqual(edited["id"], first["id"])
        self.assertEqual(edited["payload"], {"value": "corrected"})
        self.assertEqual(edited["source"]["kind"], "user_correction")
        self.assertEqual(edited["verification"], "UNVERIFIED")
        self.assertIsNone(edited["confidence"])
        self.assertFalse(edited["reusable"])
        self.assertNotEqual(workbench.fingerprint(first["id"]), old_fingerprint)
        self.assertEqual(workbench.read(duplicate["id"])["payload"], {"value": "old"})

        before = workbench.list_placements()
        with self.assertRaisesRegex(RuntimeError, "memory_conflict"):
            workbench.edit(
                first["id"], {"value": "stale overwrite"},
                source={"kind": "user_correction", "id": "correction-stale"},
                expected_sha256=old_fingerprint,
            )
        self.assertEqual(workbench.list_placements(), before)

    def test_forget_uses_exact_target_identity_and_rejects_stale_fingerprint(self):
        workbench = MemoryWorkbench()
        first = workbench.put({"value": "same"}, kind="FACT")
        second = workbench.put({"value": "same"}, kind="FACT")
        first_hash = workbench.fingerprint(first["id"])

        with self.assertRaisesRegex(RuntimeError, "memory_conflict"):
            workbench.forget(first["id"], expected_sha256="0" * 64)
        self.assertEqual(len(workbench.list_placements()), 2)

        result = workbench.forget(first["id"], expected_sha256=first_hash)
        self.assertTrue(result["forgotten"])
        self.assertEqual(result["placement_id"], first["id"])
        self.assertEqual([row["id"] for row in workbench.list_placements()], [second["id"]])
        with self.assertRaises(KeyError):
            workbench.read(first["id"])

    def test_forget_rejects_incoming_links_and_requires_static_opt_in(self):
        workbench = MemoryWorkbench()
        target = workbench.put("target", kind="FACT")
        workbench.put("dependent", kind="FACT", links=[
            {"relation": "derived_from", "target": target["id"]},
        ])
        with self.assertRaisesRegex(PermissionError, "referenced"):
            workbench.forget(target["id"], expected_sha256=workbench.fingerprint(target["id"]))

        static = workbench.put(
            "persistent", kind="REFERENCE", desk="STATIC", reality="FACT",
            interpretation="ORIGINAL", verification="CONFIRMED",
        )
        with self.assertRaises(PermissionError):
            workbench.forget(static["id"], expected_sha256=workbench.fingerprint(static["id"]))
        forgotten = workbench.forget(
            static["id"], expected_sha256=workbench.fingerprint(static["id"]), allow_static=True,
        )
        self.assertTrue(forgotten["forgotten"])

    def test_static_edit_and_forget_are_persisted(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory")
            workbench = MemoryWorkbench(store=store)
            record = workbench.put(
                {"value": "before"}, kind="REFERENCE", desk="STATIC",
                reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
            )
            workbench.save_static()
            edited = workbench.edit(
                record["id"], {"value": "after"},
                source={"kind": "correction", "id": "c-1"},
                expected_sha256=workbench.fingerprint(record["id"]),
            )
            self.assertEqual(edited["verification"], "UNVERIFIED")
            restored = MemoryWorkbench(store=store)
            self.assertEqual(restored.read(record["id"])["payload"], {"value": "after"})

            restored.forget(
                record["id"], expected_sha256=restored.fingerprint(record["id"]), allow_static=True,
            )
            after_forget = MemoryWorkbench(store=store)
            self.assertEqual(after_forget.list_placements(), [])


    def test_static_edit_and_forget_roll_back_when_snapshot_persistence_fails(self):
        class FailingMemoryStore(MemoryStore):
            fail_save = False

            def save_snapshot(self, name, state):
                if self.fail_save:
                    raise OSError("synthetic snapshot failure")
                return super().save_snapshot(name, state)

        with tempfile.TemporaryDirectory() as temp:
            store = FailingMemoryStore(Path(temp) / "memory")
            workbench = MemoryWorkbench(store=store)
            record = workbench.put(
                {"value": "before"}, kind="REFERENCE", desk="STATIC",
                reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
            )
            workbench.save_static()
            original_hash = workbench.fingerprint(record["id"])
            store.fail_save = True

            with self.assertRaisesRegex(OSError, "synthetic snapshot failure"):
                workbench.edit(
                    record["id"], {"value": "after"}, source={"kind": "correction", "id": "c-2"},
                    expected_sha256=original_hash,
                )
            self.assertEqual(workbench.fingerprint(record["id"]), original_hash)
            self.assertEqual(workbench.read(record["id"])["payload"], {"value": "before"})

            with self.assertRaisesRegex(OSError, "synthetic snapshot failure"):
                workbench.forget(
                    record["id"], expected_sha256=original_hash, allow_static=True,
                )
            self.assertEqual(workbench.fingerprint(record["id"]), original_hash)
            self.assertEqual(workbench.read(record["id"])["payload"], {"value": "before"})


    def test_model_context_exposes_both_desk_occupancy_and_measured_access_latency(self):
        workbench = MemoryWorkbench(static_budget_bytes=4096, dynamic_budget_bytes=2048)
        dynamic = workbench.put({"value": "temporary"}, kind="SCRATCH")
        static = workbench.put(
            {"value": "reference"}, kind="REFERENCE", desk="STATIC",
            reality="FACT", interpretation="ORIGINAL", verification="CONFIRMED",
        )
        workbench.read(dynamic["id"])
        workbench.read(static["id"])

        context = workbench.model_context()
        desks = context["desks"]
        self.assertEqual(desks["default"], "DYNAMIC")
        self.assertIn("dynamic", desks)
        self.assertIn("static", desks)
        self.assertGreater(desks["dynamic"]["occupancy"], 0)
        self.assertGreater(desks["static"]["occupancy"], 0)
        self.assertEqual(desks["dynamic"]["latency"]["sample_count"], 1)
        self.assertEqual(desks["static"]["latency"]["sample_count"], 1)
        self.assertGreaterEqual(desks["dynamic"]["latency"]["p50_ms"], 0)
        self.assertGreaterEqual(desks["static"]["latency"]["p95_ms"], 0)

    def test_audit_history_is_hash_chained_persistent_and_contains_correction_snapshots(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory")
            workbench = MemoryWorkbench(store=store)
            original = workbench.put(
                {"claim": "incorrect"}, kind="MODEL_INTERPRETATION",
                reality="HYPOTHETICAL", interpretation="PREDICTED",
                verification="UNVERIFIED", source={"kind": "model"},
            )
            workbench.edit(
                original["id"], {"claim": "corrected"},
                source={"kind": "user_correction", "id": "correction-1"},
                expected_sha256=workbench.fingerprint(original["id"]),
            )

            events = workbench.history(limit=10)
            edit = next(event for event in events if event["operation"] == "edit")
            self.assertEqual(edit["before"]["payload"]["claim"], "incorrect")
            self.assertEqual(edit["after"]["payload"]["claim"], "corrected")
            self.assertEqual(edit["after"]["verification"], "UNVERIFIED")
            self.assertEqual(edit["previous_sha256"], workbench._record_fingerprint(edit["before"]))
            self.assertEqual(edit["current_sha256"], workbench.fingerprint(original["id"]))

            restored = MemoryWorkbench(store=store)
            restored_events = restored.history(limit=10)
            self.assertEqual([event["event_sha256"] for event in restored_events],
                             [event["event_sha256"] for event in events])

    def test_audit_history_rejects_tampered_hash_chain(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory")
            workbench = MemoryWorkbench(store=store)
            workbench.put({"claim": "original"}, kind="FACT")
            history_path = store.root / "workbench_history.jsonl"
            lines = history_path.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines)
            lines[0] = lines[0].replace('"operation":"put"', '"operation":"forget"')
            history_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "history"):
                MemoryWorkbench(store=store)


    def test_model_proposal_can_reference_cleared_dynamic_memory_by_verified_history_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory")
            workbench = MemoryWorkbench(store=store)
            original = workbench.put(
                {"claim": "old dynamic assumption"}, kind="MODEL_INTERPRETATION",
                reality="HYPOTHETICAL", interpretation="PREDICTED",
                verification="UNVERIFIED", source={"kind": "model"},
            )
            original_event = next(
                event for event in workbench.history(limit=10, placement_id=original["id"])
                if event["operation"] == "put"
            )
            for index in range(260):
                workbench.put({"index": index}, kind="SCRATCH")
            workbench.clear_dynamic()
            self.assertEqual(workbench.list_placements(desk="DYNAMIC"), [])
            self.assertTrue(any(
                event["operation"] == "clear_dynamic"
                for event in workbench.history(limit=10, placement_id=original["id"])
            ))

            proposal = workbench.add_model_proposals(
                interpretation="The prior assumption is being challenged.",
                related_history_refs=[{
                    "placement_id": original["id"],
                    "event_sha256": original_event["event_sha256"],
                }],
            )["interpretation"]
            self.assertEqual(proposal["payload"]["related_history_refs"], [{
                "placement_id": original["id"],
                "event_sha256": original_event["event_sha256"],
            }])
            self.assertEqual(proposal["verification"], "UNVERIFIED")
            with self.assertRaisesRegex(ValueError, "history reference"):
                workbench.add_model_proposals(
                    interpretation="invalid historical reference",
                    related_history_refs=[{
                        "placement_id": original["id"], "event_sha256": "0" * 64,
                    }],
                )


if __name__ == "__main__":
    unittest.main()
