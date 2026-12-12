import tempfile
import unittest
from pathlib import Path

from src.compute_executor import CPUExecutor
from src.foundations.memory.store import MemoryStore
from src.foundations.memory.workbench import MemoryWorkbench
from src.memory_reasoning import MemoryReasoningCore


class RecordingExecutor(CPUExecutor):
    name = "TEST_CPU"

    def __init__(self):
        self.calls = []

    def binary_op(self, operation, left, right):
        self.calls.append((operation, left, right))
        return super().binary_op(operation, left, right)


class MemoryReasoningCoreTests(unittest.TestCase):
    def test_memory_graph_scores_and_retrieves_context_by_link(self):
        executor = RecordingExecutor()
        core = MemoryReasoningCore(executor)
        selected = core.rank_contexts("database retry", [
            {"text": "database retry policy", "importance": 0.9, "overlap": 1.0},
            {"text": "weather forecast", "importance": 0.5, "overlap": 0.0},
        ])
        self.assertEqual([row["text"] for row in selected], ["database retry policy", "weather forecast"])
        self.assertAlmostEqual(selected[0]["score"], 0.945)
        snapshot = core.inspect()["snapshot"]
        self.assertEqual(snapshot["links"][0]["relation"], "context0")
        self.assertAlmostEqual(snapshot["cells"]["score_0"]["value"], 0.945)
        self.assertGreaterEqual(len(executor.calls), 6)

    def test_model_context_can_omit_raw_task_tree_without_disabling_workbench(self):
        core = MemoryReasoningCore()
        core.rank_contexts("question", [])
        context = core.model_context(include_task_tree=False)
        self.assertIsNone(context["task_tree"])
        self.assertIsInstance(context["workbench"], dict)
        assembled = core.compose_prompt(
            "selected context", include_workbench_context=True, workbench_context=context,
        )
        self.assertIn('"task_tree":null', assembled)
        self.assertIn('"execution_authorized":false', assembled)

    def test_memory_graph_composes_final_model_prompt(self):
        core = MemoryReasoningCore()
        core.rank_contexts("question", [])
        assembled = core.compose_prompt("selected context", include_workbench_context=True)
        self.assertTrue(assembled.endswith("selected context question"))
        self.assertIn("[DC-M01 STRUCTURED WORKBENCH", assembled)
        self.assertIn('"FACT"', assembled)
        graph = core.inspect()
        self.assertEqual(graph["snapshot"]["cells"]["assembled_prompt"]["value"], assembled)
        self.assertTrue(any(row["phase"] == "compose" for row in graph["trace"]))

    def test_memory_graph_commits_answer_and_verifies_roundtrip(self):
        core = MemoryReasoningCore()
        core.rank_contexts("prompt", [])
        result = core.commit_answer("answer")
        self.assertTrue(result["answer_verified"])
        self.assertEqual(core.inspect()["snapshot"]["cells"]["answer"]["value"], "answer")

    def test_context_candidates_are_bounded_and_invalid_values_rejected(self):
        core = MemoryReasoningCore(max_contexts=2)
        with self.assertRaisesRegex(ValueError, "finite"):
            core.rank_contexts("prompt", [{"text": "x", "importance": float("nan"), "overlap": 1.0}])
        self.assertEqual(core.inspect()["ranked_context_count"], 0)

    def test_memory_graph_rejects_prompt_and_context_over_the_cell_limit(self):
        core = MemoryReasoningCore()
        with self.assertRaisesRegex(ValueError, "prompt cell exceeds"):
            core.rank_contexts("x" * (16 * 1024 + 1), [])
        with self.assertRaisesRegex(ValueError, "context cell exceeds"):
            core.rank_contexts("prompt", [{"text": "x" * (16 * 1024 + 1), "importance": 1.0, "overlap": 1.0}])

    def test_candidate_iterator_is_consumed_only_up_to_the_configured_bound(self):
        seen = []
        def candidates():
            for index in range(100):
                seen.append(index)
                yield {"text": f"fact {index}", "importance": 1.0, "overlap": 0.0}
        core = MemoryReasoningCore(max_contexts=2)
        core.rank_contexts("prompt", candidates())
        self.assertEqual(seen, [0, 1])

    def test_static_world_bootstrap_exposes_typed_world_schema(self):
        core = MemoryReasoningCore(static_schema_profile="dcm")
        static = {row["kind"]: row for row in core.workbench.list_placements(desk="STATIC")}
        expected = {
            "EPISTEMIC_SCHEMA", "INTERPRETATION_SCHEMA", "WORKSPACE_POLICY",
            "TYPE_RELATION_SCHEMA", "SPATIAL_SCHEMA", "COST_COMPUTE_SCHEMA",
            "SOURCE_CATALOG_SCHEMA", "LOGICAL_VIRTUAL_LINUX_SCHEMA",
        }
        self.assertEqual(set(static), expected)
        self.assertTrue(all(row["reality"] == "FACT" and row["interpretation"] == "ORIGINAL"
                            and row["verification"] == "CONFIRMED" for row in static.values()))
        spatial = static["SPATIAL_SCHEMA"]["payload"]
        self.assertIn("coordinate_frame", spatial["concepts"])
        self.assertIn("uncertainty", spatial["concepts"])
        cost = static["COST_COMPUTE_SCHEMA"]["payload"]
        self.assertEqual(cost["measurement_states"], ["MEASURED", "ESTIMATED", "UNAVAILABLE"])
        source = static["SOURCE_CATALOG_SCHEMA"]["payload"]
        self.assertIn("license", source["provenance_fields"])
        self.assertIn("teacher_output_rights", source["provenance_fields"])
        virtual_linux = static["LOGICAL_VIRTUAL_LINUX_SCHEMA"]["payload"]
        self.assertFalse(virtual_linux["host_execution_enabled"])
        projected = core.workbench.model_context()["static_schemas"]
        self.assertEqual({row["kind"] for row in projected}, expected)

    def test_static_world_bootstrap_adds_new_schemas_to_legacy_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory")
            legacy = MemoryWorkbench(store=store)
            for kind, payload in (
                ("EPISTEMIC_SCHEMA", {"values": ["FACT", "INTENT", "HYPOTHETICAL"]}),
                ("INTERPRETATION_SCHEMA", {"values": ["ORIGINAL", "PREDICTED"]}),
                ("WORKSPACE_POLICY", {"default_desk": "DYNAMIC"}),
            ):
                legacy.put(
                    payload, kind=kind, reality="FACT", interpretation="ORIGINAL",
                    verification="CONFIRMED", reusable=True, desk="STATIC",
                    source={"kind": "system_schema", "version": 1},
                )
            legacy.save_static()

            upgraded = MemoryReasoningCore(workbench_store=store, static_schema_profile="dcm")
            kinds = {row["kind"] for row in upgraded.workbench.list_placements(desk="STATIC")}
            self.assertEqual(len(kinds), 8)
            self.assertTrue({"SPATIAL_SCHEMA", "COST_COMPUTE_SCHEMA", "SOURCE_CATALOG_SCHEMA"}.issubset(kinds))
            self.assertEqual(len(store.load_snapshot("workbench_static_v1")["placements"]), 8)

    def test_workbench_separates_facts_while_task_tree_owns_workflow_lifecycle(self):
        core = MemoryReasoningCore(static_schema_profile="dcm")
        self.assertGreaterEqual(core.workbench.summary()["kind_counts"].get("STATIC:EPISTEMIC_SCHEMA", 0), 1)
        core.rank_contexts("user instruction", [{"text": "source fact", "importance": 1.0, "overlap": 1.0}])
        raw = next(row for row in core.workbench.list_placements(desk="DYNAMIC")
                   if row["kind"] == "USER_INPUT")
        declared = next(row for row in core.workbench.list_placements(desk="DYNAMIC")
                        if row["kind"] == "REQUEST_INTENT")
        predicted = next(row for row in core.workbench.list_placements(desk="DYNAMIC")
                         if row["kind"] == "INTERPRETATION_SLOT")
        self.assertEqual((raw["reality"], raw["interpretation"]), ("FACT", "ORIGINAL"))
        self.assertEqual((declared["reality"], declared["interpretation"]), ("INTENT", "ORIGINAL"))
        self.assertEqual((predicted["reality"], predicted["interpretation"]), ("HYPOTHETICAL", "PREDICTED"))
        self.assertTrue(predicted["payload"]["must_not_drive_actions"])
        self.assertEqual(predicted["payload"]["declared_intent"], declared["id"])
        core.compose_prompt("source fact")
        core.commit_answer("verified output")
        graph = core.inspect()
        self.assertIsNone(graph["workbench_task"])
        self.assertEqual(graph["workflow_id"], graph["task_tree_root"]["root_id"])
        self.assertFalse(any(row["kind"] in {"TASK", "CHECKLIST_ITEM"}
                             for row in core.workbench.list_placements(desk="DYNAMIC")))
        nodes = {row["title"]: row for row in core.task_tree.nodes(core.task_tree_root_id)}
        self.assertEqual(nodes["Classify source and declared intent"]["status"], "COMPLETED")
        self.assertEqual(nodes["Record model decomposition proposal"]["status"], "SKIPPED")
        self.assertEqual(nodes["Retrieve relevant context"]["status"], "COMPLETED")
        self.assertEqual(nodes["Build model prompt"]["status"], "COMPLETED")
        self.assertEqual(nodes["Verify and commit answer"]["status"], "COMPLETED")

    def test_workbench_drive_projection_reads_task_tree_without_copying_its_nodes(self):
        core = MemoryReasoningCore()
        core.rank_contexts("drive projection", [])
        context = core.model_context()
        workbench_context = context["workbench"]
        task_context = context["task_tree"]
        self.assertEqual(workbench_context["current_workflow"]["root_id"], task_context["root_id"])
        self.assertEqual(workbench_context["current_workflow"]["node_count"], task_context["node_count"])
        self.assertGreater(workbench_context["drives"]["pending_work"], 0)
        self.assertEqual(workbench_context["current_workflow"]["pending_count"], workbench_context["drives"]["pending_work"])
        self.assertNotIn("nodes", workbench_context["current_workflow"])
        self.assertNotIn("nodes", task_context)
        self.assertTrue(task_context["node_details_omitted"])
        self.assertFalse(task_context["execution_authorized"])
        core.compose_prompt("")
        core.commit_answer("done")
        completed = core.model_context()["workbench"]
        self.assertEqual(completed["current_workflow"]["pending_count"], 0)
        self.assertEqual(completed["drives"]["completion_drive"], 0.0)

    def test_model_proposals_remain_in_workbench_but_are_not_workflow_nodes(self):
        core = MemoryReasoningCore()
        core.rank_contexts("proposal", [])
        result = core.record_model_plan(
            decomposition_required=True,
            interpretation="The task may need two steps",
            checklist=[{
                "title": "Inspect input", "action": {"op": "memory.inspect"},
                "success_criteria": {"source_linked": True}, "stage": "DECOMPOSE",
            }],
        )
        self.assertEqual(result["executed_actions"], 0)
        proposal = result["checklist"][0]
        self.assertEqual(proposal["source"]["task_id"], core.task_tree_root_id)
        self.assertEqual(proposal["payload"]["execution_state"], "NOT_EXECUTED")
        self.assertEqual(core.task_tree.get(core.task_tree_node_ids["decompose"])["status"], "COMPLETED")
        self.assertFalse(any(row["kind"] == "TASK" for row in core.workbench.list_placements()))

    def test_new_turn_releases_only_dynamic_workbench_placements(self):
        core = MemoryReasoningCore()
        core.rank_contexts("first", [])
        static_before = core.workbench.list_placements(desk="STATIC")
        core.rank_contexts("second", [])
        dynamic = core.workbench.list_placements(desk="DYNAMIC")
        self.assertEqual(len(static_before), len(core.workbench.list_placements(desk="STATIC")))
        self.assertEqual(sum(row["kind"] == "USER_INPUT" for row in dynamic), 1)
        self.assertEqual(next(row for row in dynamic if row["kind"] == "USER_INPUT")["payload"]["text"], "second")

    def test_task_tree_tracks_parallel_plan_branches_through_commit(self):
        core = MemoryReasoningCore()
        core.rank_contexts("task tree", [{"text": "context", "importance": 1.0, "overlap": 1.0}])
        root_id = core.task_tree_root_id
        self.assertIsNotNone(root_id)
        nodes = {row["title"]: row for row in core.task_tree.nodes(root_id)}
        self.assertEqual(nodes["Classify source and declared intent"]["status"], "COMPLETED")
        self.assertEqual(nodes["Retrieve relevant context"]["status"], "COMPLETED")
        self.assertEqual(nodes["Build model prompt"]["status"], "READY")
        core.compose_prompt("context")
        core.commit_answer("answer")
        root = core.task_tree.get(root_id)
        self.assertEqual(root["status"], "COMPLETED")
        self.assertTrue(root["evidence"])
        self.assertFalse(root["execution_authorized"])

    def test_task_tree_is_persisted_separately_from_dynamic_turn_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory")
            first = MemoryReasoningCore(workbench_store=store)
            first.rank_contexts("first turn", [])
            first.compose_prompt("")
            first.commit_answer("first answer")
            first_root = first.task_tree_root_id
            second = MemoryReasoningCore(workbench_store=store)
            self.assertEqual(second.task_tree.get(first_root)["status"], "COMPLETED")
            second.rank_contexts("second turn", [])
            self.assertNotEqual(second.task_tree_root_id, first_root)
            self.assertEqual(second.task_tree.get(first_root)["status"], "COMPLETED")

    def test_memory_state_is_not_owned_by_executor(self):
        core = MemoryReasoningCore(CPUExecutor())
        core.rank_contexts("prompt", [{"text": "fact", "importance": 1.0, "overlap": 1.0}])
        self.assertEqual(core.inspect()["owner"], "memory_graph")
        self.assertEqual(core.inspect()["executor"], "CPU")


if __name__ == "__main__":
    unittest.main()
