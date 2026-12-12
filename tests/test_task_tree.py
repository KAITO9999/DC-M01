from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.foundations.memory.store import MemoryStore
from src.foundations.planning.task_tree import TaskTree, TaskTreeError


class TaskTreeTests(unittest.TestCase):
    def test_create_plan_persists_the_entire_graph_in_one_snapshot_write(self):
        class CountingStore(MemoryStore):
            def __init__(self, root):
                super().__init__(root)
                self.writes = 0

            def save_snapshot(self, name, state):
                self.writes += 1
                return super().save_snapshot(name, state)

        with tempfile.TemporaryDirectory() as directory:
            store = CountingStore(Path(directory) / "memory")
            tree = TaskTree(store=store)
            plan = tree.create_plan("single transaction", [
                {"key": "classify", "title": "Classify"},
                {"key": "retrieve", "title": "Retrieve", "depends_on": ["classify"]},
                {"key": "parallel", "title": "Parallel branch", "depends_on": ["classify"]},
            ])
            self.assertEqual(store.writes, 1)
            self.assertEqual(plan["tasks"]["retrieve"]["status"], "WAITING")
            self.assertEqual(plan["tasks"]["parallel"]["status"], "WAITING")
            self.assertEqual(len(tree.ready_tasks(plan["root"]["id"])), 1)

    def test_create_plan_rejects_cycle_before_persisting(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory")
            tree = TaskTree(store=store)
            with self.assertRaisesRegex(TaskTreeError, "cycle"):
                tree.create_plan("cyclic", [
                    {"key": "a", "title": "A", "depends_on": ["b"]},
                    {"key": "b", "title": "B", "depends_on": ["a"]},
                ])
            with self.assertRaises(FileNotFoundError):
                store.load_snapshot(TaskTree.SNAPSHOT_NAME)

    def test_independent_branches_become_ready_in_parallel(self):
        tree = TaskTree()
        root = tree.create_root("build runtime", goal="deliver a validated runtime")
        left = tree.add_task(root["id"], "inspect CPU path", goal="measure CPU path")
        right = tree.add_task(root["id"], "inspect memory path", goal="measure memory path")
        join = tree.add_task(root["id"], "integrate findings", goal="integrate both", depends_on=[left["id"], right["id"]])
        self.assertEqual({row["id"] for row in tree.ready_tasks(root["id"])}, {left["id"], right["id"]})
        self.assertEqual(tree.get(join["id"])["status"], "WAITING")

    def test_dependency_completion_releases_only_its_downstream_branch(self):
        tree = TaskTree()
        root = tree.create_root("plan")
        a = tree.add_task(root["id"], "A")
        b = tree.add_task(root["id"], "B", depends_on=[a["id"]])
        c = tree.add_task(root["id"], "C")
        tree.activate(a["id"])
        tree.complete(a["id"], evidence={"test": "A passed"})
        ready = {row["id"] for row in tree.ready_tasks(root["id"])}
        self.assertEqual(ready, {b["id"], c["id"]})

    def test_dependency_cycle_is_rejected_without_mutating_graph(self):
        tree = TaskTree()
        root = tree.create_root("cycle")
        a = tree.add_task(root["id"], "A")
        b = tree.add_task(root["id"], "B", depends_on=[a["id"]])
        before = tree.snapshot()
        with self.assertRaises(TaskTreeError):
            tree.add_dependency(a["id"], b["id"])
        self.assertEqual(tree.snapshot(), before)

    def test_completion_requires_activation_and_evidence(self):
        tree = TaskTree()
        root = tree.create_root("verify")
        node = tree.add_task(root["id"], "test")
        with self.assertRaises(TaskTreeError):
            tree.complete(node["id"], evidence={"passed": True})
        tree.activate(node["id"])
        with self.assertRaises(ValueError):
            tree.complete(node["id"], evidence={})
        completed = tree.complete(node["id"], evidence={"test_id": "unit-1", "passed": True})
        self.assertEqual(completed["status"], "COMPLETED")

    def test_unapproved_model_proposal_is_not_ready_until_evidence_review(self):
        tree = TaskTree()
        root = tree.create_root("review proposal")
        proposal = tree.add_task(root["id"], "proposed external action", goal="not executable", approved=False,
                                 reality="HYPOTHETICAL", interpretation="PREDICTED",
                                 source_kind="model_proposal", action={"op": "remote_call"})
        self.assertEqual(proposal["status"], "PLANNED")
        self.assertEqual(tree.ready_tasks(root["id"]), [])
        tree.approve(proposal["id"], evidence={"review": "accepted as a plan only"})
        self.assertEqual(tree.get(proposal["id"])["status"], "READY")
        self.assertFalse(tree.get(proposal["id"])["execution_authorized"])

    def test_task_tree_persists_across_reconstruction(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory")
            tree = TaskTree(store=store)
            root = tree.create_root("durable task")
            node = tree.add_task(root["id"], "persist me")
            restored = TaskTree(store=store)
            self.assertEqual(restored.get(node["id"]), tree.get(node["id"]))
            self.assertEqual(restored.ready_tasks(root["id"])[0]["id"], node["id"])

    def test_move_and_delete_preserve_references_and_audit(self):
        tree = TaskTree()
        root = tree.create_root("root")
        first = tree.add_task(root["id"], "first")
        second = tree.add_task(root["id"], "second")
        child = tree.add_task(first["id"], "child")
        tree.move(child["id"], second["id"])
        self.assertEqual(tree.get(child["id"])["parent_id"], second["id"])
        tree.delete_subtree(child["id"], reason="obsolete branch")
        self.assertNotIn(child["id"], {row["id"] for row in tree.nodes(root["id"])})
        self.assertEqual(tree.snapshot()["events"][-1]["event"], "subtree_deleted")

    def test_deleting_dependency_target_is_rejected(self):
        tree = TaskTree()
        root = tree.create_root("root")
        a = tree.add_task(root["id"], "A")
        b = tree.add_task(root["id"], "B", depends_on=[a["id"]])
        with self.assertRaises(TaskTreeError):
            tree.delete_subtree(a["id"], reason="still referenced")
        self.assertEqual(tree.get(b["id"])["depends_on"], [a["id"]])

    def test_terminal_parent_cannot_receive_or_lose_children(self):
        tree = TaskTree()
        root = tree.create_root("root")
        child = tree.add_task(root["id"], "child")
        tree.activate(child["id"])
        tree.complete(child["id"], evidence={"passed": True})
        tree.activate(root["id"])
        tree.complete(root["id"], evidence={"children_complete": True})
        before = tree.snapshot()
        with self.assertRaisesRegex(TaskTreeError, "terminal parent"):
            tree.add_task(root["id"], "late child")
        with self.assertRaisesRegex(TaskTreeError, "terminal parent"):
            tree.delete_subtree(child["id"], reason="should not rewrite completed history")
        self.assertEqual(tree.snapshot(), before)

    def test_active_or_completed_node_cannot_be_moved_or_replanned(self):
        tree = TaskTree()
        root = tree.create_root("root")
        group_a = tree.add_task(root["id"], "group A")
        group_b = tree.add_task(root["id"], "group B")
        child = tree.add_task(group_a["id"], "child")
        tree.activate(child["id"])
        with self.assertRaisesRegex(TaskTreeError, "cannot be moved"):
            tree.move(child["id"], group_b["id"])
        tree.complete(child["id"], evidence={"done": True})
        with self.assertRaisesRegex(TaskTreeError, "cannot be moved"):
            tree.move(child["id"], group_b["id"])

    def test_ready_task_can_be_completed_with_one_persisted_revision(self):
        class CountingStore(MemoryStore):
            def __init__(self, root):
                super().__init__(root)
                self.writes = 0

            def save_snapshot(self, name, state):
                self.writes += 1
                return super().save_snapshot(name, state)

        with tempfile.TemporaryDirectory() as directory:
            store = CountingStore(Path(directory) / "memory")
            tree = TaskTree(store=store)
            root = tree.create_root("root")
            task = tree.add_task(root["id"], "leaf")
            before_writes = store.writes
            completed = tree.complete_ready(task["id"], evidence={"test": "passed"})
            self.assertEqual(completed["status"], "COMPLETED")
            self.assertEqual(completed["attempts"], 1)
            self.assertEqual(store.writes - before_writes, 1)

    def test_parent_root_can_finalize_after_all_children_become_terminal(self):
        tree = TaskTree()
        root = tree.create_root("aggregate")
        child = tree.add_task(root["id"], "finish")
        tree.activate(child["id"])
        tree.complete(child["id"], evidence={"verified": True})
        tree.activate(root["id"])
        result = tree.complete(root["id"], evidence={"children_terminal": True})
        self.assertEqual(result["status"], "COMPLETED")

    def test_audit_revisions_are_monotonic_and_do_not_exceed_snapshot_revision(self):
        tree = TaskTree()
        root = tree.create_root("audit")
        tree.add_task(root["id"], "child")
        snapshot = tree.snapshot()
        revisions = [event["revision"] for event in snapshot["events"]]
        self.assertEqual(revisions, sorted(revisions))
        self.assertLessEqual(max(revisions), snapshot["revision"])

    @staticmethod
    def _cost_observation(at: float = 100.0):
        return {
            "schema_version": 1,
            "observed_at_unix": at,
            "scope": "host_observed_turn_cost",
            "model_process_pid": 42,
            "metrics": {
                "latency_ms": {"status": "MEASURED", "value": 12.5, "unit": "ms", "source": "test", "scope": "turn"},
                "gpu_time_ms": {"status": "UNAVAILABLE", "value": None, "unit": "ms", "source": "test", "scope": "device", "reason": "not_exposed"},
            },
            "unknown_is_zero": False,
        }

    def test_resource_observation_persists_on_completed_task_without_changing_status(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory")
            tree = TaskTree(store=store)
            root = tree.create_root("measured task")
            task = tree.add_task(root["id"], "inference")
            tree.activate(task["id"])
            tree.complete(task["id"], evidence={"verified": True})
            recorded = tree.record_resource_observation(task["id"], self._cost_observation())
            self.assertEqual(recorded["status"], "COMPLETED")
            self.assertEqual(recorded["resource_observations"], [self._cost_observation()])
            restored = TaskTree(store=store)
            self.assertEqual(restored.get(task["id"])["resource_observations"], [self._cost_observation()])
            self.assertEqual(restored.latest_resource_observation()["task_id"], task["id"])

    def test_latest_resource_observation_excludes_the_current_turn_tree(self):
        tree = TaskTree()
        previous = tree.create_root("previous turn")
        previous_task = tree.add_task(previous["id"], "previous inference")
        tree.record_resource_observation(previous_task["id"], self._cost_observation(100.0))
        current = tree.create_root("current turn")
        current_task = tree.add_task(current["id"], "current inference")
        self.assertEqual(
            tree.latest_resource_observation(exclude_root_id=current["id"])["task_id"],
            previous_task["id"],
        )
        self.assertEqual(tree.get(current_task["id"])["resource_observations"], [])

    def test_resource_observation_rejects_unknown_as_numeric_zero_and_bad_status(self):
        tree = TaskTree()
        root = tree.create_root("invalid cost")
        invalid = self._cost_observation()
        invalid["metrics"]["gpu_time_ms"]["value"] = 0
        with self.assertRaises(TaskTreeError):
            tree.record_resource_observation(root["id"], invalid)
        invalid = self._cost_observation()
        invalid["metrics"]["latency_ms"]["status"] = []
        with self.assertRaises(TaskTreeError):
            tree.record_resource_observation(root["id"], invalid)

    def test_legacy_snapshot_without_resource_observations_is_migrated_in_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory")
            tree = TaskTree(store=store)
            root = tree.create_root("legacy")
            snapshot = tree.snapshot()
            snapshot["nodes"][root["id"]].pop("resource_observations")
            store.save_snapshot(TaskTree.SNAPSHOT_NAME, snapshot)
            restored = TaskTree(store=store)
            self.assertEqual(restored.get(root["id"])["resource_observations"], [])

    def test_context_is_compact_and_never_authorizes_execution(self):
        tree = TaskTree()
        root = tree.create_root("root")
        tree.add_task(root["id"], "step", action={"op": "file_write"})
        context = tree.context(root["id"])
        self.assertFalse(context["execution_authorized"])
        self.assertTrue(all(not node["execution_authorized"] for node in context["nodes"]))


if __name__ == "__main__":
    unittest.main()
