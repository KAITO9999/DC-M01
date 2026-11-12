from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.foundations.memory.store import MemoryStore
from src.foundations.planning.session import DevelopmentPlanningSession, PlanningPermissionError


class DevelopmentPlanningSessionTests(unittest.TestCase):
    def test_plan_combines_task_tree_and_relevant_repository_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            (src / "memory.py").write_text(
                '"""Persistent memory snapshot handling."""\nclass MemorySnapshotStore:\n    def restore_snapshot(self, key: str) -> dict:\n        return {}\n', encoding="utf-8"
            )
            (src / "video.py").write_text(
                '"""Video decoder."""\nclass VideoDecoder: pass\n', encoding="utf-8"
            )
            session = DevelopmentPlanningSession(root)
            result = session.create_plan(
                "Improve memory restoration",
                [
                    {"key": "inspect", "title": "Inspect snapshot code", "goal": "find snapshot path"},
                    {"key": "implement", "title": "Implement fix", "depends_on": ["inspect"]},
                ],
                goal="reduce repeated memory reconstruction",
            )
            self.assertEqual(result["mode"], "PLAN")
            self.assertFalse(result["execution_authorized"])
            self.assertIn("src/memory.py", [x["path"] for x in result["repository_map"]["entries"]])
            self.assertEqual(result["plan"]["tasks"]["inspect"]["status"], "READY")
            self.assertEqual(result["plan"]["tasks"]["implement"]["status"], "WAITING")

    def test_current_task_context_reuses_incremental_repo_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "src"
            src.mkdir()
            (src / "memory.py").write_text("class MemoryStore: pass\n", encoding="utf-8")
            session = DevelopmentPlanningSession(root)
            plan = session.create_plan("Memory store", [
                {"key": "inspect", "title": "Inspect MemoryStore"},
            ])
            context = session.task_context(plan["plan"]["root"]["id"], plan["plan"]["tasks"]["inspect"]["id"])
            self.assertEqual(context["mode"], "PLAN")
            self.assertEqual(context["repository_map"]["entries"][0]["path"], "src/memory.py")
            self.assertFalse(context["execution_authorized"])

    def test_plan_approval_is_not_build_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            store = MemoryStore(root / "state")
            session = DevelopmentPlanningSession(root, store=store)
            plan = session.create_plan("Plan", [
                {"key": "task", "title": "Do planned work", "approved": False,
                 "reality": "HYPOTHETICAL", "interpretation": "PREDICTED", "source_kind": "model_proposal"},
            ])
            task_id = plan["plan"]["tasks"]["task"]["id"]
            approved = session.approve_task(task_id, evidence={"host_review": "accepted as plan"})
            self.assertEqual(approved["status"], "READY")
            with self.assertRaises(PlanningPermissionError):
                session.execute(task_id)
            self.assertFalse(session.task_tree.get(task_id)["execution_authorized"])
            restored = DevelopmentPlanningSession(root, store=store)
            self.assertEqual(restored.task_tree.get(task_id)["status"], "READY")


if __name__ == "__main__":
    unittest.main()
