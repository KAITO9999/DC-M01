import json
import tempfile
import unittest
from pathlib import Path

from src.context_value_policy import ContextValuePolicy
from src.learning_memory import ContextMemoryRegion
from src.memory_reallocation import MemoryReallocationController
from src.self_memory import MemoryWorkspace


class MemoryReallocationControllerTests(unittest.TestCase):
    def test_layout_action_repositions_logical_slots_and_preserves_values(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = MemoryWorkspace()
            workspace.write("prompt", "task")
            workspace.write("context", {"reference": 3})
            controller = MemoryReallocationController(workspace, Path(temp) / "actions.jsonl")
            result = controller.apply_action(
                {
                    "action": "reconfigure_layout", "layout": "context_first",
                    "justification": "Context is the current task bottleneck.",
                    "evidence": ["context was selected by the policy"],
                    "expected_effect": "Move context slot preference to the front.",
                }, actor="model"
            )
            self.assertEqual(result["status"], "ok")
            self.assertEqual(workspace.layout_name, "context_first")
            self.assertEqual(workspace.read("prompt"), "task")
            self.assertEqual(workspace.read("context"), {"reference": 3})
            rows = [json.loads(line) for line in (Path(temp) / "actions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["actor"], "model")
            self.assertEqual(rows[0]["action"], "reconfigure_layout")

    def test_action_surface_rejects_prompt_overwrite_and_unknown_actions(self):
        with tempfile.TemporaryDirectory() as temp:
            controller = MemoryReallocationController(MemoryWorkspace(), Path(temp) / "actions.jsonl")
            with self.assertRaises(ValueError):
                controller.apply_action({
                    "action": "write_slot", "key": "prompt", "value": "override",
                    "justification": "test", "evidence": ["test"], "expected_effect": "test",
                }, actor="model")
            with self.assertRaises(ValueError):
                controller.apply_action({"action": "execute_shell"}, actor="model")
            with self.assertRaisesRegex(ValueError, "justification"):
                controller.apply_action({"action": "reconfigure_layout", "layout": "context_first"}, actor="model")

    def test_write_slot_is_bounded_and_clear_scratch_is_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = MemoryWorkspace()
            controller = MemoryReallocationController(workspace, Path(temp) / "actions.jsonl")
            workspace.write("prompt", "keep me")
            controller.apply_action({
                "action": "write_slot", "key": "plan", "value": ["inspect", "compare"],
                "justification": "A plan slot is needed for the next step.",
                "evidence": ["current workspace has no plan"],
                "expected_effect": "Store a short plan in the bounded plan slot.",
            }, actor="model")
            controller.apply_action({
                "action": "write_slot", "key": "scratch", "value": "temporary",
                "justification": "Temporary calculation is needed.",
                "evidence": ["current task requires an intermediate value"],
                "expected_effect": "Store a temporary value for this task only.",
            }, actor="model")
            self.assertEqual(workspace.read("plan"), ["inspect", "compare"])
            with self.assertRaises(ValueError):
                controller.apply_action({
                    "action": "write_slot", "key": "scratch", "value": "x" * 17000,
                    "justification": "test", "evidence": ["test"], "expected_effect": "test",
                }, actor="model")
            controller.apply_action({
                "action": "clear_scratch",
                "justification": "Temporary values are no longer needed.",
                "evidence": ["task phase completed"],
                "expected_effect": "Clear scratch only and preserve all other slots.",
            }, actor="runtime")
            self.assertIsNone(workspace.read("scratch"))
            self.assertEqual(workspace.read("plan"), ["inspect", "compare"])
            self.assertEqual(workspace.read("prompt"), "keep me")

    def test_context_policy_selection_is_connected_to_workspace_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            region = ContextMemoryRegion(root / "contexts", capacity=5)
            old = region.append("verified prior method", metadata={"task_family": "reasoning"})
            current = region.append("continue", metadata={"task_family": "reasoning"})
            policy = ContextValuePolicy(root / "private", exploration_interval=1)
            policy.observe_comparison("reasoning", score_without_context=0.1, score_with_context=0.9)
            workspace = MemoryWorkspace()
            controller = MemoryReallocationController(workspace, root / "actions.jsonl")
            result = controller.select_context(
                policy, region, "reasoning", "continue", immediate_penalty=0.001,
                difficulty=0.5, current_record_id=current["id"],
            )
            self.assertTrue(result["use_context"])
            self.assertIn(old["id"], result["context_record_ids"])
            self.assertIn("verified prior method", result["composed_prompt"])
            self.assertEqual(workspace.layout_name, "context_first")


if __name__ == "__main__":
    unittest.main()
