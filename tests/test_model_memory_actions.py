import json
import tempfile
import unittest
from pathlib import Path

from src.agent_runtime import PersistentAgentRuntime
from src.foundations.memory.model_actions import (
    ModelMemoryActionGateway,
    parse_model_memory_actions,
)
from src.foundations.memory.workspace import MemoryWorkspace
from src.markdown_history_cache import MarkdownHistoryCache
from src.memory_reallocation import MemoryReallocationController


class ModelMemoryActionTests(unittest.TestCase):
    def test_parser_extracts_bounded_action_block_and_preserves_answer(self):
        text = 'answer\n<dcm_memory_actions>{"actions":[{"action":"inspect_state"}]}</dcm_memory_actions>'
        answer, actions = parse_model_memory_actions(text)
        self.assertEqual(answer, 'answer')
        self.assertEqual(actions, [{"action": "inspect_state"}])

    def test_gateway_applies_only_allowlisted_model_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = MemoryWorkspace()
            workspace.write("scratch", {"runtime_context": "preserve me"})
            controller = MemoryReallocationController(workspace, Path(directory) / 'audit.jsonl')
            gateway = ModelMemoryActionGateway(controller)
            result = gateway.apply([{
                "action": "write_slot", "key": "scratch", "value": {"content": "batch4", "ephemeral": True, "expires_after_turns": 1},
                "justification": "Keep a temporary execution note.",
                "evidence": ["The current task has a bounded intermediate result."],
                "expected_effect": "Store the temporary note without changing prompt or context.",
            }])
            self.assertEqual(result[0]["status"], "ok")
            self.assertEqual(workspace.read("model_scratch"), {"content": "batch4", "ephemeral": True, "expires_after_turns": 1})
            self.assertEqual(workspace.read("scratch"), {"runtime_context": "preserve me"})
            with self.assertRaisesRegex(PermissionError, "occupied"):
                gateway.apply([{
                    "action": "write_slot", "key": "scratch",
                    "value": {"content": "overwrite", "ephemeral": True, "expires_after_turns": 1},
                    "justification": "Overwrite scratch.", "evidence": ["occupied"],
                    "expected_effect": "replace existing scratch",
                }])
            audit = json.loads((Path(directory) / 'audit.jsonl').read_text().splitlines()[0])
            self.assertEqual(audit["actor"], "model")
            with self.assertRaisesRegex(ValueError, "not permitted"):
                gateway.apply([{
                    "action": "write_slot", "key": "context", "value": "overwrite",
                    "justification": "x", "evidence": ["x"], "expected_effect": "x",
                }])

    def test_model_plan_slot_requires_measurable_hypothesis_and_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = MemoryWorkspace()
            gateway = ModelMemoryActionGateway(
                MemoryReallocationController(workspace, Path(directory) / "audit.jsonl")
            )
            base = {
                "action": "write_slot", "key": "plan",
                "justification": "Record a bounded experiment.",
                "evidence": ["The current baseline has a measurable failure."],
                "expected_effect": "Make the experiment independently reviewable.",
            }
            with self.assertRaisesRegex(ValueError, "structured plan"):
                gateway.apply([{**base, "value": "try something faster"}])
            plan = {
                "hypothesis": "Length bucketing reduces padded recurrent work.",
                "baseline": "Random batches: 11280 padding positions.",
                "metric": "Total padded positions and validation exact match.",
                "test": "Run fixed-seed A/B on identical train/validation rows.",
                "rollback": "Restore random batching if quality drops or throughput regresses.",
            }
            result = gateway.apply([{**base, "value": plan}])
            self.assertEqual(result[0]["status"], "ok")
            self.assertEqual(workspace.read("plan"), plan)

    def test_clear_scratch_requires_explicit_ephemeral_marker_and_short_ttl(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = MemoryWorkspace()
            controller = MemoryReallocationController(workspace, Path(directory) / "audit.jsonl")
            gateway = ModelMemoryActionGateway(controller)
            workspace.write("scratch", "runtime context must survive model scratch clearing")
            base = {
                "action": "clear_scratch",
                "justification": "Discard expired temporary scratch only.",
                "evidence": ["The scratch entry was marked ephemeral for one turn."],
                "expected_effect": "Remove only the expired scratch entry.",
            }
            workspace.write("model_scratch", "unclassified note")
            with self.assertRaisesRegex(PermissionError, "ephemeral"):
                gateway.apply([base])
            workspace.write("model_scratch", {
                "content": "temporary intermediate result",
                "ephemeral": True,
                "expires_after_turns": 1,
            })
            inspected = gateway.apply([{"action": "inspect_state"}])[0]
            self.assertTrue(inspected["system_capabilities"]["scratch_clear_allowed"])
            result = gateway.apply([base])
            self.assertTrue(result[0]["scratch_cleared"])
            self.assertIsNone(workspace.read("model_scratch"))
            self.assertEqual(workspace.read("scratch"), "runtime context must survive model scratch clearing")

    def test_scratch_clear_rejects_missing_or_excessive_ttl(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = MemoryWorkspace()
            gateway = ModelMemoryActionGateway(
                MemoryReallocationController(workspace, Path(directory) / "audit.jsonl")
            )
            workspace.write("model_scratch", {
                "content": "not yet eligible",
                "ephemeral": True,
                "expires_after_turns": 9,
            })
            action = {
                "action": "clear_scratch",
                "justification": "Clear scratch.",
                "evidence": ["The entry is temporary."],
                "expected_effect": "Clear temporary scratch.",
            }
            with self.assertRaisesRegex(PermissionError, "ephemeral"):
                gateway.apply([action])
            inspected = gateway.apply([{"action": "inspect_state"}])[0]
            self.assertFalse(inspected["system_capabilities"]["scratch_clear_allowed"])

    def test_runtime_records_model_plan_executes_safe_action_and_strips_control_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = "<dcm_memory_actions>" + json.dumps({
                "actions": [{
                    "action": "write_slot",
                    "key": "scratch",
                    "value": {
                        "content": "remember for this turn",
                        "ephemeral": True,
                        "expires_after_turns": 1,
                    },
                    "justification": "A temporary note helps the next phase.",
                    "evidence": ["The task has an intermediate result."],
                    "expected_effect": "Store only a temporary scratch note.",
                }]
            }) + "</dcm_memory_actions>"
            calls = []
            def infer(prompt):
                calls.append(prompt)
                return raw if len(calls) == 1 else 'Final answer after memory update.'
            runtime = PersistentAgentRuntime(
                infer, memory_first=True,
                audit_path=root / 'audit.jsonl',
                markdown_cache=MarkdownHistoryCache(root / 'md'),
                model_memory_actions_enabled=True,
            )
            answer = runtime.respond('do a task')
            self.assertEqual(answer, 'Final answer after memory update.')
            self.assertEqual(len(calls), 2)
            self.assertIn('HOST-VALIDATED MEMORY ACTION RESULTS', calls[1])
            self.assertEqual(runtime.workspace.read('model_scratch'), {"content": "remember for this turn", "ephemeral": True, "expires_after_turns": 1})
            self.assertEqual(runtime.last_model_memory_actions[0]["result"]["status"], "ok")
            audit = [json.loads(line) for line in (root / 'audit.jsonl').read_text().splitlines()]
            self.assertTrue(any(row.get("actor") == "model" for row in audit))


if __name__ == '__main__':
    unittest.main()
