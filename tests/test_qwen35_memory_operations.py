import tempfile
import unittest
from pathlib import Path

from src.ai.external.dcm_memory_runtime import DCM01MemoryRuntime
from src.ai.external.provider import ExternalProviderSession
from src.foundations.execution.tool_gateway import ToolAuthorizationError
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class _Runner:
    def close(self):
        return None


class QwenMemoryOperationTests(unittest.TestCase):
    def profile(self):
        return {
            "schema_version": 1,
            "model": {
                "id": "qwen35-test", "architecture": "qwen35", "sha256": "a" * 64,
                "metadata_policy": {"immutable": True, "history_eligible": False,
                    "moe_routing_eligible": False, "adaptive_transform_eligible": False,
                    "weight_mutation_eligible": False},
            },
            "control": {"system_prompt": "DC-M01 test", "reasoning": "off"},
            "generation": {"max_tokens": 64, "temperature": 0.2, "top_p": 0.8,
                "top_k": 20, "presence_penalty": 0.0, "seed": 1},
            "memory": {"max_history": 8, "max_context_bytes": 12000},
        }

    def runtime(self, root):
        return DCM01MemoryRuntime(
            chat=lambda messages, **kwargs: {"text": "stored", "finish_reason": "stop"},
            memory_root=root,
            profile=self.profile(),
        )

    def test_memory_records_can_be_listed_edited_and_forgotten_without_model_inference(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = self.runtime(root)
            runtime.respond("My project is DC-M01.")
            before = runtime.memory_list()
            self.assertEqual(len(before), 1)
            turn = before[0]["turn"]

            edited = runtime.memory_edit(turn, prompt="My project is DC-M01 v2.", answer="stored revised")
            self.assertTrue(edited["updated"])
            self.assertEqual(runtime.memory_list()[0]["prompt"], "My project is DC-M01 v2.")

            forgotten = runtime.memory_forget(turn)
            self.assertTrue(forgotten["forgotten"])
            self.assertEqual(runtime.memory_list(), [])
            reopened = self.runtime(root)
            self.assertEqual(reopened.turn_count, 1)
            self.assertEqual(reopened.history, [])

    def test_memory_edit_and_forget_reject_unknown_turn(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = self.runtime(root)
            with self.assertRaises(KeyError):
                runtime.memory_edit(1, prompt="x", answer="y")
            with self.assertRaises(KeyError):
                runtime.memory_forget(1)

    def test_external_provider_routes_direct_memory_operations_to_dc_m01_memory(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = self.runtime(root)
            runtime.respond("My project is DC-M01.")
            policy = FeatureFreezeController(Path(root) / "feature-freeze.json")
            session = ExternalProviderSession(
                _Runner(), runtime, "qwen35-memory", freeze_policy=policy,
            )
            listed = session.handle({"action": "memory_list"})
            self.assertEqual(len(listed["memory"]), 1)
            turn = listed["memory"][0]["turn"]
            edit_request = {"action": "memory_edit", "turn": turn,
                            "prompt": "Updated fact", "answer": "Updated response"}
            forget_request = {"action": "memory_forget", "turn": turn}
            with self.assertRaises(ToolAuthorizationError):
                session.handle(edit_request)
            with self.assertRaises(ToolAuthorizationError):
                session.handle(forget_request)
            with self.assertRaises(ToolAuthorizationError):
                session.handle_host(forget_request)
            self.assertEqual(len(runtime.memory_list()), 1)

            policy.set_frozen(
                "model.session_state.manage", False,
                reason="host-approved logical memory edit and deletion test",
            )
            with self.assertRaises(ToolAuthorizationError):
                session.handle(edit_request)
            edited = session.handle_host(edit_request)
            self.assertTrue(edited["updated"])
            forgotten = session.handle_host(forget_request)
            self.assertTrue(forgotten["forgotten"])
            self.assertEqual(runtime.memory_list(), [])


if __name__ == "__main__":
    unittest.main()
