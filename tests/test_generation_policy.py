import tempfile
import unittest
from pathlib import Path

from src.agent_runtime import PersistentAgentRuntime
from src.foundations.execution.generation_policy import GenerationPolicyController
from src.foundations.memory.model_actions import (
    ModelMemoryActionGateway,
    memory_action_instruction,
)
from src.foundations.memory.workspace import MemoryWorkspace
from src.markdown_history_cache import MarkdownHistoryCache
from src.memory_reallocation import MemoryReallocationController


class GenerationPolicyTests(unittest.TestCase):
    def test_policy_modes_are_prompt_preferences_not_token_penalties(self):
        policy = GenerationPolicyController()
        result = policy.set_mode(
            "allow_repetition",
            justification="The task explicitly requests identical fixture rows.",
            evidence=["The task requests 8 identical rows."],
            expected_effect="Permit exact repetition when needed.",
        )
        self.assertEqual(result["mode"], "allow_repetition")
        self.assertFalse(result["logit_penalty_applied"])
        self.assertFalse(result["sampling_penalty_applied"])
        self.assertEqual(result["hard_guard"], "emergency_exact_cycle_only")
        self.assertFalse(result["guard_can_be_disabled"])

    def test_gateway_accepts_bounded_model_policy_action(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryReallocationController(
                MemoryWorkspace(), Path(directory) / "audit.jsonl"
            )
            policy = GenerationPolicyController()
            gateway = ModelMemoryActionGateway(
                memory, generation_policy_controller=policy
            )
            result = gateway.apply([{
                "action": "set_generation_policy",
                "mode": "prefer_progress",
                "justification": "The task requires distinct code cases.",
                "evidence": ["The requested cases must be unique."],
                "expected_effect": "Avoid unnecessary duplicate code.",
            }])
            self.assertEqual(result[0]["status"], "ok")
            self.assertEqual(policy.describe()["mode"], "prefer_progress")
            self.assertFalse(result[0]["logit_penalty_applied"])

    def test_gateway_inspection_returns_safe_self_improvement_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryReallocationController(
                MemoryWorkspace(), Path(directory) / "audit.jsonl"
            )
            policy = GenerationPolicyController()
            result = ModelMemoryActionGateway(
                memory, generation_policy_controller=policy
            ).apply([{"action": "inspect_state"}])[0]
            capabilities = result["system_capabilities"]
            self.assertIn("reconfigure_layout", capabilities["memory_actions"])
            self.assertEqual(
                capabilities["generation_policy"]["effect"],
                "subsequent_turn_prompt_conditioning_only",
            )
            self.assertFalse(capabilities["generation_policy"]["logit_or_sampling_penalty"])
            self.assertFalse(capabilities["hard_guards"]["model_can_disable"])
            self.assertFalse(capabilities["weight_control"]["direct_model_weight_mutation"])
            self.assertIn("rollback unless", capabilities["self_improvement_protocol"][-1])
            self.assertEqual(result["generation_policy"]["mode"], "balanced")

    def test_instruction_requires_baseline_and_rollback_before_self_improvement_claims(self):
        instruction = memory_action_instruction()
        self.assertIn("baseline", instruction)
        self.assertIn("rollback condition", instruction)
        self.assertIn("host-measured results", instruction)
        self.assertIn("cannot disable the emergency exact-cycle guard", instruction)

    def test_gateway_rejects_unconfigured_or_unsafe_policy_mutations(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryReallocationController(
                MemoryWorkspace(), Path(directory) / "audit.jsonl"
            )
            action = {
                "action": "set_generation_policy",
                "mode": "disable_guard",
                "justification": "unsafe",
                "evidence": ["unsafe"],
                "expected_effect": "disable all protections",
            }
            gateway = ModelMemoryActionGateway(
                memory, generation_policy_controller=GenerationPolicyController()
            )
            with self.assertRaises(ValueError):
                gateway.apply([{"action": "inspect_state", "unexpected": "ignored"}])
            with self.assertRaises(ValueError):
                gateway.apply([action])
            valid = {**action, "mode": "allow_repetition"}
            with self.assertRaises(PermissionError):
                ModelMemoryActionGateway(memory).apply([valid])

    def test_runtime_applies_selected_mode_to_subsequent_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            action_block = (
                '<dcm_memory_actions>{"actions":[{"action":"set_generation_policy",'
                '"mode":"prefer_progress","justification":"The task needs unique code cases.",'
                '"evidence":["The requested cases must be unique."],'
                '"expected_effect":"Avoid redundant output unless required."}]}'
                '</dcm_memory_actions>'
            )
            calls = []

            def infer(prompt):
                calls.append(prompt)
                if len(calls) == 1:
                    return "First answer. " + action_block
                return "Second answer."

            runtime = PersistentAgentRuntime(
                infer,
                memory_first=True,
                audit_path=root / "audit.jsonl",
                markdown_cache=MarkdownHistoryCache(root / "md"),
                model_memory_actions_enabled=True,
            )
            self.assertEqual(runtime.respond("make unique tests"), "First answer.")
            self.assertEqual(
                runtime.generation_policy_controller.describe()["mode"],
                "prefer_progress",
            )
            self.assertEqual(runtime.respond("continue"), "Second answer.")
            self.assertIn("Current generation mode: prefer_progress", calls[1])


if __name__ == "__main__":
    unittest.main()
