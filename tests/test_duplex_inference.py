import threading
import time
import unittest

import torch

from src.ai.duplex_inference import DuplexTaskManager, NCMInferencePath
from src.ai.native.latent_experts import LatentExpertPool
from src.ai.native.model import CharTokenizer, TinyCharGRU


class DuplexInferenceTests(unittest.TestCase):
    def test_ncm_path_uses_single_pass_for_simple_requests(self):
        plan = NCMInferencePath().plan("What time is it?")
        self.assertEqual(plan["mode"], "single_pass")
        self.assertEqual(plan["stages"], ["coarse"])
        self.assertEqual(plan["context_limit"], 1)

    def test_ncm_path_expands_complex_requests_coarse_to_fine(self):
        plan = NCMInferencePath().plan(
            "Compare these architectures, identify constraints, explain trade-offs, "
            "then design and verify an implementation plan."
        )
        self.assertEqual(plan["mode"], "coarse_to_fine")
        self.assertEqual(plan["stages"], ["coarse", "structure", "detail", "verification"])
        self.assertGreaterEqual(plan["context_limit"], 3)

    def test_memory_volume_does_not_inflate_task_complexity(self):
        planner = NCMInferencePath()
        without_context = planner.plan("What time is it?")
        with_context = planner.plan("What time is it?", context_count=24, background_count=8)
        self.assertEqual(with_context["mode"], without_context["mode"])
        self.assertEqual(with_context["stages"], without_context["stages"])

    def test_repeated_verb_does_not_manufacture_multiple_reasoning_stages(self):
        planner = NCMInferencePath()
        plan = planner.plan("verify verify verify verify this result")
        self.assertEqual(plan["mode"], "single_pass")
        self.assertEqual(plan["intent_signal_count"], 1)

    def test_routing_context_does_not_duplicate_the_user_prompt(self):
        planner = NCMInferencePath()
        prompt = "Compare options, analyze constraints, design and implement a plan, then verify the result."
        plan = planner.plan(prompt, context_count=2, background_count=1)
        context = planner.build_routing_context(
            prompt, structural_inputs=["constraints"], detail_inputs=["evidence"], plan=plan,
        )
        self.assertNotIn(prompt, context)
        self.assertIn("constraints", context)
        self.assertIn("evidence", context)
        balanced = planner.build_routing_context(
            prompt, structural_inputs=["x" * 4000], detail_inputs=["y" * 4000],
            plan=plan, max_bytes=256,
        )
        self.assertIn("[NCM STRUCTURE]", balanced)
        self.assertIn("[NCM DETAIL]", balanced)
        self.assertIn("[NCM VERIFY]", balanced)
        self.assertLessEqual(len(balanced.encode("utf-8")), 256)

    def test_ncm_japanese_action_is_counted_once(self):
        plan = NCMInferencePath().plan("比較")
        self.assertAlmostEqual(plan["complexity"], 0.0879, places=4)

    def test_ncm_path_recognizes_japanese_reasoning_requests(self):
        plan = NCMInferencePath().plan("この構成を比較して分析し、設計・実装・検証してください")
        self.assertEqual(plan["mode"], "coarse_to_fine")
        self.assertIn("verification", plan["stages"])

    def test_refinement_stage_instructions_are_distinct_and_explicit(self):
        planner = NCMInferencePath()
        plan = planner.plan("Compare, analyze, design, implement, and verify this system.")
        self.assertEqual(plan["stages"], ["coarse", "structure", "detail", "verification"])
        instructions = [planner.stage_instruction(stage) for stage in plan["stages"]]
        self.assertEqual(len(set(instructions)), len(instructions))
        self.assertIn("draft", instructions[0].lower())
        self.assertIn("constraints", instructions[1].lower())
        self.assertIn("evidence", instructions[2].lower())
        self.assertIn("verification", instructions[3].lower())
        self.assertIn("final check", instructions[3].lower())

    def test_duplex_tasks_share_one_chat_callable_and_complete_asynchronously(self):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def chat(messages, **settings):
            calls.append((messages, settings))
            started.set()
            release.wait(2)
            return {"text": "background result", "finish_reason": "stop"}

        manager = DuplexTaskManager(chat, max_workers=1, max_pending=2)
        try:
            task = manager.submit("inspect the architecture", parent_prompt="design DC-M")
            self.assertTrue(started.wait(1))
            status = manager.poll(task["task_id"])
            self.assertEqual(status["status"], "running")
            self.assertTrue(status["shared_model"])
            self.assertEqual(status["model_instances"], 1)
            slot_state = manager.inspect()["peer_slots"]
            self.assertEqual(slot_state["counts"]["active"], 1)
            self.assertEqual(slot_state["counts"]["idle"], 2)
            release.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = manager.poll(task["task_id"])
                if status["status"] == "completed":
                    break
                time.sleep(0.01)
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["result"], "background result")
            self.assertGreaterEqual(status["duration_seconds"], 0.0)
            self.assertIsNotNone(status["peer_slot_id"])
            final_slots = manager.inspect()["peer_slots"]
            self.assertEqual(final_slots["counts"]["active"], 0)
            self.assertGreaterEqual(final_slots["counts"]["idle"], 2)
            self.assertEqual(len(calls), 1)
            collected = manager.collect_completed()
            self.assertEqual(len(collected), 1)
            self.assertEqual(collected[0]["result"], "background result")
            self.assertEqual(manager.collect_completed(), [])
        finally:
            release.set()
            manager.close()

    def test_duplex_task_queue_is_bounded(self):
        started = threading.Event()
        release = threading.Event()

        def chat(messages, **settings):
            started.set()
            release.wait(2)
            return {"text": "ok", "finish_reason": "stop"}

        manager = DuplexTaskManager(chat, max_workers=1, max_pending=1)
        try:
            first = manager.submit("first", parent_prompt="root")
            self.assertTrue(started.wait(1))
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                manager.submit("second", parent_prompt="root")
            self.assertEqual(manager.poll(first["task_id"])["status"], "running")
        finally:
            release.set()
            manager.close()

    def test_latent_expert_router_accepts_dynamic_context_without_new_expert_models(self):
        torch.manual_seed(17)
        pool = LatentExpertPool(hidden_dim=8, num_experts=4, top_k=2)
        states = torch.randn(2, 3, 8, requires_grad=True)
        route_context = torch.randn(2, 8, requires_grad=True)
        output, loss, stats = pool(states, routing_context=route_context)
        self.assertEqual(tuple(output.shape), (2, 3, 8))
        self.assertEqual(stats["valid_token_count"], 6)
        (output.square().mean() + loss).backward()
        self.assertIsNotNone(route_context.grad)
        self.assertIsNotNone(states.grad)

    def test_tiny_char_gru_accepts_separate_dynamic_routing_input(self):
        tokenizer = CharTokenizer.from_texts(["user question", "background evidence"])
        model = TinyCharGRU(
            vocab_size=tokenizer.vocab_size,
            embedding_dim=8,
            hidden_dim=16,
            latent_moe_enabled=True,
            expert_count=3,
            expert_top_k=2,
        )
        main = torch.tensor([tokenizer.encode("user question")], dtype=torch.long)
        context = torch.tensor([tokenizer.encode("background evidence")], dtype=torch.long)
        logits = model(main, routing_context_ids=context)
        self.assertEqual(tuple(logits.shape), (1, main.shape[1], tokenizer.vocab_size))
        self.assertIsNotNone(model.last_expert_stats)
        generated = model.generate_cached(
            "user question", tokenizer, max_new_tokens=2,
            routing_context="background evidence",
        )
        self.assertIsInstance(generated, str)
        ncm_generated = model.generate_ncm(
            "Compare, analyze, design, and verify this architecture.",
            tokenizer,
            structural_inputs=["constraints and dependencies"],
            detail_inputs=["background evidence"],
            max_new_tokens=2,
        )
        self.assertIsInstance(ncm_generated["text"], str)
        self.assertGreater(ncm_generated["routing_context_bytes"], 0)
        self.assertIn("verification", ncm_generated["inference_path"]["stages"])


if __name__ == "__main__":
    unittest.main()
