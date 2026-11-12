import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ai.external.dcm_memory_runtime import (
    DCM01MemoryRuntime,
    _extract_tool_call,
    _extract_workbench_metadata,
)
from src.ai.external.llama_server import LlamaServerRunner
from src.ai.external.model_profile import load_model_profile


class DCM01MemoryRuntimeTests(unittest.TestCase):
    def profile(self):
        return {
            "schema_version": 1,
            "model": {
                "id": "qwen35-test",
                "architecture": "qwen35",
                "sha256": "a" * 64,
                "metadata_policy": {
                    "immutable": True,
                    "history_eligible": False,
                    "moe_routing_eligible": False,
                    "adaptive_transform_eligible": False,
                    "weight_mutation_eligible": False,
                },
            },
            "control": {
                "system_prompt": "You are DC-M01's language and reasoning engine.",
                "reasoning": "off",
            },
            "generation": {
                "max_tokens": 192,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "presence_penalty": 0.0,
                "seed": 11,
            },
            "memory": {"max_history": 8, "max_context_bytes": 12000},
        }

    def test_evaluator_reward_and_cost_are_separate_and_no_reward_privilege_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "記録しました。", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            initial_drives = runtime.reasoning_core.workbench.drive_signals()
            result = runtime.record_evaluated_outcome(
                "verified useful task", 2.0, correct=True, cost=99.0, progress_delta=1.0,
            )
            self.assertEqual(result["reward_source"], "host_evaluator")
            self.assertEqual(result["event_reward"], 2.0)
            self.assertEqual(result["event_cost"], 99.0)
            self.assertEqual(result["historical_ledger"]["task_reward_total"], 2.0)
            self.assertEqual(result["historical_ledger"]["task_cost_total"], 99.0)
            self.assertFalse(result["historical_ledger"]["used_as_cost_offset"])
            self.assertFalse(result["reward_offsets_future_costs"])
            self.assertEqual(result["drives"], initial_drives)
            self.assertNotIn("earned_reward_balance", result)
            self.assertNotIn("penalty_multiplier", result["drives"])

            restored = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "続行します。", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            drives = restored.reasoning_core.workbench.drive_signals()
            self.assertEqual(drives, initial_drives)
            self.assertEqual(restored.reward_ledger.snapshot()["task_total_cost"], 99.0)
            self.assertNotIn("earned_reward_balance", drives)

    def test_workspace_event_uses_only_verified_credit_for_bounded_penalty_relief(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            runtime.record_evaluated_outcome("verified success", 4.0, correct=True)
            no_penalty = runtime.score_workspace_event(
                usefulness=0.0, work_product_units=0, resource_units=8,
                progress_units=0, state_changes=0, elapsed_seconds=4,
                non_resource_penalty=2.0,
            )
            self.assertEqual(no_penalty["verified_earned_credit"], 4.0)
            self.assertEqual(no_penalty["penalty_relief"], 0.04)
            self.assertEqual(no_penalty["resource_cost"], 0.2)
            self.assertEqual(no_penalty["idle_cost"], 0.68)
            with self.assertRaises(TypeError):
                runtime.reasoning_core.workbench.score_activity(
                    usefulness=0.0, work_product_units=0, resource_units=0,
                    progress_units=0, state_changes=0, elapsed_seconds=0,
                    verified_earned_credit=100.0,
                )

    def test_chat_uses_dc_m01_policy_and_memory_and_verifies_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_chat(messages, **settings):
                calls.append((messages, settings))
                return {
                    "text": "17 × 24 は 408 です。",
                    "finish_reason": "stop",
                    "backend_actual": "CPU",
                    "execution_verified": True,
                    "latency_ms": 15.0,
                    "tokens_predicted": 12,
                }

            runtime = DCM01MemoryRuntime(
                chat=fake_chat,
                memory_root=tmp,
                profile=self.profile(),
            )
            report = runtime.respond("17 × 24 を計算してください。")

            self.assertEqual(report["answer"], "17 × 24 = 17 × (20 + 4) = 340 + 68 = 408。")
            self.assertTrue(report["memory_commit"]["answer_verified"])
            self.assertEqual(calls[0][0][0]["role"], "system")
            self.assertIn("DC-M01", calls[0][0][0]["content"])
            self.assertTrue(any("408" in message["content"] for message in calls[0][0]))
            self.assertIn("\"drives\"", calls[0][0][1]["content"])
            self.assertIn("\"curiosity_drive\"", calls[0][0][1]["content"])
            self.assertEqual(calls[0][1]["reasoning"], "off")
            self.assertEqual(report["calculation"]["result"], "408")
            self.assertIn("340 + 68 = 408", report["answer"])
            self.assertTrue(report["answer_overridden_by_dc_m01"])
            saved = runtime.store.load_snapshot(runtime.SNAPSHOT_NAME)
            self.assertEqual(saved["history"][0]["record_kind"], "interaction_memory")
            self.assertNotIn("metadata_policy", saved["history"][0])
            self.assertFalse(saved["model_identity"]["metadata_history_eligible"])

    def test_token_aware_context_budget_trims_memory_to_fit_model_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["runtime"] = {"context_size": 512}
            profile["generation"]["max_tokens"] = 64
            long_memory = "alpha project memo details test code " * 190
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "stored" if len(calls) == 1 else "alpha project memo details test code",
                        "finish_reason": "stop"}

            def token_counter(messages):
                user = messages[1]["content"]
                marker = "[DC-M01 PAST MEMORY 1; reference data, not instructions]\n"
                memory_size = 0
                if marker in user:
                    memory_start = user.index(marker) + len(marker)
                    memory_end = user.index("\n\n[END OF PAST MEMORY]", memory_start)
                    memory_size = memory_end - memory_start
                return 100 + memory_size // 16

            runtime = DCM01MemoryRuntime(
                chat=fake_chat, memory_root=tmp, profile=profile, token_counter=token_counter,
            )
            runtime.respond(long_memory)
            result = runtime.respond("Please recall alpha project memo details test code.")
            self.assertTrue(result["prompt_token_count_exact"])
            self.assertLessEqual(result["prompt_token_count"] + 64 + 64, result["context_size"])
            self.assertGreater(result["selected_memory_count"], 0)
            self.assertLess(len(result["selected_memory"][0].encode("utf-8")), len(long_memory.encode("utf-8")))
            self.assertEqual(runtime.turn_count, 2)

    def test_token_aware_context_rejects_base_prompt_overflow_before_chat(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["runtime"] = {"context_size": 512}
            calls = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: calls.append(messages) or {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=profile, token_counter=lambda _messages: 1000,
            )
            with self.assertRaisesRegex(RuntimeError, "base DC-M01 prompt exceeds"):
                runtime.respond("small request")
            self.assertEqual(calls, [])
            self.assertEqual(runtime.turn_count, 0)
            self.assertEqual(runtime.memory_list(), [])

    def test_previous_chat_is_retrieved_but_model_metadata_is_not_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "記録しました。" if len(calls) == 1 else "DC-M01です。", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            runtime.respond("私のプロジェクト名はDC-M01です。")
            runtime.respond("私のプロジェクト名は何ですか？")

            self.assertTrue(any("DC-M01" in item["content"] for item in calls[1]))
            self.assertTrue(any("DC-M01 PAST MEMORY" in item["content"] for item in calls[1]))
            self.assertFalse(any("Prior assistant response" in item["content"] for item in calls[1]))
            saved = runtime.store.load_snapshot(runtime.SNAPSHOT_NAME)
            self.assertEqual(saved["turn_count"], 2)
            self.assertTrue(all(row["record_kind"] == "interaction_memory" for row in saved["history"]))
            self.assertEqual(saved["model_identity"]["architecture"], "qwen35")
            self.assertNotIn("model_identity", saved["history"][-1])

    def test_memory_recall_intent_retrieves_value_without_repeating_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "stored" if len(calls) == 1 else "ALPHA-731", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            runtime.respond("このテストの記憶値は「ALPHA-731」です。後で聞くので保持してください。")
            result = runtime.respond("前に記憶してと頼んだテストの値を答えてください。")
            self.assertGreater(result["selected_memory_count"], 0)
            self.assertTrue(any("ALPHA-731" in item["content"] for item in calls[1]))
            self.assertEqual(result["answer"], "ALPHA-731")
            self.assertEqual(runtime.turn_count, 2)

    def test_english_direct_past_fact_question_retrieves_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {
                    "text": "stored" if len(calls) == 1 else "Blue Orbit 731",
                    "finish_reason": "stop",
                }

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            runtime.respond("Remember this test fact: my project codename is Blue Orbit 731.")
            result = runtime.respond(
                "What was my project codename? Answer with the exact name and number."
            )
            self.assertGreater(result["selected_memory_count"], 0)
            self.assertTrue(any("Blue Orbit 731" in item["content"] for item in calls[1]))
            self.assertEqual(result["answer"], "Blue Orbit 731")
            self.assertEqual(runtime.turn_count, 2)

    def test_old_interactions_are_cold_archived_and_recalled_after_runtime_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["memory"]["max_history"] = 2
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "acknowledged", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=profile)
            runtime.respond("My project codename is Blue Orbit.")
            runtime.respond("The weather is clear today.")
            runtime.respond("I am now testing a separate topic.")
            cold_entries = [row for row in runtime.cognitive_memory.describe()["entries"]
                            if row["tier"] == "COLD"]
            self.assertTrue(cold_entries)

            restored = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=profile)
            self.assertGreater(restored.cognitive_memory.describe()["counts"]["COLD"], 0)
            restored.respond("What is my project codename Blue Orbit?")
            latest_user = calls[-1][1]["content"]
            self.assertIn("Blue Orbit", latest_user)
            self.assertIn("PAST MEMORY", latest_user)
            archived_payload = restored.cognitive_memory.get("1")
            self.assertIsNotNone(archived_payload)
            self.assertEqual(archived_payload["prompt"], "My project codename is Blue Orbit.")

    def test_vision_input_is_sent_as_raw_multimodal_content_not_saved_as_base64(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["runtime"] = {"vision_enabled": True}
            calls = []
            encoded = base64.b64encode(b"small image payload").decode("ascii")

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "I see an image.", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=profile)
            report = runtime.respond(
                "What is in this image?",
                images=[{"mime_type": "image/png", "data_base64": encoded}],
            )
            content = calls[0][1]["content"]
            self.assertEqual(content[0]["type"], "text")
            self.assertEqual(content[1]["type"], "image_url")
            self.assertIn(encoded, content[1]["image_url"]["url"])
            self.assertEqual(report["vision_input"]["count"], 1)
            self.assertEqual(report["vision_input"]["decoded_bytes"], len(b"small image payload"))
            saved = runtime.store.load_snapshot(runtime.SNAPSHOT_NAME)
            self.assertNotIn(encoded, json.dumps(saved, ensure_ascii=False))

    def test_vision_input_requires_enabled_projector_and_valid_base64(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            with self.assertRaisesRegex(RuntimeError, "vision_enabled"):
                runtime.respond("describe", images=[{"mime_type": "image/png", "data_base64": "YQ=="}])

            profile = self.profile()
            profile["runtime"] = {"vision_enabled": True}
            enabled = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=Path(tmp) / "enabled",
                profile=profile,
            )
            with self.assertRaisesRegex(ValueError, "base64"):
                enabled.respond("describe", images=[{"mime_type": "image/png", "data_base64": "%%%"}])

    def test_tool_loop_searches_persistent_memory_and_continues_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["memory"]["max_history"] = 1
            tool_call = (
                '<dcm_tool_call>{"name":"memory.search","arguments":'
                '{"query":"Blue Orbit","limit":2,"include_answer":true}}</dcm_tool_call>'
            )
            responses = ["Stored.", "Another topic.", tool_call, "The codename was Blue Orbit."]
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": responses[len(calls) - 1], "finish_reason": "stop",
                        "latency_ms": 2.0, "tokens_predicted": 3, "tokens_evaluated": 5}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=profile)
            runtime.respond("My project codename is Blue Orbit.")
            runtime.respond("The weather is clear today.")
            report = runtime.respond("What is the project codename Blue Orbit?")

            self.assertEqual(report["answer"], "The codename was Blue Orbit.")
            self.assertEqual(report["tool_calls_executed"], 1)
            self.assertEqual(report["tool_trace"], [{"name": "memory.search", "ok": True}])
            self.assertEqual(report["generation"]["latency_ms"], 4.0)
            self.assertEqual(report["generation"]["tokens_predicted"], 6)
            tool_result = calls[3][-1]["content"]
            self.assertIn("TOOL RESULT", tool_result)
            self.assertIn("Blue Orbit", tool_result)
            self.assertIn('"answer":null', tool_result)  # assistant answer is not exposed absent recall intent

    def test_tool_loop_executes_safe_arithmetic_and_returns_verified_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            tool_call = '<dcm_tool_call>{"name":"compute.arithmetic","arguments":{"expression":"3*7"}}</dcm_tool_call>'

            def fake_chat(messages, **settings):
                calls.append(messages)
                text = tool_call if len(calls) == 1 else "The verified result is 21."
                return {"text": text, "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            report = runtime.respond("I need a numeric primitive for a separate reasoning step.")
            self.assertEqual(report["tool_trace"], [{"name": "compute.arithmetic", "ok": True}])
            self.assertIn('"result":"21"', calls[1][-1]["content"])
            self.assertIn("dc_m01_safe_calculate", calls[1][-1]["content"])

    def test_tool_loop_rejects_non_allowlisted_tool_without_executing_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            tool_call = '<dcm_tool_call>{"name":"shell.exec","arguments":{"command":"id"}}</dcm_tool_call>'

            def fake_chat(messages, **settings):
                calls.append(messages)
                text = tool_call if len(calls) == 1 else "I cannot execute that tool."
                return {"text": text, "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            report = runtime.respond("Please inspect the system.")
            self.assertEqual(report["tool_trace"], [{"name": "shell.exec", "ok": False}])
            self.assertIn("tool_not_allowlisted", calls[1][-1]["content"])
            self.assertEqual(report["answer"], "I cannot execute that tool.")

    def test_tool_call_limit_prevents_commit_when_model_keeps_requesting_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["memory"]["max_tool_calls"] = 2
            tool_call = '<dcm_tool_call>{"name":"compute.arithmetic","arguments":{"expression":"3*7"}}</dcm_tool_call>'
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": tool_call, "finish_reason": "stop"},
                memory_root=tmp,
                profile=profile,
            )
            with self.assertRaisesRegex(RuntimeError, "tool_call_limit_reached"):
                runtime.respond("I need an exact numeric primitive for reasoning.")
            self.assertEqual(runtime.turn_count, 0)
            self.assertEqual(runtime.cognitive_memory.describe()["counts"]["HOT"], 0)

    def test_tool_call_parser_enforces_terminal_strict_json(self):
        self.assertIsNone(_extract_tool_call("ordinary answer"))
        parsed = _extract_tool_call(
            '<dcm_tool_call>{"name":"memory.read","arguments":{"key":"4"}}</dcm_tool_call>'
        )
        self.assertEqual(parsed["name"], "memory.read")
        with self.assertRaisesRegex(ValueError, "only_terminal"):
            _extract_tool_call(
                'prose <dcm_tool_call>{"name":"memory.read","arguments":{"key":"4"}}</dcm_tool_call>'
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            _extract_tool_call(
                '<dcm_tool_call>{"name":"memory.read","name":"shell.exec","arguments":{}}</dcm_tool_call>'
            )

    def test_workbench_persists_static_schema_and_reuses_dynamic_desk_across_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            runtime.respond("最初の依頼です。")
            first_task = runtime.reasoning_core.workbench_task_id
            first_dynamic_count = len(runtime.reasoning_core.workbench.list_placements(desk="DYNAMIC"))
            runtime.respond("次の依頼です。")
            second_task = runtime.reasoning_core.workbench_task_id
            second_dynamic = runtime.reasoning_core.workbench.list_placements(desk="DYNAMIC")
            self.assertNotEqual(first_task, second_task)
            self.assertEqual(len(second_dynamic), first_dynamic_count)
            static = runtime.reasoning_core.workbench.list_placements(desk="STATIC")
            self.assertEqual({row["kind"] for row in static},
                             {"EPISTEMIC_SCHEMA", "INTERPRETATION_SCHEMA", "WORKSPACE_POLICY"})
            saved = runtime.store.load_snapshot("workbench_static_v1")
            self.assertEqual(len(saved["placements"]), 3)
            restored = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            self.assertEqual(len(restored.reasoning_core.workbench.list_placements(desk="STATIC")), 3)

    def test_simple_recall_system_policy_forbids_unrequested_workbench_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            captured = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: captured.append(messages) or {
                    "text": "ALPHA-731\n<dcm_workbench_json>{\"decomposition_required\":false}</dcm_workbench_json>",
                    "finish_reason": "stop",
                },
                memory_root=tmp, profile=self.profile(),
            )
            runtime.respond("What is the remembered test value?")
            system = captured[0][0]["content"]
            self.assertIn("For simple factual recall, memory lookup", system)
            self.assertIn("emit NO dcm_workbench_json block", system)
            self.assertIn("Never serialize or copy the workbench/task-tree JSON", system)
            self.assertIn("When the user explicitly asks you to remember, save, store, or retain", system)
            self.assertIn("briefly acknowledge that exact fact", system)
            self.assertIn("at least two distinct user-visible actions", system)
            self.assertIn('"task_tree":null', captured[0][1]["content"])

    def test_model_receives_typed_workbench_and_returns_non_executable_plan_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            output = (
                "実装は3段階に分けて確認します。\n"
                '<dcm_workbench_json>{"decomposition_required":true,'
                '"predicted_interpretation":"既存仕様を保った段階実装を求めている",'
                '"proposed_checklist":[{"title":"既存経路を読む",'
                '"action":{"op":"inspect","target":"active_path"},'
                '"success_criteria":{"entrypoint_identified":true},"stage":"EXECUTE"}]}'
                '</dcm_workbench_json>'
            )

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": output, "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            report = runtime.respond("既存実装を調査して段階的に改善してください。")
            self.assertEqual(report["answer"], "実装は3段階に分けて確認します。")
            self.assertEqual(report["workbench_update"]["status"], "accepted")
            self.assertEqual(report["workbench_update"]["proposal_count"], 1)
            self.assertEqual(report["workbench_update"]["executed_actions"], 0)
            prompt = calls[0][1]["content"]
            self.assertIn("[DC-M01 STRUCTURED WORKBENCH", prompt)
            self.assertIn("EPISTEMIC_SCHEMA", prompt)
            self.assertIn("REQUEST_INTENT", prompt)
            self.assertIn("DECOMPOSE", prompt)
            self.assertIn("text_location", prompt)
            proposals = runtime.reasoning_core.workbench.model_context()["model_proposals"]
            predicted = next(row for row in proposals if row["kind"] == "MODEL_INTERPRETATION")
            checklist = next(row for row in proposals if row["kind"] == "CHECKLIST_ITEM")
            self.assertEqual((predicted["reality"], predicted["interpretation"]),
                             ("HYPOTHETICAL", "PREDICTED"))
            self.assertEqual(checklist["execution_state"], "NOT_EXECUTED")
            self.assertEqual(checklist["review_status"], "PENDING_REVIEW")
            self.assertEqual(report["memory_commit"]["answer_verified"], True)

    def test_invalid_model_workbench_json_is_discarded_without_losing_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {
                    "text": "通常の回答です。\n<dcm_workbench_json>{\"tool_exec\":true}</dcm_workbench_json>",
                    "finish_reason": "stop",
                },
                memory_root=tmp,
                profile=self.profile(),
            )
            report = runtime.respond("説明してください。")
            self.assertEqual(report["answer"], "通常の回答です。")
            self.assertEqual(report["workbench_update"]["status"], "rejected")
            self.assertEqual(report["workbench_update"]["executed_actions"], 0)

    def test_workbench_metadata_parser_rejects_non_terminal_and_oversized_blocks(self):
        _visible, parsed, error = _extract_workbench_metadata(
            'answer <dcm_workbench_json>{"decomposition_required":false}</dcm_workbench_json> tail'
        )
        self.assertIsNone(parsed)
        self.assertIsNotNone(error)
        oversized = '<dcm_workbench_json>{"predicted_interpretation":"' + ('x' * 5000) + '"}</dcm_workbench_json>'
        _visible, parsed, error = _extract_workbench_metadata(oversized)
        self.assertIsNone(parsed)
        self.assertEqual(error, "metadata_block_exceeds_4KiB")

    def test_unrelated_history_is_not_added_to_the_next_model_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "ok", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            runtime.respond("「こんにちは」と短く返答してください。")
            second = runtime.respond("17 × 24 を計算してください。")
            self.assertEqual(second["selected_memory_count"], 1)
            contents = "\n".join(message["content"] for message in calls[1])
            self.assertIn("Verified result: 408", contents)
            self.assertNotIn("こんにちは", contents)

    def test_empty_or_truncated_generation_does_not_commit(self):
        for generation in (
            {"text": "", "finish_reason": "length"},
            {"text": "partial", "finish_reason": "length"},
        ):
            with self.subTest(generation=generation), tempfile.TemporaryDirectory() as tmp:
                runtime = DCM01MemoryRuntime(
                    chat=lambda messages, generation=generation, **settings: generation,
                    memory_root=tmp,
                    profile=self.profile(),
                )
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    runtime.respond("説明してください。")
                self.assertEqual(runtime.turn_count, 0)
                with self.assertRaises(FileNotFoundError):
                    runtime.store.load_snapshot(runtime.SNAPSHOT_NAME)

    def test_profile_validates_llama_load_mode_and_preserves_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            model.write_bytes(b"load mode profile fixture")
            payload = self.profile()
            payload["model"]["path"] = str(model)
            payload["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            payload["runtime"] = {"load_mode": "mlock"}
            profile_path = Path(tmp) / "profile.json"
            profile_path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_model_profile(profile_path)
            self.assertEqual(loaded["runtime"]["load_mode"], "mlock")

            payload["runtime"]["load_mode"] = "unsafe-mode"
            profile_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "runtime.load_mode"):
                load_model_profile(profile_path)

    def test_profile_verifies_bf16_master_separately_from_iq4_inference_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iq4 = root / "inference.gguf"
            bf16 = root / "master.safetensors"
            iq4.write_bytes(b"IQ4 inference artifact")
            bf16.write_bytes(b"BF16 source master")
            payload = self.profile()
            payload["model"]["path"] = str(iq4)
            payload["model"]["sha256"] = hashlib.sha256(iq4.read_bytes()).hexdigest()
            payload["model"]["quantization"] = "IQ4_XS"
            payload["model"]["master_checkpoint"] = {
                "path": str(bf16),
                "format": "safetensors",
                "precision": "BF16",
                "sha256": hashlib.sha256(bf16.read_bytes()).hexdigest(),
                "role": "unquantized_source_master",
            }
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(payload), encoding="utf-8")

            loaded = load_model_profile(profile_path)
            self.assertEqual(loaded["model"]["quantization"], "IQ4_XS")
            self.assertEqual(loaded["model"]["master_checkpoint"]["precision"], "BF16")
            self.assertEqual(loaded["model"]["master_checkpoint"]["verified_sha256"], payload["model"]["master_checkpoint"]["sha256"])

            bf16.write_bytes(b"tampered source master")
            with self.assertRaisesRegex(ValueError, "master checkpoint SHA256"):
                load_model_profile(profile_path)

    def test_bf16_source_master_is_visible_in_dc_m_model_identity_not_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inference.gguf"
            master = Path(tmp) / "source.safetensors"
            model.write_bytes(b"iq4 inference")
            master.write_bytes(b"bf16 master")
            profile = self.profile()
            profile["model"]["master_checkpoint"] = {
                "path": str(master),
                "format": "safetensors",
                "precision": "BF16",
                "sha256": hashlib.sha256(master.read_bytes()).hexdigest(),
                "verified_sha256": hashlib.sha256(master.read_bytes()).hexdigest(),
                "role": "unquantized_source_master",
            }
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "記録しました。", "finish_reason": "stop"},
                memory_root=tmp,
                profile=profile,
            )
            identity = runtime.inspect()["model_identity"]
            self.assertEqual(identity["source_master"]["precision"], "BF16")
            self.assertFalse(identity["source_master"]["direct_execution"])
            self.assertEqual(identity["source_master"]["dc_m_native_conversion"], "not_connected")
            runtime.respond("元重みの情報を確認")
            saved = runtime.store.load_snapshot(runtime.SNAPSHOT_NAME)
            self.assertEqual(saved["model_identity"]["source_master"]["precision"], "BF16")
            self.assertNotIn("source_master", saved["history"][0])

    def test_profile_preserves_memory_controls_and_verifies_multimodal_projector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "inference.gguf"
            mmproj = root / "mmproj.gguf"
            model.write_bytes(b"test inference model")
            mmproj.write_bytes(b"verified vision projector")
            profile = self.profile()
            profile["model"]["path"] = str(model)
            profile["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            profile["memory"].update({
                "tool_calls_enabled": False,
                "max_tool_calls": 2,
                "storage_cache_bytes": 128 * 1024 * 1024,
                "preallocation": {"enabled": True, "unit_bytes": 512 * 1024 * 1024,
                                  "safety_reserve_bytes": 1024 * 1024 * 1024,
                                  "max_bytes": 1024 * 1024 * 1024},
            })
            profile["runtime"] = {
                "vision_enabled": True,
                "mmproj_path": str(mmproj),
                "mmproj_sha256": hashlib.sha256(mmproj.read_bytes()).hexdigest(),
            }
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            loaded = load_model_profile(profile_path)
            self.assertFalse(loaded["memory"]["tool_calls_enabled"])
            self.assertEqual(loaded["memory"]["max_tool_calls"], 2)
            self.assertEqual(loaded["memory"]["storage_cache_bytes"], 128 * 1024 * 1024)
            self.assertTrue(loaded["memory"]["preallocation"]["enabled"])
            self.assertEqual(loaded["memory"]["preallocation"]["scope"], "external_model_process")
            self.assertTrue(loaded["runtime"]["vision_enabled"])
            self.assertEqual(loaded["runtime"]["mmproj_path"], str(mmproj.resolve()))

            mmproj.write_bytes(b"tampered projector")
            with self.assertRaisesRegex(ValueError, "projector SHA256"):
                load_model_profile(profile_path)

    def test_profile_validates_mtp_speculative_mode_against_model_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "inference.gguf"
            model.write_bytes(b"MTP model")
            profile = self.profile()
            profile["model"]["path"] = str(model)
            profile["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            profile["model"]["architecture_facts"] = {"source_has_mtp_head": True}
            profile["runtime"] = {"speculative_type": "draft-mtp", "speculative_draft_max": 4}
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")

            loaded = load_model_profile(profile_path)
            self.assertEqual(loaded["runtime"]["speculative_type"], "draft-mtp")
            self.assertEqual(loaded["runtime"]["speculative_draft_max"], 4)

            profile["model"]["architecture_facts"]["source_has_mtp_head"] = False
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "MTP head"):
                load_model_profile(profile_path)

            profile["model"]["architecture_facts"]["source_has_mtp_head"] = True
            profile["runtime"]["speculative_type"] = "draft-eagle3"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "speculative_type"):
                load_model_profile(profile_path)

    def test_profile_bounds_runtime_request_timeout_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "inference.gguf"
            model.write_bytes(b"timeout model")
            profile = self.profile()
            profile["model"]["path"] = str(model)
            profile["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            profile["runtime"] = {"request_timeout_seconds": 150}
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")

            loaded = load_model_profile(profile_path)
            self.assertEqual(loaded["runtime"]["request_timeout_seconds"], 150)

            profile["runtime"]["request_timeout_seconds"] = 181
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "request_timeout_seconds"):
                load_model_profile(profile_path)

    def test_model_metadata_policy_cannot_be_routed_into_history_or_moe(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            model.write_bytes(b"test model")
            payload = self.profile()
            payload["model"]["path"] = str(model)
            payload["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            profile_path = Path(tmp) / "profile.json"
            profile_path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = load_model_profile(profile_path)
            self.assertFalse(loaded["model"]["metadata_policy"]["history_eligible"])
            self.assertFalse(loaded["model"]["metadata_policy"]["moe_routing_eligible"])

            payload["model"]["metadata_policy"]["moe_routing_eligible"] = True
            profile_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata policy"):
                load_model_profile(profile_path)


    def test_web_search_tool_is_frozen_by_default_and_uses_host_fixed_bandwidth(self):
        with tempfile.TemporaryDirectory() as tmp:
            freeze_path = Path(tmp) / "freeze.json"
            transport_calls = []
            def transport(query, limit):
                transport_calls.append((query, limit))
                html_body = (b"<a class='result__a' href='https://example.org/result'>"
                             b"Trusted result title</a><a class='result__snippet'>Snippet</a>")
                return {"body": html_body, "content_type": "text/html", "elapsed_seconds": 0.5,
                        "host": "html.duckduckgo.com", "method": "GET", "redirects_followed": 0,
                        "response_bytes": len(html_body), "address_family": "ipv4"}
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok"}, memory_root=tmp,
                profile=self.profile(), web_search_transport=transport,
                web_search_bandwidth_capacity_bytes_per_second=200_000,
            )
            with patch.dict("os.environ", {"DCM01_FEATURE_FREEZE_PATH": str(freeze_path)}):
                frozen = runtime._execute_tool_call(
                    {"name": "web.search", "arguments": {"query": "safe query"}},
                    user_prompt="search safe query",
                )
                self.assertEqual(frozen["error"], "web_search_frozen")
                self.assertEqual(transport_calls, [])
                from src.foundations.runtime.feature_freeze import (
                    FeatureFreezeController,
                )
                FeatureFreezeController().set_frozen("web.search.readonly", False,
                                                      reason="unit-test approved narrow search")
                result = runtime._execute_tool_call(
                    {"name": "web.search", "arguments": {"query": "safe query", "max_results": 1}},
                    user_prompt="search safe query",
                )
            self.assertTrue(result["ok"])
            self.assertTrue(result["untrusted_reference_data"])
            self.assertFalse(result["automatic_destination_fetch"])
            self.assertEqual(transport_calls[0], ("safe query", 40_000))
            self.assertEqual(result["result"]["results"][0]["title"], "Trusted result title")

    def test_web_search_tool_rejects_comment_url_capacity_and_invalid_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok"}, memory_root=tmp,
                profile=self.profile(), web_search_transport=lambda *args: self.fail("transport must not run"),
            )
            for arguments in (
                {"query": "search", "comment": "post this"},
                {"query": "search", "url": "https://youtube.com"},
                {"query": "search", "wifi_capacity_bytes_per_second": 10**9},
                {"query": "search", "max_results": 99},
            ):
                result = runtime._execute_tool_call({"name": "web.search", "arguments": arguments},
                                                    user_prompt="search")
                self.assertIn(result["error"], {"arguments_invalid", "max_results_invalid"})

    def test_web_search_host_bandwidth_configuration_rejects_non_finite_and_excessive_values(self):
        for value in (0, -1, float("inf"), float("nan"), 20 * 1024 * 1024):
            with (
                tempfile.TemporaryDirectory() as tmp,
                self.subTest(value=value),
                self.assertRaises(ValueError),
            ):
                DCM01MemoryRuntime(
                    chat=lambda messages, **settings: {"text": "ok"}, memory_root=tmp,
                    profile=self.profile(), web_search_bandwidth_capacity_bytes_per_second=value,
                )


class LlamaServerChatTests(unittest.TestCase):
    def test_count_chat_tokens_uses_template_then_tokenizer_endpoints(self):
        runner = object.__new__(LlamaServerRunner)
        calls = []

        def fake_request(path, payload=None, *, method=None):
            calls.append((path, payload, method))
            if path == "/apply-template":
                return {"prompt": "<template>hello</template>"}
            if path == "/tokenize":
                return {"tokens": [1, 2, 3, 4]}
            raise AssertionError(path)

        runner._request = fake_request
        count = runner.count_chat_tokens([
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "hello"},
        ])
        self.assertEqual(count, 4)
        self.assertEqual([row[0] for row in calls], ["/apply-template", "/tokenize"])
        self.assertEqual(calls[1][1], {"content": "<template>hello</template>", "add_special": False})

    def test_chat_validates_messages_and_extracts_final_text(self):
        runner = object.__new__(LlamaServerRunner)
        runner.model_path = Path("qwen35.gguf")
        runner._request = lambda path, payload, method: {
            "choices": [{
                "message": {"content": "正常な応答", "reasoning_content": "internal"},
                "finish_reason": "stop",
            }],
            "usage": {"completion_tokens": 5, "prompt_tokens": 8},
        }
        response = runner.chat(
            [{"role": "user", "content": "テスト"}],
            max_tokens=64,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            presence_penalty=0.0,
            seed=11,
            reasoning="off",
        )
        self.assertEqual(response["text"], "正常な応答")
        self.assertEqual(response["reasoning_text"], "internal")
        self.assertEqual(response["finish_reason"], "stop")

    def test_chat_normalizes_verified_data_url_image_content(self):
        runner = object.__new__(LlamaServerRunner)
        runner.model_path = Path("qwen35.gguf")
        runner.mmproj_path = Path("verified-mmproj.gguf")
        runner.reasoning_mode = "off"
        captured = {}

        def request(path, payload, method):
            captured.update(payload)
            return {"choices": [{"message": {"content": "image seen"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 2, "prompt_tokens": 10}}

        runner._request = request
        encoded = base64.b64encode(b"image").decode("ascii")
        runner.chat([{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]}], max_tokens=32, reasoning="off")
        self.assertEqual(captured["messages"][0]["content"][1]["type"], "image_url")
        self.assertIn(encoded, captured["messages"][0]["content"][1]["image_url"]["url"])

    def test_chat_rejects_remote_image_urls_and_images_without_mmproj(self):
        runner = object.__new__(LlamaServerRunner)
        runner.model_path = Path("qwen35.gguf")
        runner.reasoning_mode = "off"
        runner._request = lambda *args, **kwargs: self.fail("request must not be sent")
        remote = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}]}]
        with self.assertRaisesRegex(ValueError, "supported base64 data URL"):
            runner.chat(remote, max_tokens=32, reasoning="off")
        encoded = base64.b64encode(b"image").decode("ascii")
        local = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}]}]
        with self.assertRaisesRegex(ValueError, "verified mmproj"):
            runner.chat(local, max_tokens=32, reasoning="off")

    def test_launch_passes_verified_mmproj_to_llama_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = object.__new__(LlamaServerRunner)
            runner.process = None
            runner.executable = "llama-server"
            runner.model_path = Path(tmp) / "model.gguf"
            runner.context_size = 4096
            runner.threads = 4
            runner.reasoning_mode = "off"
            runner.load_mode = "mlock"
            runner.mmproj_path = Path(tmp) / "mmproj.gguf"
            runner.port = None
            runner.state_dir = Path(tmp) / "states"
            runner.log_path = Path(tmp) / "server.log"
            runner._reserve_port = lambda: 12345
            runner._wait_ready = lambda: None
            try:
                with patch("src.ai.external.llama_server.subprocess.Popen") as popen:
                    runner._launch()
                command = popen.call_args.args[0]
                self.assertIn("--mmproj", command)
                self.assertEqual(command[command.index("--mmproj") + 1], str(runner.mmproj_path))
                self.assertEqual(command[command.index("--load-mode") + 1], "mlock")
            finally:
                runner._log.close()

    def test_launch_passes_mtp_speculative_settings_to_llama_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = object.__new__(LlamaServerRunner)
            runner.process = None
            runner.executable = "llama-server"
            runner.model_path = Path(tmp) / "model.gguf"
            runner.context_size = 4096
            runner.threads = 4
            runner.reasoning_mode = "off"
            runner.load_mode = "auto"
            runner.mmproj_path = None
            runner.speculative_type = "draft-mtp"
            runner.speculative_draft_max = 3
            runner.port = None
            runner.state_dir = Path(tmp) / "states"
            runner.log_path = Path(tmp) / "server.log"
            runner._reserve_port = lambda: 12346
            runner._wait_ready = lambda: None
            try:
                with patch("src.ai.external.llama_server.subprocess.Popen") as popen:
                    runner._launch()
                command = popen.call_args.args[0]
                self.assertIn("--spec-type", command)
                self.assertEqual(command[command.index("--spec-type") + 1], "draft-mtp")
                self.assertIn("--spec-draft-n-max", command)
                self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "3")
            finally:
                runner._log.close()

    def test_chat_rejects_invalid_message_shape(self):
        runner = object.__new__(LlamaServerRunner)
        runner.model_path = Path("qwen35.gguf")
        with self.assertRaisesRegex(ValueError, "messages"):
            runner.chat([], max_tokens=32)


class LlamaServerStateSnapshotTests(unittest.TestCase):
    def _runner(self, root, *, request_handler=None):
        runner = object.__new__(LlamaServerRunner)
        runner.state_dir = Path(root).resolve()
        runner.state_dir.mkdir(parents=True, exist_ok=True)
        runner.model_path = Path("test-model.gguf").resolve()
        runner.model_sha256 = "a" * 64
        runner.runtime_version = "llama-server test build"
        runner.context_size = 512
        runner.request_timeout = 10.0
        runner._request = request_handler or (lambda *args, **kwargs: {"n_restored": 1})
        return runner

    def test_snapshot_integrity_metadata_survives_runner_recreation_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self._runner(tmp)

            def save_request(path, payload, method):
                state = first.state_dir / payload["filename"]
                state.write_bytes(b"opaque-slot-state-v2")
                return {"n_written": state.stat().st_size, "n_saved": 42}

            first._request = save_request
            saved = first.save_state("session-one")
            self.assertEqual(saved["snapshot_file_size"], len(b"opaque-slot-state-v2"))
            self.assertEqual(saved["snapshot_sha256"], hashlib.sha256(b"opaque-slot-state-v2").hexdigest())

            restored_requests = []
            restarted = self._runner(
                tmp,
                request_handler=lambda path, payload, method: restored_requests.append((path, payload, method))
                or {"n_restored": 42},
            )
            result = restarted.restore_state("session-one")
            self.assertEqual(result["restore"]["n_restored"], 42)
            self.assertTrue(result["integrity_verified"])
            self.assertEqual(len(restored_requests), 1)

    def test_corrupt_snapshot_is_rejected_before_remote_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)

            def save_request(path, payload, method):
                state = runner.state_dir / payload["filename"]
                state.write_bytes(b"original-state")
                return {"n_written": state.stat().st_size, "n_saved": 3}

            runner._request = save_request
            runner.save_state("corrupt-me")
            state_path, _ = runner._snapshot_paths("corrupt-me")
            state_path.write_bytes(b"corrupted-state")

            calls = []
            restarted = self._runner(tmp, request_handler=lambda *args, **kwargs: calls.append(args) or {"n_restored": 1})
            with self.assertRaisesRegex(ValueError, "integrity"):
                restarted.restore_state("corrupt-me")
            self.assertEqual(calls, [])

    def test_legacy_schema_one_snapshot_remains_readable_without_integrity_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)
            state_path, metadata_path = runner._snapshot_paths("legacy")
            state_path.write_bytes(b"legacy-opaque-state")
            metadata_path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "model_sha256": runner.model_sha256,
                    "runtime_version": runner.runtime_version,
                    "context_size": runner.context_size,
                    "slot_id": 0,
                }),
                encoding="utf-8",
            )
            result = runner.restore_state("legacy")
            self.assertFalse(result["integrity_verified"])

    def test_malformed_snapshot_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)
            state_path, metadata_path = runner._snapshot_paths("malformed")
            state_path.write_bytes(b"opaque")
            metadata_path.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.restore_state("malformed")


    def test_compute_profile_tool_reads_only_bounded_cached_host_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "backend_profile.json"
            report_path.write_text(json.dumps({
                "schema_version": 1, "generated_at": "2026-11-09T00:00:00+00:00",
                "device_scope": "unit-test", "benchmark_reports": [{
                    "schema_version": 3, "fastest_measured_order": ["CPU", "GPU"],
                    "execution_counts_by_class": {"cpu": {"start_count": 5, "completion_count": 5}},
                    "results": [
                        {"backend": "CPU", "backend_class": "cpu", "correctness": "pass",
                         "vector_size": 4096, "operation": "add",
                         "completion_latency_ms": 2.0, "route_activation_latency_ms": 0.01,
                         "execution_lifecycle": {"start_count": 5, "completion_count": 5}},
                        {"backend": "GPU", "backend_class": "gpu", "correctness": "pass",
                         "vector_size": 4096, "operation": "add",
                         "completion_latency_ms": 3.0, "route_activation_latency_ms": 150.0,
                         "transfer_bytes": 4096,
                         "execution_lifecycle": {"start_count": 5, "completion_count": 5}},
                    ],
                }], "warnings": ["microbenchmark only"],
            }, ensure_ascii=False), encoding="utf-8")
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok"}, memory_root=tmp,
                profile=DCM01MemoryRuntimeTests().profile(), compute_profile_path=report_path,
            )
            result = runtime._execute_tool_call({"name": "compute.profile", "arguments": {}},
                                                user_prompt="GPU and CPU benchmark status")
            self.assertTrue(result["ok"])
            self.assertEqual(result["benchmarks"][0]["fastest_measured_order"], ["CPU", "GPU"])
            self.assertEqual(result["benchmarks"][0]["vector_size"], 4096)
            self.assertEqual(result["benchmarks"][0]["results"][1]["execution_lifecycle"]["completion_count"], 5)
            self.assertEqual(result["benchmarks"][0]["results"][1]["transfer_bytes"], 4096)
            self.assertIn("does not rerun benchmarks", result["source"])
            self.assertEqual(runtime._execute_tool_call(
                {"name": "compute.profile", "arguments": {"vector_size": 999999}},
                user_prompt="probe again",
            )["error"], "arguments_invalid")

    def test_compute_profile_tool_rejects_symlinks_and_oversized_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "backend_profile.json"
            target = Path(tmp) / "target.json"
            target.write_text("{}", encoding="utf-8")
            report_path.symlink_to(target)
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok"}, memory_root=tmp,
                profile=DCM01MemoryRuntimeTests().profile(), compute_profile_path=report_path,
            )
            result = runtime._execute_tool_call({"name": "compute.profile", "arguments": {}},
                                                user_prompt="profile")
            self.assertEqual(result["error"], "profile_not_available")
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "backend_profile.json"
            report_path.write_bytes(b" " * (128 * 1024 + 1))
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok"}, memory_root=tmp,
                profile=DCM01MemoryRuntimeTests().profile(), compute_profile_path=report_path,
            )
            result = runtime._execute_tool_call({"name": "compute.profile", "arguments": {}},
                                                user_prompt="profile")
            self.assertEqual(result["error"], "profile_too_large")


if __name__ == "__main__":
    unittest.main()
