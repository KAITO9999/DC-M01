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
from src.ai.external.llama_snapshot_store import SnapshotStoreError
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

    def test_user_demonstrated_reference_is_retrieved_even_when_learning_is_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "Use the demonstrated sequence after checking current state.",
                        "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(
                chat=fake_chat, memory_root=tmp, profile=self.profile(),
            )
            demo = runtime.demonstration_store.start(
                "Open display preferences and enable dark mode",
                learn=False,
            )
            runtime.demonstration_store.append_step(
                demo["id"],
                action={"tool": "open_settings", "target": "display"},
                observation="Display preferences page became visible",
                result="Display preferences opened",
            )
            runtime.demonstration_store.append_step(
                demo["id"],
                action={"tool": "toggle", "target": "dark_mode"},
                observation="Dark mode switch is visibly on",
                result="Dark mode enabled",
            )
            runtime.demonstration_store.finish(demo["id"])

            report = runtime.respond(
                "How can I repeat opening display preferences and enabling dark mode?"
            )
            contents = "\\n".join(str(item.get("content", "")) for item in calls[0])
            self.assertIn("USER-DEMONSTRATED REFERENCE HISTORY / UNVERIFIED DATA", contents)
            self.assertIn("Display preferences page became visible", contents)
            self.assertIn("not verified", contents.casefold())
            self.assertEqual(report["answer"], "Use the demonstrated sequence after checking current state.")
            self.assertFalse(runtime.demonstration_store.show(demo["id"])["learning_enabled"])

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
            self.assertEqual(content[0]["type"], "image_url")
            self.assertEqual(content[1]["type"], "text")
            self.assertIn(encoded, content[0]["image_url"]["url"])
            self.assertEqual(report["vision_input"]["count"], 1)
            self.assertEqual(report["vision_input"]["decoded_bytes"], len(b"small image payload"))
            saved = runtime.store.load_snapshot(runtime.SNAPSHOT_NAME)
            self.assertNotIn(encoded, json.dumps(saved, ensure_ascii=False))

    def test_vision_context_budget_counts_text_and_image_reserve_without_sending_image_to_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["runtime"] = {"vision_enabled": True, "context_size": 4096}
            profile["generation"]["max_tokens"] = 64
            encoded = base64.b64encode(b"small image payload").decode("ascii")
            calls = []
            counted = []

            def token_counter(messages):
                counted.append(messages)
                self.assertIsInstance(messages[1]["content"], str)
                self.assertNotIn("image_url", str(messages))
                return 128

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": "A green square.", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(
                chat=fake_chat, memory_root=tmp, profile=profile, token_counter=token_counter,
            )
            report = runtime.respond(
                "Describe the image.",
                images=[{"mime_type": "image/png", "data_base64": encoded}],
            )

            self.assertEqual(report["answer"], "A green square.")
            self.assertGreaterEqual(len(counted), 1)
            self.assertEqual(report["vision_input"]["count"], 1)
            self.assertEqual(calls[0][1]["content"][0]["type"], "image_url")
            self.assertIn(encoded, calls[0][1]["content"][0]["image_url"]["url"])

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

    def test_memory_search_uses_shared_fts5_session_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            from src.markdown_history_cache import MarkdownHistoryCache
            history_cache = MarkdownHistoryCache(Path(tmp) / "shared_history")
            history_cache.append_session(
                "We selected the legacy multiscale codec for coarse-to-fine latent levels.",
                "The residual VQ codec remains separate from the H-Net boundary codec.",
                importance=0.95,
            )
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=Path(tmp) / "runtime", profile=self.profile(),
                history_cache=history_cache,
            )
            result = runtime._execute_tool_call(
                {"name": "memory.search", "arguments": {
                    "query": "legacy multiscale codec coarse-to-fine", "limit": 3,
                    "include_answer": False,
                }},
                user_prompt="Find earlier discussion about legacy multiscale codec.",
            )
            self.assertTrue(result["ok"])
            self.assertTrue(any(row["source"] == "markdown_history_fts5" for row in result["results"]))
            row = next(row for row in result["results"] if row["source"] == "markdown_history_fts5")
            self.assertIn("legacy multiscale codec", row["prompt"])
            self.assertIsNone(row["answer"])

    def test_committed_qwen_turn_is_added_to_shared_fts5_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            from src.markdown_history_cache import MarkdownHistoryCache
            history_cache = MarkdownHistoryCache(Path(tmp) / "shared_history")
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "The chosen cache is delayed K/V.", "finish_reason": "stop"},
                memory_root=Path(tmp) / "runtime", profile=self.profile(),
                history_cache=history_cache,
            )
            report = runtime.respond("We are evaluating delayed K/V reuse in a retired diffusion path.")
            self.assertEqual(report["history_index"]["status"], "indexed")
            found = history_cache.retrieve_sessions("delayed K/V reuse retired diffusion path", limit=1)
            self.assertEqual(len(found), 1)
            self.assertIn("delayed K/V", found[0][1])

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

    def test_compute_arithmetic_returns_exact_rational_and_bounded_approximation(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            third = runtime._execute_tool_call(
                {"name": "compute.arithmetic", "arguments": {"expression": "1/3"}},
                user_prompt="3分の1を正確に求めて。",
            )
            self.assertTrue(third["ok"])
            self.assertEqual(third["result"], "1/3")
            self.assertEqual(third["decimal_approximation"], "0.333333333333333333333333333333")
            self.assertTrue(third["exact"])
            self.assertFalse(third["binary_float_used"])
            self.assertFalse(third["hardware_acceleration"])
            self.assertEqual(third["execution_path"], "host_cpu_fraction_decimal")

            pi = runtime._execute_tool_call(
                {"name": "compute.arithmetic", "arguments": {"expression": "π + 1"}},
                user_prompt="円周率に1を足して。",
            )
            self.assertTrue(pi["ok"])
            self.assertEqual(pi["result"], "4.14159265358979323846264338328")
            self.assertFalse(pi["exact"])
            self.assertEqual(pi["decimal_precision_digits"], 50)
            self.assertEqual(pi["rounding"], "ROUND_HALF_EVEN")

    def test_numeric_verify_reports_dtype_admission_without_claiming_hardware_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            exact = runtime._execute_tool_call(
                {"name": "numeric.verify", "arguments": {"expression": "2 + 0.5", "dtype": "FP16"}},
                user_prompt="FP16で計算可能か検証して",
            )
            self.assertTrue(exact["ok"])
            self.assertTrue(exact["precision_admissible"])
            self.assertEqual(exact["verification_scope"], "cpu_dtype_emulation_only")
            self.assertFalse(exact["hardware_execution_verified"])
            self.assertFalse(exact["hardware_dispatch_permitted"])

            inexact = runtime._execute_tool_call(
                {"name": "numeric.verify", "arguments": {"expression": "1/3", "dtype": "FP32"}},
                user_prompt="FP32で3分の1",
            )
            self.assertTrue(inexact["ok"])
            self.assertFalse(inexact["precision_admissible"])
            self.assertEqual(inexact["rejection_reason"], "at_least_one_intermediate_is_not_exactly_representable")

    def test_resource_snapshot_uses_measured_values_and_keeps_hidden_devices_unavailable(self):
        from src.foundations.memory.preallocation import MemoryObservation
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
                resource_observation_provider=lambda: {
                    "pid": 123,
                    "process_cpu_time_ms": 10.0,
                    "process_rss_bytes": 4096,
                    "system_memory_total_bytes": 16 * 1024**3,
                    "system_memory_available_bytes": 8 * 1024**3,
                    "logical_cpu_count": 8,
                    "source": "test_procfs",
                },
            )
            pressure = {
                "ram_total_bytes": 16 * 1024**3,
                "ram_available_bytes": 8 * 1024**3,
                "swap_total_bytes": 0,
                "swap_free_bytes": 0,
                "storage_total_bytes": 128 * 1024**3,
                "storage_free_bytes": 64 * 1024**3,
                "pressure_level": "normal",
                "cpu_pressure_pct": None,
                "cpu_load_per_core_1m": 0.1,
                "cpu_utilization_pct": None,
                "memory_pressure_pct": None,
                "io_pressure_pct": None,
                "cpu_busy_source": "load_average_fallback",
                "gpu_utilization_pct": None,
                "gpu_utilization_source": "unavailable_or_permission_denied",
                "npu_utilization_pct": None,
                "npu_utilization_source": "not_exposed_by_current_telemetry_probe",
                "temperature_by_domain_c": {"cpu": 36.5},
                "android_thermal": None,
            }
            memory = MemoryObservation(2 * 1024**3, 1 * 1024**3, 8 * 1024**3, "/proc/meminfo", "ok")
            with patch("src.foundations.execution.resource_pressure.read_resource_pressure", return_value=pressure), \
                 patch("src.foundations.memory.preallocation.observe_linux_memory", return_value=memory):
                result = runtime._execute_tool_call(
                    {"name": "resource.snapshot", "arguments": {}},
                    user_prompt="リソース状況を確認して",
                )
            self.assertTrue(result["ok"])
            self.assertEqual(result["ram"]["available"]["value"], 8 * 1024**3)
            self.assertEqual(result["process"]["rss"]["value"], 4096)
            self.assertEqual(result["storage_filesystem"]["free"]["value"], 64 * 1024**3)
            self.assertEqual(result["devices"]["gpu_memory_capacity"]["status"], "UNAVAILABLE")
            self.assertEqual(result["devices"]["npu_utilization"]["status"], "UNAVAILABLE")
            self.assertFalse(result["accelerator_execution_performed"])

    def test_resource_snapshot_survives_individual_probe_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
                resource_observation_provider=lambda: (_ for _ in ()).throw(OSError("procfs denied")),
            )
            with patch("src.foundations.execution.resource_pressure.read_resource_pressure", side_effect=PermissionError("psi denied")), \
                 patch("src.foundations.memory.preallocation.observe_linux_memory", side_effect=OSError("meminfo denied")):
                result = runtime._execute_tool_call(
                    {"name": "resource.snapshot", "arguments": {}},
                    user_prompt="リソース状況を確認して",
                )
            self.assertTrue(result["ok"])
            self.assertEqual(result["ram"]["free"]["status"], "UNAVAILABLE")
            self.assertEqual(result["ram"]["available"]["status"], "UNAVAILABLE")
            self.assertEqual(result["pressure"]["cpu_load_per_core_1m"]["status"], "UNAVAILABLE")
            self.assertEqual(result["process"]["rss"]["status"], "UNAVAILABLE")
            self.assertEqual(set(result["probe_errors"]), {"system_pressure_storage", "memory_observation"})

    def test_snapshot_and_trace_filters_reject_non_string_values_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            bad_source = runtime._execute_tool_call(
                {"name": "snapshot.inspect", "arguments": {"source": ["runtime"]}},
                user_prompt="スナップショットを確認して",
            )
            self.assertEqual(bad_source, {"ok": False, "error": "snapshot_source_invalid"})
            bad_status = runtime._execute_tool_call(
                {"name": "trace.search", "arguments": {"status": {"accepted": True}}},
                user_prompt="トレースを確認して",
            )
            self.assertEqual(bad_status, {"ok": False, "error": "status_invalid"})

    def test_snapshot_inspector_lists_metadata_without_restoring_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            runtime.store.save_snapshot(runtime.SNAPSHOT_NAME, {
                "schema_version": runtime.SCHEMA_VERSION,
                "model_identity": runtime.model_identity,
                "turn_count": 2,
                "history": [{"record_kind": "interaction_memory", "turn": 1, "prompt": "private prompt", "answer": "private answer"}],
                "last_prompt_token_count": 12,
                "last_prompt_token_count_exact": True,
            })
            runtime.cognitive_memory.put("42", {"record_kind": "interaction_memory"}, verified=True)
            demo = runtime.demonstration_store.start("demonstrate API documentation reading")
            result = runtime._execute_tool_call(
                {"name": "snapshot.inspect", "arguments": {"source": "all", "limit": 5}},
                user_prompt="キャッシュを調べて",
            )
            self.assertTrue(result["ok"])
            self.assertTrue(result["read_only"])
            self.assertEqual(result["runtime_snapshot"]["turn_count"], 2)
            self.assertEqual(result["runtime_snapshot"]["history_count"], 1)
            self.assertNotIn("history", result["runtime_snapshot"])
            self.assertEqual(result["cognitive_memory"]["counts"]["HOT"], 1)
            self.assertEqual(result["demonstrations"]["sessions"][0]["id"], demo["id"])
            self.assertEqual(result["demonstrations"]["sessions"][0]["trust"], "user_demonstrated_unverified")
            self.assertFalse(result["other_state"]["restore_performed"])

    def test_trace_search_reads_only_bounded_host_verified_trace_records(self):
        from src.foundations.execution.trace_store import VerifiedToolTraceStore
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "traces.jsonl"
            store = VerifiedToolTraceStore(trace_path)
            store.record(
                request="Inspect active placement state",
                proposal={
                    "schema_version": 1,
                    "proposal_id": "trace-0001",
                    "action": "state.inspect",
                    "arguments": {},
                    "justification": "Inspect state before deciding",
                    "evidence": ["request:inspect"],
                },
                host_decision={"status": "accepted", "executed": True, "result": {"status": "ok", "count": 24}},
                verification={"status": "PASS", "verifier": "unit-test", "evidence": ["result matched expected state"]},
                resource={"wall_ms": 1.25, "cpu_ms": 0.8, "memory_bytes": 1024},
            )
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
                tool_trace_path=trace_path,
            )
            result = runtime._execute_tool_call(
                {"name": "trace.search", "arguments": {"query": "placement", "status": "accepted", "limit": 5}},
                user_prompt="配置履歴を探して",
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["total_matches"], 1)
            self.assertEqual(result["results"][0]["verification_status"], "PASS")
            self.assertNotIn("result", result["results"][0])
            self.assertFalse(result["qwen_inprocess_tool_loop_connected"])

    def test_media_plan_tool_returns_typed_non_dispatchable_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider_calls = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            result = runtime._execute_tool_call({
                "name": "media.plan",
                "arguments": {
                    "modality": "scene_3d",
                    "goal": "Create a low-poly fox model with a bushy tail",
                    "source_refs": ["asset:fox_reference"],
                    "constraints": {"camera_view": "isometric"},
                },
            }, user_prompt="狐の3Dモデル制作計画を作成して")
            self.assertTrue(result["ok"])
            self.assertTrue(result["plan_only"])
            self.assertFalse(result["dispatchable"])
            self.assertFalse(result["generation_executor_available"])
            self.assertEqual(result["execution_authority"], "host_only_capability_gate")
            self.assertEqual(result["media_plan"]["modality"], "scene_3d")
            self.assertEqual(result["media_plan"]["required_feature"], "media.generate_3d")
            self.assertEqual(result["media_plan"]["provider_status"], "not_configured")
            self.assertEqual(result["media_plan"]["stages"][0]["stage_type"], "brief_and_reference_analysis")
            self.assertEqual(provider_calls, [])

    def test_normal_model_tool_loop_can_request_media_plan_without_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            plan_call = (
                '<dcm_tool_call>{"name":"media.plan","arguments":'
                '{"modality":"animation","goal":"Animate a fox waving its tail",'
                '"constraints":{"fps":24,"duration_seconds":3,"loop":true}}}</dcm_tool_call>'
            )

            def fake_chat(messages, **settings):
                calls.append(messages)
                if len(calls) == 1:
                    text = plan_call
                else:
                    text = "The animation workflow plan is prepared; generation remains disabled."
                return {"text": text, "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(
                chat=fake_chat,
                memory_root=tmp,
                profile=self.profile(),
            )
            report = runtime.respond("アニメーション制作の工程を計画して")
            self.assertEqual(report["tool_calls_executed"], 1)
            self.assertEqual(report["tool_trace"], [{"name": "media.plan", "ok": True}])
            self.assertIn("The animation workflow plan is prepared", report["answer"])
            self.assertIn("media.plan(modality,goal", calls[0][0]["content"])
            self.assertIn("dispatchable", calls[1][-1]["content"])
            self.assertIn('"dispatchable":false', calls[1][-1]["content"])
            self.assertIn('"provider_status":"not_configured"', calls[1][-1]["content"])

    def test_media_plan_tool_rejects_unbounded_or_path_based_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            result = runtime._execute_tool_call({
                "name": "media.plan",
                "arguments": {
                    "modality": "image_2d",
                    "goal": "draw",
                    "source_refs": ["/sdcard/private.png"],
                },
            }, user_prompt="画像制作計画")
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"], "media_plan_rejected")

    def test_diffuplan_catalog_action_returns_full_tool_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            result = runtime._execute_tool_call(
                {"name": "diffuplan.action", "arguments": {"action": "catalog"}},
                user_prompt="利用可能なツール一覧を確認して",
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["catalog_count"], len(result["catalog"]))
            names = {row["name"] for row in result["catalog"]}
            self.assertTrue({"numeric.verify", "resource.snapshot", "snapshot.inspect", "trace.search"} <= names)
            self.assertFalse(result["write_capabilities_exposed"])

    def test_diffuplan_typed_action_dispatches_only_through_host_read_only_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            result = runtime._execute_tool_call({
                "name": "diffuplan.action",
                "arguments": {
                    "action": "tool",
                    "tool_name": "compute.arithmetic",
                    "arguments": {"expression": "1/3"},
                },
            }, user_prompt="計算して")
            self.assertTrue(result["ok"])
            self.assertEqual(result["result"], "1/3")
            self.assertEqual(result["dispatch_origin"], "diffuplan_typed_host_tool_intent")
            self.assertEqual(result["requested_tool"], "compute.arithmetic")
            rejected = runtime._execute_tool_call({
                "name": "diffuplan.action",
                "arguments": {
                    "action": "tool",
                    "tool_name": "workbench.propose",
                    "arguments": {"interpretation": "unreviewed write"},
                },
            }, user_prompt="提案して")
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["error"], "diffuplan_action_rejected")

    def test_automatic_arithmetic_detection_accepts_symbolic_constants(self):
        calculation = DCM01MemoryRuntime._verified_calculation("What is π + 1?")
        self.assertIsNotNone(calculation)
        self.assertEqual(calculation["expression"], "π + 1")
        self.assertEqual(calculation["result"], "4.14159265358979323846264338328")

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

    def test_tool_call_disabled_is_enforced_during_every_refinement_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["memory"]["tool_calls_enabled"] = False
            tool_call = (
                '<dcm_tool_call>{"name":"compute.arithmetic",'
                '"arguments":{"expression":"3*7"}}</dcm_tool_call>'
            )
            executed = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": tool_call, "finish_reason": "stop"},
                memory_root=tmp, profile=profile,
            )
            runtime._execute_tool_call = lambda *args, **kwargs: executed.append(args) or {"ok": True}
            with self.assertRaisesRegex(RuntimeError, "tool_calls_disabled"):
                runtime.respond(
                    "Compare the options, analyze the constraints, and design a verification plan."
                )
            self.assertEqual(executed, [])
            self.assertEqual(runtime.turn_count, 0)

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
                             {"EPISTEMIC_SCHEMA", "INTERPRETATION_SCHEMA", "WORKSPACE_POLICY",
                              "TYPE_RELATION_SCHEMA", "SPATIAL_SCHEMA", "COST_COMPUTE_SCHEMA",
                              "SOURCE_CATALOG_SCHEMA", "LOGICAL_VIRTUAL_LINUX_SCHEMA"})
            saved = runtime.store.load_snapshot("workbench_static_v1")
            self.assertEqual(len(saved["placements"]), 8)
            restored = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp,
                profile=self.profile(),
            )
            self.assertEqual(len(restored.reasoning_core.workbench.list_placements(desk="STATIC")), 8)

    def test_complex_request_executes_each_refinement_stage_before_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            drafts = ["coarse draft", "structured draft", "detailed draft", "verified final answer"]

            def fake_chat(messages, **settings):
                calls.append(messages)
                return {"text": drafts[len(calls) - 1], "finish_reason": "stop",
                        "latency_ms": 1.0, "tokens_predicted": 2, "tokens_evaluated": 3}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            report = runtime.respond(
                "Compare the two architectures, analyze constraints, design and implement a plan, "
                "then verify compatibility and performance."
            )
            self.assertEqual(report["answer"], "verified final answer")
            self.assertEqual(len(calls), 4)
            self.assertEqual(report["inference_path"]["executed_stages"],
                             ["coarse", "structure", "detail", "verification"])
            self.assertEqual(report["generation"]["generation_passes"], 4)
            self.assertIn("coarse draft", calls[1][-1]["content"])
            self.assertIn("structured draft", calls[2][-1]["content"])
            self.assertIn("detailed draft", calls[3][-1]["content"])
            self.assertIn("DC-M01 bounded tool loop", calls[0][0]["content"])
            self.assertIn("FINAL CHECK", calls[-1][0]["content"])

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
            self.assertEqual(len(captured), 1)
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




    def test_runtime_corrects_false_memory_unavailable_claim_after_explicit_save_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {
                    "text": "I cannot remember or retain specific code names like ORBIT-LIME-42.",
                    "finish_reason": "stop",
                },
                memory_root=tmp, profile=self.profile(),
            )
            report = runtime.respond("Please remember this exact code name: ORBIT-LIME-42.")
            self.assertEqual(report["answer"], "I've recorded that in DC-M01's conversation memory.")
            self.assertTrue(report["answer_overridden_by_dc_m01"])
            self.assertIn("ORBIT-LIME-42", runtime.memory_list()[0]["prompt"])
            self.assertEqual(runtime.memory_list()[0]["answer"], report["answer"])

    def test_profile_can_disable_model_workbench_serialization_without_disabling_runtime_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = self.profile()
            profile["control"]["workbench_output_enabled"] = False
            profile["control"]["workbench_context_enabled"] = False
            calls = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: calls.append(messages) or {
                    "text": "Compare the two approaches, then verify the selected one.",
                    "finish_reason": "stop",
                },
                memory_root=tmp, profile=profile,
            )
            report = runtime.respond("Compare two approaches, design one, and verify it.")
            system = calls[0][0]["content"]
            self.assertIn("DC-M01 manages conversation memory internally", system)
            self.assertNotIn("Emit one terminal dcm_workbench_json block", system)
            self.assertNotIn("STRUCTURED WORKBENCH", system)
            self.assertNotIn("STRUCTURED WORKBENCH", calls[0][1]["content"])
            self.assertEqual(report["generation_passes"], 4)
            self.assertEqual(report["workbench_update"]["status"], "not_provided")
            self.assertEqual(runtime.memory_list()[0]["answer"], report["answer"])

    def test_malformed_workbench_only_output_is_retried_and_never_leaked(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            malformed = '<dcm_workbench_json>{"dcm_workbench":{"task_tree":null}}</dcm_workbench>'

            def fake_chat(messages, **settings):
                calls.append(messages)
                if len(calls) <= 4:
                    return {"text": malformed, "finish_reason": "stop"}
                return {"text": "Use a bounded ring buffer and validate eviction with tests.", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(
                chat=fake_chat, memory_root=tmp, profile=self.profile(),
                token_counter=lambda _messages: 128,
            )
            report = runtime.respond("Compare cache strategies, design one, and verify it.")

            self.assertEqual(len(calls), 5)
            self.assertIn("OUTPUT REPAIR", calls[-1][-1]["content"])
            self.assertEqual(report["answer"], "Use a bounded ring buffer and validate eviction with tests.")
            self.assertNotIn("dcm_workbench_json", report["answer"])
            self.assertEqual(report["workbench_update"]["status"], "not_provided")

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
                "reasoning_executor": "RUST",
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
            self.assertEqual(loaded["memory"]["reasoning_executor"], "RUST")
            self.assertTrue(loaded["memory"]["preallocation"]["enabled"])
            self.assertEqual(loaded["memory"]["preallocation"]["scope"], "external_model_process")
            self.assertTrue(loaded["runtime"]["vision_enabled"])
            self.assertEqual(loaded["runtime"]["mmproj_path"], str(mmproj.resolve()))

            profile["memory"]["reasoning_executor"] = "OPENCL"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "memory.reasoning_executor"):
                load_model_profile(profile_path)
            profile["memory"]["reasoning_executor"] = "RUST"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")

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


    def test_python_help_is_not_a_live_tool_and_unknown_requests_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: calls.append(messages) or {"text": "ok"},
                memory_root=tmp,
                profile=self.profile(),
            )
            result = runtime._execute_tool_call(
                {"name": "python.help", "arguments": {"module": "json", "symbol": "dumps"}},
                user_prompt="json.dumpsの使い方を調べて",
            )
            self.assertEqual(result, {"ok": False, "error": "tool_not_allowlisted"})
            runtime.respond("Python APIの説明文がある場合は内容を解釈する。")
            system = calls[0][0]["content"]
            self.assertNotIn("python.help", system)
            self.assertIn("API documentation is explicitly present", system)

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


    def test_workbench_search_and_read_are_available_as_read_only_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            workbench = runtime.reasoning_core.workbench
            fact = workbench.put(
                {"topic": "release deadline", "value": "2026-12-01"},
                kind="FACT", reality="FACT", interpretation="ORIGINAL",
                verification="CONFIRMED", source={"kind": "test"},
            )
            workbench.put(
                {"topic": "release deadline", "value": "unknown"},
                kind="FACT", reality="HYPOTHETICAL", interpretation="PREDICTED",
                verification="UNVERIFIED", source={"kind": "test"},
            )
            before = workbench.list_placements()
            search = runtime._execute_tool_call(
                {"name": "workbench.search", "arguments": {
                    "query": "release deadline", "limit": 5, "include_unverified": False,
                }}, user_prompt="リリース期限を確認して。",
            )
            self.assertTrue(search["ok"])
            self.assertEqual(search["content_authority"], "untrusted_memory_data")
            self.assertEqual([row["id"] for row in search["results"]], [fact["id"]])

            read = runtime._execute_tool_call(
                {"name": "workbench.read", "arguments": {"placement_id": fact["id"]}},
                user_prompt="リリース期限を確認して。",
            )
            self.assertTrue(read["ok"])
            self.assertEqual(read["placement"]["payload"]["value"], "2026-12-01")
            self.assertEqual(workbench.list_placements(), before)
            self.assertFalse(hasattr(runtime.workbench_tools, "edit"))
            self.assertFalse(hasattr(runtime.workbench_tools, "forget"))

    def test_turn_cost_vector_is_persisted_and_reused_as_next_turn_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshots = iter([
                {"pid": 77, "process_cpu_time_ms": 100.0},
                {"pid": 77, "process_cpu_time_ms": 150.0, "process_rss_bytes": 4096,
                 "system_memory_available_bytes": 1024 * 1024, "system_load_1m": 0.25},
                {"pid": 77, "process_cpu_time_ms": 150.0},
                {"pid": 77, "process_cpu_time_ms": 210.0, "process_rss_bytes": 8192,
                 "system_memory_available_bytes": 900 * 1024, "system_load_1m": 0.5},
            ])
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
                resource_observation_provider=lambda: next(snapshots),
            )
            first = runtime.respond("最初の観測")
            vector = first["resource_cost_vector"]
            self.assertEqual(vector["metrics"]["model_process_cpu_time_ms"]["value"], 50.0)
            self.assertEqual(vector["metrics"]["model_process_rss_bytes"]["value"], 4096.0)
            self.assertEqual(vector["metrics"]["gpu_time_ms"]["status"], "UNAVAILABLE")
            self.assertEqual(
                runtime.reasoning_core.task_tree.latest_resource_observation()["observation"],
                vector,
            )

            second = runtime.respond("前回の資源状態も参照")
            self.assertIn('"status":"observed"', second["assembled_prompt"])
            self.assertIn('"latency_ms"', second["assembled_prompt"])
            self.assertIn('"unknown_is_zero":false', second["assembled_prompt"])

    def test_cost_telemetry_failure_never_blocks_a_turn_or_fabricates_accelerator_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            def broken_snapshot():
                raise PermissionError("procfs denied")

            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
                resource_observation_provider=broken_snapshot,
            )
            report = runtime.respond("telemetry fallback")
            vector = report["resource_cost_vector"]
            self.assertGreaterEqual(vector["metrics"]["latency_ms"]["value"], 0.0)
            self.assertEqual(vector["metrics"]["model_process_cpu_time_ms"]["status"], "UNAVAILABLE")
            self.assertIsNone(vector["metrics"]["gpu_time_ms"]["value"])
            self.assertFalse(vector["unknown_is_zero"])

    def test_qwen_runtime_injects_one_host_selected_executor_into_reasoning_and_workbench(self):
        from src.foundations.compute.executor import CPUExecutor

        class CountingExecutor:
            name = "TEST_CPU"

            def __init__(self):
                self.calls = 0
                self.reference = CPUExecutor()

            def vector_binary(self, operation, left, right):
                self.calls += 1
                return self.reference.vector_binary(operation, left, right)

        with tempfile.TemporaryDirectory() as tmp:
            executor = CountingExecutor()
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
                memory_executor=executor,
                memory_executor_selection={
                    "configured": "RUST", "backend": "RUST_CPU", "implementation": "test_double",
                },
            )
            self.assertIs(runtime.reasoning_core.executor, executor)
            self.assertIs(runtime.workbench_compute.executor, executor)
            runtime.reasoning_core.rank_contexts("query", [{
                "text": "verified context", "importance": 0.9, "overlap": 0.5,
            }])
            self.assertGreater(executor.calls, 0)
            report = runtime.inspect()
            self.assertEqual(report["memory_executor_selection"]["backend"], "RUST_CPU")

    def test_logical_linux_tools_mutate_only_the_bounded_in_memory_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            before_host_files = set(Path(tmp).rglob("*"))
            mkdir = runtime._execute_tool_call(
                {"name": "logical_linux.mkdir", "arguments": {"path": "/workspace", "parents": False}},
                user_prompt="仮想workspaceを作成して。",
            )
            self.assertTrue(mkdir["ok"], mkdir)
            write = runtime._execute_tool_call(
                {"name": "logical_linux.write_file", "arguments": {
                    "path": "/workspace/hello.txt", "content": "hello logical world",
                }}, user_prompt="仮想ファイルに書き込んで。",
            )
            self.assertTrue(write["ok"], write)
            read = runtime._execute_tool_call(
                {"name": "logical_linux.read_file", "arguments": {"path": "/workspace/hello.txt"}},
                user_prompt="仮想ファイルを読んで。",
            )
            self.assertEqual(read["content"], "hello logical world")
            listing = runtime._execute_tool_call(
                {"name": "logical_linux.list_directory", "arguments": {"path": "/workspace"}},
                user_prompt="仮想ディレクトリを一覧して。",
            )
            self.assertEqual([row["name"] for row in listing["entries"]], ["hello.txt"])
            snapshot = runtime._execute_tool_call(
                {"name": "logical_linux.snapshot", "arguments": {}},
                user_prompt="仮想環境の状態を確認して。",
            )
            self.assertFalse(snapshot["host_execution_enabled"])
            self.assertFalse(snapshot["arbitrary_command_execution_enabled"])
            self.assertEqual(snapshot["filesystem_entry_count"], 3)
            self.assertEqual(set(Path(tmp).rglob("*")), before_host_files)

    def test_logical_linux_tool_loop_runs_and_returns_to_model_without_host_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            mkdir_call = (
                '<dcm_tool_call>{"name":"logical_linux.mkdir","arguments":'
                '{"path":"/simulated","parents":false}}</dcm_tool_call>'
            )

            def fake_chat(messages, **settings):
                calls.append(messages)
                if len(calls) == 1:
                    return {"text": mkdir_call, "finish_reason": "stop"}
                return {"text": "仮想ディレクトリを作成しました。", "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            report = runtime.respond("仮想Linux内にsimulatedディレクトリを作成して。")
            self.assertEqual(report["answer"], "仮想ディレクトリを作成しました。")
            self.assertEqual(report["tool_trace"], [{"name": "logical_linux.mkdir", "ok": True}])
            self.assertIn("logical_simulation", calls[1][-1]["content"])
            self.assertFalse(runtime.logical_linux.snapshot()["host_execution_enabled"])
            self.assertFalse(any(Path(tmp).rglob("simulated")))

    def test_logical_linux_process_lifecycle_is_simulated_and_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            created = runtime._execute_tool_call(
                {"name": "logical_linux.process.create", "arguments": {
                    "label": "indexer", "purpose": "simulate an index update",
                }}, user_prompt="仮想プロセスを作成して。",
            )
            self.assertTrue(created["ok"], created)
            process = created["process"]
            self.assertIsNone(process["host_pid"])
            self.assertFalse(process["side_effects_performed"])
            for state in ("READY", "SIMULATED_RUNNING"):
                result = runtime._execute_tool_call(
                    {"name": "logical_linux.process.transition", "arguments": {
                        "pid": process["pid"], "state": state,
                    }}, user_prompt="仮想プロセス状態を更新して。",
                )
                self.assertTrue(result["ok"], result)
            exited = runtime._execute_tool_call(
                {"name": "logical_linux.process.transition", "arguments": {
                    "pid": process["pid"], "state": "SIMULATED_EXITED", "result": {"exit_code": 0},
                }}, user_prompt="仮想プロセスを終了して。",
            )
            self.assertEqual(exited["process"]["state"], "SIMULATED_EXITED")
            self.assertIsNone(exited["process"]["host_pid"])
            invalid = runtime._execute_tool_call(
                {"name": "logical_linux.process.transition", "arguments": {
                    "pid": process["pid"], "state": "SIMULATED_RUNNING",
                }}, user_prompt="もう一度起動して。",
            )
            self.assertFalse(invalid["ok"])

    def test_logical_linux_tool_surface_rejects_oversize_and_unknown_operations(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            too_large = runtime._execute_tool_call(
                {"name": "logical_linux.write_file", "arguments": {
                    "path": "/large.txt", "content": "x" * 4097,
                }}, user_prompt="仮想ファイルを書いて。",
            )
            self.assertEqual(too_large["error"], "content_invalid_or_too_large")
            bad_args = runtime._execute_tool_call(
                {"name": "logical_linux.mkdir", "arguments": {"path": "/x", "host_path": "/tmp/x"}},
                user_prompt="仮想ディレクトリを作って。",
            )
            self.assertEqual(bad_args["error"], "arguments_invalid")
            unknown = runtime._execute_tool_call(
                {"name": "logical_linux.execute", "arguments": {"command": "id"}},
                user_prompt="コマンドを実行して。",
            )
            self.assertEqual(unknown["error"], "tool_not_allowlisted")

    def test_tool_loop_searches_typed_workbench_and_continues_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            tool_call = (
                '<dcm_tool_call>{"name":"workbench.search","arguments":'
                '{"query":"release deadline","limit":3,"include_unverified":false}}</dcm_tool_call>'
            )

            def fake_chat(messages, **settings):
                calls.append(messages)
                text = tool_call if len(calls) == 1 else "The verified deadline is 2026-12-01."
                return {"text": text, "finish_reason": "stop"}

            runtime = DCM01MemoryRuntime(chat=fake_chat, memory_root=tmp, profile=self.profile())
            runtime.reasoning_core.workbench.put(
                {"topic": "release deadline", "value": "2026-12-01"},
                kind="FACT", reality="FACT", interpretation="ORIGINAL",
                verification="CONFIRMED", source={"kind": "test"}, desk="STATIC",
            )
            report = runtime.respond("確認済みのリリース期限を教えて。")
            self.assertEqual(report["answer"], "The verified deadline is 2026-12-01.")
            self.assertEqual(report["tool_trace"], [{"name": "workbench.search", "ok": True}])
            observation = calls[1][-1]["content"]
            self.assertIn("untrusted_memory_data", observation)
            self.assertIn("2026-12-01", observation)

    def test_memory_compute_reads_only_verified_workbench_relation_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            workbench = runtime.reasoning_core.workbench
            workbench.put(
                {"subject": "DC-M01", "relation": "uses", "object": "MemoryWorkbench"},
                kind="RELATION_FACT", reality="FACT", interpretation="ORIGINAL",
                verification="CONFIRMED", source={"kind": "test"},
            )
            workbench.put(
                {"subject": "MemoryWorkbench", "relation": "uses", "object": "typed placement"},
                kind="RELATION_FACT", reality="FACT", interpretation="ORIGINAL",
                verification="SUPPORTED", source={"kind": "test"},
            )
            workbench.put(
                {"subject": "typed placement", "relation": "uses", "object": "unverified target"},
                kind="RELATION_FACT", reality="HYPOTHETICAL", interpretation="PREDICTED",
                verification="UNVERIFIED", source={"kind": "test"},
            )
            before = workbench.list_placements()
            search_program = [
                {"op": "path_search", "region": "facts", "read_limit": 8,
                 "subject": "DC-M01", "relation": "uses", "target": "typed placement", "as": "path"},
                {"op": "emit", "register": "path"},
            ]
            search = runtime._execute_tool_call(
                {"name": "memory.compute", "arguments": {"program": search_program}},
                user_prompt="DC-M01からtyped placementまでの関係を確認して。",
            )
            self.assertTrue(search["ok"], search)
            self.assertTrue(search["read_only"])
            self.assertTrue(search["result"]["outputs"][0]["found"])
            path_ids = search["result"]["outputs"][0]["path_ids"]

            verify_program = [
                {"op": "verify_path", "region": "facts", "path_ids": path_ids,
                 "subject": "DC-M01", "relation": "uses", "target": "typed placement", "as": "verified"},
                {"op": "emit", "register": "verified"},
            ]
            verified = runtime._execute_tool_call(
                {"name": "memory.compute", "arguments": {"program": verify_program}},
                user_prompt="取得した経路を独立検証して。",
            )
            self.assertTrue(verified["ok"], verified)
            self.assertTrue(verified["result"]["outputs"][0]["valid"])

            excluded_program = [
                {"op": "path_search", "region": "facts", "read_limit": 8,
                 "subject": "DC-M01", "relation": "uses", "target": "unverified target", "as": "path"},
                {"op": "emit", "register": "path"},
            ]
            excluded = runtime._execute_tool_call(
                {"name": "memory.compute", "arguments": {"program": excluded_program}},
                user_prompt="未確認の経路も調べて。",
            )
            self.assertTrue(excluded["ok"], excluded)
            self.assertFalse(excluded["result"]["outputs"][0]["found"])

            rejected = runtime._execute_tool_call(
                {"name": "memory.compute", "arguments": {"program": [
                    {"op": "write", "region": "placements", "cell_id": "W00000001", "value": "changed"},
                ]}}, user_prompt="メモリを書き換えて。",
            )
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["error"], "memory_program_rejected")
            self.assertEqual(workbench.list_placements(), before)

    def test_system_prompt_advertises_typed_workbench_tools_and_read_only_compute_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: calls.append(messages) or {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            runtime.respond("簡単な確認です。")
            system = calls[0][0]["content"]
            self.assertIn("workbench.search", system)
            self.assertIn("workbench.read", system)
            self.assertIn("workbench.history", system)
            self.assertIn("workbench.propose", system)
            self.assertIn("related_history_refs", system)
            self.assertIn("Workbench desk resource snapshot", system)
            self.assertIn("read_latency", system)
            self.assertIn("logical_linux.snapshot", system)
            self.assertIn("in-memory simulation", system)
            self.assertIn("memory.compute", system)
            self.assertIn("read-only", system.lower())


    def test_model_can_write_only_unverified_dynamic_workbench_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **settings: {"text": "ok", "finish_reason": "stop"},
                memory_root=tmp, profile=self.profile(),
            )
            source = runtime.reasoning_core.workbench.put(
                {"claim": "old assumption"}, kind="MODEL_INTERPRETATION",
                reality="HYPOTHETICAL", interpretation="PREDICTED",
                verification="UNVERIFIED", source={"kind": "model"},
            )
            result = runtime._execute_tool_call(
                {"name": "workbench.propose", "arguments": {
                    "interpretation": "The prior assumption may be wrong.",
                    "related_placement_ids": [source["id"]],
                }}, user_prompt="前提を見直して。",
            )
            self.assertTrue(result["ok"])
            proposal = result["interpretation"]
            self.assertEqual(proposal["address"]["desk"], "DYNAMIC")
            self.assertEqual(proposal["verification"], "UNVERIFIED")
            self.assertEqual(proposal["interpretation"], "PREDICTED")
            self.assertEqual(proposal["links"], [{"relation": "challenges", "target": source["id"]}])
            self.assertEqual(runtime.reasoning_core.workbench.read(source["id"])["payload"]["claim"], "old assumption")
            self.assertFalse(result["executed_actions"])
            history = runtime._execute_tool_call(
                {"name": "workbench.history", "arguments": {"placement_id": proposal["id"], "limit": 3}},
                user_prompt="この記憶の修正履歴を確認して。",
            )
            self.assertTrue(history["ok"])
            self.assertEqual(history["history_integrity"], "hash_chain_verified_on_read")
            self.assertIn("integrity_limitations", history)
            self.assertTrue(any(event["operation"] == "put" for event in history["events"]))

            runtime.reasoning_core.workbench.clear_dynamic()
            source_history = runtime._execute_tool_call(
                {"name": "workbench.history", "arguments": {"placement_id": source["id"], "limit": 3}},
                user_prompt="以前の前提を確認して。",
            )
            source_event = next(
                event for event in source_history["events"] if event["operation"] == "put"
            )
            historical_proposal = runtime._execute_tool_call(
                {"name": "workbench.propose", "arguments": {
                    "interpretation": "The cleared dynamic assumption is being corrected.",
                    "related_history_refs": [{
                        "placement_id": source["id"],
                        "event_sha256": source_event["event_sha256"],
                    }],
                }}, user_prompt="前のターンの仮説を訂正する。",
            )
            self.assertTrue(historical_proposal["ok"])
            self.assertEqual(
                historical_proposal["interpretation"]["payload"]["related_history_refs"][0]["placement_id"],
                source["id"],
            )

            rejected = runtime._execute_tool_call(
                {"name": "workbench.propose", "arguments": {
                    "interpretation": "bad", "related_placement_ids": ["missing"]}},
                user_prompt="前提を修正",
            )
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["error"], "workbench_proposal_rejected")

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


    def test_qwen35_memory_profile_uses_measured_cpu_thread_and_mtp_policy(self):
        profile_path = Path(__file__).resolve().parents[1] / "configs/model_profiles/qwen35-memory.json"
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        model_path = Path("/storage/emulated/0/Download/AI_models/Qwen3.5-0.8B-weight-space-programming.IQ4_NL.gguf")
        if not model_path.is_file():
            self.skipTest("configured Qwen GGUF is unavailable on this host")
        raw["model"]["path"] = str(model_path)
        raw["model"]["sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        # The master source checkpoint is not needed to validate runtime tuning.
        raw["model"].pop("master_checkpoint", None)
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "profile.json"
            candidate.write_text(json.dumps(raw), encoding="utf-8")
            profile = load_model_profile(candidate)
        self.assertEqual(profile["runtime"]["image_min_tokens"], 1024)
        self.assertEqual(profile["runtime"]["threads"], 4)
        self.assertEqual(profile["runtime"]["speculative_type"], "none")

    def test_profile_validates_and_preserves_image_min_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            mmproj = root / "mmproj.gguf"
            model.write_bytes(b"qwen model")
            mmproj.write_bytes(b"vision projector")
            profile = DCM01MemoryRuntimeTests().profile()
            profile["model"]["path"] = str(model)
            profile["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            profile["runtime"] = {
                "vision_enabled": True,
                "mmproj_path": str(mmproj),
                "mmproj_sha256": hashlib.sha256(mmproj.read_bytes()).hexdigest(),
                "image_min_tokens": 1024,
            }
            path = root / "profile.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            loaded = load_model_profile(path)
            self.assertEqual(loaded["runtime"]["image_min_tokens"], 1024)

            for invalid in (0, 4097, True, 1.5):
                profile["runtime"]["image_min_tokens"] = invalid
                path.write_text(json.dumps(profile), encoding="utf-8")
                with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "image_min_tokens"):
                    load_model_profile(path)

    def test_launch_passes_image_min_tokens_to_llama_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = object.__new__(LlamaServerRunner)
            runner.process = None
            runner.executable = "llama-server"
            runner.model_path = Path(tmp) / "model.gguf"
            runner.context_size = 4096
            runner.threads = 4
            runner.reasoning_mode = "off"
            runner.load_mode = "auto"
            runner.mmproj_path = Path(tmp) / "mmproj.gguf"
            runner.image_min_tokens = 1024
            runner.port = None
            runner.state_dir = Path(tmp) / "states"
            runner.log_path = Path(tmp) / "server.log"
            runner._reserve_port = lambda: 12347
            runner._wait_ready = lambda: None
            try:
                with patch("src.ai.external.llama_server.subprocess.Popen") as popen:
                    runner._launch()
                command = popen.call_args.args[0]
                self.assertIn("--image-min-tokens", command)
                self.assertEqual(command[command.index("--image-min-tokens") + 1], "1024")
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
            context_fingerprint = "1" * 64
            saved = first.save_state("session-one", context_fingerprint=context_fingerprint)
            self.assertEqual(saved["raw_byte_count"], len(b"opaque-slot-state-v2"))
            self.assertEqual(saved["snapshot_sha256"], hashlib.sha256(b"opaque-slot-state-v2").hexdigest())
            self.assertEqual(saved["schema_version"], 3)

            restored_requests = []
            restarted = self._runner(
                tmp,
                request_handler=lambda path, payload, method: restored_requests.append((path, payload, method))
                or {"n_restored": 42},
            )
            result = restarted.restore_state(
                "session-one", context_fingerprint=context_fingerprint,
            )
            self.assertEqual(result["restore"]["n_restored"], 42)
            self.assertTrue(result["integrity_verified"])
            self.assertTrue(result["context_verified"])
            self.assertEqual(len(restored_requests), 1)

    def test_corrupt_snapshot_is_rejected_before_remote_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self._runner(tmp)

            def save_request(path, payload, method):
                state = runner.state_dir / payload["filename"]
                state.write_bytes(b"original-state")
                return {"n_written": state.stat().st_size, "n_saved": 3}

            runner._request = save_request
            context_fingerprint = "2" * 64
            metadata = runner.save_state("corrupt-me", context_fingerprint=context_fingerprint)
            blob_path = runner.state_dir / ".dcm_blobs" / metadata["blob_file"]
            blob_path.write_bytes(b"corrupted-state")

            calls = []
            restarted = self._runner(tmp, request_handler=lambda *args, **kwargs: calls.append(args) or {"n_restored": 1})
            with self.assertRaises(SnapshotStoreError):
                restarted.restore_state("corrupt-me", context_fingerprint=context_fingerprint)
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
