import hashlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ai.external.dcm_memory_runtime import DCM01MemoryRuntime
from src.ai.external.llama_server import LlamaServerRunner
from src.ai.external.model_profile import load_model_profile


class SharedModelDuplexIntegrationTests(unittest.TestCase):
    def profile(self):
        return {
            "schema_version": 1,
            "model": {
                "id": "qwen35-duplex-test",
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
            "control": {"system_prompt": "You are DC-M01.", "reasoning": "off"},
            "generation": {
                "max_tokens": 128, "temperature": 0.2, "top_p": 0.8,
                "top_k": 20, "presence_penalty": 0.0, "seed": 11,
            },
            "memory": {"max_history": 8, "max_context_bytes": 12000, "tool_calls_enabled": True},
            "runtime": {"context_size": 4096, "parallel_slots": 2,
                        "duplex": {"enabled": True, "max_pending": 3}},
        }

    def test_model_can_delegate_without_blocking_and_receive_result_next_turn(self):
        background_started = threading.Event()
        background_release = threading.Event()
        main_calls = []
        all_calls = []

        def chat(messages, **settings):
            all_calls.append(messages)
            system = messages[0]["content"]
            if "background inference worker" in system:
                background_started.set()
                background_release.wait(2)
                return {"text": "Architecture analysis complete: the shared router can reuse context.", "finish_reason": "stop"}
            main_calls.append(messages)
            if len(main_calls) == 1:
                return {
                    "text": '<dcm_tool_call>{"name":"reasoning.defer","arguments":{"task":"Analyze the shared MoE input path","context":"Compare coarse and detailed routing context."}}</dcm_tool_call>',
                    "finish_reason": "stop",
                }
            return {"text": "I can continue while the background analysis runs.", "finish_reason": "stop"}

        with tempfile.TemporaryDirectory() as tmp:
            runtime = DCM01MemoryRuntime(chat=chat, memory_root=tmp, profile=self.profile())
            try:
                first = runtime.respond("Analyze the DC-M architecture and its shared MoE routing path.")
                self.assertIn("continue", first["answer"])
                self.assertTrue(runtime.duplex_enabled)
                self.assertIn("reasoning.defer", main_calls[0][0]["content"])
                self.assertIn("Use the selected refinement passes in order", main_calls[0][0]["content"])
                self.assertEqual(runtime.duplex.inspect()["model_instances"], 1)
                self.assertTrue(background_started.wait(1))
                task_id = next(iter(runtime.duplex.tasks))
                running = runtime.background_task_status(task_id)
                self.assertIn(running["status"], {"running", "completed"})
                self.assertTrue(running["shared_model"])
                background_release.set()
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    status = runtime.background_task_status(task_id)
                    if status["status"] == "completed":
                        break
                    time.sleep(0.01)
                self.assertEqual(status["status"], "completed")
                checked = runtime._execute_tool_call(
                    {"name": "reasoning.status", "arguments": {"task_id": task_id}},
                    user_prompt="Check background status",
                )
                self.assertEqual(checked["status"], "completed")
                self.assertIn("shared router", checked["result"])

                second = runtime.respond("Continue the DC-M architecture analysis with the completed result.")
                self.assertEqual(second["background_results_injected"], 1)
                self.assertEqual(second["background_task_ids_injected"], [task_id])
                self.assertTrue(any(
                    "Architecture analysis complete" in str(message.get("content", ""))
                    for message in main_calls[-1]
                ))
                self.assertEqual(runtime.duplex.inspect()["model_instances"], 1)
                self.assertEqual(len([call for call in all_calls if call[0]["role"] == "system"]), 6)
            finally:
                background_release.set()
                runtime.close()

    def test_duplex_requires_multiple_server_slots(self):
        profile = self.profile()
        profile["runtime"]["parallel_slots"] = 1
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "at least two"):
            DCM01MemoryRuntime(
                    chat=lambda messages, **settings: {"text": "unused", "finish_reason": "stop"},
                    memory_root=tmp, profile=profile,
                )

    def test_server_readiness_requires_all_configured_slots(self):
        runner = LlamaServerRunner.__new__(LlamaServerRunner)
        runner.parallel_slots = 2
        runner.startup_timeout = 0.5
        runner.process = type("Process", (), {"poll": lambda self: None})()
        runner._request = lambda path: {"status": "ok"} if path == "/health" else [{"id": 0}]
        with (
            patch("src.ai.external.llama_server.time.monotonic", side_effect=[0.0, 0.0, 1.0]),
            patch("src.ai.external.llama_server.time.sleep"),
            self.assertRaises(TimeoutError),
        ):
            runner._wait_ready()

    def test_model_profile_validates_duplex_slot_requirement_and_preserves_per_slot_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "tiny.gguf"
            model_path.write_bytes(b"test-model")
            model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
            profile = {
                "schema_version": 1,
                "model": {
                    "id": "tiny-duplex-test", "architecture": "qwen35",
                    "path": str(model_path), "sha256": model_sha,
                    "metadata_policy": {
                        "immutable": True, "history_eligible": False,
                        "moe_routing_eligible": False, "adaptive_transform_eligible": False,
                        "weight_mutation_eligible": False,
                    },
                },
                "control": {"system_prompt": "DC-M01 test", "reasoning": "off"},
                "runtime": {
                    "context_size": 2048, "parallel_slots": 2,
                    "duplex": {"enabled": True, "max_pending": 3},
                },
            }
            profile_path = root / "profile.json"
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            loaded = load_model_profile(profile_path)
            self.assertEqual(loaded["runtime"]["parallel_slots"], 2)
            self.assertEqual(loaded["runtime"]["context_size"], 2048)
            self.assertEqual(loaded["runtime"]["duplex"], {"enabled": True, "max_pending": 3})
            profile["runtime"]["parallel_slots"] = 1
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least two"):
                load_model_profile(profile_path)

    def test_llama_server_uses_one_model_with_two_independent_context_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = LlamaServerRunner.__new__(LlamaServerRunner)
            runner.parallel_slots = 2
            runner.context_size = 4096
            runner.model_path = Path(tmp) / "model.gguf"
            runner.state_dir = Path(tmp) / "states"
            runner.log_path = Path(tmp) / "server.log"
            runner.executable = "llama-server"
            runner.threads = 2
            runner.load_mode = "auto"
            runner.reasoning_mode = "off"
            runner.mmproj_path = None
            runner.speculative_type = "none"
            runner.speculative_draft_max = 3
            runner._reserve_port = lambda: 23456
            runner._wait_ready = lambda: None
            with patch("src.ai.external.llama_server.subprocess.Popen") as popen:
                popen.return_value.poll.return_value = None
                runner._launch()
                command = popen.call_args.args[0]
                self.assertIn("--parallel", command)
                self.assertEqual(command[command.index("--parallel") + 1], "2")
                self.assertIn("--kv-unified-per-slot", command)
                self.assertEqual(command[command.index("--kv-unified-per-slot") + 1], "4096")
                self.assertNotIn("--ctx-size", command)
                self.assertEqual(command.count("-m"), 1)
            runner._log.close()


if __name__ == "__main__":
    unittest.main()
