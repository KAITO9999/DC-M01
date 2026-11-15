import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.ai.external.dcm_memory_runtime import DCM01MemoryRuntime
from src.ai.external.provider import ExternalProviderSession


class _Runner:
    def __init__(self):
        self.context_size = 2048
        self.set_context_size = Mock(side_effect=self._set)

    def _set(self, value):
        self.context_size = value
        return {"changed": True, "context_size": value, "restarted": True}


class ExternalProviderContextTests(unittest.TestCase):
    def test_context_change_persists_to_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory) / "profile.json"
            profile_path.write_text(json.dumps({"runtime": {"context_size": 2048}, "other": "keep"}), encoding="utf-8")
            runner = _Runner()
            session = ExternalProviderSession(runner, object(), "qwen35-memory", context_profile_path=profile_path)
            report = session.handle_host({"action": "context_set", "context_size": 4096})
            saved = json.loads(profile_path.read_text(encoding="utf-8"))
            self.assertEqual(report["context_size"], 4096)
            self.assertEqual(saved["runtime"]["context_size"], 4096)
            self.assertEqual(saved["other"], "keep")

    def test_model_request_cannot_reconfigure_runtime_context(self):
        runner = _Runner()
        session = ExternalProviderSession(runner, object(), "qwen35-memory")
        from src.foundations.execution.tool_gateway import ToolAuthorizationError
        with self.assertRaises(ToolAuthorizationError):
            session.handle({"action": "context_set", "context_size": 4096})
        self.assertEqual(runner.context_size, 2048)
        runner.close = lambda: None

    def test_chat_action_passes_image_payload_to_dcm_runtime(self):
        import base64

        with tempfile.TemporaryDirectory() as directory:
            profile = {
                "model": {"id": "vision-test", "architecture": "qwen35", "sha256": "a" * 64,
                          "metadata_policy": {"immutable": True, "history_eligible": False,
                                              "moe_routing_eligible": False,
                                              "adaptive_transform_eligible": False,
                                              "weight_mutation_eligible": False}},
                "control": {"system_prompt": "test", "reasoning": "off"},
                "generation": {"max_tokens": 64, "temperature": 0.0, "top_p": 1.0,
                               "top_k": 20, "presence_penalty": 0.0, "seed": 1},
                "memory": {"max_history": 2, "max_context_bytes": 4096},
                "runtime": {"vision_enabled": True},
            }
            seen = []
            runtime = DCM01MemoryRuntime(
                chat=lambda messages, **kwargs: seen.append(messages) or {
                    "text": "Image received", "finish_reason": "stop"},
                memory_root=directory,
                profile=profile,
            )
            session = ExternalProviderSession(_Runner(), runtime, "qwen35-memory")
            encoded = base64.b64encode(b"image payload").decode("ascii")
            response = session.handle({
                "action": "chat", "prompt": "Describe this image.",
                "images": [{"mime_type": "image/png", "data_base64": encoded}],
            })
            self.assertEqual(response["answer"], "Image received")
            self.assertEqual(seen[0][1]["content"][0]["type"], "image_url")
            self.assertEqual(seen[0][1]["content"][1]["type"], "text")
            self.assertIn(encoded, seen[0][1]["content"][0]["image_url"]["url"])

    def test_profile_persistence_failure_rolls_back_runner_context(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory) / "missing" / "profile.json"
            runner = _Runner()
            session = ExternalProviderSession(runner, object(), "qwen35-memory", context_profile_path=profile_path)
            with self.assertRaisesRegex(RuntimeError, "profile persistence failed"):
                session.handle_host({"action": "context_set", "context_size": 4096})
            self.assertEqual(runner.context_size, 2048)
            self.assertEqual(runner.set_context_size.call_args_list[0].args, (4096,))
            self.assertEqual(runner.set_context_size.call_args_list[1].args, (2048,))


if __name__ == "__main__":
    unittest.main()
