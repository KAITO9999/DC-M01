import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.external_llm import ExternalLLMRunner, ModelRuntimeError


class ExternalLLMRunnerTests(unittest.TestCase):
    def test_inspect_reports_model_size_and_runtime_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="llama-cli")
            with patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"):
                info = runner.inspect()
            self.assertEqual(info["model_path"], str(model))
            self.assertEqual(info["model_bytes"], 9)
            self.assertTrue(info["runtime_found"])
            self.assertTrue(info["model_found"])
            self.assertFalse(info["loaded"])

    def test_missing_model_is_rejected_before_subprocess_execution(self):
        runner = ExternalLLMRunner(model_path="/missing/model.gguf")
        with patch("src.external_llm.subprocess.run") as execute:
            with self.assertRaisesRegex(ModelRuntimeError, "model_not_found"):
                runner.generate("test")
            execute.assert_not_called()

    def test_generate_uses_bounded_tokens_and_returns_cli_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")
            fake = type("Result", (), {"returncode": 0, "stdout": "answer text\n", "stderr": ""})()
            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", return_value=fake) as execute,
            ):
                result = runner.generate("hello", max_new_tokens=12, timeout_seconds=30)
            self.assertEqual(result["text"], "answer text")
            self.assertEqual(result["max_new_tokens"], 12)
            self.assertEqual(result["runtime"], "/bin/llama-cli")
            args, kwargs = execute.call_args
            self.assertIn("-n", args[0])
            self.assertIn("12", args[0])
            self.assertIn("--single-turn", args[0])
            self.assertIn("--output", args[0])
            self.assertEqual(kwargs["timeout"], 30)
            self.assertFalse(kwargs["text"])
            self.assertNotIn("errors", kwargs)
            self.assertFalse(kwargs["shell"])

    def test_generate_extracts_assistant_only_and_parses_speed_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")

            def fake_run(command, **kwargs):
                output_path = Path(command[command.index("--output") + 1])
                output_path.write_text("User:\nhello\n\nAssistant:\nclean answer\n", encoding="utf-8")
                return type(
                    "Result",
                    (),
                    {
                        "returncode": 0,
                        "stdout": "[ Prompt: 70.0 t/s | Generation: 40.5 t/s ]",
                        "stderr": "",
                    },
                )()

            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", side_effect=fake_run),
            ):
                result = runner.generate("hello", max_new_tokens=12)
            self.assertEqual(result["text"], "clean answer")
            self.assertEqual(result["prompt_tokens_per_second"], 70.0)
            self.assertEqual(result["generation_tokens_per_second"], 40.5)
            self.assertGreater(result["latency_ms"], 0)

    def test_nonzero_exit_is_reported_as_runtime_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")
            fake = type("Result", (), {"returncode": 2, "stdout": "", "stderr": "load failed"})()
            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", return_value=fake),
                self.assertRaisesRegex(ModelRuntimeError, "exit_2"),
            ):
                runner.generate("hello")




class ExternalLLMEncodingRecoveryTests(unittest.TestCase):
    def test_invalid_utf8_triggers_one_penalized_model_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")
            calls = []

            def fake_run(command, **kwargs):
                calls.append(command)
                output_path = Path(command[command.index("--output") + 1])
                if len(calls) == 1:
                    output_path.write_bytes(b"User:\nhello\n\nAssistant:\nanswer\xfftail\n")
                else:
                    self.assertIn("UTF-8", command[command.index("-p") + 1])
                    self.assertIn("PENALTY", command[command.index("-p") + 1])
                    output_path.write_bytes(b"User:\nrepair\n\nAssistant:\nrepaired answer\n")
                return type("Result", (), {"returncode": 0, "stdout": b"[ Generation: 35.0 t/s ]", "stderr": b""})()

            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", side_effect=fake_run),
            ):
                result = runner.generate("hello", max_new_tokens=12)

            self.assertEqual(len(calls), 2)
            self.assertEqual(result["text"], "repaired answer")
            self.assertEqual(result["encoding_status"], "repaired_by_model")
            self.assertTrue(result["encoding_repair_succeeded"])
            self.assertEqual(result["format_penalty"], 1.0)

    def test_literal_replacement_marker_in_valid_utf8_triggers_model_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")
            prompts = []

            def fake_run(command, **kwargs):
                prompts.append(command[command.index("-p") + 1])
                output_path = Path(command[command.index("--output") + 1])
                output = "User:\nhello\n\nAssistant:\npartial � text\n" if len(prompts) == 1 else (
                    "User:\nrepair\n\nAssistant:\nreconstructed text\n"
                )
                output_path.write_bytes(output.encode("utf-8"))
                return type("Result", (), {"returncode": 0, "stdout": b"", "stderr": b""})()

            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", side_effect=fake_run),
            ):
                result = runner.generate("hello")

            self.assertEqual(len(prompts), 2)
            self.assertIn("U+FFFD", prompts[1])
            self.assertEqual(result["text"], "reconstructed text")
            self.assertEqual(result["encoding_status"], "repaired_by_model")
            self.assertEqual(result["format_penalty"], 1.0)

    def test_repair_that_is_still_invalid_utf8_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")

            def fake_run(command, **kwargs):
                Path(command[command.index("--output") + 1]).write_bytes(b"Assistant:\nwrong\xff\n")
                return type("Result", (), {"returncode": 0, "stdout": b"", "stderr": b""})()

            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", side_effect=fake_run),
                self.assertRaisesRegex(ModelRuntimeError, "utf8_repair_failed"),
            ):
                runner.generate("hello")

    def test_bom_marked_utf16_is_transcoded_without_model_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny.gguf"
            model.write_bytes(b"gguf-test")
            runner = ExternalLLMRunner(model_path=model, executable="/bin/llama-cli")

            def fake_run(command, **kwargs):
                Path(command[command.index("--output") + 1]).write_bytes(
                    "Assistant:\n復元成功\n".encode("utf-16")
                )
                return type("Result", (), {"returncode": 0, "stdout": b"", "stderr": b""})()

            with (
                patch("src.external_llm.shutil.which", return_value="/bin/llama-cli"),
                patch("src.external_llm.subprocess.run", side_effect=fake_run) as execute,
            ):
                result = runner.generate("hello")

            self.assertEqual(execute.call_count, 1)
            self.assertEqual(result["text"], "復元成功")
            self.assertEqual(result["encoding_status"], "transcoded_utf16_bom")


if __name__ == "__main__":
    unittest.main()
