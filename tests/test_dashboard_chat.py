import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark_dashboard import chat_request, context_request, web_search_request


class DashboardChatTests(unittest.TestCase):
    def test_text_file_is_stored_and_bounded_text_context_is_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = b"Project notes: DC-M01 is a memory-first assistant."
            with patch("src.benchmark_dashboard.ROOT", root), patch(
                "src.benchmark_dashboard._runtime_request",
                return_value={"answer": "summarized", "provider_id": "qwen35-memory"},
            ) as request:
                result = chat_request({
                    "prompt": "Summarize this",
                    "attachments": [{"name": "notes.md", "type": "text/markdown",
                                     "content_base64": base64.b64encode(raw).decode()}],
                })
                self.assertEqual(result["answer"], "summarized")
                self.assertTrue(result["attachments"][0]["content_included"])
                payload = request.call_args.args[0]
                self.assertIn("Project notes", payload["observed_state"]["text_attachment_context"])
                saved = list((root / "data" / "chat_uploads").iterdir())
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0].read_bytes(), raw)

    def test_binary_attachment_is_saved_but_not_claimed_as_decoded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = b"\x89PNG\r\n\x1a\n"
            with patch("src.benchmark_dashboard.ROOT", root), patch(
                "src.benchmark_dashboard._runtime_request",
                return_value={"answer": "file metadata received"},
            ) as request:
                result = chat_request({"prompt": "What is in this image?", "attachments": [{
                    "name": "picture.png", "type": "image/png",
                    "content_base64": base64.b64encode(raw).decode(),
                }]})
                attachment = result["attachments"][0]
                self.assertFalse(attachment["content_included"])
                self.assertFalse(attachment["vision_included"])
                self.assertEqual(attachment["vision_status"], "decode_failed")
                saved = list((root / "data" / "chat_uploads").iterdir())
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0].read_bytes(), raw)
                self.assertIn("Do not claim", request.call_args.args[0]["prompt"])

    def test_upload_limits_and_missing_input_are_rejected_before_runtime(self):
        with patch("src.benchmark_dashboard._runtime_request") as request:
            with self.assertRaises(ValueError):
                chat_request({"prompt": "", "attachments": []})
            with self.assertRaises(ValueError):
                chat_request({"prompt": "hi", "attachments": [{"name": "bad.txt",
                    "type": "text/plain", "content_base64": "!!!"}]})
            request.assert_not_called()

    def test_context_request_validates_and_routes_selected_length(self):
        with patch("src.benchmark_dashboard._runtime_request", return_value={"context_size": 4096}) as request:
            self.assertEqual(context_request({"context_size": 4096})["context_size"], 4096)
            request.assert_called_once_with({"action": "context_set", "context_size": 4096}, timeout=120.0)
        for value in (True, 256, 3072, 16384, "4096"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                context_request({"context_size": value})

    def test_web_search_request_respects_an_explicitly_frozen_search_policy(self):
        from src.ai.native.lightweight_web_search import (
            WebAccessFrozen,
        )
        from src.foundations.runtime.feature_freeze import FeatureFreezeController
        with tempfile.TemporaryDirectory() as root:
            freeze = FeatureFreezeController(Path(root) / "freeze.json")
            with patch("src.ai.native.lightweight_web_search.FeatureFreezeController", return_value=freeze), \
                    self.assertRaises(WebAccessFrozen):
                web_search_request({"query": "DC-M01", "wifi_capacity_bytes_per_second": 200_000})


if __name__ == "__main__":
    unittest.main()
