import base64
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.runtime_extensions import media_command


class MediaCliTests(unittest.TestCase):
    def test_analyze_routes_local_image_to_qwen_vision_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "screen.png"
            payload = b"png fixture"
            source.write_bytes(payload)
            with (
                patch(
                    "src.benchmark_dashboard.chat_request",
                    return_value={"answer": "Image analyzed"},
                ) as request,
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                media_command(["analyze", str(source), "--prompt", "Describe this screen"])
        request.assert_called_once()
        sent = request.call_args.args[0]
        self.assertEqual(sent["prompt"], "Describe this screen")
        self.assertEqual(sent["attachments"][0]["type"], "image/png")
        self.assertEqual(
            base64.b64decode(sent["attachments"][0]["content_base64"]),
            payload,
        )
        self.assertIn("Image analyzed", output.getvalue())

    def test_analyze_rejects_symlink_and_unsupported_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = root / "real.png"
            real.write_bytes(b"image")
            link = root / "link.png"
            link.symlink_to(real)
            with self.assertRaisesRegex(SystemExit, "symbolic-link"):
                media_command(["analyze", str(link)])
            unsupported = root / "payload.txt"
            unsupported.write_text("not media", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "supports local"):
                media_command(["analyze", str(unsupported)])


if __name__ == "__main__":
    unittest.main()
