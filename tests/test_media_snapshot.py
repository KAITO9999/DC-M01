import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.media_snapshot import MediaSnapshotError, generate_recent_gif

GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


class MediaSnapshotTests(unittest.TestCase):
    def test_recent_gif_generation_is_bounded_and_atomic(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.mp4"
            source.write_bytes(b"video-placeholder")
            output = Path(root) / "recent.gif"
            def fake_run(command, **kwargs):
                self.assertFalse(kwargs.get("shell", True))
                self.assertIn("-protocol_whitelist", command)
                self.assertEqual(command[command.index("-protocol_whitelist") + 1], "file,pipe")
                self.assertIn("-sseof", command)
                self.assertTrue(any("palettegen=max_colors=64:stats_mode=diff" in arg for arg in command))
                Path(command[-1]).write_bytes(GIF)
                class Result:
                    returncode = 0
                    stderr = ""
                return Result()
            with patch("src.media_snapshot.subprocess.run", side_effect=fake_run):
                result = generate_recent_gif(source, lookback_seconds=3, fps=2,
                                              width=320, quality=64, output=output,
                                              ffmpeg_path="/mock/ffmpeg")
            self.assertEqual(result["status"], "created")
            self.assertEqual(result["frame_count"], 1)
            self.assertEqual(result["lookback_seconds"], 3.0)
            self.assertTrue(output.is_file())
            self.assertEqual(output.read_bytes(), GIF)
            self.assertEqual(source.read_bytes(), b"video-placeholder")
            self.assertFalse(result["network_input_allowed"])

    def test_rejects_url_symlink_and_unsafe_options(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.mp4"
            source.write_bytes(b"video")
            with self.assertRaises(ValueError):
                generate_recent_gif("https://example.org/video.mp4", ffmpeg_path="/mock/ffmpeg")
            with self.assertRaises(ValueError):
                generate_recent_gif(source, fps=30, ffmpeg_path="/mock/ffmpeg")
            link = Path(root) / "alias.mp4"
            link.symlink_to(source)
            with self.assertRaises(ValueError):
                generate_recent_gif(link, ffmpeg_path="/mock/ffmpeg")

    def test_rejects_invalid_or_oversized_output(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.mp4"
            source.write_bytes(b"video")
            output = Path(root) / "bad.gif"
            def fake_run(command, **kwargs):
                Path(command[-1]).write_bytes(b"not-a-gif")
                class Result:
                    returncode = 0
                    stderr = ""
                return Result()
            with patch("src.media_snapshot.subprocess.run", side_effect=fake_run):
                with self.assertRaises(MediaSnapshotError):
                    generate_recent_gif(source, output=output, ffmpeg_path="/mock/ffmpeg")
            self.assertFalse(output.exists())

    def test_ffmpeg_failure_is_reported_without_output(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.mp4"
            source.write_bytes(b"video")
            output = Path(root) / "bad.gif"
            class Result:
                returncode = 2
                stderr = "unsupported codec"
            with patch("src.media_snapshot.subprocess.run", return_value=Result()):
                with self.assertRaisesRegex(MediaSnapshotError, "unsupported codec"):
                    generate_recent_gif(source, output=output, ffmpeg_path="/mock/ffmpeg")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
