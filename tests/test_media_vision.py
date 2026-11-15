import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.media_vision import (
    MAX_FRAME_BYTES,
    MediaVisionAdapter,
    _choose_scene_timestamps,
)


class MediaVisionTests(unittest.TestCase):
    def test_scene_timestamp_selection_spreads_across_available_scenes(self):
        plan = {
            "source_fps": 10.0,
            "scenes": [
                {
                    "scene": 0, "start_frame": 0, "end_frame": 100,
                    "duration_seconds": 10.0, "complexity": 0.1,
                    "timestamps_seconds": [0.0, 5.0, 9.0],
                },
                {
                    "scene": 1, "start_frame": 100, "end_frame": 200,
                    "duration_seconds": 10.0, "complexity": 0.9,
                    "timestamps_seconds": [10.0, 15.0, 19.0],
                },
                {
                    "scene": 2, "start_frame": 200, "end_frame": 300,
                    "duration_seconds": 10.0, "complexity": 0.5,
                    "timestamps_seconds": [20.0, 25.0, 29.0],
                },
            ],
            "timestamps_seconds": [0.0, 5.0, 9.0, 10.0, 15.0, 19.0, 20.0, 25.0, 29.0],
        }
        selected = _choose_scene_timestamps(
            plan, duration_seconds=30.0, max_frames=4,
        )
        times = [item[0] for item in selected]
        self.assertLessEqual(len(times), 4)
        self.assertEqual(times, sorted(times))
        self.assertGreaterEqual(len({item[1] for item in selected if item[1] >= 0}), 3)

    def test_image_is_normalized_to_small_jpeg(self):
        png = (
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
            + (640).to_bytes(4, "big") + (480).to_bytes(4, "big")
            + b"\x00" * 8
        )
        jpeg = b"\xff\xd8\xff\xd9"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "screen.png"
            path.write_bytes(png)
            with patch(
                "src.media_vision.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout=jpeg, stderr=b""),
            ) as runner:
                prepared = MediaVisionAdapter().prepare_image(path)
        self.assertEqual(prepared["image"]["mime_type"], "image/jpeg")
        self.assertLessEqual(prepared["metadata"]["normalized_bytes"], MAX_FRAME_BYTES)
        self.assertEqual(prepared["metadata"]["source_width"], 640)
        self.assertEqual(runner.call_count, 1)
        self.assertIn("image2pipe", runner.call_args.args[0])

    def test_video_uses_scene_sampler_and_returns_timestamped_bounded_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"video")
            metadata = {
                "status": "metadata_ready", "media_type": "VIDEO",
                "frame_count": 300, "detected_fps": 30.0,
                "duration_seconds": 10.0, "width": 1280, "height": 720,
            }
            jpeg = b"\xff\xd8\xff\xd9"
            with (
                patch("src.media_vision.MediaObservationRoute.inspect", return_value=metadata),
                patch(
                    "src.media_vision.detect_video_scenes",
                    return_value=(
                        [
                            {"start_frame": 0, "end_frame": 100, "complexity": 0.8},
                            {"start_frame": 100, "end_frame": 200, "complexity": 0.2},
                            {"start_frame": 200, "end_frame": 300, "complexity": 0.9},
                        ],
                        {"status": "ok", "scene_cut_count": 2},
                    ),
                ),
                patch(
                    "src.media_vision.subprocess.run",
                    return_value=SimpleNamespace(returncode=0, stdout=jpeg, stderr=b""),
                ) as runner,
            ):
                prepared = MediaVisionAdapter(max_frames=4).prepare_video(path)
        self.assertEqual(len(prepared["frames"]), 4)
        times = [frame["timestamp_seconds"] for frame in prepared["frames"]]
        self.assertEqual(times, sorted(times))
        self.assertEqual(prepared["metadata"]["analysis_mode"],
                         "bounded_scene_aware_keyframes_not_continuous_video")
        self.assertEqual(runner.call_count, 4)

    def test_unsupported_scheme_and_invalid_source_are_rejected(self):
        with self.assertRaises(ValueError):
            MediaVisionAdapter().prepare_image("https://example.invalid/image.png")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-image.txt"
            path.write_text("not an image")
            with self.assertRaises(ValueError):
                MediaVisionAdapter().prepare_image(path)

    def test_frame_and_source_limits_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "screen.png"
            path.write_bytes(b"x" * (8 * 1024 * 1024 + 1))
            with self.assertRaises(ValueError):
                MediaVisionAdapter().prepare_image(path)
        with self.assertRaises(ValueError):
            MediaVisionAdapter(max_frames=5)
        with self.assertRaises(ValueError):
            MediaVisionAdapter(max_frame_bytes=MAX_FRAME_BYTES + 1)


if __name__ == "__main__":
    unittest.main()
