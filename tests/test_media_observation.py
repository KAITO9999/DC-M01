import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.media_observation import (
    MediaObservationRoute,
    _automatic_snapshot_count,
    _evenly_spaced_indices,
    _gif_duration_seconds,
    _gif_frame_count,
    _parse_fps,
    _scene_sampling_plan,
)


class MediaObservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_png_header_is_detected_and_dimensions_are_bounded(self):
        path = self.root / "still.png"
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (16).to_bytes(4, "big") + (9).to_bytes(4, "big") + b"\x08\x02")
        result = MediaObservationRoute().inspect(path, snapshot_count=12)
        self.assertEqual(result["media_type"], "PNG")
        self.assertEqual((result["width"], result["height"]), (16, 9))
        self.assertEqual(result["snapshot_count_actual"], 1)
        self.assertFalse(result["model_vision_connected"])

    def test_gif_frame_parser_and_sampling_route(self):
        gif = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
        self.assertEqual(_gif_frame_count(gif), 1)
        path = self.root / "still.gif"
        path.write_bytes(gif)
        result = MediaObservationRoute().inspect(path, snapshot_count=12)
        self.assertEqual(result["media_type"], "GIF")
        self.assertEqual(result["frame_count"], 1)
        self.assertEqual(_gif_duration_seconds(gif), 0.02)
        self.assertEqual(result["sampled_frame_indices"], [0])
        self.assertEqual(result["snapshot_count_actual"], 1)

    def test_automatic_snapshot_count_scales_with_frame_rate_and_respects_user_range(self):
        self.assertEqual(_automatic_snapshot_count(300), 12)
        self.assertEqual(_automatic_snapshot_count(1800), 60)
        self.assertEqual(_automatic_snapshot_count(9000), 120)
        self.assertEqual(_automatic_snapshot_count(1800, 24, 48), 48)
        self.assertEqual(_automatic_snapshot_count(1800, 24, 48, 60), 30)
        with self.assertRaises(ValueError):
            _automatic_snapshot_count(1800, 49, 48)

    def test_scene_sampling_rate_varies_from_one_to_user_selected_cap(self):
        plan = _scene_sampling_plan(1200, 60.0, [
            {"start_frame": 0, "end_frame": 600, "complexity": 0.0},
            {"start_frame": 600, "end_frame": 1200, "complexity": 1.0},
        ], max_snapshot_fps=120)
        self.assertEqual(plan[0]["sampling_fps"], 1)
        self.assertEqual(plan[1]["sampling_fps"], 60.0)
        self.assertEqual(len(plan[0]["frame_indices"]), 10)
        self.assertEqual(len(plan[1]["frame_indices"]), 600)
        self.assertEqual(plan[1]["timestamps_seconds"][0], 10.0)

    def test_scene_sampling_respects_user_maximum_and_rejects_out_of_range(self):
        plan = _scene_sampling_plan(120, 120.0,
            [{"start_frame": 0, "end_frame": 120, "complexity": 1.0}], 24)
        self.assertEqual(plan[0]["sampling_fps"], 24)
        with self.assertRaises(ValueError):
            _scene_sampling_plan(120, 120.0, [], 121)

    def test_video_fps_metadata_drives_automatic_snapshot_selection(self):
        path = self.root / "clip.mp4"
        path.write_bytes(b"test-video-placeholder")
        payload = {"streams": [{"width": 1920, "height": 1080,
                                "nb_read_frames": "1800", "duration": "30.0",
                                "avg_frame_rate": "60/1", "r_frame_rate": "60/1"}]}
        class Probe:
            returncode = 0
            stdout = __import__("json").dumps(payload)
        with patch("src.media_observation.shutil.which", side_effect=lambda name: "/usr/bin/" + name), \
             patch("src.media_observation.subprocess.run", return_value=Probe()):
            result = MediaObservationRoute().inspect(path, snapshot_range=(24, 48))
        self.assertEqual(result["detected_fps"], 60.0)
        self.assertEqual(result["snapshot_count_selected"], 48)
        self.assertEqual(result["snapshot_count_actual"], 48)
        self.assertEqual(result["sampled_frame_indices"][0], 0)
        self.assertEqual(result["sampled_frame_indices"][-1], 1799)

    def test_fixed_snapshot_count_overrides_automatic_mode(self):
        path = self.root / "clip.mp4"
        path.write_bytes(b"test-video-placeholder")
        payload = {"streams": [{"width": 640, "height": 480,
                                "nb_read_frames": "1800", "duration": "30.0",
                                "avg_frame_rate": "60/1", "r_frame_rate": "60/1"}]}
        class Probe:
            returncode = 0
            stdout = __import__("json").dumps(payload)
        with patch("src.media_observation.shutil.which", side_effect=lambda name: "/usr/bin/" + name), \
             patch("src.media_observation.subprocess.run", return_value=Probe()):
            result = MediaObservationRoute().inspect(path, snapshot_count=12)
        self.assertEqual(result["snapshot_count_mode"], "fixed")
        self.assertEqual(result["snapshot_count_selected"], 12)

    def test_fps_parser_handles_rational_metadata(self):
        self.assertEqual(_parse_fps("30000/1001"), 30000 / 1001)
        self.assertIsNone(_parse_fps("0/0"))

    def test_snapshot_sampling_spans_first_and_last_frame(self):
        indices = _evenly_spaced_indices(1000, 12)
        self.assertEqual(len(indices), 12)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 999)
        self.assertEqual(indices, sorted(set(indices)))

    def test_video_path_reports_missing_decoder_without_failing_silently(self):
        path = self.root / "clip.mp4"
        path.write_bytes(b"test-video-placeholder")
        with patch("src.media_observation.shutil.which", return_value=None):
            result = MediaObservationRoute().inspect(path, snapshot_count=24)
        self.assertEqual(result["status"], "decoder_unavailable")
        self.assertEqual(result["media_type"], "VIDEO")
        self.assertFalse(result["available"]["ffmpeg"])
        self.assertFalse(result["model_vision_connected"])

    def test_rejects_bad_signature_invalid_count_and_oversized_file(self):
        path = self.root / "unknown.bin"
        path.write_bytes(b"not-media")
        with self.assertRaisesRegex(ValueError, "unsupported media"):
            MediaObservationRoute().inspect(path)
        with self.assertRaises(ValueError):
            MediaObservationRoute().inspect(path, snapshot_count=11)
        with self.assertRaises(ValueError):
            MediaObservationRoute(max_file_bytes=4).inspect(path)


if __name__ == "__main__":
    unittest.main()
