import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.adaptive_media_observation import AdaptiveMediaObservationRoute
from src.adaptive_scene_sampler import detect_video_scenes, plan_scene_snapshots


class AdaptiveSceneSamplerTests(unittest.TestCase):
    def test_baseline_one_fps_is_reserved_before_high_motion_scene_gets_extra_frames(self):
        result = plan_scene_snapshots(
            1200, 60.0, 20.0,
            [
                {"start_frame": 0, "end_frame": 600, "complexity": 0.0},
                {"start_frame": 600, "end_frame": 1200, "complexity": 1.0},
            ],
            snapshot_limit=120, sampling_fps_cap=120,
        )
        self.assertEqual(result["selected_count"], 120)
        self.assertLessEqual(result["selected_count"], 120)
        self.assertEqual(result["scenes"][0]["selected_count"], 10)
        self.assertEqual(result["scenes"][0]["sampling_fps"], 1.0)
        self.assertGreater(result["scenes"][1]["selected_count"], 10)
        self.assertGreater(result["scenes"][1]["sampling_fps"], 1.0)

    def test_sampling_fps_can_be_limited_to_one_through_120(self):
        result = plan_scene_snapshots(
            3600, 60.0, 60.0,
            [{"start_frame": 0, "end_frame": 3600, "complexity": 1.0}],
            snapshot_limit=120, sampling_fps_cap=1,
        )
        self.assertEqual(result["selected_count"], 60)
        self.assertAlmostEqual(result["effective_sampling_fps"], 1.0)
        self.assertEqual(result["sampling_fps_cap"], 1)

    def test_total_snapshot_limit_wins_over_dense_scene_targets(self):
        result = plan_scene_snapshots(
            6000, 60.0, 100.0,
            [
                {"start_frame": 0, "end_frame": 3000, "complexity": 0.0},
                {"start_frame": 3000, "end_frame": 6000, "complexity": 1.0},
            ],
            snapshot_limit=24, sampling_fps_cap=120,
        )
        self.assertLessEqual(result["selected_count"], 24)
        self.assertEqual(result["selected_count"], 24)
        self.assertEqual(len(result["frame_indices"]), len(set(result["frame_indices"])))

    def test_scene_detector_converts_pts_time_to_source_frame_indices(self):
        output = (
            "[Parsed_metadata_1] frame:0 pts_time:1.666667\n"
            "lavfi.scene_score=0.82\n"
            "[Parsed_metadata_1] frame:1 pts_time:5.000000\n"
            "lavfi.scene_score=0.55\n"
        )
        with patch("src.adaptive_scene_sampler.shutil.which", return_value="/usr/bin/ffmpeg"), \
             patch("src.adaptive_scene_sampler.subprocess.run",
                   return_value=SimpleNamespace(returncode=0, stdout="", stderr=output)):
            scenes, report = detect_video_scenes("clip.mp4", 600, 60.0)
        self.assertEqual(report["scene_cut_count"], 2)
        self.assertEqual(scenes[0]["end_frame"], 100)
        self.assertEqual(scenes[1]["start_frame"], 100)
        self.assertEqual(scenes[1]["end_frame"], 300)
        self.assertEqual(scenes[1]["complexity"], 0.82)

    def test_static_image_uses_one_second_elapsed_time(self):
        png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (16).to_bytes(4, "big") + (9).to_bytes(4, "big") + b"\x08\x02"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "still.png"
            path.write_bytes(png)
            result = AdaptiveMediaObservationRoute().inspect(path, snapshot_limit=48, sampling_fps_cap=24)
        self.assertEqual(result["snapshot_count_selected"], 1)
        self.assertEqual(result["sampled_timestamps_seconds"], [1.0])
        self.assertEqual(result["elapsed_seconds"], [1.0])
        self.assertEqual(result["effective_sampling_fps"], 1.0)


if __name__ == "__main__":
    unittest.main()
