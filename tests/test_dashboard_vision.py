import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import benchmark_dashboard


class DashboardVisionTests(unittest.TestCase):
    @staticmethod
    def attachment(name, mime, raw):
        return {
            "name": name,
            "type": mime,
            "content_base64": base64.b64encode(raw).decode("ascii"),
        }

    def test_image_and_video_frames_are_sent_to_qwen_vision_with_timestamps(self):
        jpeg = b"\xff\xd8\xff\xd9"
        image_metadata = {
            "kind": "image", "source_name": "screen.png",
            "source_width": 640, "source_height": 480,
            "normalized_bytes": len(jpeg),
        }
        video_metadata = {
            "kind": "video", "source_name": "clip.mp4", "duration_seconds": 10.0,
            "analysis_mode": "bounded_scene_aware_keyframes_not_continuous_video",
        }
        video_frames = [
            {
                "image": {
                    "mime_type": "image/jpeg",
                    "data_base64": base64.b64encode(jpeg).decode("ascii"),
                },
                "timestamp_seconds": float(index + 1),
                "scene_index": index,
                "scene_complexity": 0.5,
                "frame_bytes": len(jpeg),
                "frame_index": (index + 1) * 30,
                "label": f"Frame {index + 1}",
            }
            for index in range(3)
        ]
        captured = []

        def runtime_request(payload, timeout=120.0):
            captured.append(payload)
            return {"answer": "Vision received", "provider_id": "qwen35-memory"}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark_dashboard, "ROOT", Path(directory)),
            patch(
                "src.media_vision.MediaVisionAdapter.prepare_image",
                autospec=True,
                return_value={"image": {
                    "mime_type": "image/jpeg",
                    "data_base64": base64.b64encode(jpeg).decode("ascii"),
                }, "metadata": image_metadata},
            ),
            patch(
                "src.media_vision.MediaVisionAdapter.prepare_video",
                autospec=True,
                side_effect=lambda self, path: (
                    self.max_frames == 3
                    and {"frames": video_frames, "metadata": video_metadata}
                ),
            ),
            patch.object(benchmark_dashboard, "_runtime_request", side_effect=runtime_request),
        ):
            result = benchmark_dashboard.chat_request({
                "prompt": "Compare the static screenshot to the video sequence.",
                "attachments": [
                    self.attachment("screen.png", "image/png", b"png input"),
                    self.attachment("clip.mp4", "video/mp4", b"video input"),
                ],
            })

        self.assertEqual(result["answer"], "Vision received")
        self.assertTrue(result["vision_analysis"]["enabled"])
        self.assertEqual(result["vision_analysis"]["frame_count"], 4)
        self.assertEqual(len(captured[0]["images"]), 4)
        self.assertEqual(captured[0]["images"][0]["mime_type"], "image/jpeg")
        descriptors = captured[0]["observed_state"]["vision_frames"]
        self.assertEqual(len(descriptors), 4)
        self.assertEqual(descriptors[1]["timestamp_seconds"], 1.0)
        self.assertIn("not continuous video", captured[0]["prompt"])
        self.assertTrue(all(row["vision_included"] for row in result["attachments"]))

    def test_nonvisual_file_preserves_text_only_fallback(self):
        captured = []

        def runtime_request(payload, timeout=120.0):
            captured.append(payload)
            return {"answer": "Text extracted", "provider_id": "qwen35-memory"}

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark_dashboard, "ROOT", Path(directory)),
            patch.object(benchmark_dashboard, "_runtime_request", side_effect=runtime_request),
        ):
            result = benchmark_dashboard.chat_request({
                "prompt": "Read this source file.",
                "attachments": [
                    self.attachment("snippet.txt", "text/plain", b"print('hello')"),
                ],
            })
        self.assertEqual(result["answer"], "Text extracted")
        self.assertNotIn("images", captured[0])
        self.assertIn("print('hello')", captured[0]["observed_state"]["text_attachment_context"])
        self.assertFalse(result["vision_analysis"]["enabled"])

    def test_vision_payload_rejects_oversize_request_before_runtime_call(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(benchmark_dashboard, "ROOT", Path(directory)),
            patch(
                "src.media_vision.MediaVisionAdapter.prepare_image",
                autospec=True,
                return_value={
                    "image": {
                        "mime_type": "image/jpeg",
                        "data_base64": "A" * (230 * 1024),
                    },
                    "metadata": {
                        "kind": "image", "source_name": "large.png",
                        "source_width": 640, "source_height": 480,
                    },
                },
            ),
            patch.object(benchmark_dashboard, "_runtime_request") as runtime_request,
        ):
            with self.assertRaises(ValueError):
                benchmark_dashboard.chat_request({
                    "prompt": "Inspect image",
                    "attachments": [
                        self.attachment("one.png", "image/png", b"x"),
                        self.attachment("two.png", "image/png", b"x"),
                        self.attachment("three.png", "image/png", b"x"),
                        self.attachment("four.png", "image/png", b"x"),
                    ],
                })
            runtime_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
