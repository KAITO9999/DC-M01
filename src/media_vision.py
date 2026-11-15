"""FFmpeg-backed local image/video frame preparation for the Qwen Vision route.

Only local files are accepted. Video is represented by a bounded, scene-aware
set of timestamped JPEG frames; it is not treated as continuous video input.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.adaptive_scene_sampler import detect_video_scenes, plan_scene_snapshots
from src.media_observation import MediaObservationRoute

MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_SOURCE_PIXELS = 50_000_000
MAX_FRAME_BYTES = 150 * 1024
MAX_VISION_FRAMES = 4
MAX_VIDEO_SNAPSHOTS = 12

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}


class MediaVisionError(RuntimeError):
    """A local media asset could not be safely prepared for model vision."""


def _local_file(path: str | Path) -> Path:
    raw = str(path)
    if "://" in raw or raw.startswith(("data:", "content:", "rtsp:", "rtmp:")):
        raise ValueError("only local file paths are accepted")
    original = Path(path).expanduser()
    if original.is_symlink():
        raise ValueError("symbolic-link media inputs are rejected")
    resolved = original.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("media input must be a regular file")
    size = resolved.stat().st_size
    if not 1 <= size <= MAX_SOURCE_BYTES:
        raise ValueError(f"media source must be between 1 byte and {MAX_SOURCE_BYTES} bytes")
    return resolved


def _ffmpeg_path() -> str:
    value = shutil.which("ffmpeg")
    if not value:
        raise MediaVisionError("FFmpeg is unavailable")
    return value


def _encode_jpeg(
    source: Path,
    *,
    timestamp: float | None,
    timeout_seconds: int,
) -> bytes:
    ffmpeg = _ffmpeg_path()
    if timestamp is not None and (not math.isfinite(timestamp) or timestamp < 0):
        raise ValueError("frame timestamp must be finite and non-negative")
    attempts = ((640, 10), (512, 13), (384, 16))
    last_error = "FFmpeg produced no JPEG frame"
    for width, quality in attempts:
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-protocol_whitelist", "file,pipe"]
        if timestamp is not None:
            command.extend(["-ss", f"{timestamp:.6f}"])
        command.extend([
            "-i", str(source), "-frames:v", "1",
            "-vf", f"scale='min({width},iw)':-2:flags=lanczos,format=yuvj420p",
            "-q:v", str(quality), "-an", "-sn", "-dn",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ])
        try:
            result = subprocess.run(
                command, capture_output=True, timeout=timeout_seconds,
                check=False, shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MediaVisionError(f"FFmpeg frame conversion timed out after {timeout_seconds}s") from exc
        except OSError as exc:
            raise MediaVisionError(f"FFmpeg could not execute: {type(exc).__name__}") from exc
        if result.returncode != 0:
            last_error = (result.stderr or b"").decode("utf-8", errors="replace")[-1000:]
            continue
        data = result.stdout
        if not data.startswith(b"\xff\xd8") or len(data) < 4:
            last_error = "FFmpeg did not return a valid JPEG stream"
            continue
        if len(data) <= MAX_FRAME_BYTES:
            return data
        last_error = f"encoded JPEG remains above {MAX_FRAME_BYTES} bytes at width {width}"
    raise MediaVisionError(last_error)


def _choose_scene_timestamps(
    plan: dict[str, Any],
    *,
    duration_seconds: float,
    max_frames: int,
) -> list[tuple[float, int, float]]:
    """Choose one central frame per high-value scene, then fill temporal gaps."""
    if not 1 <= max_frames <= MAX_VISION_FRAMES:
        raise ValueError(f"max_frames must be within 1..{MAX_VISION_FRAMES}")
    scene_rows = []
    for scene in plan.get("scenes", []):
        timestamps = scene.get("timestamps_seconds", [])
        if not timestamps:
            continue
        center = (float(scene["start_frame"]) + float(scene["end_frame"]) - 1.0) / 2.0
        fps = float(plan["source_fps"])
        timestamp = min(timestamps, key=lambda item: abs(float(item) * fps - center))
        scene_rows.append((
            float(timestamp),
            int(scene.get("scene", 0)),
            float(scene.get("complexity", 0.0)),
            float(scene.get("duration_seconds", 0.0)),
        ))
    scene_rows.sort(
        key=lambda item: (-(item[2] * 0.7 + min(item[3] / 10.0, 1.0) * 0.3), item[0])
    )
    chosen = scene_rows[:max_frames]
    if len(chosen) < max_frames:
        all_times = sorted({float(value) for value in plan.get("timestamps_seconds", [])})
        remaining = [value for value in all_times if all(abs(value - item[0]) > 1e-3 for item in chosen)]
        slots = max_frames - len(chosen)
        if remaining and slots:
            indices = (
                [len(remaining) // 2]
                if slots == 1 else
                sorted({round(i * (len(remaining) - 1) / (slots - 1)) for i in range(slots)})
            )
            for index in indices:
                if index < len(remaining):
                    chosen.append((remaining[index], -1, 0.0, 0.0))
    if not chosen:
        timestamps = plan.get("timestamps_seconds", [])
        if timestamps:
            chosen = [(float(timestamps[0]), -1, 0.0, 0.0)]
        else:
            chosen = [(0.0, -1, 0.0, duration_seconds)]
    chosen.sort(key=lambda item: item[0])
    # De-duplicate and reapply the hard cap after temporal fill.
    result = []
    for item in chosen:
        if all(abs(item[0] - prior[0]) > 1e-3 for prior in result):
            result.append(item)
        if len(result) >= max_frames:
            break
    return result


class MediaVisionAdapter:
    """Prepare local image/video attachments for the existing Qwen Vision model."""

    def __init__(
        self,
        *,
        max_source_bytes: int = MAX_SOURCE_BYTES,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        max_frames: int = MAX_VISION_FRAMES,
        ffmpeg_timeout_seconds: int = 30,
        scene_timeout_seconds: int = 45,
    ):
        if isinstance(max_source_bytes, bool) or not isinstance(max_source_bytes, int) or not 1 <= max_source_bytes <= MAX_SOURCE_BYTES:
            raise ValueError("max_source_bytes is outside the safe range")
        if isinstance(max_frame_bytes, bool) or not isinstance(max_frame_bytes, int) or not 32 * 1024 <= max_frame_bytes <= MAX_FRAME_BYTES:
            raise ValueError("max_frame_bytes is outside the safe range")
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= MAX_VISION_FRAMES:
            raise ValueError("max_frames must be within 1..4")
        if not 1 <= ffmpeg_timeout_seconds <= 120 or not 1 <= scene_timeout_seconds <= 90:
            raise ValueError("media timeouts are outside the safe range")
        self.max_source_bytes = max_source_bytes
        self.max_frame_bytes = max_frame_bytes
        self.max_frames = max_frames
        self.ffmpeg_timeout_seconds = ffmpeg_timeout_seconds
        self.scene_timeout_seconds = scene_timeout_seconds
        self.inspector = MediaObservationRoute(max_file_bytes=max_source_bytes)

    def _frame(self, source: Path, *, timestamp: float | None) -> bytes:
        data = _encode_jpeg(
            source, timestamp=timestamp, timeout_seconds=self.ffmpeg_timeout_seconds,
        )
        if len(data) > self.max_frame_bytes:
            raise MediaVisionError("normalized JPEG exceeds the configured frame byte limit")
        return data

    @staticmethod
    def _vision_item(data: bytes) -> dict[str, str]:
        import base64
        return {
            "mime_type": "image/jpeg",
            "data_base64": base64.b64encode(data).decode("ascii"),
        }

    def prepare_image(self, path: str | Path) -> dict[str, Any]:
        source = _local_file(path)
        if source.stat().st_size > self.max_source_bytes:
            raise ValueError("image source exceeds the configured byte limit")
        if source.suffix.casefold() not in IMAGE_SUFFIXES:
            raise ValueError("unsupported image suffix")
        if source.suffix.casefold() in {".png", ".jpg", ".jpeg", ".gif"}:
            metadata = self.inspector.inspect(source)
        else:
            # WebP, BMP and TIFF use ffprobe directly; Pillow is not required.
            metadata = self._probe_with_ffprobe(source)
        width, height = int(metadata.get("width", 0)), int(metadata.get("height", 0))
        if width < 1 or height < 1 or width * height > MAX_SOURCE_PIXELS:
            raise ValueError("image dimensions are invalid or exceed 50 megapixels")
        jpeg = self._frame(source, timestamp=None)
        return {
            "image": self._vision_item(jpeg),
            "metadata": {
                "kind": "image",
                "source_name": source.name,
                "source_width": width,
                "source_height": height,
                "source_bytes": source.stat().st_size,
                "normalized_mime_type": "image/jpeg",
                "normalized_bytes": len(jpeg),
                "analysis_is_lossy_resize": True,
            },
        }

    def _probe_with_ffprobe(self, source: Path) -> dict[str, Any]:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise MediaVisionError("ffprobe is unavailable")
        result = subprocess.run(
            [
                ffprobe, "-nostdin", "-protocol_whitelist", "file,pipe",
                "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "json", str(source),
            ],
            capture_output=True, text=True, timeout=20, check=False, shell=False,
        )
        if result.returncode != 0:
            raise MediaVisionError("ffprobe could not read image metadata")
        import json
        payload = json.loads(result.stdout)
        streams = payload.get("streams", [])
        if not streams:
            raise MediaVisionError("image stream was not found")
        return {
            "media_type": "IMAGE",
            "width": int(streams[0].get("width", 0)),
            "height": int(streams[0].get("height", 0)),
        }

    def prepare_video(self, path: str | Path) -> dict[str, Any]:
        source = _local_file(path)
        if source.suffix.casefold() not in VIDEO_SUFFIXES:
            raise ValueError("unsupported video suffix")
        info = self.inspector.inspect(
            source, snapshot_count=MAX_VIDEO_SNAPSHOTS,
            snapshot_range=(12, 12), frames_per_snapshot=30,
            max_snapshot_fps=12,
        )
        if info.get("status") != "metadata_ready":
            raise MediaVisionError("video metadata could not be established")
        frame_count = int(info["frame_count"])
        source_fps = float(info.get("detected_fps") or info.get("avg_frame_rate_metadata") or 0.0)
        duration = float(info.get("duration_seconds") or 0.0)
        width, height = int(info.get("width", 0)), int(info.get("height", 0))
        if frame_count < 1 or source_fps <= 0 or duration <= 0:
            raise MediaVisionError("video frame count, frame rate, or duration is invalid")
        if width < 1 or height < 1 or width * height > MAX_SOURCE_PIXELS:
            raise MediaVisionError("video frame dimensions exceed the 50-megapixel safety limit")
        if duration > 600 or frame_count > 100_000:
            raise MediaVisionError("video exceeds the 10-minute / 100,000-frame analysis limit")
        scenes, detection = detect_video_scenes(
            source, frame_count, source_fps, threshold=0.30,
            timeout_seconds=self.scene_timeout_seconds,
        )
        if detection.get("status") not in {"ok", "scene_detection_partial"}:
            scenes = [{"start_frame": 0, "end_frame": frame_count, "complexity": 0.0}]
        plan = plan_scene_snapshots(
            frame_count, source_fps, duration, scenes,
            snapshot_limit=MAX_VIDEO_SNAPSHOTS, sampling_fps_cap=12,
        )
        selected = _choose_scene_timestamps(
            plan, duration_seconds=duration, max_frames=self.max_frames,
        )
        frames = []
        for index, (timestamp, scene_index, complexity, _scene_duration) in enumerate(selected):
            jpeg = self._frame(source, timestamp=timestamp)
            frames.append({
                "image": self._vision_item(jpeg),
                "timestamp_seconds": round(timestamp, 3),
                "scene_index": scene_index,
                "scene_complexity": round(complexity, 4),
                "frame_bytes": len(jpeg),
                "frame_index": round(timestamp * source_fps),
                "label": f"Frame {index + 1} at {timestamp:.3f}s",
            })
        return {
            "frames": frames,
            "metadata": {
                "kind": "video",
                "source_name": source.name,
                "source_bytes": source.stat().st_size,
                "source_width": width,
                "source_height": height,
                "source_fps": source_fps,
                "duration_seconds": round(duration, 3),
                "source_frame_count": frame_count,
                "scene_detection": detection,
                "selected_frames": [
                    {key: frame[key] for key in (
                        "timestamp_seconds", "scene_index", "scene_complexity",
                        "frame_bytes", "frame_index",
                    )}
                    for frame in frames
                ],
                "frame_count": len(frames),
                "analysis_mode": "bounded_scene_aware_keyframes_not_continuous_video",
            },
        }


__all__ = [
    "IMAGE_SUFFIXES",
    "VIDEO_SUFFIXES",
    "MediaVisionAdapter",
    "MediaVisionError",
]
