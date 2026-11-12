"""Bounded media intake for image/GIF/video observation.

This is an acquisition adapter, not a vision model. It decodes pixels only when
Pillow is installed; video frame extraction requires ffmpeg/ffprobe. The route
never executes media-provided code and never loads a whole video into RAM.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.state_observation import SnapshotPolicy

DEFAULT_MAX_FILE_BYTES = 128 * 1024 * 1024
HARD_MAX_FILE_BYTES = 512 * 1024 * 1024
SUPPORTED_IMAGE_TYPES = {"PNG", "JPEG", "GIF"}


def _gif_frame_count(data: bytes) -> int:
    if len(data) < 13 or data[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError("invalid GIF header")
    packed = data[10]
    offset = 13
    if packed & 0x80:
        offset += 3 * (2 ** ((packed & 0x07) + 1))
    frames = 0
    while offset < len(data):
        marker = data[offset]
        offset += 1
        if marker == 0x3B:  # trailer
            break
        if marker == 0x21:  # extension; skip label and data sub-blocks
            if offset >= len(data):
                raise ValueError("truncated GIF extension")
            offset += 1
            while True:
                if offset >= len(data):
                    raise ValueError("truncated GIF extension block")
                size = data[offset]
                offset += 1
                if size == 0:
                    break
                offset += size
        elif marker == 0x2C:  # image descriptor
            if offset + 9 > len(data):
                raise ValueError("truncated GIF image descriptor")
            local_packed = data[offset + 8]
            offset += 9
            if local_packed & 0x80:
                offset += 3 * (2 ** ((local_packed & 0x07) + 1))
            if offset >= len(data):
                raise ValueError("truncated GIF image data")
            offset += 1  # LZW minimum code size
            while True:
                if offset >= len(data):
                    raise ValueError("truncated GIF image sub-block")
                size = data[offset]
                offset += 1
                if size == 0:
                    break
                offset += size
            frames += 1
        else:
            raise ValueError(f"invalid GIF block marker: 0x{marker:02x}")
        if offset > len(data):
            raise ValueError("truncated GIF data")
    if frames < 1:
        raise ValueError("GIF contains no frames")
    return frames


def _gif_duration_seconds(data: bytes) -> float:
    """Read per-frame GIF delays without decoding image pixels."""
    if len(data) < 13 or data[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError("invalid GIF header")
    packed = data[10]
    offset = 13 + (3 * (2 ** ((packed & 0x07) + 1)) if packed & 0x80 else 0)
    pending_delay = 0.1
    total_duration = 0.0
    frames = 0
    while offset < len(data):
        marker = data[offset]
        offset += 1
        if marker == 0x3B:
            break
        if marker == 0x21:
            if offset >= len(data):
                raise ValueError("truncated GIF extension")
            label = data[offset]
            offset += 1
            if label == 0xF9:
                if offset + 6 > len(data) or data[offset] != 4:
                    raise ValueError("invalid GIF graphic control extension")
                delay_cs = int.from_bytes(data[offset + 2:offset + 4], "little")
                pending_delay = max(delay_cs / 100.0, 0.02)
            while True:
                if offset >= len(data):
                    raise ValueError("truncated GIF extension block")
                block_size = data[offset]
                offset += 1
                if block_size == 0:
                    break
                offset += block_size
        elif marker == 0x2C:
            if offset + 9 > len(data):
                raise ValueError("truncated GIF image descriptor")
            local_packed = data[offset + 8]
            offset += 9
            if local_packed & 0x80:
                offset += 3 * (2 ** ((local_packed & 0x07) + 1))
            if offset >= len(data):
                raise ValueError("truncated GIF image data")
            offset += 1
            while True:
                if offset >= len(data):
                    raise ValueError("truncated GIF image sub-block")
                block_size = data[offset]
                offset += 1
                if block_size == 0:
                    break
                offset += block_size
            frames += 1
            total_duration += pending_delay
            pending_delay = 0.1
        else:
            raise ValueError(f"invalid GIF block marker: 0x{marker:02x}")
        if offset > len(data):
            raise ValueError("truncated GIF data")
    if frames < 1:
        raise ValueError("GIF contains no frames")
    return total_duration


def _parse_fps(value: Any) -> float | None:
    if not isinstance(value, str) or not value or value == "0/0":
        return None
    try:
        fps = float(Fraction(value))
    except (ValueError, ZeroDivisionError, TypeError):
        return None
    return fps if math.isfinite(fps) and 0 < fps <= 1000 else None


def _automatic_snapshot_count(frame_count: int, minimum: int = 12, maximum: int = 120,
                              frames_per_snapshot: int = 30) -> int:
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError("frame_count must be a positive integer")
    if not 1 <= minimum <= maximum <= 120 or minimum < 12:
        raise ValueError("snapshot range must be within 12..120")
    if isinstance(frames_per_snapshot, bool) or not isinstance(frames_per_snapshot, int) or frames_per_snapshot < 1:
        raise ValueError("frames_per_snapshot must be a positive integer")
    return min(maximum, max(minimum, math.ceil(frame_count / frames_per_snapshot)))



def _scene_sampling_plan(frame_count: int, source_fps: float,
                        scenes: list[dict[str, float | int]], max_snapshot_fps: int = 120) -> list[dict[str, Any]]:
    """Allocate 1..max_snapshot_fps samples per second per detected scene.

    Scene complexity is supplied by a detector as a normalized [0,1] score.
    This planner is deterministic and does not pretend to detect scenes itself.
    """
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError("frame_count must be a positive integer")
    if not math.isfinite(float(source_fps)) or source_fps <= 0:
        raise ValueError("source_fps must be finite and positive")
    if isinstance(max_snapshot_fps, bool) or not isinstance(max_snapshot_fps, int) or not 12 <= max_snapshot_fps <= 120:
        raise ValueError("max_snapshot_fps must be an integer from 12 to 120")
    if not scenes:
        scenes = [{"start_frame": 0, "end_frame": frame_count, "complexity": 0.0}]
    plan = []
    for scene_index, scene in enumerate(scenes):
        start = int(scene["start_frame"])
        end = int(scene["end_frame"])
        complexity = float(scene.get("complexity", 0.0))
        if start < 0 or end <= start or end > frame_count or not math.isfinite(complexity) or not 0 <= complexity <= 1:
            raise ValueError("scene boundaries or complexity are invalid")
        rate = min(max_snapshot_fps, max(1, math.ceil(1 + complexity * (max_snapshot_fps - 1))))
        stride = max(1, math.floor(source_fps / rate))
        indices = list(range(start, end, stride))
        if not indices:
            indices = [start]
        plan.append({"scene": scene_index, "start_frame": start, "end_frame": end,
                     "complexity": complexity, "sampling_fps": min(rate, source_fps),
                     "frame_stride": stride, "frame_indices": indices,
                     "timestamps_seconds": [index / source_fps for index in indices]})
    return plan


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("invalid JPEG header")
    offset = 2
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            offset += 1
            continue
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        if offset >= len(data):
            break
        marker = data[offset]
        offset += 1
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7 or marker == 0x01:
            continue
        if offset + 2 > len(data):
            break
        length = int.from_bytes(data[offset:offset + 2], "big")
        if length < 2 or offset + length > len(data):
            break
        if marker in sof and length >= 7:
            height = int.from_bytes(data[offset + 3:offset + 5], "big")
            width = int.from_bytes(data[offset + 5:offset + 7], "big")
            if width and height:
                return width, height
        offset += length
    raise ValueError("JPEG dimensions could not be read")


def _evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total < 1:
        return []
    count = SnapshotPolicy._validate_count(count)
    count = min(total, count)
    if count == 1 or total == 1:
        return [0]
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})


class MediaObservationRoute:
    def __init__(self, *, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES):
        if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int) or not 1 <= max_file_bytes <= HARD_MAX_FILE_BYTES:
            raise ValueError(f"max_file_bytes must be 1..{HARD_MAX_FILE_BYTES}")
        self.max_file_bytes = max_file_bytes

    def inspect(self, path: str | Path, *, snapshot_count: int | None = None,
                snapshot_range: tuple[int, int] = (12, 120),
                frames_per_snapshot: int = 30, max_snapshot_fps: int = 120) -> dict[str, Any]:
        if (not isinstance(snapshot_range, tuple) or len(snapshot_range) != 2):
            raise ValueError("snapshot_range must be a (minimum, maximum) pair")
        minimum = SnapshotPolicy._validate_count(snapshot_range[0])
        maximum = SnapshotPolicy._validate_count(snapshot_range[1])
        if minimum > maximum:
            raise ValueError("snapshot range minimum cannot exceed maximum")
        if isinstance(frames_per_snapshot, bool) or not isinstance(frames_per_snapshot, int) or not 1 <= frames_per_snapshot <= 10000:
            raise ValueError("frames_per_snapshot must be an integer from 1 to 10000")
        if isinstance(max_snapshot_fps, bool) or not isinstance(max_snapshot_fps, int) or not 12 <= max_snapshot_fps <= 120:
            raise ValueError("max_snapshot_fps must be an integer from 12 to 120")
        if snapshot_count is not None:
            count = SnapshotPolicy._validate_count(snapshot_count)
            mode = "fixed"
        else:
            count = None
            mode = "fps_auto"
        source = Path(path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError("media path must be a regular file")
        size = source.stat().st_size
        if size < 1 or size > self.max_file_bytes:
            raise ValueError(f"media file size must be 1..{self.max_file_bytes} bytes")
        with source.open("rb") as stream:
            header = stream.read(32)
        common = {"status": "inspected", "path_name": source.name, "file_bytes": size,
                  "snapshot_count_mode": mode, "snapshot_count_requested": count,
                  "snapshot_count_range": list(snapshot_range) if count is None else None,
                  "pixel_decode": "not_attempted"}
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            with source.open("rb") as stream:
                png_header = stream.read(24)
            width, height = int.from_bytes(png_header[16:20], "big"), int.from_bytes(png_header[20:24], "big")
            if not width or not height:
                raise ValueError("invalid PNG dimensions")
            return self._image_result(common, "PNG", width, height, 1)
        if header.startswith(b"\xff\xd8"):
            if size > 32 * 1024 * 1024:
                raise ValueError("JPEG exceeds 32 MiB metadata-scan limit")
            data = source.read_bytes()
            width, height = _jpeg_dimensions(data)
            return self._image_result(common, "JPEG", width, height, 1)
        if header[:6] in (b"GIF87a", b"GIF89a"):
            data = source.read_bytes()
            width, height = int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
            frames = _gif_frame_count(data)
            duration = _gif_duration_seconds(data)
            fps = frames / duration if duration > 0 else None
            selected_count = count if count is not None else _automatic_snapshot_count(
                frames, minimum, maximum, frames_per_snapshot)
            result = self._image_result(common, "GIF", width, height, frames)
            result.update({"duration_seconds": duration, "detected_fps": fps,
                           "snapshot_count_selected": selected_count,
                           "sampled_frame_indices": _evenly_spaced_indices(frames, selected_count),
                           "pixel_decode": self._try_pillow(source, animated=True)})
            result["snapshot_count_actual"] = len(result["sampled_frame_indices"])
            return result
        if self._looks_like_video(source):
            return self._inspect_video(source, common, count, snapshot_range, frames_per_snapshot, max_snapshot_fps)
        raise ValueError("unsupported media signature; supported inputs are PNG, JPEG, GIF, and ffmpeg-readable video")

    @staticmethod
    def _looks_like_video(source: Path) -> bool:
        return source.suffix.lower() in {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}

    @staticmethod
    def _try_pillow(source: Path, *, animated: bool) -> str:
        try:
            from PIL import Image
        except ImportError:
            return "metadata_only_pillow_unavailable"
        with Image.open(source) as image:
            image.verify()
        return "container_verified_pillow_pixels_not_exported" if animated else "container_verified_pixels_not_exported"

    def _image_result(self, common: dict[str, Any], media_type: str, width: int, height: int, frames: int) -> dict[str, Any]:
        if width < 1 or height < 1 or width * height > 100_000_000:
            raise ValueError("media dimensions are invalid or exceed 100 megapixels")
        result = {**common, "media_type": media_type, "width": width, "height": height,
                  "frame_count": frames, "route": "media_intake", "model_vision_connected": False}
        if media_type != "GIF":
            result["pixel_decode"] = "metadata_only"
            result["snapshot_count_actual"] = 1
            result["sampled_frame_indices"] = [0]
            result["elapsed_seconds"] = [0.0]
            result["elapsed_time_step_seconds"] = 1.0
        return result

    def _inspect_video(self, source: Path, common: dict[str, Any], count: int | None,
                        snapshot_range: tuple[int, int], frames_per_snapshot: int,
                        max_snapshot_fps: int = 120) -> dict[str, Any]:
        ffprobe, ffmpeg = shutil.which("ffprobe"), shutil.which("ffmpeg")
        if not ffprobe or not ffmpeg:
            return {**common, "status": "decoder_unavailable", "media_type": "VIDEO",
                    "route": "media_intake", "decoder_requirements": ["ffprobe", "ffmpeg"],
                    "available": {"ffprobe": bool(ffprobe), "ffmpeg": bool(ffmpeg)},
                    "model_vision_connected": False}
        probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                                "-show_entries", "stream=width,height,nb_read_frames,duration,avg_frame_rate,r_frame_rate", "-of", "json", str(source)],
                               capture_output=True, text=True, timeout=20, check=False)
        if probe.returncode != 0:
            raise ValueError("ffprobe could not read the video")
        payload = json.loads(probe.stdout)
        streams = payload.get("streams", [])
        if not streams:
            raise ValueError("video has no readable video stream")
        stream = streams[0]
        total = int(stream.get("nb_read_frames") or 0)
        width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
        if total < 1 or width < 1 or height < 1 or width * height > 100_000_000:
            raise ValueError("video metadata is invalid or frame count is unknown")
        duration = float(stream.get("duration") or 0.0)
        avg_fps = _parse_fps(stream.get("avg_frame_rate"))
        nominal_fps = _parse_fps(stream.get("r_frame_rate"))
        detected_fps = (total / duration) if duration > 0 else (avg_fps or nominal_fps)
        if count is None:
            minimum, maximum = snapshot_range
            selected_count = _automatic_snapshot_count(total, minimum, maximum, frames_per_snapshot)
        else:
            selected_count = count
        indices = _evenly_spaced_indices(total, selected_count)
        timestamps = [duration * index / max(total - 1, 1) for index in indices]
        sampling_fps = detected_fps or avg_fps or nominal_fps
        scene_plan = _scene_sampling_plan(total, sampling_fps, [], max_snapshot_fps) if sampling_fps else []
        return {**common, "status": "metadata_ready", "media_type": "VIDEO", "width": width, "height": height,
                "frame_count": total, "detected_fps": detected_fps, "avg_frame_rate_metadata": avg_fps,
                "nominal_frame_rate_metadata": nominal_fps, "snapshot_count_selected": selected_count,
                "sampled_frame_indices": indices, "sampled_timestamps_seconds": timestamps,
                "snapshot_count_actual": len(indices), "duration_seconds": duration, "route": "media_intake",
                "max_snapshot_fps": max_snapshot_fps, "scene_sampling_plan": scene_plan,
                "scene_detection": "not_available_in_current_intake_path",
                "pixel_decode": "metadata_only_ffmpeg_frame_extraction_not_enabled", "model_vision_connected": False}
