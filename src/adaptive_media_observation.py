"""Adapter that applies scene-aware snapshot density to the existing media metadata route."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.adaptive_scene_sampler import detect_video_scenes, plan_scene_snapshots
from src.media_observation import (
    MediaObservationRoute,
)


class AdaptiveMediaObservationRoute:
    """The selected sample positions are returned; pixel export remains a separate capability."""

    def __init__(self, base: MediaObservationRoute | None = None):
        self.base = base or MediaObservationRoute()

    def inspect(self, path: str | Path, *, snapshot_limit: int = 120,
                sampling_fps_cap: int = 120, scene_threshold: float = 0.30) -> dict[str, Any]:
        if isinstance(snapshot_limit, bool) or not isinstance(snapshot_limit, int) or not 12 <= snapshot_limit <= 120:
            raise ValueError("snapshot_limit must be within 12..120")
        if isinstance(sampling_fps_cap, bool) or not isinstance(sampling_fps_cap, int) or not 1 <= sampling_fps_cap <= 120:
            raise ValueError("sampling_fps_cap must be within 1..120")
        source = Path(path).expanduser().resolve(strict=True)
        result = self.base.inspect(source)
        result["snapshot_limit"] = snapshot_limit
        result["sampling_fps_cap"] = sampling_fps_cap

        if result.get("media_type") == "VIDEO":
            if result.get("status") != "metadata_ready":
                return result
            frame_count = int(result["frame_count"])
            duration = float(result.get("duration_seconds") or 0.0)
            source_fps = float(result.get("detected_fps") or result.get("avg_frame_rate_metadata") or 0.0)
            if duration <= 0.0 or source_fps <= 0.0:
                result.update({"status": "metadata_incomplete", "scene_detection": {"status": "not_run"},
                               "sampling_plan": None})
                return result
            scenes, detection = detect_video_scenes(source, frame_count, source_fps, threshold=scene_threshold)
            plan = plan_scene_snapshots(frame_count, source_fps, duration, scenes,
                                        snapshot_limit=snapshot_limit,
                                        sampling_fps_cap=sampling_fps_cap)
            result.update({
                "snapshot_count_selected": plan["selected_count"],
                "snapshot_count_actual": plan["selected_count"],
                "sampled_frame_indices": plan["frame_indices"],
                "sampled_timestamps_seconds": plan["timestamps_seconds"],
                "effective_sampling_fps": plan["effective_sampling_fps"],
                "scene_sampling_plan": plan["scenes"],
                "scene_detection": detection,
                "pixel_decode": "scene_metadata_only_pixel_frame_export_not_connected",
                "model_vision_connected": False,
            })
            return result

        if result.get("media_type") == "GIF":
            duration = float(result.get("duration_seconds") or 0.0)
            frame_count = int(result.get("frame_count") or 1)
            if duration > 0 and frame_count > 0:
                source_fps = frame_count / duration
                plan = plan_scene_snapshots(frame_count, source_fps, duration, [],
                                            snapshot_limit=snapshot_limit,
                                            sampling_fps_cap=sampling_fps_cap)
                result.update({
                    "snapshot_count_selected": plan["selected_count"],
                    "snapshot_count_actual": plan["selected_count"],
                    "sampled_frame_indices": plan["frame_indices"],
                    "sampled_timestamps_seconds": plan["timestamps_seconds"],
                    "effective_sampling_fps": plan["effective_sampling_fps"],
                    "scene_detection": {"status": "not_available_for_gif_intake"},
                    "scene_sampling_plan": plan["scenes"],
                })
            return result

        if result.get("media_type") in {"PNG", "JPEG"}:
            result.update({
                "sampled_timestamps_seconds": [1.0],
                "elapsed_seconds": [1.0],
                "elapsed_time_step_seconds": 1.0,
                "time_reference": "static_image_single_observation_at_one_second",
                "effective_sampling_fps": 1.0,
                "snapshot_count_selected": 1,
            })
        return result
