"""Scene-aware temporal sampler for media inputs."""
from __future__ import annotations

import itertools
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

_SCENE_RE = re.compile(r"pts_time:([0-9.]+).*?lavfi\.scene_score=([0-9.]+)", re.DOTALL)


def _validate_limits(snapshot_limit: int, sampling_fps_cap: int) -> None:
    if isinstance(snapshot_limit, bool) or not isinstance(snapshot_limit, int) or not 12 <= snapshot_limit <= 120:
        raise ValueError("snapshot_limit must be an integer from 12 to 120")
    if isinstance(sampling_fps_cap, bool) or not isinstance(sampling_fps_cap, int) or not 1 <= sampling_fps_cap <= 120:
        raise ValueError("sampling_fps_cap must be an integer from 1 to 120")


def detect_video_scenes(path: str | Path, frame_count: int, source_fps: float, *,
                        threshold: float = 0.30, timeout_seconds: int = 45) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read frame-accurate scene-cut timestamps through FFmpeg metadata output."""
    if not math.isfinite(float(threshold)) or not 0.05 <= threshold <= 0.95:
        raise ValueError("scene threshold must be within [0.05, 0.95]")
    if not math.isfinite(float(source_fps)) or source_fps <= 0:
        raise ValueError("source_fps must be finite and positive")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return [], {"status": "decoder_unavailable", "scene_cut_count": 0}
    command = [
        ffmpeg, "-nostdin", "-protocol_whitelist", "file,pipe",
        "-hide_banner", "-i", str(Path(path)),
        "-vf", f"select='gt(scene,{threshold})',metadata=print:file=-",
        "-an", "-f", "null", "-",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=timeout_seconds, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], {"status": "scene_detection_failed", "error": f"{type(exc).__name__}: {exc}"}
    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    cuts: dict[int, float] = {}
    for match in _SCENE_RE.finditer(output):
        timestamp, raw_score = float(match.group(1)), float(match.group(2))
        frame = round(timestamp * source_fps)
        if 0 < frame < frame_count and math.isfinite(raw_score):
            cuts[frame] = max(0.0, min(1.0, raw_score))
    boundaries = [0] + sorted(cuts) + [frame_count]
    scenes = []
    for index, (start, end) in enumerate(itertools.pairwise(boundaries)):
        score = cuts.get(start, 0.0)
        scenes.append({"start_frame": start, "end_frame": end, "complexity": score})
    return scenes, {
        "status": "ok" if completed.returncode == 0 else "scene_detection_partial",
        "scene_cut_count": len(cuts), "threshold": threshold,
        "stderr_tail": (completed.stderr or "")[-1000:],
    }


def _even_indices(start: int, end: int, count: int) -> list[int]:
    length = end - start
    count = min(length, count)
    if count <= 0:
        return []
    if count == 1:
        return [start]
    return sorted({start + round(i * (length - 1) / (count - 1)) for i in range(count)})


def _distribute_budget(candidates: list[dict[str, Any]], desired: list[int],
                       baseline: list[int], budget: int) -> list[int]:
    counts = [min(want, base) for want, base in zip(desired, baseline)]
    if sum(counts) > budget:
        # When the 1 FPS baseline itself exceeds the ceiling, retain scene coverage
        # first, then distribute residual capacity by scene duration.
        counts = [0] * len(candidates)
        ranking = sorted(
            range(len(candidates)),
            key=lambda i: (candidates[i]["duration_seconds"], candidates[i]["complexity"]),
            reverse=True,
        )
        for index in ranking[:budget]:
            counts[index] = 1
        remaining = budget - sum(counts)
        while remaining > 0:
            eligible = [i for i, cap in enumerate(desired) if counts[i] < cap]
            if not eligible:
                break
            weights = [max(1e-9, candidates[i]["duration_seconds"]) for i in eligible]
            total = sum(weights)
            quotas = [(i, remaining * weight / total) for i, weight in zip(eligible, weights)]
            used = 0
            for i, quota in quotas:
                add = min(desired[i] - counts[i], math.floor(quota))
                counts[i] += add
                used += add
            remaining -= used
            if remaining:
                for i, quota in sorted(quotas, key=lambda pair: pair[1] - math.floor(pair[1]), reverse=True):
                    if counts[i] < desired[i]:
                        counts[i] += 1
                        remaining -= 1
                        if not remaining:
                            break
        return counts

    remaining = budget - sum(counts)
    while remaining > 0:
        eligible = [i for i, cap in enumerate(desired) if counts[i] < cap]
        if not eligible:
            break
        weights = [
            max(1e-9, (desired[i] - counts[i]) * (1.0 + 2.0 * candidates[i]["complexity"]))
            for i in eligible
        ]
        total = sum(weights)
        quotas = [(i, remaining * weight / total) for i, weight in zip(eligible, weights)]
        used = 0
        for i, quota in quotas:
            add = min(desired[i] - counts[i], math.floor(quota))
            counts[i] += add
            used += add
        remaining -= used
        if remaining:
            for i, quota in sorted(quotas, key=lambda pair: pair[1] - math.floor(pair[1]), reverse=True):
                if counts[i] < desired[i]:
                    counts[i] += 1
                    remaining -= 1
                    if not remaining:
                        break
    return counts


def plan_scene_snapshots(frame_count: int, source_fps: float, duration_seconds: float,
                         scenes: list[dict[str, Any]], *, snapshot_limit: int = 120,
                         sampling_fps_cap: int = 120) -> dict[str, Any]:
    """Allocate up to snapshot_limit frames; baseline is 1 FPS then dense-scene weighting."""
    _validate_limits(snapshot_limit, sampling_fps_cap)
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError("frame_count must be a positive integer")
    if not math.isfinite(float(source_fps)) or source_fps <= 0:
        raise ValueError("source_fps must be finite and positive")
    if not math.isfinite(float(duration_seconds)) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and positive")
    if not scenes:
        scenes = [{"start_frame": 0, "end_frame": frame_count, "complexity": 0.0}]

    normalized = []
    prior_end = 0
    for scene in scenes:
        start, end = int(scene["start_frame"]), int(scene["end_frame"])
        complexity = float(scene.get("complexity", 0.0))
        if start < prior_end or end <= start or end > frame_count or not math.isfinite(complexity) or not 0 <= complexity <= 1:
            raise ValueError("scene boundaries or complexity are invalid or overlap")
        if start > prior_end:
            normalized.append({"start_frame": prior_end, "end_frame": start, "complexity": 0.0})
        normalized.append({"start_frame": start, "end_frame": end, "complexity": complexity})
        prior_end = end
    if prior_end < frame_count:
        normalized.append({"start_frame": prior_end, "end_frame": frame_count, "complexity": 0.0})

    candidates, desired, baseline = [], [], []
    for index, scene in enumerate(normalized):
        start, end, complexity = scene["start_frame"], scene["end_frame"], scene["complexity"]
        scene_frames = end - start
        scene_duration = scene_frames / source_fps
        scene_rate = min(float(sampling_fps_cap), max(1.0, 1.0 + complexity * (sampling_fps_cap - 1)))
        desired_count = min(scene_frames, max(1, math.ceil(scene_duration * scene_rate - 1e-9)))
        baseline_count = min(desired_count, max(1, math.ceil(scene_duration - 1e-9)))
        candidates.append({
            "scene": index, "start_frame": start, "end_frame": end,
            "complexity": complexity, "duration_seconds": scene_duration,
            "target_fps": scene_rate, "desired_count": desired_count,
        })
        desired.append(desired_count)
        baseline.append(baseline_count)

    # Ceiling is total output frames, while sampling_fps_cap is a per-second rate.
    physical_cap = max(1, math.floor(duration_seconds * sampling_fps_cap + 1e-9))
    physical_cap = min(frame_count, snapshot_limit, physical_cap)
    budget = min(physical_cap, sum(desired))
    counts = _distribute_budget(candidates, desired, baseline, budget)

    scene_rows, all_indices = [], []
    for row, count in zip(candidates, counts):
        if not count:
            continue
        indices = _even_indices(row["start_frame"], row["end_frame"], count)
        actual_fps = count / max(row["duration_seconds"], 1e-9)
        scene_rows.append({
            **row, "selected_count": len(indices),
            "sampling_fps": min(float(sampling_fps_cap), min(source_fps, actual_fps)),
            "frame_indices": indices,
            "timestamps_seconds": [frame / source_fps for frame in indices],
        })
        all_indices.extend(indices)
    all_indices = sorted(set(all_indices))
    effective_fps = len(all_indices) / duration_seconds
    return {
        "snapshot_limit": snapshot_limit, "sampling_fps_cap": sampling_fps_cap,
        "source_fps": source_fps, "effective_sampling_fps": effective_fps,
        "selected_count": len(all_indices), "frame_indices": all_indices,
        "timestamps_seconds": [frame / source_fps for frame in all_indices],
        "scenes": scene_rows,
    }
