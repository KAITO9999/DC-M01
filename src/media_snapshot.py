"""Safe local-file video-to-GIF snapshots for semi-live observation."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from src.media_observation import _gif_frame_count

ALLOWED_VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}
MAX_SOURCE_BYTES = 512 * 1024 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024


class MediaSnapshotError(RuntimeError):
    """A media snapshot request could not be completed safely."""


def _validate_source(path: str | Path) -> Path:
    raw_path = str(path)
    if "://" in raw_path or raw_path.startswith(("data:", "content:", "rtsp:", "rtmp:")):
        raise ValueError("network and URI media inputs are not accepted; provide a local file path")
    original = Path(path).expanduser()
    if original.is_symlink():
        raise ValueError("symbolic-link video inputs are rejected")
    source = original.resolve(strict=True)
    if not source.is_file() or source.suffix.casefold() not in ALLOWED_VIDEO_SUFFIXES:
        raise ValueError("source must be an existing local video file with a supported container suffix")
    if source.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("video source exceeds the 512 MiB safety limit")
    return source


def _validate_options(lookback_seconds: float, fps: int, width: int, quality: int) -> None:
    if isinstance(lookback_seconds, bool) or not isinstance(lookback_seconds, (int, float)) or not 1 <= lookback_seconds <= 30:
        raise ValueError("lookback_seconds must be within 1..30")
    if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= 12:
        raise ValueError("fps must be an integer within 1..12")
    if isinstance(width, bool) or not isinstance(width, int) or not 160 <= width <= 1280:
        raise ValueError("width must be an integer within 160..1280")
    if isinstance(quality, bool) or not isinstance(quality, int) or quality not in {32, 64, 96, 128, 192, 256}:
        raise ValueError("quality must be one of 32, 64, 96, 128, 192, or 256 palette colors")


def generate_recent_gif(
    source: str | Path,
    *,
    lookback_seconds: float = 6.0,
    fps: int = 4,
    width: int = 480,
    quality: int = 128,
    output: str | Path | None = None,
    overwrite: bool = False,
    ffmpeg_path: str | None = None,
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Encode the latest N seconds of a local video into an atomic GIF output.

    All input/output protocols are restricted to local file/pipe; no URL or live
    network media input is accepted. No source file is modified.
    """
    _validate_options(lookback_seconds, fps, width, quality)
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be boolean")
    video = _validate_source(source)
    ffmpeg = ffmpeg_path or shutil.which("ffmpeg")
    if not ffmpeg:
        raise MediaSnapshotError("ffmpeg is unavailable; install the Termux ffmpeg package to enable local video decoding")
    if output is None:
        destination_dir = Path.home() / "DC-M01" / "runtime" / "media-snapshots"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / f"{video.stem}_{int(time.time() * 1000)}.gif"
    else:
        destination = Path(output).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.casefold() != ".gif":
            raise ValueError("output path must end with .gif")
    if destination.is_symlink():
        raise ValueError("symbolic-link output paths are rejected")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {destination}")
    filter_graph = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
        f"[s0]palettegen=max_colors={quality}:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    started = time.perf_counter_ns()
    with tempfile.TemporaryDirectory(prefix="dc-m01-gif-", dir=str(destination.parent)) as temp_dir:
        temporary = Path(temp_dir) / "capture.tmp.gif"
        command = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-protocol_whitelist", "file,pipe", "-sseof", f"-{float(lookback_seconds):g}",
            "-i", str(video), "-t", f"{float(lookback_seconds):g}",
            "-an", "-sn", "-dn", "-filter_complex", filter_graph,
            "-loop", "0", "-f", "gif", str(temporary),
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout_seconds,
                check=False, shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MediaSnapshotError(f"ffmpeg timed out after {timeout_seconds} seconds") from exc
        if completed.returncode != 0:
            raise MediaSnapshotError(f"ffmpeg exited {completed.returncode}: {completed.stderr[-1200:]}")
        if not temporary.is_file():
            raise MediaSnapshotError("ffmpeg reported success but did not create the GIF output")
        size = temporary.stat().st_size
        if size < 14 or size > MAX_OUTPUT_BYTES:
            raise MediaSnapshotError(f"GIF output size is outside safe bounds: {size} bytes")
        data = temporary.read_bytes()
        frames = _gif_frame_count(data)
        temporary.replace(destination)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    return {
        "status": "created", "source": str(video), "output": str(destination),
        "lookback_seconds": float(lookback_seconds), "fps_target": fps,
        "width_target": width, "palette_colors": quality,
        "frame_count": frames, "output_bytes": size,
        "elapsed_ms": round(elapsed_ms, 3),
        "format": "GIF89a", "source_modified": False,
        "network_input_allowed": False, "atomic_output": True,
        "view_command": ["termux-open", str(destination)],
    }


def open_gif(path: str | Path, *, opener: str = "termux-open") -> dict[str, Any]:
    """Open a generated GIF using Android's registered viewer."""
    file_path = Path(path).expanduser()
    if file_path.is_symlink():
        raise ValueError("symbolic-link GIF paths are rejected")
    resolved = file_path.resolve(strict=True)
    if not resolved.is_file() or resolved.suffix.casefold() != ".gif":
        raise ValueError("viewer accepts only an existing local .gif file")
    data = resolved.read_bytes()
    frames = _gif_frame_count(data)
    executable = shutil.which(opener)
    if not executable:
        raise MediaSnapshotError(f"Android viewer launcher unavailable: {opener}")
    subprocess.run([executable, str(resolved)], check=True, timeout=15, shell=False)
    return {"status": "opened", "path": str(resolved), "frame_count": frames, "viewer": executable}


__all__ = ["MediaSnapshotError", "generate_recent_gif", "open_gif"]
