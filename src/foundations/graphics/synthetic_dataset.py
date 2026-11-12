"""Deterministic, exact-label SceneGraph samples for the native visual curriculum."""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.foundations.graphics.scene_graph import SceneGraph

GENERATOR_VERSION = "scene-primitive-v1"
MAX_SCENES_PER_DATASET = 100_000
CANVAS_SIZE = 128


def _polygon(points: list[tuple[float, float]]) -> list[dict[str, Any]]:
    if len(points) < 3:
        raise ValueError("a closed polygon requires at least three points")
    commands: list[dict[str, Any]] = [{"op": "M", "x": points[0][0], "y": points[0][1]}]
    commands.extend({"op": "L", "x": x, "y": y} for x, y in points[1:])
    commands.append({"op": "Z"})
    return commands


def _octagon(cx: float, cy: float, radius_x: float, radius_y: float) -> list[tuple[float, float]]:
    return [
        (cx - radius_x * 0.42, cy - radius_y),
        (cx + radius_x * 0.42, cy - radius_y),
        (cx + radius_x, cy - radius_y * 0.42),
        (cx + radius_x, cy + radius_y * 0.42),
        (cx + radius_x * 0.42, cy + radius_y),
        (cx - radius_x * 0.42, cy + radius_y),
        (cx - radius_x, cy + radius_y * 0.42),
        (cx - radius_x, cy - radius_y * 0.42),
    ]


def _sample(seed: int, scene_index: int) -> dict[str, Any]:
    rng = random.Random((seed << 32) ^ scene_index)
    center_x = CANVAS_SIZE / 2 + rng.randint(-5, 5)
    body_width = rng.randint(42, 54)
    body_height = rng.randint(54, 68)
    body_top = rng.randint(47, 55)
    body_bottom = min(CANVAS_SIZE - 8, body_top + body_height)
    left = center_x - body_width / 2
    right = center_x + body_width / 2
    body_points = [
        (center_x - body_width * 0.30, body_top),
        (center_x + body_width * 0.30, body_top),
        (right, body_top + body_height * 0.28),
        (right * 0.98, body_bottom - body_height * 0.18),
        (center_x, body_bottom),
        (left * 1.02, body_bottom - body_height * 0.18),
        (left, body_top + body_height * 0.28),
    ]
    eye_y = body_top + body_height * rng.uniform(0.24, 0.34)
    eye_offset = body_width * rng.uniform(0.18, 0.25)
    eye_radius_x = rng.uniform(3.0, 4.5)
    eye_radius_y = rng.uniform(4.0, 5.5)
    eye_left = _octagon(center_x - eye_offset, eye_y, eye_radius_x, eye_radius_y)
    eye_right = _octagon(center_x + eye_offset, eye_y, eye_radius_x, eye_radius_y)

    body_colors = ("#e9b6a0", "#d9a7a0", "#e5c39b", "#b9c9d6")
    body_color = body_colors[rng.randrange(len(body_colors))]
    scene = SceneGraph()
    scene.add_layer("flat", name="Flat colors", role="flat", z_index=10)
    scene.add_layer("line", name="Contours", role="line", z_index=20)
    scene.add_palette("palette", {"body": body_color, "eye": "#f7f4ef"})
    contour_data = {
        "body_outline": body_points,
        "eye_left_outline": eye_left,
        "eye_right_outline": eye_right,
    }
    for contour_id, points in contour_data.items():
        scene.add_contour(contour_id, _polygon(points), layer_id="line", stroke_color="#29252a", stroke_width=1.5)
    scene.add_region(
        "body", contour_id="body_outline", palette_id="palette", color_id="body",
        layer_id="flat", region_kind="object",
    )
    scene.add_region(
        "eye_left", contour_id="eye_left_outline", palette_id="palette", color_id="eye",
        layer_id="flat", region_kind="part", contained_by="body", adjacent_to=["eye_right"],
    )
    scene.add_region(
        "eye_right", contour_id="eye_right_outline", palette_id="palette", color_id="eye",
        layer_id="flat", region_kind="part", contained_by="body", adjacent_to=["eye_left"],
    )
    validation = scene.validate()
    if validation["status"] != "valid":
        raise RuntimeError("synthetic generator produced an invalid scene: " + "; ".join(validation["errors"]))
    labels = {
        "canvas": {"width": CANVAS_SIZE, "height": CANVAS_SIZE},
        "regions": [
            {"region_id": "body", "kind": "object", "color_id": "body", "contained_by": None, "adjacent_to": [], "contour": body_points},
            {"region_id": "eye_left", "kind": "part", "color_id": "eye", "contained_by": "body", "adjacent_to": ["eye_right"], "contour": eye_left},
            {"region_id": "eye_right", "kind": "part", "color_id": "eye", "contained_by": "body", "adjacent_to": ["eye_left"], "contour": eye_right},
        ],
        "layers": [
            {"layer_id": "flat", "role": "flat", "z_index": 10},
            {"layer_id": "line", "role": "line", "z_index": 20},
        ],
        "palette": {"body": body_color, "eye": "#f7f4ef"},
    }
    return {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "scene_index": scene_index,
        "scene": scene.to_dict(),
        "labels": labels,
        "render_svg": scene.export_svg(),
    }


def iter_synthetic_scenes(*, count: int, seed: int) -> Iterator[dict[str, Any]]:
    """Yield deterministic samples without materializing the complete dataset."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_SCENES_PER_DATASET:
        raise ValueError(f"count must be an integer in [1, {MAX_SCENES_PER_DATASET}]")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be a non-negative 63-bit integer")
    for scene_index in range(count):
        yield _sample(seed, scene_index)


def write_synthetic_dataset(
    path: str | os.PathLike[str], *, count: int, seed: int,
) -> dict[str, Any]:
    """Write JSONL atomically and return a content fingerprint for reproducibility."""
    target = Path(path).expanduser().resolve()
    if not target.parent.is_dir():
        raise FileNotFoundError(target.parent)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent,
    )
    digest = hashlib.sha256()
    written = 0
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            for sample in iter_synthetic_scenes(count=count, seed=seed):
                if written:
                    digest.update(b"\n")
                line = json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                stream.write(line + "\n")
                digest.update(line.encode("utf-8"))
                written += 1
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return {
        "path": str(target),
        "record_count": written,
        "seed": seed,
        "generator_version": GENERATOR_VERSION,
        "sha256": digest.hexdigest(),
        "atomic_replace": True,
    }


__all__ = [
    "CANVAS_SIZE", "GENERATOR_VERSION", "MAX_SCENES_PER_DATASET",
    "iter_synthetic_scenes", "write_synthetic_dataset",
]
