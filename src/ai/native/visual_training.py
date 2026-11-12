"""Small, deterministic visual-structure training path over the shared Native GRU."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.ai.native.model import EOS_ID, PAD_ID
from src.foundations.graphics.synthetic_dataset import CANVAS_SIZE


def _hex_color(value: str) -> tuple[int, int, int]:
    if not isinstance(value, str) or len(value) not in {7, 9} or not value.startswith("#"):
        raise ValueError("synthetic palette colors must use #RRGGBB or #RRGGBBAA")
    try:
        return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))
    except ValueError as exc:
        raise ValueError("synthetic palette contains an invalid color") from exc


def _fill_polygon(canvas: np.ndarray, points: Sequence[Sequence[float]], color: tuple[int, int, int]) -> None:
    height, width = canvas.shape[:2]
    if len(points) < 3:
        raise ValueError("region contour requires at least three points")
    min_y = max(0, math.floor(min(float(point[1]) for point in points)))
    max_y = min(height, math.ceil(max(float(point[1]) for point in points)))
    for row in range(min_y, max_y):
        y = row + 0.5
        intersections: list[float] = []
        for index, point in enumerate(points):
            x1, y1 = float(point[0]), float(point[1])
            x2, y2 = (float(value) for value in points[(index + 1) % len(points)])
            if (y1 <= y < y2) or (y2 <= y < y1):
                intersections.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        intersections.sort()
        for start in range(0, len(intersections) - 1, 2):
            left = max(0, math.ceil(intersections[start] - 0.5))
            right = min(width, math.ceil(intersections[start + 1] - 0.5))
            if right > left:
                canvas[row, left:right] = color


def _draw_outline(canvas: np.ndarray, points: Sequence[Sequence[float]], color: tuple[int, int, int]) -> None:
    height, width = canvas.shape[:2]
    for index, point in enumerate(points):
        x1, y1 = float(point[0]), float(point[1])
        x2, y2 = (float(value) for value in points[(index + 1) % len(points)])
        steps = max(1, math.ceil(max(abs(x2 - x1), abs(y2 - y1)) * 2))
        for step in range(steps + 1):
            ratio = step / steps
            x = round(x1 + (x2 - x1) * ratio)
            y = round(y1 + (y2 - y1) * ratio)
            if 0 <= x < width and 0 <= y < height:
                canvas[y, x] = color


def rasterize_synthetic_scene(sample: Mapping[str, Any], *, output_size: int = CANVAS_SIZE) -> np.ndarray:
    """Rasterize exact polygon labels to deterministic uint8 RGB [3,H,W]."""
    if isinstance(output_size, bool) or not isinstance(output_size, int) or not 16 <= output_size <= 512:
        raise ValueError("output_size must be an integer in [16, 512]")
    if not isinstance(sample, Mapping) or not isinstance(sample.get("labels"), Mapping):
        raise TypeError("sample must contain a labels object")
    labels = sample["labels"]
    canvas_meta = labels.get("canvas", {})
    source_width, source_height = canvas_meta.get("width"), canvas_meta.get("height")
    if (
        isinstance(source_width, bool) or not isinstance(source_width, int)
        or isinstance(source_height, bool) or not isinstance(source_height, int)
        or source_width < 1 or source_height < 1
    ):
        raise ValueError("sample canvas dimensions are invalid")
    regions, palette = labels.get("regions"), labels.get("palette")
    if not isinstance(regions, list) or not isinstance(palette, Mapping):
        raise TypeError("sample requires region labels and a palette")
    scale_x, scale_y = output_size / source_width, output_size / source_height
    canvas = np.full((output_size, output_size, 3), 255, dtype=np.uint8)
    scaled_regions: list[tuple[dict[str, Any], list[tuple[float, float]]]] = []
    for region in regions:
        if not isinstance(region, Mapping) or not isinstance(region.get("contour"), list):
            raise TypeError("each region requires a contour list")
        color_id = region.get("color_id")
        if not isinstance(color_id, str) or color_id not in palette:
            raise ValueError("region color_id is missing from the palette")
        points = [(float(point[0]) * scale_x, float(point[1]) * scale_y) for point in region["contour"]]
        if len(points) < 3 or any(not math.isfinite(value) for point in points for value in point):
            raise ValueError("region contour geometry is invalid")
        scaled_regions.append((dict(region), points))
        _fill_polygon(canvas, points, _hex_color(palette[color_id]))
    line_color = (41, 37, 42)
    for _region, points in scaled_regions:
        _draw_outline(canvas, points, line_color)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))


def encode_visual_target(sample: Mapping[str, Any]) -> str:
    """Encode contour/region/layer labels as a compact deterministic byte target."""
    if not isinstance(sample, Mapping) or not isinstance(sample.get("labels"), Mapping):
        raise TypeError("sample must contain labels")
    labels = sample["labels"]
    regions = labels.get("regions")
    if not isinstance(regions, list):
        raise TypeError("sample regions must be a list")
    by_id = {row.get("region_id"): row for row in regions if isinstance(row, Mapping)}
    if set(by_id) != {"body", "eye_left", "eye_right"}:
        raise ValueError("visual target requires body, eye_left and eye_right regions")

    def points_for(region_id: str) -> str:
        points = by_id[region_id].get("contour")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"region {region_id} has invalid contour labels")
        encoded = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("contour points must be x/y pairs")
            x, y = (float(value) for value in point)
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("contour coordinates must be finite")
            encoded.append(f"{round(max(0, min(127, x))):02x}{round(max(0, min(127, y))):02x}")
        return ".".join(encoded)

    palette = labels.get("palette")
    layers = labels.get("layers")
    if not isinstance(palette, Mapping) or not isinstance(layers, list):
        raise TypeError("visual target requires palette and layer labels")
    body_color, eye_color = palette.get("body"), palette.get("eye")
    if not isinstance(body_color, str) or not isinstance(eye_color, str):
        raise TypeError("visual target palette colors are missing")
    layer_z = {row.get("layer_id"): row.get("z_index") for row in layers if isinstance(row, Mapping)}
    if not isinstance(layer_z.get("flat"), int) or not isinstance(layer_z.get("line"), int):
        raise TypeError("visual target flat/line layer ordering is missing")
    return (
        "V1|B:" + points_for("body")
        + "|L:" + points_for("eye_left")
        + "|R:" + points_for("eye_right")
        + "|P:L>B,R>B|A:L-R"
        + f"|Z:F{layer_z['flat']:02x},C{layer_z['line']:02x}"
        + f"|C:{body_color[1:].lower()},{eye_color[1:].lower()}"
    )


def build_visual_batch(
    samples: Sequence[Mapping[str, Any]], tokenizer: Any, *, patch_size: int = 8,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError("samples must be a non-empty sequence")
    if isinstance(patch_size, bool) or not isinstance(patch_size, int) or not 1 <= patch_size <= 64:
        raise ValueError("patch_size must be an integer in [1, 64]")
    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must expose encode(text)")
    if CANVAS_SIZE % patch_size:
        raise ValueError("patch_size must divide the synthetic canvas dimensions")
    patch_count = (CANVAS_SIZE // patch_size) ** 2
    images, targets = [], []
    for sample in samples:
        image = rasterize_synthetic_scene(sample)
        encoded = list(tokenizer.encode(encode_visual_target(sample))) + [EOS_ID]
        if len(encoded) > patch_count:
            raise ValueError(f"visual target needs {len(encoded)} tokens but patch sequence has {patch_count}")
        targets.append(encoded + [PAD_ID] * (patch_count - len(encoded)))
        images.append(image.astype(np.float32) / 255.0)
    resolved_device = torch.device(device) if device is not None else torch.device("cpu")
    return (
        torch.from_numpy(np.stack(images)).to(device=resolved_device, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.long, device=resolved_device),
    )


def _validate_visual_tensors(model: Any, images: torch.Tensor, targets: torch.Tensor) -> None:
    if not bool(getattr(model, "multimodal_enabled", False)):
        raise ValueError("model multimodal image path must be enabled")
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must be a [batch, 3, height, width] tensor")
    if (
        not isinstance(targets, torch.Tensor)
        or targets.dtype != torch.long
        or targets.ndim != 2
    ):
        raise ValueError("targets must be a [batch, patch_sequence] torch.long tensor")
    if targets.shape[0] != images.shape[0] or targets.device != images.device:
        raise ValueError("images and targets must share batch size and device")
    if targets.shape[1] < 1 or images.shape[0] < 1:
        raise ValueError("visual evaluation batch must not be empty")


def train_visual_batch(
    model: Any, images: torch.Tensor, targets: torch.Tensor, optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    _validate_visual_tensors(model, images, targets)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model.forward_image_tokens(images)
    if tuple(logits.shape[:2]) != tuple(targets.shape):
        raise ValueError("target sequence must match the visual patch sequence")
    if bool((targets < 0).any().item()) or bool((targets >= logits.shape[-1]).any().item()):
        raise ValueError("visual target contains token IDs outside the model vocabulary")
    token_count = int(targets.ne(PAD_ID).sum().item())
    if token_count < 1:
        raise ValueError("visual target must contain at least one supervised token")
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=PAD_ID)
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("visual structure loss is not finite")
    loss.backward()
    optimizer.step()
    return {
        "loss": float(loss.detach().item()),
        "target_tokens": token_count,
        "patch_tokens": int(targets.shape[1]),
        "batch_size": int(images.shape[0]),
        "shared_gru_used": True,
        "shared_text_output_head_used": True,
    }


def evaluate_visual_batch(model: Any, images: torch.Tensor, targets: torch.Tensor) -> dict[str, Any]:
    """Evaluate masked token and exact-sequence accuracy without updating model state."""
    _validate_visual_tensors(model, images, targets)
    previous_training = bool(getattr(model, "training", False))
    try:
        model.eval()
        with torch.inference_mode():
            logits = model.forward_image_tokens(images)
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
                raise ValueError("visual model logits must be [batch, sequence, vocabulary]")
            if tuple(logits.shape[:2]) != tuple(targets.shape):
                raise ValueError("target sequence must match the visual patch sequence")
            if bool((targets < 0).any().item()) or bool((targets >= logits.shape[-1]).any().item()):
                raise ValueError("visual target contains token IDs outside the model vocabulary")
            mask = targets.ne(PAD_ID)
            token_count = int(mask.sum().item())
            if token_count < 1:
                raise ValueError("visual target must contain at least one supervised token")
            predictions = logits.argmax(dim=-1)
            correct = predictions.eq(targets) & mask
            token_correct = int(correct.sum().item())
            exact_rows = predictions.eq(targets) | ~mask
            exact_per_sample = exact_rows.all(dim=1)
            return {
                "token_count": token_count,
                "token_correct": token_correct,
                "token_accuracy": token_correct / token_count,
                "exact_sequence_correct": int(exact_per_sample.sum().item()),
                "exact_sequence_accuracy": float(exact_per_sample.float().mean().item()),
                "batch_size": int(images.shape[0]),
                "shared_gru_used": True,
                "shared_text_output_head_used": True,
                "optimizer_step": False,
            }
    finally:
        model.train(previous_training)


__all__ = [
    "build_visual_batch", "encode_visual_target", "evaluate_visual_batch",
    "rasterize_synthetic_scene", "train_visual_batch",
]
