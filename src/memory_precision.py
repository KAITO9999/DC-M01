"""Selectable floating-point formats for stored DC-M01 context representations.

The payload format is independent of GGUF/TQ4 codecs. All decoded tensors are
returned as float32 for current model consumers; the stored bytes use the
requested FP32, FP16, or FP8 E4M3FN representation.
"""
from __future__ import annotations

import base64
import math
from typing import Any

import torch

FORMAT_ID = "DCM01_FLOAT_MEMORY_V1"
SUPPORTED_PRECISIONS = ("fp32", "fp16", "fp8")
_PRECISION_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
}
if hasattr(torch, "float8_e4m3fn"):
    _PRECISION_DTYPES["fp8"] = torch.float8_e4m3fn
_BYTES_PER_VALUE = {"fp32": 4, "fp16": 2, "fp8": 1}


def fp8_runtime_supported() -> bool:
    """Probe the exact CPU encode/decode operations used by the memory codec."""
    dtype = _PRECISION_DTYPES.get("fp8")
    if dtype is None:
        return False
    try:
        sample = torch.tensor([0.25, -0.5], dtype=torch.float32).to(dtype=dtype)
        raw = bytes(sample.view(torch.uint8).tolist())
        restored = torch.frombuffer(bytearray(raw), dtype=dtype).clone().to(torch.float32)
        return restored.numel() == 2 and bool(torch.isfinite(restored).all().item())
    except (AttributeError, RuntimeError, TypeError, ValueError, NotImplementedError):
        return False


def normalize_precision(precision: str) -> str:
    if not isinstance(precision, str):
        raise TypeError("memory precision must be a string")
    value = precision.strip().lower()
    if value not in SUPPORTED_PRECISIONS:
        raise ValueError(f"memory precision must be one of {SUPPORTED_PRECISIONS}")
    if value == "fp8" and not fp8_runtime_supported():
        raise RuntimeError("this PyTorch build cannot encode/decode float8_e4m3fn on CPU")
    return value


def select_memory_precision(normalized_entropy: float) -> dict[str, Any]:
    """Choose storage precision from model uncertainty (heuristic, not trained)."""
    uncertainty = float(normalized_entropy)
    if not math.isfinite(uncertainty) or not 0.0 <= uncertainty <= 1.0:
        raise ValueError("normalized_entropy must be finite and within [0, 1]")
    if uncertainty >= 0.66:
        precision = "fp32"
        reason = "high_uncertainty_preserve_full_precision"
    elif uncertainty >= 0.33:
        precision = "fp16"
        reason = "medium_uncertainty_balanced_storage"
    elif fp8_runtime_supported():
        precision = "fp8"
        reason = "low_uncertainty_compact_storage"
    else:
        precision = "fp16"
        reason = "fp8_dtype_unavailable_fallback_to_fp16"
    return {
        "precision": precision,
        "normalized_entropy": uncertainty,
        "selection_source": "model_confidence_heuristic",
        "reason": reason,
    }


def pack_float_payload(value: torch.Tensor, precision: str) -> dict[str, Any]:
    precision = normalize_precision(precision)
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError("memory representation must be a floating-point tensor")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError("memory representation contains non-finite values")
    source = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    stored = source.to(dtype=_PRECISION_DTYPES[precision]).contiguous()
    raw = bytes(stored.view(torch.uint8).reshape(-1).tolist())
    restored = stored.to(dtype=torch.float32)
    if not bool(torch.isfinite(restored).all().item()):
        raise ValueError(f"{precision} conversion overflowed; choose a wider memory precision")
    difference = restored - source
    source_norm = float(torch.linalg.vector_norm(source).item())
    relative_l2 = float(torch.linalg.vector_norm(difference).item()) / max(source_norm, 1e-12)
    return {
        "format_id": FORMAT_ID,
        "precision": precision,
        "compute_dtype": "float32",
        "shape": list(source.shape),
        "n_values": int(source.numel()),
        "bytes_per_value": _BYTES_PER_VALUE[precision],
        "data_b64": base64.b64encode(raw).decode("ascii"),
        "max_abs_error": float(difference.abs().max().item()) if source.numel() else 0.0,
        "relative_l2_error": relative_l2,
    }


def unpack_float_payload(payload: dict[str, Any]) -> torch.Tensor:
    if not isinstance(payload, dict) or payload.get("format_id") != FORMAT_ID:
        raise ValueError("unsupported floating memory payload")
    precision = normalize_precision(payload.get("precision"))
    shape = payload.get("shape")
    n_values = payload.get("n_values")
    if (not isinstance(shape, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in shape)
            or isinstance(n_values, bool) or not isinstance(n_values, int) or n_values < 0
            or math.prod(shape) != n_values):
        raise ValueError("invalid floating memory shape metadata")
    if payload.get("bytes_per_value") != _BYTES_PER_VALUE[precision]:
        raise ValueError("floating memory element size does not match precision")
    try:
        raw = base64.b64decode(payload["data_b64"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("malformed floating memory payload") from exc
    expected = n_values * _BYTES_PER_VALUE[precision]
    if len(raw) != expected:
        raise ValueError("floating memory payload length does not match metadata")
    dtype = _PRECISION_DTYPES[precision]
    if not n_values:
        return torch.empty(shape, dtype=torch.float32)
    stored = torch.frombuffer(bytearray(raw), dtype=dtype).clone()
    restored = stored.to(dtype=torch.float32).reshape(shape)
    if not bool(torch.isfinite(restored).all().item()):
        raise ValueError("floating memory payload contains non-finite values")
    return restored
