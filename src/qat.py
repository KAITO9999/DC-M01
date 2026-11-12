"""QAT primitives for chunk-wise, staged quantization-aware fine-tuning.

DCM01_TQ4_PROXY_V1 is an internal symmetric 4-bit proxy, not a GGUF TQ4/IQ4
codec. It preserves FP weights and uses a straight-through estimator in training.
"""
from __future__ import annotations

import base64
import json
import math
from typing import Any

import torch
from torch.func import functional_call

STAGE_BITS = {1: 8, 2: 6, 3: 5, 4: 4}
TQ4_PROXY_FORMAT = "DCM01_TQ4_PROXY_V1"


def _validate_quantization(bits: int, group_size: int) -> None:
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer between 2 and 8")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")


def fake_quantize_tensor(
    value: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 256,
    straight_through: bool = True,
) -> torch.Tensor:
    """Blockwise symmetric fake-quantize/dequantize while retaining FP weights."""
    _validate_quantization(bits, group_size)
    if not value.is_floating_point():
        raise TypeError("QAT tensors must use a floating-point dtype")
    if value.numel() == 0:
        return value
    flat = value.reshape(-1)
    qmax = (1 << (bits - 1)) - 1
    reconstructed: list[torch.Tensor] = []
    for start in range(0, flat.numel(), group_size):
        block = flat[start : start + group_size]
        max_abs = block.detach().abs().max()
        scale = max_abs / qmax
        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        code = torch.round(block / safe_scale).clamp(-qmax, qmax)
        dequantized = code * scale
        reconstructed.append(dequantized)
    quantized = torch.cat(reconstructed).reshape_as(value)
    if straight_through:
        return value + (quantized - value).detach()
    return quantized


def pack_tq4_payload(value: torch.Tensor, *, group_size: int = 256) -> dict[str, Any]:
    """Encode a tensor as packed signed 4-bit codes plus one scale per block."""
    _validate_quantization(4, group_size)
    flat = value.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    codes: list[int] = []
    scales: list[float] = []
    qmax = 7
    for start in range(0, flat.numel(), group_size):
        block = flat[start : start + group_size]
        max_abs = float(block.abs().max().item()) if block.numel() else 0.0
        scale = max_abs / qmax if max_abs else 0.0
        scales.append(scale)
        if scale:
            q = torch.round(block / scale).clamp(-qmax, qmax).to(torch.int16).tolist()
        else:
            q = [0] * block.numel()
        # Offset-binary nibble: -7..+7 maps to 1..15; 0 maps to 8.
        codes.extend(int(item) + 8 for item in q)

    if len(codes) % 2:
        codes.append(8)  # zero padding nibble; n_values excludes it
    packed = bytearray()
    for index in range(0, len(codes), 2):
        packed.append((codes[index] & 0x0F) | ((codes[index + 1] & 0x0F) << 4))
    return {
        "format_id": TQ4_PROXY_FORMAT,
        "bits_per_value": 4,
        "group_size": group_size,
        "shape": list(value.shape),
        "n_values": int(flat.numel()),
        "scales": scales,
        "data_b64": base64.b64encode(bytes(packed)).decode("ascii"),
    }


def unpack_tq4_payload(payload: dict[str, Any]) -> torch.Tensor:
    """Decode the internal packed TQ4 proxy into a float32 tensor."""
    if payload.get("format_id") != TQ4_PROXY_FORMAT or payload.get("bits_per_value") != 4:
        raise ValueError("unsupported quantized payload format")
    group_size = payload.get("group_size")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("invalid TQ4 group_size")
    n_values = payload.get("n_values")
    if isinstance(n_values, bool) or not isinstance(n_values, int) or n_values < 0:
        raise ValueError("invalid TQ4 value count")
    try:
        packed = base64.b64decode(payload["data_b64"], validate=True)
        scales = [float(scale) for scale in payload["scales"]]
        shape = tuple(int(size) for size in payload["shape"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("malformed TQ4 payload") from exc
    if any(not math.isfinite(scale) or scale < 0 for scale in scales):
        raise ValueError("invalid TQ4 block scale")
    expected_bytes = (n_values + 1) // 2
    expected_scales = (n_values + group_size - 1) // group_size
    if len(packed) != expected_bytes or len(scales) != expected_scales:
        raise ValueError("TQ4 payload length does not match metadata")
    if math.prod(shape) != n_values:
        raise ValueError("TQ4 shape does not match value count")
    codes: list[int] = []
    for byte in packed:
        codes.extend((byte & 0x0F, (byte >> 4) & 0x0F))
    values = []
    for index in range(n_values):
        code = codes[index]
        if not 1 <= code <= 15:
            raise ValueError("invalid TQ4 signed code")
        values.append((code - 8) * scales[index // group_size])
    return torch.tensor(values, dtype=torch.float32).reshape(shape)



def pack_model_state_dict(state_dict: dict[str, Any], *, group_size: int = 256) -> dict[str, Any]:
    """Pack floating tensors into TQ4 proxy and record real serialization overhead."""
    _validate_quantization(4, group_size)
    packed = {}
    float_master_bytes = 0
    parameter_values = 0
    packed_nibble_bytes = 0
    for name, tensor in state_dict.items():
        if not hasattr(tensor, "is_floating_point") or not tensor.is_floating_point():
            continue
        packed[name] = pack_tq4_payload(tensor, group_size=group_size)
        float_master_bytes += int(tensor.numel() * tensor.element_size())
        parameter_values += int(tensor.numel())
        packed_nibble_bytes += len(base64.b64decode(packed[name]["data_b64"]))
    result = {
        "format_id": TQ4_PROXY_FORMAT,
        "bits_per_value": 4,
        "group_size": group_size,
        "tensor_count": len(packed),
        "parameter_values": parameter_values,
        "float_master_bytes": float_master_bytes,
        "packed_nibble_bytes": packed_nibble_bytes,
        "serialized_payload_bytes": 0,
        "serialized_bits_per_value": 0.0,
        "serialized_size_ratio_vs_float": 0.0,
        "tensors": packed,
        "compatibility": "internal proxy only; not GGUF TQ4 or IQ4",
    }
    # Include the metadata envelope, tensor names, scales, and base64 expansion.
    # Iterate because the serialized-size metrics themselves slightly affect size.
    for _ in range(4):
        serialized_bytes = len(
            json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        )
        result["serialized_payload_bytes"] = serialized_bytes
        result["serialized_bits_per_value"] = (
            serialized_bytes * 8.0 / parameter_values if parameter_values else 0.0
        )
        result["serialized_size_ratio_vs_float"] = (
            serialized_bytes / float_master_bytes if float_master_bytes else 0.0
        )
    return result


def unpack_model_state_dict(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Reconstruct the quantized approximation of each tensor from a model sidecar."""
    if payload.get("format_id") != TQ4_PROXY_FORMAT or payload.get("bits_per_value") != 4:
        raise ValueError("unsupported quantized model format")
    tensors = payload.get("tensors")
    if not isinstance(tensors, dict) or len(tensors) != payload.get("tensor_count"):
        raise ValueError("invalid quantized model tensor map")
    return {name: unpack_tq4_payload(item) for name, item in tensors.items()}



def quantized_model_copy(model: torch.nn.Module, *, group_size: int = 256) -> torch.nn.Module:
    """Return an independent eval copy with every floating tensor dequantized from TQ4 proxy."""
    import copy

    clone = copy.deepcopy(model)
    original_state = clone.state_dict()
    quantized_state = unpack_model_state_dict(pack_model_state_dict(model.state_dict(), group_size=group_size))
    for name, value in quantized_state.items():
        if name not in original_state:
            raise ValueError(f"packed tensor is absent from model: {name}")
        original_state[name] = value.to(device=original_state[name].device, dtype=original_state[name].dtype)
    clone.load_state_dict(original_state)
    clone.eval()
    return clone


def _fake_quantize_selected_chunks(
    value: torch.Tensor,
    selected_chunks: set[int],
    *,
    bits: int,
    chunk_size: int,
) -> torch.Tensor:
    flat = value.reshape(-1)
    pieces = []
    for chunk_index, start in enumerate(range(0, flat.numel(), chunk_size)):
        chunk = flat[start : start + chunk_size]
        if chunk_index in selected_chunks:
            chunk = fake_quantize_tensor(chunk, bits=bits, group_size=max(1, chunk.numel()))
        pieces.append(chunk)
    return torch.cat(pieces).reshape_as(value) if pieces else value


class ChunkedQATController:
    """Rotate fake quantization through small parameter chunks without stage gates.

    Stage 4 can be selected immediately; the controller does not require earlier
    stages to pass before experimenting with a small 4-bit subset.
    """

    def __init__(self, *, stage: int = 4, chunk_size: int = 256, chunks_per_step: int = 1):
        if isinstance(stage, bool) or stage not in STAGE_BITS:
            raise ValueError("stage must be 1, 2, 3, or 4")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(chunks_per_step, bool) or not isinstance(chunks_per_step, int) or chunks_per_step < 1:
            raise ValueError("chunks_per_step must be a positive integer")
        self.stage = stage
        self.bits = STAGE_BITS[stage]
        self.chunk_size = chunk_size
        self.chunks_per_step = chunks_per_step
        self.cursor = 0
        self.steps = 0
        self.quantized_chunks: set[tuple[str, int]] = set()
        self.last_selected_chunks: list[tuple[str, int]] = []
        self.last_new_chunks: list[tuple[str, int]] = []

    def _chunk_index(self, model: torch.nn.Module) -> list[tuple[str, int]]:
        chunks = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            count = (parameter.numel() + self.chunk_size - 1) // self.chunk_size
            chunks.extend((name, index) for index in range(count))
        return chunks

    def forward(self, model: torch.nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        available = self._chunk_index(model)
        self._last_total_chunks = len(available)
        if not available:
            raise ValueError("model has no trainable parameter chunks")
        pending = [chunk for chunk in available if chunk not in self.quantized_chunks]
        newly_selected = pending[: self.chunks_per_step]
        self.quantized_chunks.update(newly_selected)
        # Once introduced, a chunk remains fake-quantized on every later step.
        # After all chunks have been introduced, the full model stays in QAT mode.
        selected = [chunk for chunk in available if chunk in self.quantized_chunks]
        self.cursor = len(self.quantized_chunks) % len(available)
        self.steps += 1
        self.last_selected_chunks = selected
        self.last_new_chunks = newly_selected
        selected_by_name: dict[str, set[int]] = {}
        for name, chunk_index in selected:
            selected_by_name.setdefault(name, set()).add(chunk_index)
        replacements = {}
        for name, parameter in model.named_parameters():
            chunks = selected_by_name.get(name)
            if chunks:
                replacements[name] = _fake_quantize_selected_chunks(
                    parameter, chunks, bits=self.bits, chunk_size=self.chunk_size
                )
        return functional_call(model, replacements, args, kwargs)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "stage": self.stage,
            "target_bits": self.bits,
            "scheme": TQ4_PROXY_FORMAT if self.bits == 4 else f"symmetric_int{self.bits}_proxy",
            "chunk_size": self.chunk_size,
            "chunks_per_step": self.chunks_per_step,
            "steps": self.steps,
            "cursor": self.cursor,
            "unique_chunks_quantized": len(self.quantized_chunks),
            "total_chunks": getattr(self, "_last_total_chunks", None),
            "new_chunks_this_step": [
                {"parameter": name, "chunk": index} for name, index in self.last_new_chunks
            ],
            "active_quantized_chunks": len(self.last_selected_chunks),
            "last_selected_chunks": [
                {"parameter": name, "chunk": index} for name, index in self.last_selected_chunks
            ],
            "export_note": "training-time fake quantization; float master and packed 4-bit proxy are retained",
        }
