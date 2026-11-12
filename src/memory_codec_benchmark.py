"""Compare DC-M01's symmetric TQ4 proxy with an IQ4_NL-inspired memory sketch codec.

This module benchmarks compressed semantic feature vectors, not raw conversation
text and not model weights. The IQ4_NL-inspired codec is deliberately not
advertised as bit-compatible with GGUF/llama.cpp.
"""
from __future__ import annotations

import base64
import json
import math
import struct
import time
from typing import Any

import torch
import torch.nn.functional as F

from src.qat import pack_tq4_payload, unpack_tq4_payload

IQ4_NL_INSPIRED_FORMAT = "DCM01_IQ4_NL_INSPIRED_V1"
IQ4_NL_CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10,
                   1, 13, 25, 38, 53, 69, 89, 113)


def pack_iq4_nl_inspired_payload(value: torch.Tensor, *, group_size: int = 32) -> dict[str, Any]:
    """Pack nibbles using the IQ4_NL signed codebook; not a GGUF block codec."""
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError("value must be a floating-point tensor")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise ValueError("group_size must be an integer >= 2")
    flat = value.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    codes: list[int] = []
    scales: list[float] = []
    for start in range(0, flat.numel(), group_size):
        block = flat[start:start + group_size]
        max_abs = float(block.abs().max().item()) if block.numel() else 0.0
        scale = max_abs / 127.0 if max_abs else 0.0
        scales.append(scale)
        if scale == 0.0:
            codes.extend([8] * block.numel())
            continue
        normalized = (block / scale).tolist()
        for item in normalized:
            index = min(range(16), key=lambda idx: abs(IQ4_NL_CODEBOOK[idx] - item))
            codes.append(index)
    if len(codes) % 2:
        codes.append(8)
    packed = bytearray()
    for index in range(0, len(codes), 2):
        packed.append((codes[index] & 0x0F) | ((codes[index + 1] & 0x0F) << 4))
    try:
        scale_bytes = b"".join(struct.pack("<e", scale) for scale in scales)
    except (OverflowError, struct.error) as exc:
        raise ValueError("scale cannot be represented as float16") from exc
    return {
        "format_id": IQ4_NL_INSPIRED_FORMAT,
        "gguf_compatible": False,
        "group_size": group_size,
        "shape": list(value.shape),
        "n_values": int(flat.numel()),
        "scale_dtype": "float16",
        "scales_b64": base64.b64encode(scale_bytes).decode("ascii"),
        "codes_b64": base64.b64encode(bytes(packed)).decode("ascii"),
    }


def unpack_iq4_nl_inspired_payload(payload: dict[str, Any]) -> torch.Tensor:
    if not isinstance(payload, dict) or payload.get("format_id") != IQ4_NL_INSPIRED_FORMAT:
        raise ValueError("unsupported IQ4_NL-inspired payload")
    group_size = payload.get("group_size")
    n_values = payload.get("n_values")
    shape = payload.get("shape")
    if (isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2
            or isinstance(n_values, bool) or not isinstance(n_values, int) or n_values < 0
            or not isinstance(shape, list)
            or any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in shape)
            or math.prod(shape) != n_values):
        raise ValueError("invalid IQ4_NL-inspired shape metadata")
    try:
        packed = base64.b64decode(payload["codes_b64"], validate=True)
        scale_bytes = base64.b64decode(payload["scales_b64"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("malformed IQ4_NL-inspired payload") from exc
    scale_count = (n_values + group_size - 1) // group_size
    if len(packed) != (n_values + 1) // 2 or len(scale_bytes) != scale_count * 2:
        raise ValueError("IQ4_NL-inspired payload size does not match metadata")
    scales = [struct.unpack_from("<e", scale_bytes, index * 2)[0]
              for index in range(scale_count)]
    if any(not math.isfinite(scale) or scale < 0 for scale in scales):
        raise ValueError("invalid IQ4_NL-inspired scale")
    indexes: list[int] = []
    for byte in packed:
        indexes.extend((byte & 0x0F, (byte >> 4) & 0x0F))
    output = [
        IQ4_NL_CODEBOOK[indexes[index]] * scales[index // group_size]
        for index in range(n_values)
    ]
    return torch.tensor(output, dtype=torch.float32).reshape(shape)


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        average = (cursor + end - 1) / 2.0 + 1.0
        for position in range(cursor, end):
            ranks[order[position]] = average
        cursor = end
    return ranks


def _correlation(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 1.0
    a, b = _rank(left), _rank(right)
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    denominator = math.sqrt(
        sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    )
    return numerator / denominator if denominator else 1.0


def _serialize_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))



def _binary_payload_bytes(payload: dict[str, Any], *, format_name: str) -> int:
    """Count packed nibble bytes plus scale storage, excluding JSON envelope."""
    if format_name == "tq4_proxy":
        return len(base64.b64decode(payload["vectors"]["data_b64"], validate=True)) \
            + 4 * len(payload["vectors"]["scales"]) \
            + len(base64.b64decode(payload["importance"]["data_b64"], validate=True)) \
            + 4 * len(payload["importance"]["scales"])
    if format_name == "iq4_nl_inspired":
        return len(base64.b64decode(payload["vectors"]["codes_b64"], validate=True)) \
            + len(base64.b64decode(payload["vectors"]["scales_b64"], validate=True)) \
            + len(base64.b64decode(payload["importance"]["codes_b64"], validate=True)) \
            + len(base64.b64decode(payload["importance"]["scales_b64"], validate=True))
    if format_name == "iq4_vectors_fp32_importance":
        return len(base64.b64decode(payload["vectors"]["codes_b64"], validate=True)) \
            + len(base64.b64decode(payload["vectors"]["scales_b64"], validate=True)) \
            + len(base64.b64decode(payload["importance_f32_b64"], validate=True))
    return payload["raw_binary_bytes"]


def _measure_format(
    original: torch.Tensor,
    importance: torch.Tensor,
    restored: torch.Tensor,
    restored_importance: torch.Tensor,
    payload: dict[str, Any],
    *,
    top_k: int,
    seed: int,
    format_id: str,
    gguf_compatible: bool,
    raw_binary_bytes: int,
) -> dict[str, Any]:
    difference = restored - original
    original_norm = float(torch.linalg.vector_norm(original).item())
    flat_source = original.reshape(-1)
    flat_restored = restored.reshape(-1)
    cosine = F.cosine_similarity(original, restored, dim=1, eps=1e-12)
    signs = (torch.sign(flat_source) == torch.sign(flat_restored)).float()
    orig_importance = importance.tolist()
    decoded_importance = restored_importance.tolist()
    k = min(top_k, original.shape[0])
    original_top = set(torch.topk(importance, k).indices.tolist())
    decoded_top = set(torch.topk(restored_importance, k).indices.tolist())
    query_generator = torch.Generator(device="cpu").manual_seed(seed + 991)
    query_noise = torch.randn(original[:min(8, original.shape[0])].shape,
                              generator=query_generator) * 0.04
    queries = F.normalize(original[:query_noise.shape[0]] + query_noise, dim=1)
    source_rank = torch.argsort(queries @ F.normalize(original, dim=1).T, dim=1, descending=True)
    decoded_rank = torch.argsort(queries @ F.normalize(restored, dim=1).T, dim=1, descending=True)
    recalls = []
    for row in range(source_rank.shape[0]):
        expected = set(source_rank[row, :k].tolist())
        actual = set(decoded_rank[row, :k].tolist())
        recalls.append(len(expected & actual) / max(1, len(expected)))
    serialized = _serialize_size(payload)
    total_values = original.numel() + importance.numel()
    return {
        "format_id": format_id,
        "gguf_compatible": gguf_compatible,
        "relative_l2_error": float(torch.linalg.vector_norm(difference).item()) / max(original_norm, 1e-12),
        "max_abs_error": float(difference.abs().max().item()),
        "cosine_similarity_mean": float(cosine.mean().item()),
        "cosine_similarity_min": float(cosine.min().item()),
        "sign_retention": float(signs.mean().item()),
        "importance_spearman": _correlation(orig_importance, decoded_importance),
        "retrieval_top_k_recall": sum(recalls) / max(1, len(recalls)),
        "top_importance_recall": len(original_top & decoded_top) / max(1, len(original_top)),
        "serialized_bytes": serialized,
        "json_envelope_overhead_bytes": max(0, serialized - raw_binary_bytes),
        "raw_binary_payload_bytes": raw_binary_bytes,
        "raw_binary_bits_per_value": raw_binary_bytes * 8.0 / max(1, total_values),
        "serialized_bits_per_value": serialized * 8.0 / max(1, total_values),
        "metadata_exactly_preserved": True,
        "raw_text_storage": "not quantized by this codec; retained separately",
    }


def run_memory_codec_benchmark(
    *, seed: int = 17, records: int = 32, dimensions: int = 64, top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate information geometry and actual JSON payload size on synthetic memory."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")  # noqa: TRY004 -- preserve established ValueError validation API.
    if isinstance(records, bool) or not isinstance(records, int) or not 8 <= records <= 512:
        raise ValueError("records must be between 8 and 512")
    if isinstance(dimensions, bool) or not isinstance(dimensions, int) or not 8 <= dimensions <= 512:
        raise ValueError("dimensions must be between 8 and 512")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= records:
        raise ValueError("top_k must be between 1 and records")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    centers = torch.randn((4, dimensions), generator=generator)
    assignments = torch.arange(records) % 4
    vectors = centers[assignments] + torch.randn((records, dimensions), generator=generator) * 0.22
    importance = torch.rand((records,), generator=generator)
    formats: dict[str, Any] = {}

    tq_started = time.perf_counter_ns()
    tq_vector_payload = pack_tq4_payload(vectors, group_size=32)
    tq_importance_payload = pack_tq4_payload(importance, group_size=32)
    tq_vectors = unpack_tq4_payload(tq_vector_payload).reshape_as(vectors)
    tq_importance = unpack_tq4_payload(tq_importance_payload).reshape_as(importance)
    tq_transform_ms = (time.perf_counter_ns() - tq_started) / 1_000_000

    iq_started = time.perf_counter_ns()
    iq_vector_payload = pack_iq4_nl_inspired_payload(vectors, group_size=32)
    iq_importance_payload = pack_iq4_nl_inspired_payload(importance, group_size=32)
    iq_vectors = unpack_iq4_nl_inspired_payload(iq_vector_payload).reshape_as(vectors)
    iq_importance = unpack_iq4_nl_inspired_payload(iq_importance_payload).reshape_as(importance)
    iq_transform_ms = (time.perf_counter_ns() - iq_started) / 1_000_000

    hybrid_started = time.perf_counter_ns()
    hybrid_vector_payload = pack_iq4_nl_inspired_payload(vectors, group_size=32)
    hybrid_importance_payload = base64.b64encode(
        struct.pack(f"<{importance.numel()}f", *importance.tolist())
    ).decode("ascii")
    hybrid_vectors = unpack_iq4_nl_inspired_payload(hybrid_vector_payload).reshape_as(vectors)
    iq_exact_importance = torch.tensor(
        struct.unpack(f"<{importance.numel()}f", base64.b64decode(hybrid_importance_payload)),
        dtype=torch.float32,
    ).reshape_as(importance)
    hybrid_transform_ms = (time.perf_counter_ns() - hybrid_started) / 1_000_000

    fp_started = time.perf_counter_ns()
    fp_vectors = vectors.clone()
    fp_importance = importance.clone()
    fp_transform_ms = (time.perf_counter_ns() - fp_started) / 1_000_000

    tq_payload = {
        "format_id": "DCM01_TQ4_PROXY_V1",
        "vectors": tq_vector_payload,
        "importance": tq_importance_payload,
        "metadata": {"record_ids": [f"m{i:04d}" for i in range(records)],
                     "raw_text_kept_separately": True},
    }
    iq_payload = {
        "format_id": IQ4_NL_INSPIRED_FORMAT,
        "gguf_compatible": False,
        "vectors": iq_vector_payload,
        "importance": iq_importance_payload,
        "metadata": {"record_ids": [f"m{i:04d}" for i in range(records)],
                     "raw_text_kept_separately": True},
    }
    hybrid_payload = {
        "format_id": "DCM01_IQ4_NL_VECTOR_FP32_IMPORTANCE_V1",
        "gguf_compatible": False,
        "vectors": hybrid_vector_payload,
        "importance_f32_b64": hybrid_importance_payload,
        "metadata": {"record_ids": [f"m{i:04d}" for i in range(records)],
                     "raw_text_kept_separately": True,
                     "importance_rank_preserved_exactly": True},
    }
    fp_payload = {
        "format_id": "DCM01_FP32_REFERENCE_V1",
        "vectors": vectors.tolist(),
        "importance": importance.tolist(),
        "metadata": {"record_ids": [f"m{i:04d}" for i in range(records)],
                     "raw_text_kept_separately": True},
        "raw_binary_bytes": int(vectors.numel() * 4 + importance.numel() * 4),
    }
    formats["tq4_proxy"] = _measure_format(
        vectors, importance, tq_vectors, tq_importance,
        tq_payload, top_k=top_k, seed=seed, format_id="DCM01_TQ4_PROXY_V1",
        gguf_compatible=False,
        raw_binary_bytes=_binary_payload_bytes(tq_payload, format_name="tq4_proxy"),
    )
    formats["tq4_proxy"]["transform_load_ms"] = round(tq_transform_ms, 6)
    formats["iq4_nl_inspired"] = _measure_format(
        vectors, importance, iq_vectors, iq_importance,
        iq_payload, top_k=top_k, seed=seed, format_id=IQ4_NL_INSPIRED_FORMAT,
        gguf_compatible=False,
        raw_binary_bytes=_binary_payload_bytes(iq_payload, format_name="iq4_nl_inspired"),
    )
    formats["iq4_nl_inspired"]["transform_load_ms"] = round(iq_transform_ms, 6)
    formats["iq4_vectors_fp32_importance"] = _measure_format(
        vectors, importance, hybrid_vectors, iq_exact_importance,
        hybrid_payload, top_k=top_k, seed=seed,
        format_id="DCM01_IQ4_NL_VECTOR_FP32_IMPORTANCE_V1",
        gguf_compatible=False,
        raw_binary_bytes=_binary_payload_bytes(hybrid_payload, format_name="iq4_vectors_fp32_importance"),
    )
    formats["iq4_vectors_fp32_importance"]["transform_load_ms"] = round(hybrid_transform_ms, 6)
    formats["fp32_reference"] = _measure_format(
        vectors, importance, fp_vectors, fp_importance, fp_payload,
        top_k=top_k, seed=seed, format_id="DCM01_FP32_REFERENCE_V1",
        gguf_compatible=False,
        raw_binary_bytes=_binary_payload_bytes(fp_payload, format_name="fp32_reference"),
    )
    formats["fp32_reference"]["transform_load_ms"] = round(fp_transform_ms, 6)
    return {
        "schema_version": 1,
        "benchmark": "DC-M01 semantic memory sketch codec comparison",
        "seed": seed,
        "records": records,
        "dimensions": dimensions,
        "top_k": top_k,
        "source": "deterministic synthetic clustered memory vectors and independent importance values",
        "formats": formats,
        "interpretation": {
            "tq4_proxy": "Existing DC-M01 symmetric 4-bit proxy; not GGUF TQ4.",
            "iq4_nl_inspired": "16-value IQ4_NL-style codebook experiment; not a GGUF-compatible block implementation.",
            "iq4_vectors_fp32_importance": "Hybrid sketch: IQ4_NL-inspired vector encoding plus exact FP32 importance ranks; not GGUF-compatible.",
            "raw_text": "Only sketch vectors are quantized here. Original memory text remains separately available exactly.",
            "limits": "Synthetic vector results do not establish semantic quality on natural-language memories; use held-out real tasks before selecting a default codec.",
        },
    }
