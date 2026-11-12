"""Read-only checkpoint inspection for DC-M01 recurrent-model conversion.

This module does not pretend that Qwen transformer tensors can be copied into a
GRU. It builds a verified tensor/layer manifest used to plan and audit a later
teacher-to-recurrent distillation run. The source checkpoint is never modified.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Any

_HEADER_LIMIT = 64 * 1024 * 1024
_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
_LAYER_RE = re.compile(r"(?:^|\.)(?:model\.language_model|model)\.layers\.(\d+)\.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assess_iq4_tensor_layout(tensor_shapes: dict[str, list[int]]) -> dict[str, Any]:
    """Report IQ4 block-width compatibility without guessing model quality.

    For conventional Hugging Face linear weights [out, in], llama.cpp's GGML
    matrix row width is derived from the source input dimension (shape[-1])
    after the converter's transpose. Architecture-specific tensor transforms
    still belong to the pinned converter and are not inferred here.
    """
    if not isinstance(tensor_shapes, dict):
        raise TypeError("tensor_shapes must be a mapping of names to shapes")

    matrices: list[tuple[str, int]] = []
    non_matrix_counts: Counter[str] = Counter()
    special_tensor_counts: Counter[str] = Counter()
    for name, shape in tensor_shapes.items():
        if not isinstance(name, str) or not name:
            raise ValueError("tensor names must be non-empty strings")
        if (not isinstance(shape, list) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 1 for dim in shape
        )):
            raise ValueError(f"invalid tensor shape for {name}")
        if len(shape) == 2:
            matrices.append((name, shape[-1]))
        else:
            non_matrix_counts[str(len(shape))] += 1
            lowered = name.lower()
            if "linear_attn" in lowered and any(
                marker in lowered for marker in ("a_log", "dt_bias", ".norm.", "conv1d")
            ):
                special_tensor_counts["linear_attention_state_or_conv"] += 1
            elif "visual" in lowered or "vision" in lowered:
                special_tensor_counts["vision"] += 1
            elif "mtp" in lowered:
                special_tensor_counts["mtp"] += 1
            else:
                special_tensor_counts["other_non_matrix"] += 1

    def compatibility(block_width: int) -> dict[str, Any]:
        incompatible = sorted(name for name, width in matrices if width % block_width)
        return {
            "block_width": block_width,
            "compatible_tensor_count": len(matrices) - len(incompatible),
            "incompatible_tensor_count": len(incompatible),
            "incompatible_tensors": incompatible,
        }

    return {
        "matrix_tensor_count": len(matrices),
        "matrix_width_rule": "Hugging Face [out, in] -> GGML row width assumed from source shape[-1]; verify against pinned converter",
        "iq4_nl": compatibility(32),
        "iq4_xs": compatibility(256),
        "non_matrix_tensor_counts_by_rank": dict(sorted(non_matrix_counts.items())),
        "special_non_matrix_tensor_counts": dict(sorted(special_tensor_counts.items())),
        "quality_evidence": "not_measured",
        "decision": "preserve_unquantized_source_master",
        "decision_reason": (
            "Block alignment is only a format-compatibility preflight. It does not establish "
            "quantization quality. Preserve the immutable source until model-specific "
            "IQ4_NL versus IQ4_XS behavioral evaluation is available."
        ),
    }


def inspect_safetensors_checkpoint(path: str | Path) -> dict[str, Any]:
    """Return validated metadata and a compact layer inventory.

    Reads only the safetensors header for tensor descriptors, then hashes the
    complete file in a streaming manner. Tensor data is not loaded into RAM.
    """
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    file_size = checkpoint.stat().st_size
    if file_size < 8:
        raise ValueError("safetensors file is shorter than its header prefix")
    with checkpoint.open("rb") as stream:
        raw_len = stream.read(8)
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 1 or header_len > _HEADER_LIMIT:
            raise ValueError("safetensors header length is outside the supported bound")
        if 8 + header_len > file_size:
            raise ValueError("safetensors header extends beyond the file")
        header_bytes = stream.read(header_len)
    try:
        header = json.loads(header_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("safetensors header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise TypeError("safetensors header must be a JSON object")

    data_size = file_size - 8 - header_len
    dtype_counts: Counter[str] = Counter()
    tensor_count = 0
    layer_tensors: dict[int, Counter[str]] = {}
    tensor_names: list[str] = []
    tensor_shapes: dict[str, list[int]] = {}
    data_ranges: list[tuple[int, int, str]] = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            if not isinstance(descriptor, dict):
                raise ValueError("safetensors __metadata__ must be an object")
            continue
        if not isinstance(name, str) or not isinstance(descriptor, dict):
            raise TypeError("tensor descriptors must be named objects")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
            raise ValueError(f"unsupported or invalid tensor dtype: {dtype!r}")
        if (not isinstance(shape, list) or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape
        )):
            raise ValueError(f"invalid shape for tensor {name}")
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(
            isinstance(pos, bool) or not isinstance(pos, int) for pos in offsets
        )):
            raise ValueError(f"invalid data offsets for tensor {name}")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"tensor data offsets out of bounds for {name}")
        elements = 1
        for dim in shape:
            elements *= dim
        if end - start != elements * _DTYPE_BYTES[dtype]:
            raise ValueError(f"tensor byte length does not match dtype/shape for {name}")
        data_ranges.append((start, end, name))

        tensor_count += 1
        dtype_counts[dtype] += 1
        tensor_names.append(name)
        tensor_shapes[name] = list(shape)
        layer_match = _LAYER_RE.search(name)
        if layer_match:
            layer_id = int(layer_match.group(1))
            bucket = layer_tensors.setdefault(layer_id, Counter())
            if ".linear_attn." in name:
                bucket["linear_attention"] += 1
            elif ".self_attn." in name:
                bucket["full_attention"] += 1
            elif ".mlp." in name:
                bucket["feed_forward"] += 1
            else:
                bucket["other"] += 1

    if tensor_count == 0:
        raise ValueError("safetensors header contains no tensors")
    ordered_ranges = sorted(data_ranges)
    for previous, current in itertools.pairwise(ordered_ranges):
        if current[0] < previous[1]:
            raise ValueError(f"tensor data ranges overlap: {previous[2]} and {current[2]}")
    layers = [
        {"layer": layer_id, **dict(sorted(counts.items()))}
        for layer_id, counts in sorted(layer_tensors.items())
    ]
    resolved_layer_types: list[str] = []
    for expected_layer, counts in enumerate(sorted(layer_tensors.items())):
        layer_id, layer_counts = counts
        if layer_id != expected_layer:
            raise ValueError("checkpoint layer indices must be contiguous from zero")
        has_linear = layer_counts["linear_attention"] > 0
        has_full = layer_counts["full_attention"] > 0
        if has_linear == has_full:
            raise ValueError(f"layer {layer_id} must contain exactly one supported attention family")
        resolved_layer_types.append("linear_attention" if has_linear else "full_attention")
    layer_types = Counter(
        "linear_attention" if counts["linear_attention"] else
        "full_attention" if counts["full_attention"] else "other"
        for counts in layer_tensors.values()
    )
    return {
        "schema_version": 1,
        "source": str(checkpoint),
        "source_sha256": _sha256(checkpoint),
        "file_size_bytes": file_size,
        "header_size_bytes": header_len,
        "tensor_count": tensor_count,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "layer_count": len(layer_tensors),
        "layer_type_counts": dict(sorted(layer_types.items())),
        "layer_types": resolved_layer_types,
        "layers": layers,
        "tensor_names": sorted(tensor_names),
        "tensor_shapes": {name: tensor_shapes[name] for name in sorted(tensor_shapes)},
        "quantization_layout": assess_iq4_tensor_layout(tensor_shapes),
        "conversion_contract": {
            "method": "architecture_preserving_port",
            "selected_strategy": "preserve_hybrid_recurrent_and_full_attention_layers",
            "linear_attention_state": "explicit_gated_delta_net_recurrent_and_conv_state",
            "full_attention_state": "explicit_layer_kv_state",
            "direct_gru_weight_mapping": False,
            "source_is_immutable_master": True,
            "source_mutated": False,
            "model_tensor_retraining_required": False,
            "distillation_role": "selective_only_if_full_attention_or_architecture_is_replaced",
            "quality_gate_required": True,
        },
    }



def derive_qwen35_cache_dimensions(
    manifest: dict[str, Any], *, text_config: dict[str, Any], batch_size: int = 1,
) -> dict[str, int]:
    """Derive and cross-check hybrid cache dimensions against model config + tensors.

    Tensor shapes identify projection widths, while Qwen config identifies head
    factorization. Neither source is sufficient alone for all per-head dimensions.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    shapes = manifest.get("tensor_shapes") if isinstance(manifest, dict) else None
    layer_types = manifest.get("layer_types") if isinstance(manifest, dict) else None
    if not isinstance(shapes, dict) or not isinstance(layer_types, list):
        raise TypeError("manifest must contain tensor_shapes and layer_types with their expected types")
    if not isinstance(text_config, dict):
        raise TypeError("text_config must be the verified model text configuration")

    required = (
        "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "linear_num_key_heads", "linear_num_value_heads",
        "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim",
    )
    config: dict[str, int] = {}
    for key in required:
        value = text_config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"text_config.{key} must be a positive integer")
        config[key] = value
    if len(layer_types) != config["num_hidden_layers"]:
        raise ValueError("manifest layer count does not match text_config.num_hidden_layers")
    configured_types = text_config.get("layer_types")
    if configured_types is not None and configured_types != layer_types:
        raise ValueError("manifest layer_types do not match text_config.layer_types")

    def shape(suffix: str) -> list[int]:
        matches = [value for name, value in shapes.items()
                   if name.startswith("model.language_model.layers.") and name.endswith(suffix)]
        if not matches:
            raise ValueError(f"required Qwen3.5 tensor is missing: {suffix}")
        if any(not isinstance(value, list) or not value
               or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 1 for dim in value)
               for value in matches):
            raise ValueError(f"invalid Qwen3.5 tensor shape for {suffix}")
        if any(value != matches[0] for value in matches[1:]):
            raise ValueError(f"Qwen3.5 tensor shape varies across layers: {suffix}")
        return matches[0]

    qkv = shape("linear_attn.in_proj_qkv.weight")
    conv = shape("linear_attn.conv1d.weight")
    z_proj = shape("linear_attn.in_proj_z.weight")
    a_log = shape("linear_attn.A_log")
    linear_out = shape("linear_attn.out_proj.weight")
    q_proj = shape("self_attn.q_proj.weight")
    k_proj = shape("self_attn.k_proj.weight")
    v_proj = shape("self_attn.v_proj.weight")
    o_proj = shape("self_attn.o_proj.weight")
    if any(len(value) != rank for value, rank in (
        (qkv, 2), (conv, 3), (z_proj, 2), (a_log, 1), (linear_out, 2),
        (q_proj, 2), (k_proj, 2), (v_proj, 2), (o_proj, 2),
    )):
        raise ValueError("Qwen3.5 projection tensor ranks are unsupported")

    hidden = config["hidden_size"]
    num_key_heads = config["linear_num_key_heads"]
    num_value_heads = config["linear_num_value_heads"]
    key_dim = config["linear_key_head_dim"]
    value_dim = config["linear_value_head_dim"]
    conv_channels = 2 * num_key_heads * key_dim + num_value_heads * value_dim
    value_width = num_value_heads * value_dim
    expected_conv = config["linear_conv_kernel_dim"]

    if qkv != [conv_channels, hidden]:
        raise ValueError("linear QKV projection shape does not match config head factorization")
    if conv != [conv_channels, 1, expected_conv]:
        raise ValueError("linear causal-convolution shape does not match config channels/kernel")
    if z_proj != [value_width, hidden] or a_log != [num_value_heads]:
        raise ValueError("linear value/gating tensors do not match configured value heads")
    if linear_out != [hidden, value_width]:
        raise ValueError("linear output projection shape does not match configured value width")

    full_head_dim = config["head_dim"]
    full_heads = config["num_attention_heads"]
    full_kv_heads = config["num_key_value_heads"]
    full_kv_width = full_kv_heads * full_head_dim
    full_query_width = full_heads * full_head_dim
    has_output_gate = text_config.get("attn_output_gate", False)
    if not isinstance(has_output_gate, bool):
        raise TypeError("text_config.attn_output_gate must be boolean")
    query_projection_width = full_query_width * (2 if has_output_gate else 1)
    if q_proj != [query_projection_width, hidden]:
        raise ValueError("full-attention query projection shape does not match configured heads/gate")
    if k_proj != [full_kv_width, hidden] or v_proj != [full_kv_width, hidden]:
        raise ValueError("full-attention KV projection shapes do not match configured KV heads")
    if o_proj != [hidden, full_query_width]:
        raise ValueError("full-attention output projection shape does not match configured query width")
    if not all(kind in {"linear_attention", "full_attention"} for kind in layer_types):
        raise ValueError("manifest layer family information is unsupported")

    return {
        "batch_size": batch_size,
        "num_key_heads": num_key_heads,
        "num_value_heads": num_value_heads,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "conv_channels": conv_channels,
        "conv_kernel_size": expected_conv,
        "kv_heads": full_kv_heads,
        "kv_key_dim": full_head_dim,
        "kv_value_dim": full_head_dim,
    }


def choose_conversion_strategy(manifest: dict[str, Any], *, pure_recurrent_only: bool = False) -> dict[str, Any]:
    """Compare direct architecture preservation with teacher/student distillation.

    A pure recurrent-only requirement changes the decision: any full-attention
    layers must then be replaced, and distillation becomes necessary rather than
    being the cheapest first implementation.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("layer_type_counts"), dict):
        raise TypeError("manifest must contain layer_type_counts")
    counts = manifest["layer_type_counts"]
    linear_layers = counts.get("linear_attention", 0)
    full_layers = counts.get("full_attention", 0)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts.values()):
        raise ValueError("manifest layer counts must be non-negative integers")
    if not isinstance(pure_recurrent_only, bool):
        raise TypeError("pure_recurrent_only must be boolean")
    if pure_recurrent_only and full_layers:
        return {
            "selected": "selective_teacher_student_distillation",
            "reason": "full_attention_layers_must_be_replaced_to_meet_recurrent_only_constraint",
            "direct_port": {"feasibility": "high_for_state_access_but_does_not_remove_attention", "training_required": False},
            "distillation": {"feasibility": "medium_to_low", "training_required": True,
                             "quality_risk": "high", "compute_cost": "high"},
            "source_preserved": True,
            "linear_attention_layers": linear_layers,
            "full_attention_layers": full_layers,
        }
    return {
        "selected": "architecture_preserving_hybrid_state_port",
        "reason": "preserves_pretrained_weights_and_existing_recurrent_state_transitions_without_retraining",
        "direct_port": {"feasibility": "high_for_state_contract_and_layer_state_operations",
                        "training_required": False, "compute_cost": "low_relative_to_full_distillation",
                        "runtime_execution_still_required": True},
        "distillation": {"feasibility": "not_needed_for_initial_port", "training_required": True,
                         "quality_risk": "medium_to_high", "compute_cost": "high"},
        "source_preserved": True,
        "linear_attention_layers": linear_layers,
        "full_attention_layers": full_layers,
    }


def main() -> int:
    """CLI: emit a JSON conversion manifest without loading tensor payloads."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="source .safetensors checkpoint")
    parser.add_argument("--output", help="optional manifest JSON output path")
    args = parser.parse_args()
    manifest = inspect_safetensors_checkpoint(args.checkpoint)
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        destination = Path(args.output).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(destination)
    else:
        sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
