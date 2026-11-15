"""Batched Vulkan executor for TinyCharGRU.

The batch path shares one Vulkan device/context and one weight buffer across all
samples. GPU work-items are mapped to (sample, hidden/output element) pairs.
"""
from __future__ import annotations

import json
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

from src.ai.native.model import SEP_ID, CharTokenizer
from src.foundations.execution.prompt_patching import encode_text_batch_as_patch
from src.vulkan_gru_backend import (
    ROOT,
    WEIGHTS,
    _ensure_ready,
    _load_model,
    sync_weights_from_canonical,
)

EXECUTABLE = ROOT / "build" / "vulkan_gru_batch_infer"
SHADER = ROOT / "build" / "gru_batch.spv"
BATCH_MAGIC = 0x44434231
BATCH_MAGIC_PATCHED = 0x44434232
MAX_BATCH_SIZE = 128
MAX_PADDED_PROMPT_TOKENS = 65536


def _encode_batch(
    prompts: Sequence[str], tokenizer: CharTokenizer, *, return_stats: bool = False,
    use_prefix_patch: bool = True,
) -> bytes | tuple[bytes, dict[str, Any]]:
    if not prompts or len(prompts) > MAX_BATCH_SIZE:
        raise ValueError(f"batch must contain 1 through {MAX_BATCH_SIZE} prompts")
    if not isinstance(use_prefix_patch, bool):
        raise TypeError("use_prefix_patch must be boolean")
    if use_prefix_patch:
        patch = encode_text_batch_as_patch(prompts, tokenizer, separator_id=SEP_ID)
        prefix_tokens = patch["prefix_tokens"]
        suffixes = patch["suffixes"]
        expanded = patch["expanded"]
        stats = patch["stats"]
    else:
        expanded = [list(tokenizer.encode(prompt)) + [SEP_ID] for prompt in prompts]
        prefix_tokens = []
        suffixes = expanded
        stats = {
            "shared_prefix_chars": 0, "shared_prefix_tokens": 0,
            "tokenization_tokens_avoided": 0, "gpu_recurrent_steps_saved": 0,
            "expanded_token_count": sum(map(len, expanded)),
            "patched_payload_token_count": sum(map(len, expanded)),
            "gpu_prefix_reuse": False,
        }
    for tokens in expanded:
        if any(token < 0 or token >= tokenizer.vocab_size for token in tokens):
            raise ValueError("prompt token is outside the tokenizer vocabulary")
    width = max(map(len, suffixes))
    padded_token_count = len(prefix_tokens) + width * len(suffixes)
    baseline_padded_token_count = (len(prefix_tokens) + width) * len(suffixes)
    if padded_token_count > MAX_PADDED_PROMPT_TOKENS:
        raise ValueError("padded prompt token count exceeds the batch budget")
    stats["padded_payload_token_count"] = padded_token_count
    stats["baseline_padded_token_count"] = baseline_padded_token_count
    stats["gpu_recurrent_steps_saved"] = baseline_padded_token_count - padded_token_count
    stats["gpu_recurrent_step_reduction_ratio"] = (
        stats["gpu_recurrent_steps_saved"] / baseline_padded_token_count
        if baseline_padded_token_count else 0.0
    )
    lengths = [len(row) for row in suffixes]
    padded = [row + [0] * (width - len(row)) for row in suffixes]
    flat = [token for row in padded for token in row]
    if prefix_tokens:
        payload = (
            struct.pack("<4I", BATCH_MAGIC_PATCHED, len(suffixes), len(prefix_tokens), width)
            + struct.pack(f"<{len(lengths)}I", *lengths)
            + struct.pack(f"<{len(prefix_tokens)}I", *prefix_tokens)
            + struct.pack(f"<{len(flat)}I", *flat)
        )
    else:
        payload = (
            struct.pack("<3I", BATCH_MAGIC, len(suffixes), width)
            + struct.pack(f"<{len(lengths)}I", *lengths)
            + struct.pack(f"<{len(flat)}I", *flat)
        )
    return (payload, stats) if return_stats else payload


def generate_batch(
    prompts: Sequence[str],
    max_new_tokens: int = 24,
    *,
    canonical_store: Any | None = None,
    tokenizer: CharTokenizer | None = None,
    use_prefix_patch: bool = True,
    require_hardware_gpu: bool = False,
) -> list[tuple[str, dict[str, str]]]:
    """Generate for a batch in parallel Vulkan workgroups with one device context."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be an integer from 1 through 128")
    if not isinstance(require_hardware_gpu, bool):
        raise TypeError("require_hardware_gpu must be boolean")
    if canonical_store is None:
        _ensure_ready()
        source_details = {"weight_source": "checkpoint_bootstrap"}
        _, loaded_tokenizer, loaded_model = _load_model()
        if tokenizer is None:
            tokenizer = loaded_tokenizer
    else:
        source_details = sync_weights_from_canonical(canonical_store)
        loaded_model = getattr(canonical_store, "model", None)
        if tokenizer is None:
            _, tokenizer, _ = _load_model()
    if loaded_model is not None and getattr(loaded_model, "attention_io_mode", False):
        raise RuntimeError("Vulkan batch backend does not support attention_io_mode")
    if loaded_model is not None and getattr(loaded_model, "latent_moe_enabled", False):
        raise RuntimeError("Vulkan batch backend does not support latent MoE")
    payload, patch_stats = _encode_batch(
        prompts, tokenizer, return_stats=True, use_prefix_patch=use_prefix_patch,
    )
    if not EXECUTABLE.is_file() or not SHADER.is_file():
        raise RuntimeError(
            "Batched Vulkan backend is not built; run scripts/build_vulkan_batch_backend.sh"
        )

    runtime_dir = ROOT / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", prefix="vulkan-batch-", suffix=".bin",
        dir=runtime_dir, delete=True,
    ) as stream:
        stream.write(payload)
        stream.flush()
        command = [
            str(EXECUTABLE), str(WEIGHTS), str(SHADER),
            stream.name, str(max_new_tokens), str(int(require_hardware_gpu)),
        ]
        result = subprocess.run(
            command, capture_output=True, text=True,
            timeout=max(20, max_new_tokens * 2), check=False,
        )
    if result.returncode != 0 or "status=OK" not in result.stdout:
        raise RuntimeError(
            (result.stderr or result.stdout or "Batched Vulkan inference failed").strip()
        )
    fields: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key] = value
    if int(fields.get("batch_count", "-1")) != len(prompts):
        raise RuntimeError("Batched Vulkan backend returned an invalid batch count")
    if require_hardware_gpu and fields.get("hardware_gpu") != "1":
        raise RuntimeError(
            f"Vulkan selected a software/CPU device ({fields.get('device', 'unknown')}); hardware GPU required"
        )
    details = {
        "device": fields.get("device", "unknown"),
        "device_type": fields.get("device_type", "unknown"),
        "hardware_gpu": fields.get("hardware_gpu", "unknown"),
        "status": fields.get("status", "ERROR"),
        "batch_size": str(len(prompts)),
        "executor": "native_vulkan_batch",
        "prefix_patch": json.dumps(patch_stats, sort_keys=True),
        **{key: str(value) for key, value in source_details.items()},
    }
    outputs: list[tuple[str, dict[str, str]]] = []
    for index in range(len(prompts)):
        encoded_ids = fields.get(f"ids_{index}")
        if encoded_ids is None:
            raise RuntimeError(f"Batched Vulkan output is missing sample {index}")
        token_ids = [int(value) for value in encoded_ids.split(",") if value]
        if any(token_id < 0 or token_id >= tokenizer.vocab_size for token_id in token_ids):
            raise RuntimeError(f"Batched Vulkan output token is outside vocabulary for sample {index}")
        outputs.append((tokenizer.decode(token_ids), dict(details)))
    return outputs


def probe_inference_batch() -> tuple[bool, str]:
    """Compare batched Vulkan outputs with CPU greedy generation."""
    try:
        from src.canonical_weights import CanonicalWeightStore

        _, tokenizer, model = _load_model()
        if model.attention_io_mode or getattr(model, "latent_moe_enabled", False):
            return False, "vulkan_batch_model_architecture_unsupported"
        canonical = CanonicalWeightStore(model)
        prompts = [
            "数値 7 に対して応答せよ。",
            "数値 12 に対して応答せよ。",
            "数値 99 に対して応答せよ。",
        ]
        actual = generate_batch(
            prompts, max_new_tokens=8,
            canonical_store=canonical, tokenizer=tokenizer,
        )
        expected = [
            model.generate(prompt, tokenizer, max_new_tokens=8)
            for prompt in prompts
        ]
        if [answer for answer, _ in actual] != expected:
            return False, "vulkan_batch_output_mismatch"
        device = actual[0][1].get("device", "unknown") if actual else "unknown"
        return True, f"vulkan_batch_inference_ok:{device}"
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        return False, f"vulkan_batch_inference_unavailable:{type(exc).__name__}:{exc}"

if __name__ == "__main__":
    ok, detail = probe_inference_batch()
    print("Vulkan_Batch_GPU=" + ("OK" if ok else "WARNING"))
    print(detail)
