"""Batched Vulkan executor for TinyCharGRU.

The batch path shares one Vulkan device/context and one weight buffer across all
samples. GPU work-items are mapped to (sample, hidden/output element) pairs.
"""
from __future__ import annotations

import struct
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

from src.ai.native.model import SEP_ID, CharTokenizer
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
MAX_BATCH_SIZE = 128
MAX_PADDED_PROMPT_TOKENS = 65536


def _encode_batch(prompts: Sequence[str], tokenizer: CharTokenizer) -> bytes:
    if not prompts or len(prompts) > MAX_BATCH_SIZE:
        raise ValueError(f"batch must contain 1 through {MAX_BATCH_SIZE} prompts")
    encoded: list[list[int]] = []
    for prompt in prompts:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("every batch prompt must be a non-empty string")
        tokens = tokenizer.encode(prompt) + [SEP_ID]
        if any(token < 0 or token >= tokenizer.vocab_size for token in tokens):
            raise ValueError("prompt token is outside the tokenizer vocabulary")
        encoded.append(tokens)
    width = max(map(len, encoded))
    if width * len(encoded) > MAX_PADDED_PROMPT_TOKENS:
        raise ValueError("padded prompt token count exceeds the batch budget")
    padded = [tokens + [0] * (width - len(tokens)) for tokens in encoded]
    flat = [token for row in padded for token in row]
    return (
        struct.pack("<3I", BATCH_MAGIC, len(encoded), width)
        + struct.pack(f"<{len(encoded)}I", *(len(row) for row in encoded))
        + struct.pack(f"<{len(flat)}I", *flat)
    )


def generate_batch(
    prompts: Sequence[str],
    max_new_tokens: int = 24,
    *,
    canonical_store: Any | None = None,
    tokenizer: CharTokenizer | None = None,
) -> list[tuple[str, dict[str, str]]]:
    """Generate for a batch in parallel Vulkan workgroups with one device context."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be an integer from 1 through 128")
    if canonical_store is None:
        _ensure_ready()
        source_details = {"weight_source": "checkpoint_bootstrap"}
    else:
        source_details = sync_weights_from_canonical(canonical_store)
    if tokenizer is None:
        _, tokenizer, _ = _load_model()
    payload = _encode_batch(prompts, tokenizer)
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
            stream.name, str(max_new_tokens),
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
    details = {
        "device": fields.get("device", "unknown"),
        "status": fields.get("status", "ERROR"),
        "batch_size": str(len(prompts)),
        "executor": "native_vulkan_batch",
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
