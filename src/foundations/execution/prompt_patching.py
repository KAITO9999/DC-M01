"""Lossless shared-prefix patching for independent prompt batches.

The patch reduces repeated host-side tokenization and intermediate storage.
Expanded token sequences are still sent to the current GRU backend, so this
version does not claim to reduce neural FLOPs or GPU token work.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _validate_sequences(sequences: Sequence[Sequence[int]]) -> list[list[int]]:
    if not isinstance(sequences, (list, tuple)) or not sequences:
        raise ValueError("sequences must be a non-empty list or tuple")
    normalized = []
    for sequence in sequences:
        if not isinstance(sequence, (list, tuple)):
            raise TypeError("each token sequence must be a list or tuple")
        row = list(sequence)
        if any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in row):
            raise ValueError("token IDs must be non-negative integers")
        normalized.append(row)
    return normalized


def patch_token_sequences(sequences: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Factor the longest common token prefix into one shared patch."""
    rows = _validate_sequences(sequences)
    prefix_length = min(map(len, rows))
    for index in range(prefix_length):
        token = rows[0][index]
        if any(row[index] != token for row in rows[1:]):
            prefix_length = index
            break
    prefix = rows[0][:prefix_length]
    suffixes = [row[prefix_length:] for row in rows]
    return {
        "schema_version": 1,
        "prefix": prefix,
        "suffixes": suffixes,
        "sequence_count": len(rows),
        "shared_tokens_saved": prefix_length * (len(rows) - 1),
        "original_token_count": sum(map(len, rows)),
        "patched_token_count": prefix_length + sum(map(len, suffixes)),
    }


def restore_token_sequences(patch: dict[str, Any]) -> list[list[int]]:
    if not isinstance(patch, dict) or patch.get("schema_version") != 1:
        raise ValueError("unsupported prompt patch schema")
    prefix = patch.get("prefix")
    suffixes = patch.get("suffixes")
    if not isinstance(prefix, list) or not isinstance(suffixes, list):
        raise TypeError("prompt patch must contain prefix and suffixes lists")
    rows = _validate_sequences([prefix, *suffixes])
    return [rows[0] + suffix for suffix in rows[1:]]


def _longest_common_text_prefix(texts: Sequence[str]) -> str:
    prefix = texts[0]
    for text in texts[1:]:
        limit = min(len(prefix), len(text))
        index = 0
        while index < limit and prefix[index] == text[index]:
            index += 1
        prefix = prefix[:index]
        if not prefix:
            break
    return prefix


def encode_text_batch_as_patch(
    texts: Sequence[str], tokenizer: Any, *, separator_id: int = 2,
    minimum_shared_prefix_tokens: int = 8,
) -> dict[str, Any]:
    """Encode common prompt prefixes once and keep per-request suffixes separate."""
    if not isinstance(texts, (list, tuple)) or not texts:
        raise ValueError("texts must be a non-empty list or tuple")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("every text must be a non-empty string")
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise TypeError("tokenizer must expose encode(text)")
    if isinstance(separator_id, bool) or not isinstance(separator_id, int) or separator_id < 0:
        raise ValueError("separator_id must be a non-negative integer")
    if isinstance(minimum_shared_prefix_tokens, bool) or not isinstance(minimum_shared_prefix_tokens, int) or minimum_shared_prefix_tokens < 1:
        raise ValueError("minimum_shared_prefix_tokens must be a positive integer")

    prefix_text = _longest_common_text_prefix(texts) if len(texts) > 1 else ""
    prefix_tokens = list(encode(prefix_text)) if prefix_text else []
    suffixes = [list(encode(text[len(prefix_text):])) + [separator_id] for text in texts]
    if len(prefix_tokens) < minimum_shared_prefix_tokens:
        prefix_tokens = []
        suffixes = [list(encode(text)) + [separator_id] for text in texts]
    expanded = [prefix_tokens + suffix for suffix in suffixes]
    shared = len(prefix_tokens)
    return {
        "prefix_tokens": prefix_tokens,
        "suffixes": suffixes,
        "expanded": expanded,
        "stats": {
            "shared_prefix_chars": len(prefix_text) if shared else 0,
            "shared_prefix_tokens": shared,
            "tokenization_tokens_avoided": shared * (len(texts) - 1),
            "gpu_recurrent_steps_saved": shared * (len(texts) - 1),
            "expanded_token_count": sum(map(len, expanded)),
            "patched_payload_token_count": shared + sum(map(len, suffixes)),
            "gpu_prefix_reuse": bool(shared),
        },
    }


def encode_text_batch_with_shared_prefix(
    texts: Sequence[str], tokenizer: Any, *, separator_id: int = 2,
) -> tuple[list[list[int]], dict[str, int]]:
    """Return expanded tokens while sharing host-side encoding of the common prefix."""
    patch = encode_text_batch_as_patch(
        texts, tokenizer, separator_id=separator_id,
        minimum_shared_prefix_tokens=1,
    )
    stats = {key: int(value) for key, value in patch["stats"].items() if isinstance(value, int)}
    return patch["expanded"], stats


__all__ = [
    "encode_text_batch_as_patch",
    "encode_text_batch_with_shared_prefix",
    "patch_token_sequences",
    "restore_token_sequences",
]
