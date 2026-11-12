"""Numerically explicit Qwen3.5 state primitives.

These are CPU reference operations, not a complete Qwen3.5 model executor.
Projection, model-specific head mapping, attention score computation, MLP,
model-layer scheduling, and model tensor loading remain separate.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def zero_recurrent_state(
    num_heads: int,
    key_dim: int,
    value_dim: int,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Create S[head, key_dim, value_dim] initialized to zero."""
    if any(not isinstance(value, (int, np.integer)) or value <= 0
           for value in (num_heads, key_dim, value_dim)):
        raise ValueError("num_heads, key_dim and value_dim must be positive integers")
    return np.zeros((num_heads, key_dim, value_dim), dtype=dtype)


def _head_matrix(value: Any, name: str) -> tuple[np.ndarray, bool]:
    array = np.asarray(value, dtype=np.float32)
    was_vector = array.ndim == 1
    if was_vector:
        array = array[None, :]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must have shape [dim] or [heads, dim]")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array, was_vector


def _per_head(value: Any, heads: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = np.full((heads,), array.item(), dtype=np.float32)
    elif array.ndim == 2 and array.shape == (heads, 1):
        array = array[:, 0]
    if array.shape != (heads,):
        raise ValueError(f"{name} must be scalar or have shape [{heads}]")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def gated_delta_step(
    query: Any,
    key: Any,
    value: Any,
    log_decay: Any,
    beta: Any,
    state: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one token of the Gated Delta Rule and return (output, new_state).

    State layout is [heads, key_dim, value_dim]. `log_decay` is g (the
    already-computed log decay), and `beta` is the sigmoid update gate.
    Q/K must be pre-normalized by the caller; the query readout is scaled by
    sqrt(key_dim). The caller's state is never mutated.
    """
    q, q_was_vector = _head_matrix(query, "query")
    k, k_was_vector = _head_matrix(key, "key")
    v, v_was_vector = _head_matrix(value, "value")
    if q.shape != k.shape:
        raise ValueError("query and key must have matching [heads, key_dim] shapes")
    if q.shape[0] != v.shape[0]:
        raise ValueError("query/key and value head counts must match")
    if q_was_vector != k_was_vector or q_was_vector != v_was_vector:
        raise ValueError("query, key and value must use the same vector/head form")

    recurrent = np.asarray(state, dtype=np.float32)
    expected_shape = (q.shape[0], q.shape[1], v.shape[1])
    if recurrent.shape != expected_shape:
        raise ValueError(f"state must have shape {expected_shape}")
    if not np.isfinite(recurrent).all():
        raise ValueError("state must contain only finite values")

    decay = _per_head(log_decay, q.shape[0], "log_decay")
    mix = _per_head(beta, q.shape[0], "beta")
    if np.any((mix < 0.0) | (mix > 1.0)):
        raise ValueError("beta must be in the inclusive range [0, 1]")

    # S <- exp(g) S; delta <- beta (v - S^T k); S <- S + k delta^T
    updated = recurrent.copy()
    updated *= np.exp(decay)[:, None, None]
    predicted_value = np.sum(updated * k[:, :, None], axis=1)
    delta = (v - predicted_value) * mix[:, None]
    updated += k[:, :, None] * delta[:, None, :]

    output = np.sum(updated * q[:, :, None], axis=1) / np.sqrt(np.float32(q.shape[1]))
    if not np.isfinite(output).all() or not np.isfinite(updated).all():
        raise FloatingPointError("Gated DeltaNet state update produced non-finite values")
    if q_was_vector:
        return output[0], updated
    return output, updated


def causal_conv1d_step(
    current: Any,
    kernel_weights: Any,
    history: Any,
    bias: Any = None,
    *,
    activation: str = "silu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run one depthwise causal-convolution step and return output/new history.

    `current` has shape [channels], weights [channels, kernel_width], and
    history [channels, kernel_width-1] ordered oldest-to-newest. The history
    is not mutated. Qwen3.5's causal-conv activation is SiLU.
    """
    x = np.asarray(current, dtype=np.float32)
    weights = np.asarray(kernel_weights, dtype=np.float32)
    past = np.asarray(history, dtype=np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("current must have shape [channels]")
    if weights.ndim != 2 or weights.shape[0] != x.size or weights.shape[1] == 0:
        raise ValueError("kernel_weights must have shape [channels, kernel_width]")
    if past.shape != (x.size, weights.shape[1] - 1):
        raise ValueError("history shape must be [channels, kernel_width-1]")
    if not all(np.isfinite(array).all() for array in (x, weights, past)):
        raise ValueError("current, weights and history must be finite")

    if bias is None:
        bias_array = np.zeros((x.size,), dtype=np.float32)
    else:
        bias_array = np.asarray(bias, dtype=np.float32)
        if bias_array.shape != (x.size,) or not np.isfinite(bias_array).all():
            raise ValueError("bias must be finite and have shape [channels]")

    window = np.concatenate((past, x[:, None]), axis=1)
    preactivation = np.sum(window * weights, axis=1) + bias_array
    if activation == "silu":
        output = preactivation / (1.0 + np.exp(-preactivation))
    elif activation == "linear":
        output = preactivation
    elif activation == "relu":
        output = np.maximum(preactivation, 0.0)
    else:
        raise ValueError("activation must be one of: silu, linear, relu")

    if weights.shape[1] == 1:
        next_history = np.empty((x.size, 0), dtype=np.float32)
    else:
        next_history = np.concatenate((past[:, 1:], x[:, None]), axis=1)
    return output.astype(np.float32, copy=False), next_history


def append_attention_kv_state(
    key_state: Any,
    value_state: Any,
    new_key: Any,
    new_value: Any,
    *,
    max_seq_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Append current key/value tensors to a full-attention cache.

    All arrays use [..., sequence, heads, head_dim]. Key and value head
    dimensions may differ, but batch dimensions, sequence lengths, and head
    counts must agree. Returns new arrays and leaves input arrays unchanged.
    """
    old_k = np.asarray(key_state, dtype=np.float32)
    old_v = np.asarray(value_state, dtype=np.float32)
    add_k = np.asarray(new_key, dtype=np.float32)
    add_v = np.asarray(new_value, dtype=np.float32)
    arrays = (old_k, old_v, add_k, add_v)
    if any(array.ndim < 3 for array in arrays):
        raise ValueError("KV state arrays must have [..., sequence, heads, head_dim] rank >= 3")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("KV state arrays must contain only finite values")
    if old_k.shape[:-3] != old_v.shape[:-3] or add_k.shape[:-3] != add_v.shape[:-3]:
        raise ValueError("key/value batch dimensions must match")
    if old_k.shape[-2] != old_v.shape[-2] or add_k.shape[-2] != add_v.shape[-2]:
        raise ValueError("key/value head counts must match")
    if old_k.shape[:-3] != add_k.shape[:-3] or old_v.shape[:-3] != add_v.shape[:-3]:
        raise ValueError("existing and new KV batch/sequence/head layouts must match")
    if old_k.shape[-1] != add_k.shape[-1] or old_v.shape[-1] != add_v.shape[-1]:
        raise ValueError("existing and new key/value head dimensions must match")
    if old_k.shape[-3] != old_v.shape[-3] or add_k.shape[-3] != add_v.shape[-3]:
        raise ValueError("key/value sequence lengths must match")
    if add_k.shape[-3] == 0:
        raise ValueError("new KV sequence must not be empty")
    if max_seq_len is not None and (
        not isinstance(max_seq_len, (int, np.integer)) or max_seq_len <= 0
    ):
        raise ValueError("max_seq_len must be a positive integer or None")

    keys = np.concatenate((old_k, add_k), axis=-3)
    values = np.concatenate((old_v, add_v), axis=-3)
    if max_seq_len is not None:
        keys = keys[..., -max_seq_len:, :, :]
        values = values[..., -max_seq_len:, :, :]
    return keys, values
