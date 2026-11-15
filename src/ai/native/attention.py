"""Memory-bounded exact attention kernels for the native research model.

The blockwise path uses online softmax normalization (FlashAttention-style):
it never materializes the complete query-by-key score matrix. Batch and head
axes stay flattened into batched tensor operations so the active PyTorch backend
can parallelize them. Training recomputes each query tile during backward to
avoid retaining every score tile in the autograd graph.
"""
from __future__ import annotations

import math

import torch


def _validate_attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_log_weights: torch.Tensor | None,
    causal: bool,
    query_block_size: int,
    key_block_size: int,
) -> None:
    if not all(isinstance(item, torch.Tensor) and item.ndim == 4 for item in (query, key, value)):
        raise ValueError("query, key, and value must be rank-4 [batch, heads, sequence, width] tensors")
    if query.shape[:2] != key.shape[:2] or key.shape[:2] != value.shape[:2]:
        raise ValueError("query, key, and value batch/head dimensions must match")
    if query.shape[-1] != key.shape[-1] or key.shape[-2] != value.shape[-2]:
        raise ValueError("attention key/query widths and key/value sequence lengths must match")
    if query.device != key.device or key.device != value.device:
        raise ValueError("query, key, and value must be on the same device")
    if query.dtype != key.dtype or key.dtype != value.dtype:
        raise ValueError("query, key, and value must share a dtype")
    if not query.is_floating_point():
        raise ValueError("query, key, and value must use a floating-point dtype")
    if query.shape[0] < 1 or query.shape[1] < 1 or query.shape[2] < 1 or key.shape[2] < 1:
        raise ValueError("attention batch, head, and sequence dimensions must be non-empty")
    if causal and query.shape[-2] != key.shape[-2]:
        raise ValueError("causal attention requires aligned query/key sequences")
    for name, size in (("query_block_size", query_block_size), ("key_block_size", key_block_size)):
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f"{name} must be a positive integer")
    if key_log_weights is not None:
        if not isinstance(key_log_weights, torch.Tensor) or tuple(key_log_weights.shape) != (query.shape[0], key.shape[-2]):
            raise ValueError("key_log_weights must have [batch, key_sequence] shape")
        if key_log_weights.device != query.device:
            raise ValueError("key_log_weights must be on the query device")
        if not key_log_weights.is_floating_point():
            raise ValueError("key_log_weights must use a floating-point dtype")


def dense_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    key_log_weights: torch.Tensor | None = None,
    causal: bool = False,
    prefer_fused: bool = True,
) -> torch.Tensor:
    """Dense short-sequence attention, optionally preferring PyTorch fused SDPA."""
    _validate_attention_inputs(
        query, key, value, key_log_weights, causal, 1, 1,
    )
    attn_mask = None
    is_causal = causal
    if key_log_weights is not None:
        attn_mask = key_log_weights.to(dtype=query.dtype)[:, None, None, :]
        if causal:
            causal_bias = torch.zeros(
                (query.shape[-2], key.shape[-2]),
                dtype=query.dtype, device=query.device,
            )
            causal_bias = causal_bias.masked_fill(
                torch.triu(
                    torch.ones(
                        query.shape[-2], key.shape[-2],
                        dtype=torch.bool, device=query.device,
                    ),
                    diagonal=1,
                ),
                float("-inf"),
            )
            attn_mask = attn_mask + causal_bias[None, None, :, :]
            is_causal = False

    if not isinstance(prefer_fused, bool):
        raise TypeError("prefer_fused must be a boolean")
    fused = getattr(torch.nn.functional, "scaled_dot_product_attention", None)
    if prefer_fused and callable(fused):
        return fused(
            query, key, value, attn_mask=attn_mask,
            dropout_p=0.0, is_causal=is_causal,
        )

    scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(query.shape[-1])
    if key_log_weights is not None:
        scores = scores + key_log_weights.to(dtype=scores.dtype)[:, None, None, :]
    if causal:
        mask = torch.triu(
            torch.ones(
                query.shape[-2], key.shape[-2],
                dtype=torch.bool, device=query.device,
            ),
            diagonal=1,
        )
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), value)


def _online_attention_query_block(
    query_block: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_log_weights: torch.Tensor | None,
    *,
    query_start: int,
    causal: bool,
    key_block_size: int,
) -> torch.Tensor:
    batch, heads, query_length, _ = query_block.shape
    key_length = key.shape[-2]
    value_width = value.shape[-1]
    original_dtype = query_block.dtype
    compute_dtype = (
        torch.float32 if original_dtype in (torch.float16, torch.bfloat16) else original_dtype
    )
    q = query_block.to(dtype=compute_dtype)
    scale = 1.0 / math.sqrt(query_block.shape[-1])
    running_max = torch.full(
        (batch, heads, query_length, 1), -torch.inf,
        dtype=compute_dtype, device=query_block.device,
    )
    running_sum = torch.zeros_like(running_max)
    running_value = torch.zeros(
        (batch, heads, query_length, value_width),
        dtype=compute_dtype, device=query_block.device,
    )
    query_positions = (
        torch.arange(query_start, query_start + query_length, device=query_block.device)
        if causal else None
    )

    for key_start in range(0, key_length, key_block_size):
        key_end = min(key_start + key_block_size, key_length)
        # Cast only the active K/V tile. Casting the full sequence here would
        # silently reintroduce O(B*H*K*D) FP32 copies for half/bfloat16 inputs.
        key_block = key[:, :, key_start:key_end, :].to(dtype=compute_dtype)
        value_block = value[:, :, key_start:key_end, :].to(dtype=compute_dtype)
        scores = torch.matmul(q, key_block.transpose(-1, -2)) * scale
        if key_log_weights is not None:
            log_weight_block = key_log_weights[:, key_start:key_end].to(dtype=compute_dtype)
            scores = scores + log_weight_block[:, None, None, :]
        if causal:
            key_positions = torch.arange(key_start, key_end, device=query_block.device)
            allowed = key_positions[None, :] <= query_positions[:, None]
            scores = scores.masked_fill(~allowed[None, None, :, :], -torch.inf)

        block_max = scores.amax(dim=-1, keepdim=True)
        next_max = torch.maximum(running_max, block_max)
        safe_max = torch.where(torch.isfinite(next_max), next_max, torch.zeros_like(next_max))
        old_scale = torch.where(
            torch.isfinite(running_max), torch.exp(running_max - safe_max),
            torch.zeros_like(running_max),
        )
        probabilities = torch.exp(scores - safe_max)
        running_sum = running_sum * old_scale + probabilities.sum(dim=-1, keepdim=True)
        running_value = (
            running_value * old_scale + torch.matmul(probabilities, value_block)
        )
        running_max = next_max

    output = running_value / running_sum.clamp_min(torch.finfo(compute_dtype).tiny)
    return output.to(dtype=original_dtype)


def blockwise_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    key_log_weights: torch.Tensor | None = None,
    causal: bool = False,
    query_block_size: int = 128,
    key_block_size: int = 512,
) -> torch.Tensor:
    """Exact scaled dot-product attention with bounded score-tile storage.

    Inputs use [batch, heads, sequence, width]. The operation is differentiable.
    When gradients are enabled, each query tile is activation-checkpointed so
    backward recomputes score tiles rather than retaining their full sequence
    of intermediates.
    """
    _validate_attention_inputs(
        query, key, value, key_log_weights, causal, query_block_size, key_block_size,
    )
    from torch.utils.checkpoint import checkpoint

    outputs: list[torch.Tensor] = []
    for query_start in range(0, query.shape[-2], query_block_size):
        query_end = min(query_start + query_block_size, query.shape[-2])
        query_block = query[:, :, query_start:query_end, :]
        if torch.is_grad_enabled() and (
            query_block.requires_grad or key.requires_grad or value.requires_grad
            or (key_log_weights is not None and key_log_weights.requires_grad)
        ):
            block_output = checkpoint(
                lambda q, k, v, w, start=query_start: _online_attention_query_block(
                    q, k, v, w, query_start=start, causal=causal,
                    key_block_size=key_block_size,
                ),
                query_block, key, value, key_log_weights,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            block_output = _online_attention_query_block(
                query_block, key, value, key_log_weights,
                query_start=query_start, causal=causal,
                key_block_size=key_block_size,
            )
        outputs.append(block_output)
    return torch.cat(outputs, dim=-2)


__all__ = [
    "blockwise_scaled_dot_product_attention",
    "dense_scaled_dot_product_attention",
]
