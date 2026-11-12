"""Anonymous sparse latent expert pool for learned internal specialization.

Expert slots intentionally have no fixed semantic names. Routing and expert
parameters are learned jointly from task data; usage labels are numeric only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn


class LatentExpertPool(nn.Module):
    """Top-k sparse MLP experts with a router and differentiable load loss."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        expansion: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("hidden_dim", hidden_dim),
            ("num_experts", num_experts),
            ("top_k", top_k),
            ("expansion", expansion),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if top_k > num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)):
            raise ValueError("dropout must be a finite number in [0, 1)")  # noqa: TRY004 - invalid hyperparameters share ValueError
        if not math.isfinite(float(dropout)) or not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be a finite number in [0, 1)")
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        width = hidden_dim * expansion
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, width),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(width, hidden_dim),
            )
            for _ in range(num_experts)
        ])
        self.expert_labels = tuple(range(num_experts))

    def forward(
        self,
        states: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        routing_context: torch.Tensor | None = None,
    ):
        if not isinstance(states, torch.Tensor) or states.ndim != 3:
            raise ValueError("states must be a [batch, sequence, hidden] tensor")
        if states.shape[-1] != self.hidden_dim:
            raise ValueError("states hidden dimension does not match expert pool")
        batch, sequence, width = states.shape
        if valid_mask is None:
            valid_mask = torch.ones(
                (batch, sequence), dtype=torch.bool, device=states.device
            )
        elif (
            not isinstance(valid_mask, torch.Tensor)
            or valid_mask.dtype != torch.bool
            or tuple(valid_mask.shape) != (batch, sequence)
        ):
            raise ValueError("valid_mask must be a bool [batch, sequence] tensor")
        else:
            valid_mask = valid_mask.to(device=states.device)

        if routing_context is not None:
            if (not isinstance(routing_context, torch.Tensor)
                    or tuple(routing_context.shape) != (batch, width)):
                raise ValueError("routing_context must have [batch, hidden] shape")
            if not bool(torch.isfinite(routing_context).all().item()):
                raise ValueError("routing_context must contain only finite values")
            routing_context = routing_context.to(device=states.device, dtype=states.dtype)

        flat = states.reshape(-1, width)
        valid_indices = torch.nonzero(valid_mask.reshape(-1), as_tuple=False).flatten()
        valid_flat = flat.index_select(0, valid_indices)
        valid_count = int(valid_indices.numel())
        routed = torch.zeros_like(flat)
        load_counts = torch.zeros(
            self.num_experts, device=states.device, dtype=torch.float32
        )

        if valid_count == 0:
            zero_loss = states.sum() * 0.0
            stats: dict[str, Any] = {
                "expert_count": self.num_experts,
                "top_k": self.top_k,
                "valid_token_count": 0,
                "load": [0] * self.num_experts,
                "importance": [0.0] * self.num_experts,
                "routing_entropy": 0.0,
                "active_expert_count": 0,
            }
            return routed.reshape(batch, sequence, width), zero_loss, stats

        if routing_context is not None:
            context_flat = (
                routing_context.unsqueeze(1).expand(batch, sequence, width)
                .reshape(-1, width).index_select(0, valid_indices)
            )
            router_input = valid_flat + context_flat
        else:
            router_input = valid_flat
        router_logits = self.router(router_input).float()
        probabilities = torch.softmax(router_logits, dim=-1)
        top_values, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
        top_weights = top_values / top_values.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        valid_routed = torch.zeros_like(valid_flat)
        for expert_index, expert in enumerate(self.experts):
            assignments = top_indices == expert_index
            token_indices, choice_indices = torch.where(assignments)
            if token_indices.numel() == 0:
                continue
            expert_input = valid_flat.index_select(0, token_indices)
            expert_output = expert(expert_input)
            weights = top_weights[token_indices, choice_indices].to(expert_output.dtype)
            valid_routed.index_add_(0, token_indices, expert_output * weights.unsqueeze(-1))
            load_counts[expert_index] = float(token_indices.numel())

        routed.index_copy_(0, valid_indices, valid_routed)
        importance = probabilities.mean(dim=0)
        load_fraction = load_counts / max(1.0, float(valid_count * self.top_k))
        auxiliary_loss = self.num_experts * torch.sum(importance * load_fraction)
        entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1).mean()
        stats = {
            "expert_count": self.num_experts,
            "top_k": self.top_k,
            "valid_token_count": valid_count,
            "load": [int(value) for value in load_counts.detach().cpu().tolist()],
            "importance": [float(value) for value in importance.detach().cpu().tolist()],
            "routing_entropy": float(entropy.detach().cpu().item()),
            "active_expert_count": int((load_counts > 0).sum().item()),
        }
        return routed.reshape(batch, sequence, width), auxiliary_loss.to(dtype=states.dtype), stats


def aggregate_expert_stats(
    batch_stats: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Aggregate expert load/probability statistics across an epoch."""
    if not isinstance(batch_stats, Sequence) or isinstance(batch_stats, (str, bytes)):
        raise TypeError("batch_stats must be a sequence of mappings")
    if not batch_stats:
        return None

    expert_count = None
    top_k = None
    total_tokens = 0
    total_load: list[int] | None = None
    importance_sum: list[float] | None = None
    entropy_sum = 0.0
    batch_count = 0

    for index, stats in enumerate(batch_stats):
        if not isinstance(stats, Mapping):
            raise TypeError(f"batch_stats[{index}] must be a mapping")
        current_experts = stats.get("expert_count")
        current_top_k = stats.get("top_k")
        valid_tokens = stats.get("valid_token_count")
        loads = stats.get("load")
        importance = stats.get("importance")
        entropy = stats.get("routing_entropy")
        if (
            isinstance(current_experts, bool) or not isinstance(current_experts, int)
            or current_experts < 1
            or isinstance(current_top_k, bool) or not isinstance(current_top_k, int)
            or not 1 <= current_top_k <= current_experts
        ):
            raise ValueError(f"batch_stats[{index}] has invalid expert dimensions")
        if expert_count is None:
            expert_count, top_k = current_experts, current_top_k
            total_load = [0] * expert_count
            importance_sum = [0.0] * expert_count
        elif current_experts != expert_count or current_top_k != top_k:
            raise ValueError("expert dimensions must match across batches")
        if isinstance(valid_tokens, bool) or not isinstance(valid_tokens, int) or valid_tokens < 0:
            raise ValueError(f"batch_stats[{index}].valid_token_count must be non-negative")
        if not isinstance(loads, (list, tuple)) or len(loads) != expert_count:
            raise ValueError(f"batch_stats[{index}].load must match expert_count")
        checked_loads = []
        for value in loads:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("expert loads must be non-negative integers")
            checked_loads.append(value)
        if sum(checked_loads) != valid_tokens * current_top_k:
            raise ValueError("expert load sum must equal valid_token_count * top_k")
        if not isinstance(importance, (list, tuple)) or len(importance) != expert_count:
            raise ValueError(f"batch_stats[{index}].importance must match expert_count")
        checked_importance = []
        for value in importance:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError("expert importance must contain finite non-negative values")
            checked_importance.append(float(value))
        if valid_tokens and abs(sum(checked_importance) - 1.0) > 1e-4:
            raise ValueError("non-empty batch expert importance must sum to one")
        if isinstance(entropy, bool) or not isinstance(entropy, (int, float)) or not math.isfinite(float(entropy)) or entropy < 0:
            raise ValueError("routing_entropy must be finite and non-negative")

        batch_count += 1
        total_tokens += valid_tokens
        for expert_index, value in enumerate(checked_loads):
            total_load[expert_index] += value
            importance_sum[expert_index] += checked_importance[expert_index] * valid_tokens
        entropy_sum += float(entropy) * valid_tokens

    assert expert_count is not None and top_k is not None
    assert total_load is not None and importance_sum is not None
    if total_tokens:
        importance_mean = [value / total_tokens for value in importance_sum]
        routing_entropy = entropy_sum / total_tokens
    else:
        importance_mean = [0.0] * expert_count
        routing_entropy = 0.0
    assignment_count = sum(total_load)
    load_fraction = [value / assignment_count for value in total_load] if assignment_count else [0.0] * expert_count
    mean_load = assignment_count / expert_count
    load_imbalance = (
        math.sqrt(sum((value - mean_load) ** 2 for value in total_load) / expert_count) / mean_load
        if mean_load else 0.0
    )
    return {
        "expert_count": expert_count,
        "top_k": top_k,
        "batch_count": batch_count,
        "valid_token_count": total_tokens,
        "assignment_count": assignment_count,
        "load": total_load,
        "load_fraction": load_fraction,
        "importance": importance_mean,
        "routing_entropy": routing_entropy,
        "load_imbalance_cv": load_imbalance,
        "active_expert_count": sum(value > 0 for value in total_load),
    }
