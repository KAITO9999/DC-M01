"""Tokenizer-aware context budgets, phase priors, and model memory estimates.

These are runtime controls and estimates. Token counts are exact only when a
model-compatible tokenizer is supplied. TinyCharGRU uses character IDs, not
BPE/SentencePiece tokens.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from src.ai.native.attention_policy import (
    ATTENTION_KEY_BLOCK_SIZE,
    ATTENTION_QUERY_BLOCK_SIZE,
    ATTENTION_SCORE_ELEMENT_LIMIT,
)


@dataclass(frozen=True)
class ContextBudgetSettings:
    input_tokens: int = 1536
    output_tokens: int = 512
    context_tokens: int = 4096
    intake_leverage: float = 2.0
    output_draft_leverage: float = 2.0
    max_leverage: float = 4.0
    phase_weighting_enabled: bool = True
    phase_smoothing_fraction: float = 0.10

    MIN_TOKEN_LIMIT = 512
    MAX_TOKEN_LIMIT = 2048
    MIN_CONTEXT_LIMIT = 4096
    MAX_CONTEXT_LIMIT = 8192

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
            if not self.MIN_TOKEN_LIMIT <= value <= self.MAX_TOKEN_LIMIT:
                raise ValueError(f"{name} must be between 512 and 2048")
        if (
            isinstance(self.context_tokens, bool)
            or not isinstance(self.context_tokens, int)
            or not self.MIN_CONTEXT_LIMIT <= self.context_tokens <= self.MAX_CONTEXT_LIMIT
        ):
            raise ValueError("context_tokens must be between 4096 and 8192")
        for name in ("intake_leverage", "output_draft_leverage", "max_leverage"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be finite")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 1.0 <= self.intake_leverage <= self.max_leverage <= 4.0:
            raise ValueError("intake leverage must be within [1, max_leverage <= 4]")
        if not 1.0 <= self.output_draft_leverage <= self.max_leverage:
            raise ValueError("output draft leverage must be within [1, max_leverage]")
        if not isinstance(self.phase_weighting_enabled, bool):
            raise ValueError("phase_weighting_enabled must be a boolean")
        if (
            isinstance(self.phase_smoothing_fraction, bool)
            or not isinstance(self.phase_smoothing_fraction, (int, float))
            or not math.isfinite(float(self.phase_smoothing_fraction))
            or not 0.0 <= float(self.phase_smoothing_fraction) <= 0.5
        ):
            raise ValueError("phase_smoothing_fraction must be within [0, 0.5]")
        total = self.input_tokens + self.output_tokens
        ratio = self.context_tokens / total
        if not 2.0 <= ratio <= 4.0:
            raise ValueError("context_tokens / (input_tokens + output_tokens) must be in [2, 4]")

    @property
    def context_display(self) -> str:
        return f"{self.context_tokens // 1024}K"

    @property
    def budget_ratio(self) -> float:
        return self.context_tokens / (self.input_tokens + self.output_tokens)

    @property
    def raw_intake_tokens(self) -> int:
        return min(
            self.context_tokens * 4,
            int(round(self.input_tokens * self.intake_leverage)),
        )

    @property
    def workbench_draft_tokens(self) -> int:
        return min(
            self.context_tokens - self.input_tokens,
            int(round(self.output_tokens * self.output_draft_leverage)),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["context_display"] = self.context_display
        result["budget_ratio"] = self.budget_ratio
        result["raw_intake_tokens"] = self.raw_intake_tokens
        result["workbench_draft_tokens"] = self.workbench_draft_tokens
        return result

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any] | None = None,
        *,
        auto_adjust: bool = True,
    ) -> "ContextBudgetSettings":
        values = dict(values or {})
        defaults = cls()
        input_tokens = values.get("input_tokens", defaults.input_tokens)
        output_tokens = values.get("output_tokens", defaults.output_tokens)
        context_tokens = values.get("context_tokens", defaults.context_tokens)
        intake = values.get("intake_leverage", defaults.intake_leverage)
        output_leverage = values.get(
            "output_draft_leverage", defaults.output_draft_leverage
        )
        max_leverage = values.get("max_leverage", defaults.max_leverage)
        phase_enabled = values.get("phase_weighting_enabled", defaults.phase_weighting_enabled)
        phase_smoothing = values.get(
            "phase_smoothing_fraction", defaults.phase_smoothing_fraction
        )
        for name, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
            ("context_tokens", context_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if not cls.MIN_TOKEN_LIMIT <= input_tokens <= cls.MAX_TOKEN_LIMIT:
            raise ValueError("input_tokens must be between 512 and 2048")
        if not cls.MIN_TOKEN_LIMIT <= output_tokens <= cls.MAX_TOKEN_LIMIT:
            raise ValueError("output_tokens must be between 512 and 2048")
        if not cls.MIN_CONTEXT_LIMIT <= context_tokens <= cls.MAX_CONTEXT_LIMIT:
            raise ValueError("context_tokens must be between 4096 and 8192")
        lower_total = math.ceil(context_tokens / 4)
        upper_total = math.floor(context_tokens / 2)
        total = input_tokens + output_tokens
        if not lower_total <= total <= upper_total:
            if not auto_adjust:
                raise ValueError("context/token ratio must be in [2, 4]")
            if total > upper_total:
                excess = total - upper_total
                reduce_output = min(excess, output_tokens - cls.MIN_TOKEN_LIMIT)
                output_tokens -= reduce_output
                excess -= reduce_output
                input_tokens -= excess
            else:
                deficit = lower_total - total
                add_input = min(deficit, cls.MAX_TOKEN_LIMIT - input_tokens)
                input_tokens += add_input
                deficit -= add_input
                output_tokens += deficit
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            context_tokens=context_tokens,
            intake_leverage=float(intake),
            output_draft_leverage=float(output_leverage),
            max_leverage=float(max_leverage),
            phase_weighting_enabled=phase_enabled,
            phase_smoothing_fraction=float(phase_smoothing),
        )


def count_tokens(
    text: str,
    tokenizer: Any | None,
    *,
    add_special_tokens: bool = True,
) -> dict[str, Any]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if tokenizer is None:
        return {
            "token_count": None,
            "exact": False,
            "tokenizer": None,
            "basis": "tokenizer_unavailable",
            "special_tokens_included": False,
        }
    identity = type(tokenizer).__name__
    encoder = getattr(tokenizer, "encode", None)
    if not callable(encoder):
        return {
            "token_count": None,
            "exact": False,
            "tokenizer": identity,
            "basis": "encode_method_unavailable",
            "special_tokens_included": False,
        }
    special_applied = False
    try:
        encoded = encoder(text, add_special_tokens=add_special_tokens)
        special_applied = add_special_tokens
    except TypeError:
        encoded = encoder(text)
    ids = getattr(encoded, "ids", encoded)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    try:
        amount = len(ids)
    except TypeError:
        return {
            "token_count": None,
            "exact": False,
            "tokenizer": identity,
            "basis": "encoding_length_unavailable",
            "special_tokens_included": False,
        }
    basis = "model_character_ids" if identity == "CharTokenizer" else "tokenizer_input_ids"
    return {
        "token_count": amount,
        "exact": True,
        "tokenizer": identity,
        "basis": basis,
        "special_tokens_included": special_applied,
    }



def validate_prompt_completion_budgets(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    settings: ContextBudgetSettings,
) -> dict[str, Any]:
    """Validate corpus prompt/output limits using the active tokenizer."""
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        raise ValueError("an exact model tokenizer is required for budget validation")
    if not isinstance(settings, ContextBudgetSettings):
        raise TypeError("settings must be ContextBudgetSettings")

    counts = []
    violations = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"row {index} must be a mapping")
        prompt = row.get("prompt")
        completion = row.get("completion")
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError(f"row {index} requires prompt/completion strings")
        prompt_ids = tokenizer.encode(prompt)
        completion_ids = tokenizer.encode(completion)
        input_count = len(prompt_ids) + 1  # separator token
        output_count = len(completion_ids) + 1  # EOS token
        total_count = input_count + len(completion_ids)
        entry = {
            "row": index,
            "input_tokens": input_count,
            "output_tokens": output_count,
            "context_tokens": total_count,
        }
        counts.append(entry)
        if input_count > settings.input_tokens:
            violations.append({**entry, "limit": "input_tokens", "maximum": settings.input_tokens})
        if output_count > settings.output_tokens:
            violations.append({**entry, "limit": "output_tokens", "maximum": settings.output_tokens})
        if total_count > settings.context_tokens:
            violations.append({**entry, "limit": "context_tokens", "maximum": settings.context_tokens})
    return {
        "row_count": len(counts),
        "exact": True,
        "tokenizer": type(tokenizer).__name__,
        "maximum_input_tokens": max((row["input_tokens"] for row in counts), default=0),
        "maximum_output_tokens": max((row["output_tokens"] for row in counts), default=0),
        "maximum_context_tokens": max((row["context_tokens"] for row in counts), default=0),
        "violations": violations,
        "valid": not violations,
    }


def build_context_phase_plan(
    token_count: int,
    *,
    phase_lengths: Sequence[int] | None = None,
    smoothing_fraction: float = 0.10,
) -> dict[str, Any]:
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 5:
        raise ValueError("token_count must be at least five")
    if (
        isinstance(smoothing_fraction, bool)
        or not isinstance(smoothing_fraction, (int, float))
        or not math.isfinite(float(smoothing_fraction))
        or not 0.0 <= float(smoothing_fraction) <= 0.5
    ):
        raise ValueError("smoothing_fraction must be within [0, 0.5]")
    if phase_lengths is None:
        edges = [round(token_count * index / 5) for index in range(6)]
        lengths = [edges[index + 1] - edges[index] for index in range(5)]
    else:
        if len(phase_lengths) != 5:
            raise ValueError("exactly five phase lengths are required")
        lengths = list(phase_lengths)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in lengths):
            raise ValueError("phase lengths must be positive integers")
        if sum(lengths) != token_count:
            raise ValueError("phase lengths sum must equal token_count")

    priorities = (1, 1, 1, 3, 2)
    phase_weights = {1: 1.20, 2: 0.90, 3: 0.65}
    values: list[float] = []
    phase_ids: list[int] = []
    spans = []
    cursor = 0
    for phase, length in enumerate(lengths, 1):
        start, end = cursor, cursor + length
        spans.append({
            "phase": phase,
            "priority": priorities[phase - 1],
            "start": start,
            "end": end,
            "length": length,
            "base_weight": phase_weights[priorities[phase - 1]],
        })
        values.extend([phase_weights[priorities[phase - 1]]] * length)
        phase_ids.extend([phase] * length)
        cursor = end

    # Smooth transitions around phase boundaries using smoothstep interpolation.
    if smoothing_fraction > 0:
        for boundary in [item["end"] for item in spans[:-1]]:
            left_length = spans[phase_ids[boundary - 1] - 1]["length"]
            right_length = spans[phase_ids[boundary] - 1]["length"]
            radius = max(0.5, min(left_length, right_length) * smoothing_fraction)
            lo = max(0, int(math.floor(boundary - radius)))
            hi = min(token_count, int(math.ceil(boundary + radius)))
            left_value = values[boundary - 1]
            right_value = values[boundary]
            for index in range(lo, hi):
                position = index + 0.5
                progress = min(1.0, max(0.0, (position - (boundary - radius)) / (2 * radius)))
                smooth = progress * progress * (3.0 - 2.0 * progress)
                values[index] = left_value + (right_value - left_value) * smooth

    return {
        "token_count": token_count,
        "spans": spans,
        "phase_ids": phase_ids,
        "priorities": priorities,
        "weights": values,
        "priority_meanings": {
            1: "highest", 2: "medium", 3: "lowest",
        },
        "smoothing_fraction": float(smoothing_fraction),
    }


def estimate_memory_usage(
    model: Any,
    *,
    context_tokens: int,
    batch_size: int = 1,
    total_memory_bytes: int | None = None,
) -> dict[str, Any]:
    if isinstance(context_tokens, bool) or not isinstance(context_tokens, int) or context_tokens < 1:
        raise ValueError("context_tokens must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    parameters = list(model.parameters()) if callable(getattr(model, "parameters", None)) else []
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    if hasattr(model, "gru") and hasattr(model, "embedding"):
        hidden = int(model.gru.hidden_size)
        layers = int(model.gru.num_layers)
        embedding = int(model.embedding.embedding_dim)
        element_bytes = max(
            (parameter.element_size() for parameter in parameters),
            default=4,
        )
        heads = min(4, hidden)
        while hidden % heads:
            heads -= 1
        activation_bytes = batch_size * context_tokens * (hidden + embedding) * element_bytes
        recurrent_bytes = batch_size * layers * hidden * element_bytes
        attention_enabled = bool(getattr(model, "attention_io_mode", False))
        score_elements = batch_size * heads * context_tokens * context_tokens
        dense_score_bytes = score_elements * element_bytes if attention_enabled else 0
        attention_blockwise = (
            attention_enabled and score_elements > ATTENTION_SCORE_ELEMENT_LIMIT
        )
        if attention_blockwise:
            query_tile = min(context_tokens, ATTENTION_QUERY_BLOCK_SIZE)
            key_tile = min(context_tokens, ATTENTION_KEY_BLOCK_SIZE)
            score_tile_bytes = batch_size * heads * query_tile * key_tile * element_bytes
            causal_mask_bytes = query_tile * key_tile
            attention_workspace_bytes = 2 * score_tile_bytes + causal_mask_bytes
        elif attention_enabled:
            # Dense CPU path keeps score and softmax probability matrices live;
            # the causal boolean mask is another bounded Q×K allocation.
            causal_mask_bytes = context_tokens * context_tokens
            score_tile_bytes = dense_score_bytes
            attention_workspace_bytes = 2 * dense_score_bytes + causal_mask_bytes
        else:
            causal_mask_bytes = 0
            score_tile_bytes = 0
            attention_workspace_bytes = 0
        family = "TinyCharGRU"
        basis = "model_structure_estimate"
        working_bytes = activation_bytes + recurrent_bytes + attention_workspace_bytes
        details = {
            "activation_bytes": activation_bytes,
            "recurrent_state_bytes": recurrent_bytes,
            "attention_matrix_bytes": dense_score_bytes,
            "attention_score_workspace_bytes": attention_workspace_bytes,
            "attention_score_tile_bytes": score_tile_bytes,
            "attention_dense_score_bytes_theoretical": dense_score_bytes,
            "attention_causal_mask_bytes_estimate": causal_mask_bytes,
            "attention_blockwise": attention_blockwise,
        }
    else:
        config = getattr(model, "config", None)
        if config is None:
            return {
                "model_family": type(model).__name__,
                "model_parameter_bytes": parameter_bytes,
                "estimated_working_set_bytes": None,
                "estimated_memory_percent": None,
                "basis": "insufficient_architecture_metadata",
                "details": {},
            }
        layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        kv_heads = int(
            getattr(config, "num_key_value_heads", None)
            or getattr(config, "num_attention_heads", 0)
            or 0
        )
        heads = int(getattr(config, "num_attention_heads", 0) or kv_heads)
        hidden = int(getattr(config, "hidden_size", 0) or 0)
        if not all(value > 0 for value in (layers, kv_heads, heads, hidden)):
            return {
                "model_family": type(model).__name__,
                "model_parameter_bytes": parameter_bytes,
                "estimated_working_set_bytes": None,
                "estimated_memory_percent": None,
                "basis": "insufficient_architecture_metadata",
                "details": {},
            }
        head_dim = int(getattr(config, "head_dim", hidden // heads))
        element_bytes = max(
            (parameter.element_size() for parameter in parameters),
            default=2,
        )
        kv_bytes = 2 * layers * kv_heads * head_dim * context_tokens * batch_size * element_bytes
        working_bytes = kv_bytes
        family = "Transformer"
        basis = "kv_cache_formula_estimate"
        details = {"kv_cache_bytes": kv_bytes, "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim}
    total_working = parameter_bytes + working_bytes
    percent = (
        total_working / total_memory_bytes * 100.0
        if total_memory_bytes is not None and total_memory_bytes > 0 else None
    )
    return {
        "model_family": family,
        "model_parameter_bytes": parameter_bytes,
        "estimated_working_set_bytes": total_working,
        "estimated_memory_percent": percent,
        "basis": basis,
        "details": details,
    }
