"""MicroNAS-inspired, measured-budget width selection for the native GRU.

This is a bounded pre-training architecture search, not a live GRU resize.
Latency is measured on the selected execution device; peak memory is
conservatively estimated analytically for CPU and measured when CUDA is used.
"""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def estimate_gru_training_memory_bytes(
    *, vocab_size: int, embedding_dim: int, hidden_dim: int,
    batch_size: int, sequence_length: int, parameter_bytes: int = 4,
    safety_factor: float = 1.35,
) -> int:
    """Estimate GRU + embedding/output + gradients/Adam + saved activations.

    The estimate intentionally overcounts recurrent activations. It does not
    include optional MoE/vision modules, allocator fragmentation, or unrelated
    process memory; callers must reserve those separately.
    """
    vocab_size = _positive_int(vocab_size, "vocab_size")
    embedding_dim = _positive_int(embedding_dim, "embedding_dim")
    hidden_dim = _positive_int(hidden_dim, "hidden_dim")
    batch_size = _positive_int(batch_size, "batch_size")
    sequence_length = _positive_int(sequence_length, "sequence_length")
    parameter_bytes = _positive_int(parameter_bytes, "parameter_bytes")
    safety_factor = _positive_float(safety_factor, "safety_factor")

    # PyTorch's one-layer, unidirectional GRU has two bias vectors per gate.
    parameters = (
        vocab_size * embedding_dim
        + 3 * hidden_dim * embedding_dim
        + 3 * hidden_dim * hidden_dim
        + 6 * hidden_dim
        + hidden_dim * vocab_size + vocab_size
    )
    # fp32 weights + gradients + Adam first/second moments.
    persistent_bytes = parameters * parameter_bytes * 4
    # GRU gate/state buffers, embeddings, logits and loss/backward intermediates.
    activation_elements = batch_size * sequence_length * (
        8 * hidden_dim + 2 * embedding_dim + vocab_size
    )
    activation_bytes = activation_elements * parameter_bytes
    return math.ceil((persistent_bytes + activation_bytes) * safety_factor)


def select_width_candidate(
    observations: Iterable[Mapping[str, Any]], *,
    max_latency_ms: float, max_memory_bytes: int,
) -> dict[str, Any]:
    """Choose the widest *measured* candidate that satisfies both hard limits."""
    latency_limit = _positive_float(max_latency_ms, "max_latency_ms")
    memory_limit = _positive_int(max_memory_bytes, "max_memory_bytes")
    rows: list[dict[str, float | int]] = []
    seen: set[int] = set()
    for index, observation in enumerate(observations):
        if not isinstance(observation, Mapping):
            raise TypeError("each width observation must be a mapping")
        width = _positive_int(observation.get("hidden_dim"), f"observations[{index}].hidden_dim")
        if width in seen:
            raise ValueError("duplicate hidden_dim candidate")
        seen.add(width)
        latency = _positive_float(observation.get("latency_ms"), f"observations[{index}].latency_ms")
        memory = _positive_int(observation.get("peak_memory_bytes"), f"observations[{index}].peak_memory_bytes")
        rows.append({"hidden_dim": width, "latency_ms": latency, "peak_memory_bytes": memory})
    if not rows:
        raise ValueError("at least one measured width candidate is required")
    feasible = [
        row for row in rows
        if row["latency_ms"] <= latency_limit and row["peak_memory_bytes"] <= memory_limit
    ]
    if not feasible:
        raise ValueError("no measured width candidate satisfies both hard resource budgets")
    selected = max(feasible, key=lambda row: int(row["hidden_dim"]))
    rejected = sorted(
        int(row["hidden_dim"]) for row in rows
        if row not in feasible
    )
    return {
        "selected_hidden_dim": int(selected["hidden_dim"]),
        "selected_latency_ms": float(selected["latency_ms"]),
        "selected_peak_memory_bytes": int(selected["peak_memory_bytes"]),
        "max_latency_ms": latency_limit,
        "max_memory_bytes": memory_limit,
        "measured_candidates": sorted(rows, key=lambda row: int(row["hidden_dim"])),
        "rejected_candidates": rejected,
        "selection_basis": "largest_measured_width_within_hard_budget",
        "latency_source": "on_device_train_step_p50",
        "memory_source": "cuda_peak_or_conservative_analytic_estimate",
        "quality_gate": "must_be_evaluated_after_training_before_checkpoint_promotion",
    }


def benchmark_gru_width_candidates(
    *, model_factory: Callable[[int], Any], widths: Iterable[int],
    inputs: Any, targets: Any, mask: Any,
    vocab_size: int, embedding_dim: int, batch_size: int,
    max_latency_ms: float, max_memory_bytes: int,
    repeats: int = 3, warmup_steps: int = 1,
) -> dict[str, Any]:
    """Benchmark bounded GRU candidates using real forward/backward/Adam steps."""
    import torch
    import torch.nn.functional as F

    repeat_count = _positive_int(repeats, "repeats")
    warmups = _positive_int(warmup_steps, "warmup_steps") if warmup_steps else 0
    candidate_widths = [_positive_int(width, "width") for width in widths]
    if not candidate_widths or len(candidate_widths) > 12:
        raise ValueError("widths must contain between 1 and 12 candidates")
    if len(set(candidate_widths)) != len(candidate_widths):
        raise ValueError("width candidates must be unique")
    if inputs.ndim != 2 or targets.shape != inputs.shape or mask.shape != targets.shape:
        raise ValueError("inputs, targets and mask must be matching rank-2 tensors")
    if not bool(mask.any().item()):
        raise ValueError("calibration batch must contain at least one target token")
    sequence_length = int(inputs.shape[1])
    actual_batch_size = int(inputs.shape[0])
    if actual_batch_size != _positive_int(batch_size, "batch_size"):
        raise ValueError("batch_size must match the calibration input batch")
    latency_limit = _positive_float(max_latency_ms, "max_latency_ms")
    memory_limit = _positive_int(max_memory_bytes, "max_memory_bytes")
    observations: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    device = inputs.device

    for width in sorted(candidate_widths):
        estimated_memory = estimate_gru_training_memory_bytes(
            vocab_size=vocab_size, embedding_dim=embedding_dim,
            hidden_dim=width, batch_size=batch_size,
            sequence_length=sequence_length,
        )
        # Do not instantiate a candidate whose conservative estimate already
        # exceeds the hard memory budget.
        if estimated_memory > memory_limit:
            skipped.append({"hidden_dim": width, "reason": "estimated_memory_over_budget",
                            "estimated_peak_memory_bytes": estimated_memory})
            continue
        model = model_factory(width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        timings: list[float] = []
        try:
            for step in range(warmups + repeat_count):
                start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = F.cross_entropy(logits[mask], targets[mask])
                loss.backward()
                optimizer.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                if step >= warmups:
                    timings.append(elapsed_ms)
            measured_memory = (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda" else estimated_memory
            )
            if measured_memory > memory_limit:
                skipped.append({"hidden_dim": width, "reason": "measured_memory_over_budget",
                                "estimated_peak_memory_bytes": estimated_memory,
                                "peak_memory_bytes": measured_memory})
                continue
            observations.append({
                "hidden_dim": width,
                "latency_ms": float(statistics.median(timings)),
                "latency_samples_ms": timings,
                "peak_memory_bytes": measured_memory,
                "estimated_peak_memory_bytes": estimated_memory,
            })
        finally:
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()

    selection = select_width_candidate(
        observations, max_latency_ms=latency_limit, max_memory_bytes=memory_limit,
    )
    selection["skipped_candidates"] = skipped
    selection["benchmark_device"] = str(device)
    selection["repeats"] = repeat_count
    selection["warmup_steps"] = warmups
    return selection


__all__ = [
    "benchmark_gru_width_candidates", "estimate_gru_training_memory_bytes",
    "select_width_candidate",
]
