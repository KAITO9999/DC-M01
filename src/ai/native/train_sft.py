"""Train DC-M01 with completion-only SFT and exact-success elite selection."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import uuid
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.latent_experts import aggregate_expert_stats
from src.ai.native.model import (
    EOS_ID,
    PAD_ID,
    SEP_ID,
    ByteTokenizer,
    CharTokenizer,
    HybridByteTokenizer,
    TinyCharGRU,
)
from src.elite_snapshots import EliteSnapshotPool
from src.foundations.evaluation.external_feedback import ExternalFeedbackStore
from src.foundations.evaluation.model_evaluator import evaluate_model_candidate
from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy
from src.foundations.execution.training_load_policy import (
    TrainingSafetyStop,
    apply_training_load_policy,
    resource_guard,
    restore_process_thread_affinity,
    set_process_thread_affinity,
)
from src.foundations.learning.evidence_weighting import (
    SourceReliabilityLedger,
    estimate_fast_evidence_weights,
    evidence_rows_for_training_sample,
)
from src.foundations.runtime.context_budget import (
    ContextBudgetSettings,
    build_context_phase_plan,
    estimate_memory_usage,
    validate_prompt_completion_budgets,
)
from src.qat import ChunkedQATController, pack_model_state_dict, quantized_model_copy
from src.reward_control import (
    RewardCurveController,
    RewardReserve,
    conservative_update_decision,
)
from src.rl_finetune import compute_repeated_wrong_counts, reinforce_step


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: each row must be a JSON object")  # noqa: TRY004 -- preserve established ValueError validation API.
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
            raise ValueError(f"{path}:{line_number}: each row needs string prompt and completion")  # noqa: TRY004 -- preserve established ValueError validation API.
        if not row["prompt"] or not row["completion"]:
            raise ValueError(f"{path}:{line_number}: prompt/completion cannot be empty")
        if "progress_potential" in row:
            potential = row["progress_potential"]
            if (isinstance(potential, bool) or not isinstance(potential, (int, float))
                    or not math.isfinite(float(potential)) or not 0.0 <= float(potential) <= 1.0):
                raise ValueError(f"{path}:{line_number}: progress_potential must be finite and in [0, 1]")
        if "progress_key" in row and (
            not isinstance(row["progress_key"], str) or not row["progress_key"] or len(row["progress_key"]) > 256
        ):
            raise ValueError(f"{path}:{line_number}: progress_key must be a non-empty string of at most 256 characters")
        if "progress_potential" in row and "progress_key" not in row:
            raise ValueError(f"{path}:{line_number}: progress_potential requires an explicit progress_key")
        # Keep source/license/task metadata for audit and future LLM data adapters.
        rows.append(dict(row))
    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    return rows



def validate_dataset_manifest(
    manifest_path: str | Path,
    train_path: str | Path,
    valid_path: str | Path,
) -> dict[str, Any]:
    """Verify configured train/validation artifacts against a supported manifest."""
    manifest_file = Path(manifest_path).expanduser()
    train_file = Path(train_path).expanduser()
    valid_file = Path(valid_path).expanduser()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {manifest_file}")
    manifest_bytes = manifest_file.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid dataset manifest JSON: {manifest_file}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("dataset manifest must contain a JSON object")  # noqa: TRY004 -- preserve the established manifest-validation API.

    hashes = manifest.get("sha256", manifest.get("split_sha256"))
    if not isinstance(hashes, dict):
        hashes = {}
    actual_rows: dict[str, int] = {}
    actual_hashes: dict[str, str] = {}
    expected_counts: dict[str, int] = {}
    for split, path in (("train", train_file), ("valid", valid_file)):
        if not path.is_file():
            raise FileNotFoundError(f"dataset {split} split not found: {path}")
        payload = path.read_bytes()
        actual_hashes[split] = hashlib.sha256(payload).hexdigest()
        actual_rows[split] = sum(1 for line in payload.splitlines() if line.strip())
        expected_hash = hashes.get(f"{split}.jsonl", hashes.get(split))
        if expected_hash is not None:
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise ValueError(f"dataset manifest {split} hash must be a SHA-256 hex string")
            if actual_hashes[split] != expected_hash.lower():
                raise ValueError(f"dataset manifest {split} split hash mismatch")

        split_info = manifest.get(split)
        count = split_info.get("rows") if isinstance(split_info, dict) else None
        if count is None and isinstance(manifest.get("counts"), dict):
            count = manifest["counts"].get(split)
        if count is None:
            count = manifest.get(f"derived_{split}_rows")
        if count is not None:
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"dataset manifest {split} row count must be a non-negative integer")
            expected_counts[split] = count
            if actual_rows[split] != count:
                raise ValueError(f"dataset manifest {split} split row count mismatch")

    hash_count = sum(1 for split in ("train", "valid")
                     if hashes.get(f"{split}.jsonl", hashes.get(split)) is not None)
    count_count = len(expected_counts)
    if hash_count == 2 and count_count == 2:
        status = "verified"
    elif hash_count == 2:
        status = "hashes_verified"
    elif hash_count == 0 and count_count == 2:
        status = "counts_only"
    elif hash_count == 0:
        status = "hashes_unavailable"
    else:
        status = "partial_hashes"
    return {
        "status": status,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "train_rows": actual_rows["train"],
        "valid_rows": actual_rows["valid"],
        "train_sha256": actual_hashes["train"],
        "valid_sha256": actual_hashes["valid"],
        "hashes_checked": hash_count,
        "counts_checked": count_count,
    }


def _dataset_fingerprint(
    train_rows: list[dict[str, Any]],
    valid_rows: list[dict[str, Any]],
) -> str:
    payload = json.dumps(
        {"train": train_rows, "valid": valid_rows},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

def _progress_key(row: dict[str, Any]) -> str:
    explicit = row.get("progress_key")
    if not isinstance(explicit, str) or not explicit or len(explicit) > 256:
        raise ValueError("a bounded explicit progress_key is required for progress_potential")
    return explicit


def build_progress_rewards(
    rows: list[dict[str, Any]],
    controller: RewardCurveController,
    reward_config: dict[str, Any],
    *,
    verified_signals: list[dict[str, Any] | None] | None = None,
) -> list[float]:
    """Convert independently verified environment signals into non-negative progress deltas.

    Dataset fields remain available as provenance metadata, but never authorize
    reward by themselves. The trusted evaluator/tool must pass aligned signals.
    """
    if verified_signals is None:
        return [0.0] * len(rows)
    if len(verified_signals) != len(rows):
        raise ValueError("verified_signals must match dataset rows one-to-one")

    scale = float(reward_config.get("progress_reward_scale", 0.05))
    gamma = float(reward_config.get("progress_gamma", 1.0))
    rewards: list[float] = []
    for signal in verified_signals:
        if signal is None:
            rewards.append(0.0)
            continue
        if not isinstance(signal, dict):
            raise TypeError("each verified signal must be an object or None")
        key = signal.get("key")
        task_family = signal.get("task_family")
        evaluator = signal.get("evaluator")
        potential = signal.get("potential")
        for name, value, limit in (
            ("key", key, 128),
            ("task_family", task_family, 64),
            ("evaluator", evaluator, 128),
        ):
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ValueError(f"verified signal {name} must be a non-empty bounded string")
        if isinstance(potential, bool) or not isinstance(potential, (int, float)):
            raise TypeError("verified signal potential must be a finite number")
        if not math.isfinite(float(potential)) or not 0.0 <= float(potential) <= 1.0:
            raise ValueError("verified signal potential must be finite and in [0, 1]")
        stable_key = f"{task_family}:{key}"
        if len(stable_key) > 256:
            raise ValueError("verified signal identity exceeds 256 characters")
        progress_state = controller.observe_progress(
            float(potential), key=stable_key, gamma=gamma, scale=scale
        )
        rewards.append(max(0.0, float(progress_state["progress_reward_delta"])))
    return rewards


def summarize_epoch_losses(
    *,
    completion_loss_sum: float,
    total_loss_sum: float,
    auxiliary_loss_sum: float,
    token_count: int,
) -> dict[str, float]:
    """Report comparable token loss separately from auxiliary optimization loss."""
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0:
        raise ValueError("token_count must be a non-negative integer")
    values = (completion_loss_sum, total_loss_sum, auxiliary_loss_sum)
    if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in values):
        raise ValueError("epoch loss sums must be finite and non-negative")
    denominator = max(token_count, 1)
    completion = float(completion_loss_sum) / denominator
    total = float(total_loss_sum) / denominator
    auxiliary = float(auxiliary_loss_sum) / denominator
    return {
        "train_loss": completion,
        "train_completion_loss": completion,
        "train_total_loss": total,
        "train_auxiliary_loss": auxiliary,
    }


def clip_gradients_safely(parameters, *, max_norm: float = 1.0) -> float:
    """Clip gradients and fail before optimizer.step if any gradient is non-finite."""
    if not math.isfinite(float(max_norm)) or max_norm <= 0.0:
        raise ValueError("max_norm must be finite and positive")
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_norm=max_norm, error_if_nonfinite=True
    )
    return float(norm.detach().cpu())


def build_tokenizer(
    train_rows: list[dict[str, Any]],
    retained_vocab: list[str] | None = None,
    *,
    tokenizer_kind: str | None = None,
    hybrid_char_min_frequency: int = 0,
    hybrid_char_max_tokens: int = 0,
    manual_tokens: list[str] | None = None,
    tokenizer_vocab_size: int = 512,
):
    """Fit a character, byte, BPE, or unigram tokenizer from the training split only."""
    if tokenizer_kind not in (None, "char", "byte", "bpe", "unigram"):
        raise ValueError("tokenizer_kind must be char, byte, bpe, or unigram")
    if (isinstance(tokenizer_vocab_size, bool) or not isinstance(tokenizer_vocab_size, int)
            or not 261 <= tokenizer_vocab_size <= 65536):
        raise ValueError("tokenizer_vocab_size must be an integer in [261, 65536]")
    if manual_tokens is None:
        manual_tokens = []
    if not isinstance(manual_tokens, list) or any(not isinstance(token, str) or not token for token in manual_tokens):
        raise TypeError("manual_tokens must be a list of non-empty strings")
    training_texts = [text for row in train_rows for text in (row["prompt"], row["completion"])]
    # Approved pieces not found in this dataset do not consume vocabulary rows.
    active_manual_tokens = list(dict.fromkeys(
        token for token in manual_tokens
        if len(token) > 1 and any(token in text for text in training_texts)
    ))
    if (
        isinstance(hybrid_char_min_frequency, bool)
        or not isinstance(hybrid_char_min_frequency, int)
        or not 0 <= hybrid_char_min_frequency <= 1_000_000
    ):
        raise ValueError("hybrid_char_min_frequency must be an integer in [0, 1000000]")
    if (
        isinstance(hybrid_char_max_tokens, bool)
        or not isinstance(hybrid_char_max_tokens, int)
        or not 0 <= hybrid_char_max_tokens <= 1024
    ):
        raise ValueError("hybrid_char_max_tokens must be an integer in [0, 1024]")

    def frequent_tokens(existing: set[str]) -> list[str]:
        if hybrid_char_min_frequency < 1 or hybrid_char_max_tokens < 1:
            return []
        counts = Counter(
            char
            for row in train_rows
            for text in (row["prompt"], row["completion"])
            for char in text
            if ord(char) > 0x7F and char not in existing
        )
        candidates = sorted(
            ((char, count) for char, count in counts.items() if count >= hybrid_char_min_frequency),
            key=lambda item: (-item[1], item[0]),
        )
        return [char for char, _ in candidates[:hybrid_char_max_tokens]]

    if retained_vocab is not None and len(retained_vocab) > 260:
        first_piece = retained_vocab[260]
        if isinstance(first_piece, str) and first_piece.startswith(("<bpe:", "<bpe-manual:")):
            if tokenizer_kind not in (None, "bpe"):
                raise ValueError("requested tokenizer_kind conflicts with the initial BPE checkpoint")
            from src.ai.native.subword_tokenizer import ByteBPETokenizer
            return ByteBPETokenizer.from_vocab(retained_vocab, approved_tokens=active_manual_tokens)
        if isinstance(first_piece, str) and first_piece.startswith("<uni:"):
            if tokenizer_kind not in (None, "unigram"):
                raise ValueError("requested tokenizer_kind conflicts with the initial Unigram checkpoint")
            from src.ai.native.subword_tokenizer import ByteUnigramTokenizer
            return ByteUnigramTokenizer.from_vocab(retained_vocab, approved_tokens=active_manual_tokens)
    if tokenizer_kind in ("bpe", "unigram"):
        byte_vocab = ByteTokenizer().id_to_char
        if retained_vocab is not None and retained_vocab != byte_vocab:
            raise ValueError(
                "switching an existing character/hybrid vocabulary to byte-subword requires a fresh byte-subword checkpoint"
            )
        texts = [text for row in train_rows for text in (row["prompt"], row["completion"])]
        if tokenizer_kind == "bpe":
            from src.ai.native.subword_tokenizer import ByteBPETokenizer
            return ByteBPETokenizer.train(
                texts, vocab_size=tokenizer_vocab_size, manual_tokens=active_manual_tokens
            )
        from src.ai.native.subword_tokenizer import ByteUnigramTokenizer
        return ByteUnigramTokenizer.train(
            texts, vocab_size=tokenizer_vocab_size, manual_tokens=active_manual_tokens
        )
    if retained_vocab is not None:
        byte_vocab = ByteTokenizer().id_to_char
        is_byte_vocab = retained_vocab[:len(byte_vocab)] == byte_vocab
        if tokenizer_kind == "byte":
            if is_byte_vocab:
                if len(retained_vocab) > len(byte_vocab):
                    tokenizer = HybridByteTokenizer.from_vocab(retained_vocab, additional_tokens=active_manual_tokens)
                    tokenizer.manual_tokens_used = active_manual_tokens
                    return tokenizer
                extras = frequent_tokens(set())
                if extras or active_manual_tokens:
                    return HybridByteTokenizer(extras, manual_tokens=active_manual_tokens)
                return ByteTokenizer.from_vocab(retained_vocab)
            retained_chars = [token for token in retained_vocab[4:] if isinstance(token, str) and len(token) == 1 and ord(token) > 0x7F]
            extras = frequent_tokens(set(retained_chars))
            return HybridByteTokenizer([*retained_chars, *extras], manual_tokens=active_manual_tokens) if retained_chars or extras or active_manual_tokens else ByteTokenizer()
        if tokenizer_kind == "char" and is_byte_vocab:
            raise ValueError("requested tokenizer_kind conflicts with the initial checkpoint")
        if is_byte_vocab:
            if len(retained_vocab) > len(byte_vocab):
                tokenizer = HybridByteTokenizer.from_vocab(retained_vocab, additional_tokens=active_manual_tokens)
                tokenizer.manual_tokens_used = active_manual_tokens
                return tokenizer
            return HybridByteTokenizer(manual_tokens=active_manual_tokens) if active_manual_tokens else ByteTokenizer.from_vocab(retained_vocab)
        from src.ai.native.checkpoint_transfer import extend_tokenizer
        tokenizer = extend_tokenizer(train_rows, retained_vocab, additional_tokens=active_manual_tokens)
        tokenizer.manual_tokens_used = active_manual_tokens
        return tokenizer
    if tokenizer_kind == "byte":
        extras = frequent_tokens(set())
        return HybridByteTokenizer(extras, manual_tokens=active_manual_tokens) if extras or active_manual_tokens else ByteTokenizer()
    texts = [text for row in train_rows for text in (row["prompt"], row["completion"])]
    tokenizer = CharTokenizer.from_texts(texts, additional_tokens=active_manual_tokens)
    tokenizer.manual_tokens_used = active_manual_tokens
    return tokenizer



_TOKENIZED_EXAMPLE_CACHE: WeakKeyDictionary = WeakKeyDictionary()
_TOKENIZATION_CACHE_MAX_BYTES = 64 * 1024 * 1024


def clear_tokenization_cache(tokenizer: CharTokenizer | None = None) -> None:
    """Release cached CPU tensors; passing None clears all live tokenizer caches."""
    if tokenizer is None:
        _TOKENIZED_EXAMPLE_CACHE.clear()
    else:
        _TOKENIZED_EXAMPLE_CACHE.pop(tokenizer, None)


def tokenization_cache_stats(tokenizer: CharTokenizer) -> dict[str, int]:
    cache = _TOKENIZED_EXAMPLE_CACHE.get(tokenizer)
    if cache is None:
        return {"hits": 0, "misses": 0, "cached_examples": 0, "bytes": 0, "evictions": 0}
    return {
        "hits": int(cache["hits"]),
        "misses": int(cache["misses"]),
        "cached_examples": len(cache["rows"]),
        "bytes": int(cache["bytes"]),
        "evictions": int(cache["evictions"]),
    }


def build_example(row: dict[str, Any], tokenizer: CharTokenizer):
    prompt_text = row["prompt"]
    completion_text = row["completion"]
    cache = _TOKENIZED_EXAMPLE_CACHE.setdefault(
        tokenizer, {
            "rows": OrderedDict(), "hits": 0, "misses": 0,
            "evictions": 0, "bytes": 0,
        }
    )
    row_key = id(row)
    cached = cache["rows"].get(row_key)
    if cached is not None and cached[0] is row and cached[1] == prompt_text and cached[2] == completion_text:
        cache["hits"] += 1
        cache["rows"].move_to_end(row_key)
        return cached[3]
    if cached is not None:
        cache["bytes"] -= cached[4]
        del cache["rows"][row_key]

    prompt_ids = tokenizer.encode(prompt_text)
    completion_ids = tokenizer.encode(completion_text)
    prefix_ids = prompt_ids + [SEP_ID]
    all_ids = prefix_ids + completion_ids + [EOS_ID]
    inputs = torch.tensor(all_ids[:-1], dtype=torch.long)
    targets = torch.tensor(all_ids[1:], dtype=torch.long)
    first_completion_target = len(prefix_ids) - 1
    loss_mask = torch.arange(targets.numel()) >= first_completion_target
    result = (inputs, targets, loss_mask)
    cache["misses"] += 1
    entry_bytes = sum(tensor.numel() * tensor.element_size() for tensor in result)
    if entry_bytes <= _TOKENIZATION_CACHE_MAX_BYTES:
        while cache["rows"] and cache["bytes"] + entry_bytes > _TOKENIZATION_CACHE_MAX_BYTES:
            _, evicted = cache["rows"].popitem(last=False)
            cache["bytes"] -= evicted[4]
            cache["evictions"] += 1
        cache["rows"][row_key] = (row, prompt_text, completion_text, result, entry_bytes)
        cache["bytes"] += entry_bytes
    return result


def estimate_training_context_memory(
    model: TinyCharGRU,
    train_rows: list[dict[str, Any]],
    tokenizer: CharTokenizer,
    *,
    batch_size: int,
    configured_context_capacity: int,
    total_memory_bytes: int | None = None,
) -> tuple[dict[str, Any], list[int]]:
    """Estimate SFT forward working set from actual encoded rows, not max context capacity."""
    if (
        isinstance(configured_context_capacity, bool)
        or not isinstance(configured_context_capacity, int)
        or configured_context_capacity < 1
    ):
        raise ValueError("configured_context_capacity must be a positive integer")
    sequence_lengths = [build_example(row, tokenizer)[0].numel() for row in train_rows]
    maximum_sequence_tokens = max(sequence_lengths, default=1)
    estimate = estimate_memory_usage(
        model,
        context_tokens=maximum_sequence_tokens,
        batch_size=batch_size,
        total_memory_bytes=total_memory_bytes,
    )
    estimate.update({
        "configured_context_capacity_tokens": configured_context_capacity,
        "max_training_sequence_tokens": maximum_sequence_tokens,
        "sequence_length_basis": "max_encoded_training_example",
        "estimation_scope": "forward_structure_only",
        "tokenization_cache_bytes": tokenization_cache_stats(tokenizer)["bytes"],
    })
    return estimate, sequence_lengths


def build_length_bucket_batches(
    order: list[int],
    lengths: list[int],
    *,
    batch_size: int,
    bucket_multiplier: int = 8,
) -> list[list[int]]:
    """Group nearby sequence lengths while preserving one visit per sample."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(bucket_multiplier, bool) or not isinstance(bucket_multiplier, int) or not 1 <= bucket_multiplier <= 128:
        raise ValueError("bucket_multiplier must be an integer in [1, 128]")
    if any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(lengths) for index in order):
        raise ValueError("order contains an out-of-range sample index")
    if len(set(order)) != len(order):
        raise ValueError("order must not contain duplicate sample indices")
    if any(isinstance(length, bool) or not isinstance(length, int) or length < 1 for length in lengths):
        raise ValueError("lengths must contain positive integer sequence lengths")
    bucket_size = batch_size * bucket_multiplier
    batches: list[list[int]] = []
    for start in range(0, len(order), bucket_size):
        bucket = sorted(order[start:start + bucket_size], key=lambda index: (lengths[index], index))
        batches.extend(
            bucket[offset:offset + batch_size]
            for offset in range(0, len(bucket), batch_size)
        )
    random.shuffle(batches)
    return batches


def batch_examples(rows, tokenizer, indices):
    examples = [build_example(rows[index], tokenizer) for index in indices]
    max_len = max(item[0].numel() for item in examples)
    batch_size = len(examples)
    inputs = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
    targets = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for i, (x, y, m) in enumerate(examples):
        length = x.numel()
        inputs[i, :length] = x
        targets[i, :length] = y
        mask[i, :length] = m
    return inputs, targets, mask



def build_dataset_evidence_weights(
    rows: list[dict[str, Any]],
    ledger: SourceReliabilityLedger,
    *,
    minimum_weight: float = 0.25,
    maximum_weight: float = 2.0,
) -> dict[str, Any] | None:
    """Calculate one corpus-normalized weight per training row."""
    samples = [
        {"evidence": evidence_rows_for_training_sample(row)}
        for row in rows
    ]
    if not any(sample["evidence"] for sample in samples):
        return None
    return estimate_fast_evidence_weights(
        samples,
        ledger,
        minimum_weight=minimum_weight,
        maximum_weight=maximum_weight,
    )


def build_batch_evidence_weights(
    rows: list[dict[str, Any]],
    indices: list[int],
    ledger: SourceReliabilityLedger,
    *,
    minimum_weight: float = 0.25,
    maximum_weight: float = 2.0,
) -> dict[str, Any] | None:
    """Return batch weights without renormalizing away corpus-level differences."""
    dataset_result = build_dataset_evidence_weights(
        rows,
        ledger,
        minimum_weight=minimum_weight,
        maximum_weight=maximum_weight,
    )
    if dataset_result is None:
        return None
    if any(
        isinstance(index, bool) or not isinstance(index, int)
        or not 0 <= index < len(rows)
        for index in indices
    ):
        raise ValueError("batch indices must refer to existing dataset rows")
    return {
        **dataset_result,
        "weights": [dataset_result["weights"][index] for index in indices],
        "dataset_weights": dataset_result["weights"],
    }


def weighted_completion_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    sample_weights: list[float],
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply sample and optional phase/token priorities without changing token count."""
    if logits.ndim != 3 or targets.ndim != 2 or mask.ndim != 2:
        raise ValueError("expected [batch, sequence, vocab] logits and 2D targets/mask")
    if logits.shape[:2] != targets.shape or targets.shape != mask.shape:
        raise ValueError("logits, targets, and mask shapes do not align")
    if mask.dtype != torch.bool or not bool(mask.any().item()):
        raise ValueError("mask must select at least one target token")
    if not isinstance(sample_weights, list) or len(sample_weights) != targets.shape[0]:
        raise ValueError("sample_weights must contain one value per batch row")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.25 <= float(value) <= 2.0
        for value in sample_weights
    ):
        raise ValueError("sample weights must be finite values in [0.25, 2.0]")
    token_losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    mask_values = mask.to(dtype=token_losses.dtype)
    if token_weights is not None:
        if not isinstance(token_weights, torch.Tensor) or token_weights.shape != targets.shape:
            raise ValueError("token_weights must match [batch, sequence]")
        if (
            not bool(torch.isfinite(token_weights).all().item())
            or bool((token_weights <= 0).any().item())
        ):
            raise ValueError("token_weights must be finite and positive")
        mask_values = mask_values * token_weights.to(
            device=token_losses.device, dtype=token_losses.dtype
        )
    per_sample_sums = (token_losses * mask_values).sum(dim=1)
    token_counts = mask.to(dtype=token_losses.dtype).sum(dim=1)
    weights = torch.tensor(
        sample_weights, dtype=token_losses.dtype, device=token_losses.device
    )
    denominator = token_counts.sum().clamp_min(1.0)
    return (per_sample_sums * weights).sum() / denominator



def _project_mean_one_weights(
    values: list[float],
    *,
    minimum: float = 0.25,
    maximum: float = 2.0,
) -> list[float]:
    if not values:
        return []
    if any(not math.isfinite(float(value)) or float(value) <= 0 for value in values):
        raise ValueError("sample priority weights must be finite and positive")
    low, high = 0.0, max(1.0, maximum / max(min(values), 1e-12))
    target = len(values)
    for _ in range(80):
        scale = (low + high) / 2.0
        total = sum(min(maximum, max(minimum, value * scale)) for value in values)
        if total < target:
            low = scale
        else:
            high = scale
    return [
        min(maximum, max(minimum, value * high))
        for value in values
    ]


def combine_priority_sources(
    external_weights: list[float] | None,
    evidence_weights: list[float] | None,
) -> list[float] | None:
    """Combine independent priority sources without changing the evaluation labels."""
    if external_weights is None and evidence_weights is None:
        return None
    if external_weights is not None and evidence_weights is not None:
        if len(external_weights) != len(evidence_weights):
            raise ValueError("external/evidence weight arrays must be aligned")
        combined = [
            float(external) * float(evidence)
            for external, evidence in zip(external_weights, evidence_weights)
        ]
    else:
        combined = [
            float(value)
            for value in (external_weights if external_weights is not None else evidence_weights)
        ]
    mean = sum(combined) / len(combined)
    normalized = [value / mean for value in combined]
    return _project_mean_one_weights(normalized, minimum=0.25, maximum=2.0)


def build_context_phase_weights(
    inputs: torch.Tensor,
    *,
    enabled: bool,
    smoothing_fraction: float = 0.10,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Build a per-token 5-phase prior from real model input IDs."""
    if inputs.ndim != 2:
        raise ValueError("inputs must have [batch, sequence] shape")
    if not enabled:
        return None, {"enabled": False, "weighted_rows": 0, "phases": 5}
    weights = torch.ones(inputs.shape, dtype=torch.float32, device=inputs.device)
    lengths = []
    for row_index in range(inputs.shape[0]):
        length = int((inputs[row_index] != PAD_ID).sum().item())
        lengths.append(length)
        if length < 5:
            continue
        plan = build_context_phase_plan(
            length, smoothing_fraction=smoothing_fraction
        )
        row_weights = [float(value) for value in plan["weights"]]
        mean = sum(row_weights) / len(row_weights)
        row_weights = _project_mean_one_weights(
            [value / mean for value in row_weights],
            minimum=0.5,
            maximum=1.5,
        )
        weights[row_index, :length] = torch.tensor(
            row_weights, dtype=weights.dtype, device=weights.device
        )
    weighted = sum(length >= 5 for length in lengths)
    return weights, {
        "enabled": True,
        "weighted_rows": weighted,
        "phases": 5,
        "priorities": [1, 1, 1, 3, 2],
        "length_min": min(lengths, default=0),
        "length_max": max(lengths, default=0),
        "mean_weight": float(weights.mean().item()),
        "smoothing_fraction": float(smoothing_fraction),
    }


def _total_memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def evaluate_loss(model, rows, tokenizer, batch_size):
    model.eval()
    weighted_loss = 0.0
    token_count = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            indices = list(range(start, min(start + batch_size, len(rows))))
            inputs, targets, mask = batch_examples(rows, tokenizer, indices)
            logits = model(inputs)
            if not mask.any():
                continue
            loss_sum = F.cross_entropy(logits[mask], targets[mask], reduction="sum")
            weighted_loss += float(loss_sum.item())
            token_count += int(mask.sum().item())
    return weighted_loss / max(token_count, 1)


def select_validation_rows(
    rows: list[dict[str, Any]], max_examples: int | None,
) -> list[dict[str, Any]]:
    """Return a deterministic, language-stratified subset for per-epoch generation checks."""
    if max_examples is None or max_examples >= len(rows):
        return rows
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 1:
        raise ValueError("max_examples must be a positive integer or None")

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        labels = row.get("language_labels")
        if isinstance(labels, str):
            group_key = labels
        elif isinstance(labels, list) and labels and all(isinstance(item, str) for item in labels):
            group_key = ",".join(labels)
        else:
            group_key = str(row.get("task_family", "default"))
        groups.setdefault(group_key, []).append(row)

    keys = sorted(groups)
    quotas = {key: max_examples // len(keys) for key in keys}
    for key in keys[: max_examples % len(keys)]:
        quotas[key] += 1
    # Redistribute quotas when a small stratum cannot fill its allocation.
    remaining = max_examples
    selected: list[dict[str, Any]] = []
    for key in keys:
        group = groups[key]
        quota = min(len(group), quotas[key])
        if quota:
            positions = [min(len(group) - 1, int((index + 0.5) * len(group) / quota)) for index in range(quota)]
            selected.extend(group[position] for position in positions)
            remaining -= quota
    if remaining:
        already = {id(row) for row in selected}
        for key in keys:
            for row in groups[key]:
                if id(row) not in already:
                    selected.append(row)
                    remaining -= 1
                    if remaining == 0:
                        break
            if remaining == 0:
                break
    return selected


def _first_mismatch(actual: str, expected: str) -> dict[str, Any] | None:
    limit = min(len(actual), len(expected))
    index = 0
    while index < limit and actual[index] == expected[index]:
        index += 1
    if index == len(actual) == len(expected):
        return None
    return {
        "index": index,
        "actual_char": actual[index] if index < len(actual) else None,
        "expected_char": expected[index] if index < len(expected) else None,
        "actual_remaining": actual[index:index + 160],
        "expected_remaining": expected[index:index + 160],
    }


def _intra_output_repetition(text: str, ngram_size: int = 4) -> dict[str, Any]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer")
    from collections import Counter

    grams = [text[index:index + ngram_size] for index in range(max(0, len(text) - ngram_size + 1))]
    counts = Counter(grams)
    repeated = [(gram, count) for gram, count in counts.most_common(5) if count > 1]
    total = len(grams)
    repeated_positions = sum(count for count in counts.values() if count > 1)
    return {
        "ngram_size": ngram_size,
        "max_repeated_ngram_count": repeated[0][1] if repeated else 1 if total else 0,
        "repeated_ngram_fraction": repeated_positions / total if total else 0.0,
        "unique_char_ratio": len(set(text)) / len(text) if text else 0.0,
        "top_repeated_ngrams": [{"text": gram, "count": count} for gram, count in repeated],
    }


def score_validation(
    model, rows, tokenizer, *, max_examples: int | None = None,
    diagnostics_path: str | Path | None = None,
    diagnostic_metadata: dict[str, Any] | None = None,
):
    if not rows:
        raise ValueError("validation rows cannot be empty")
    selected_rows = select_validation_rows(rows, max_examples)
    generator = getattr(model, "generate_cached", None)
    if not callable(generator):
        generator = model.generate
    encode = getattr(tokenizer, "encode", None)
    predictions = []
    for row in selected_rows:
        encoded_target = encode(row["completion"]) if callable(encode) else row["completion"]
        predictions.append(generator(
            row["prompt"], tokenizer,
            max_new_tokens=max(8, len(encoded_target) + 2),
        ).strip())
    if diagnostic_metadata is not None and not isinstance(diagnostic_metadata, dict):
        raise TypeError("diagnostic_metadata must be an object or None")
    if diagnostics_path is not None:
        destination = Path(diagnostics_path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("a", encoding="utf-8") as stream:
            for index, (prediction, row) in enumerate(zip(predictions, selected_rows)):
                expected = row["completion"].strip()
                record = {
                    "schema_version": 1,
                    "metadata": dict(diagnostic_metadata or {}),
                    "sample_index": index,
                    "prompt": row["prompt"],
                    "expected": expected,
                    "actual": prediction,
                    "exact_match": prediction == expected,
                    "first_mismatch": _first_mismatch(prediction, expected),
                    "intra_output_repetition": _intra_output_repetition(prediction),
                    "actual_chars": len(prediction),
                    "expected_chars": len(expected),
                }
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    # Repetition is tracked per identical prompt/expected pair, not across
    # unrelated validation rows that happen to receive the same wrong output.
    repeated_counts = compute_repeated_wrong_counts(predictions, selected_rows)
    reward_rows = [
        evaluate_model_candidate(prediction, row["completion"].strip(), repeated_wrong_count=repeated)
        for prediction, row, repeated in zip(predictions, selected_rows, repeated_counts)
    ]
    count = len(reward_rows)
    return {
        "rows": reward_rows,
        "micro": sum(float(x["micro_reward"]) for x in reward_rows) / count,
        "correct": sum(float(x["correct_reward"]) for x in reward_rows) / count,
        "total": sum(float(x["total_reward"]) for x in reward_rows) / count,
        "far_penalty": sum(float(x["far_error_penalty"]) for x in reward_rows) / count,
        "repeat_penalty": sum(float(x["repeat_penalty"]) for x in reward_rows) / count,
        "exact": sum(bool(x["exact_match"]) for x in reward_rows),
        "count": count,
        "total_examples": len(rows),
        "full_evaluation": len(selected_rows) == len(rows),
    }


def _elite_metrics(
    scores: dict[str, Any], valid_loss: float,
    progress_state: dict[str, Any] | None = None,
    curve_state: dict[str, Any] | None = None,
    stable_reward: float | None = None,
) -> dict[str, Any]:
    result = {
        "valid_micro_reward": float(scores["micro"]),
        "valid_correct_reward": float(scores["correct"]),
        "valid_total_reward": float(scores["total"]),
        "valid_smoothed_reward": float(
            curve_state["smoothed_reward"] if curve_state is not None
            else stable_reward if stable_reward is not None
            else scores["total"]
        ),
        "valid_far_error_penalty": float(scores["far_penalty"]),
        "valid_repeat_penalty": float(scores["repeat_penalty"]),
        "valid_exact_matches": int(scores["exact"]),
        "valid_examples": int(scores["count"]),
        "valid_loss": float(valid_loss),
    }
    if progress_state is not None:
        result["progress_reward"] = float(progress_state["progress_reward"])
        result["progress_potential_high_water"] = float(progress_state["potential_high_water"])
    return result


def snapshot_existing_successes(
    candidate_paths: list[Path],
    valid_rows: list[dict[str, Any]],
    tokenizer: CharTokenizer,
    batch_size: int,
    pool: EliteSnapshotPool,
    *,
    dataset_fingerprint: str,
) -> list[dict[str, Any]]:
    """Re-evaluate only checkpoints trained against this exact data split."""
    results: list[dict[str, Any]] = []
    for path in candidate_paths:
        if not path.is_file():
            continue
        try:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            saved_fingerprint = saved.get("dataset_fingerprint")
            if not isinstance(saved_fingerprint, str) or not saved_fingerprint:
                results.append({
                    "file": path.name, "selected": False,
                    "reason": "dataset_provenance_missing",
                })
                continue
            if saved_fingerprint != dataset_fingerprint:
                results.append({
                    "file": path.name, "selected": False,
                    "reason": "dataset_fingerprint_mismatch",
                })
                continue
            if saved.get("tokenizer_vocab") != tokenizer.id_to_char:
                results.append({"file": path.name, "selected": False, "reason": "tokenizer_mismatch"})
                continue
            config = saved["model_config"]
            model = TinyCharGRU(**config)
            model.load_state_dict(saved["model_state_dict"])
            model.eval()
            valid_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
            scores = score_validation(model, valid_rows, tokenizer)
            saved_metrics = saved.get("metrics", {})
            saved_stable_reward = (
                saved_metrics.get("valid_smoothed_reward", scores["total"])
                if isinstance(saved_metrics, dict) else scores["total"]
            )
            evaluation = _elite_metrics(scores, valid_loss, stable_reward=float(saved_stable_reward))
            saved_for_archive = dict(saved)
            saved_for_archive["snapshot_evaluation"] = evaluation
            outcome = pool.add(saved_for_archive, evaluation, source="existing:" + path.name)
            outcome["file"] = path.name
            outcome["checkpoint_path"] = str(path)
            outcome["evaluation"] = evaluation
            outcome["exact_matches"] = int(scores["exact"])
            results.append(outcome)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
            results.append({
                "file": path.name,
                "selected": False,
                "reason": "checkpoint_unusable",
                "detail": f"{type(exc).__name__}: {exc}",
            })
    return results


def merge_candidate_rows(
    existing_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Append candidate prompt/completion pairs without duplicating existing examples."""
    merged = list(existing_rows)
    known = {(row["prompt"], row["completion"]) for row in existing_rows}
    added = 0
    for row in candidate_rows:
        identity = (row["prompt"], row["completion"])
        if identity in known:
            continue
        merged.append(dict(row))
        known.add(identity)
        added += 1
    return merged, added


def load_tool_demo_candidate_splits(
    demo_dir: str | Path,
    *,
    repository_root: str | Path = ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load only train/valid rows from an intact, source-matched candidate corpus."""
    from src.ai.native.tool_demo_dataset import GENERATOR_VERSION, _source_hashes

    target = Path(demo_dir).expanduser()
    if not target.is_absolute():
        target = Path(repository_root) / target
    target = target.resolve()
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"tool demo manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict)
            or isinstance(manifest.get("schema_version"), bool)
            or manifest.get("schema_version") != 1
            or manifest.get("generator") != GENERATOR_VERSION
            or manifest.get("promotion_status") != "candidate_only"
            or manifest.get("active_training_data_mutated") is not False):
        raise ValueError("tool demo manifest is not a compatible candidate-only corpus")
    if manifest.get("source_sha256") != _source_hashes(Path(repository_root)):
        raise ValueError("tool demo source hashes do not match the current runtime; regenerate the candidate corpus")
    split_paths = {split: target / f"{split}.jsonl" for split in ("train", "valid", "test")}
    if any(not path.is_file() for path in split_paths.values()):
        raise FileNotFoundError("tool demo train/valid/test split files are required")
    split_payloads = {split: path.read_bytes() for split, path in split_paths.items()}
    dataset_digest = hashlib.sha256()
    for split in ("train", "valid", "test"):
        dataset_digest.update(split.encode("ascii") + b"\0" + split_payloads[split])
    if manifest.get("dataset_sha256") != dataset_digest.hexdigest():
        raise ValueError("tool demo dataset hash does not match its split files")
    split_counts = manifest.get("split_counts")
    if (not isinstance(split_counts, dict)
            or set(split_counts) != {"train", "valid", "test"}
            or any(isinstance(count, bool) or not isinstance(count, int) or count < 1
                   for count in split_counts.values())):
        raise ValueError("tool demo manifest split counts are invalid")
    actual_counts = {
        split: sum(1 for line in payload.splitlines() if line.strip())
        for split, payload in split_payloads.items()
    }
    declared_total = manifest.get("sample_count")
    if (actual_counts != split_counts
            or isinstance(declared_total, bool)
            or not isinstance(declared_total, int)
            or declared_total != sum(actual_counts.values())):
        raise ValueError("tool demo manifest sample counts do not match its split files")
    # Test bytes are included only in the corpus-integrity hash/count checks;
    # they are never parsed into examples or supplied to the training/validation sets.
    train_rows = read_jsonl(split_paths["train"])
    valid_rows = read_jsonl(split_paths["valid"])
    if not train_rows or not valid_rows:
        raise ValueError("tool demo train and validation candidate splits must be non-empty")
    return train_rows, valid_rows, {
        "enabled": True,
        "generator": GENERATOR_VERSION,
        "train_added": 0,
        "valid_added": 0,
        "test_split_used": False,
        "promotion_status": "candidate_only",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_sha256_verified": True,
        "dataset_sha256_verified": True,
        "split_counts_verified": True,
        "test_split_integrity_verified": True,
        "candidate_train_rows": len(train_rows),
        "candidate_valid_rows": len(valid_rows),
    }


def main():
    from src.foundations.runtime.feature_freeze import FeatureFreezeController
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default=str(ROOT / "configs" / "experiment.json"))
    parser.add_argument("-e", "--epochs", type=int, default=None)
    parser.add_argument("-b", "--batch-size", type=int, default=None)
    parser.add_argument("-l", "--learning-rate", type=float, default=None)
    parser.add_argument("-s", "--seed", type=int, default=None)
    parser.add_argument("--rl-steps", type=int, default=None, help="opt-in REINFORCE updates after SFT; defaults to configs/experiment.json")
    parser.add_argument("--promote-best", action="store_true", help="promote the highest-ranked successful elite checkpoint when available; otherwise use best reward")
    parser.add_argument("--include-approved-teachers", action="store_true", help="include explicitly approved, provenance-tracked teacher artifacts in training rows")
    parser.add_argument("--include-tool-demos", action="store_true", help="include the verified tool-demo-v3 train/valid candidate split in this run")
    parser.add_argument("--tool-demo-dir", default="data/curriculum/tool_demos_v3", help="candidate corpus directory used with --include-tool-demos")
    parser.add_argument("--evidence-weighting", action="store_true", help="weight SFT samples from externally verified teacher reliability and independent evidence")
    parser.add_argument("--external-feedback-weighting", action="store_true", help="apply explicit external evaluation priority labels; does not alter validation scores")
    parser.add_argument("--checkpoint-dir", default=None, help="isolated output directory for candidate checkpoints")
    parser.add_argument("--logs-dir", default=None, help="isolated output directory for candidate training logs")
    parser.add_argument("-i", "--init-checkpoint", default=None, help="continue from a TinyCharGRU checkpoint; new characters are added without discarding shared weights")
    parser.add_argument("-q", "--qat-stage", type=int, choices=(1, 2, 3, 4), default=None, help="enable staged QAT; stage 4 targets an internal 4-bit proxy")
    parser.add_argument("--qat-chunk-size", type=int, default=None, help="number of weights in each independently fake-quantized chunk")
    parser.add_argument("--qat-chunks-per-step", type=int, default=None, help="how many parameter chunks to fake-quantize per optimizer step")
    args = parser.parse_args()
    FeatureFreezeController().require_enabled("model.student_training")
    FeatureFreezeController().require_enabled("model.weight_mutation")
    if args.promote_best:
        FeatureFreezeController().require_enabled("model.student_promotion")

    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    transfer_config = config.get("checkpoint_transfer", {})
    if not isinstance(transfer_config, dict):
        raise TypeError("checkpoint_transfer must be a JSON object")
    unknown_transfer_options = set(transfer_config) - {"allow_width_expansion", "allow_attention_disable"}
    if unknown_transfer_options:
        raise ValueError(f"unsupported checkpoint_transfer options: {sorted(unknown_transfer_options)}")
    allow_width_expansion = transfer_config.get("allow_width_expansion", False)
    allow_attention_disable = transfer_config.get("allow_attention_disable", False)
    if not isinstance(allow_width_expansion, bool) or not isinstance(allow_attention_disable, bool):
        raise TypeError("checkpoint_transfer opt-in flags must be booleans")
    run_id = uuid.uuid4().hex[:12]
    init_checkpoint = Path(args.init_checkpoint).expanduser() if args.init_checkpoint else None
    if init_checkpoint is not None and not init_checkpoint.is_absolute():
        init_checkpoint = ROOT / init_checkpoint
    initial_checkpoint = None
    if init_checkpoint is not None:
        if not init_checkpoint.is_file():
            raise FileNotFoundError(f"Initial checkpoint not found: {init_checkpoint}")
        initial_checkpoint = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(initial_checkpoint, dict) or initial_checkpoint.get("model_type") != "tiny_char_gru":
            raise ValueError("--init-checkpoint must point to a TinyCharGRU checkpoint")
    train_data_path = Path(config.get("train_data", "data/train.jsonl")).expanduser()
    valid_data_path = Path(config.get("valid_data", "data/valid.jsonl")).expanduser()
    if not train_data_path.is_absolute():
        train_data_path = ROOT / train_data_path
    if not valid_data_path.is_absolute():
        valid_data_path = ROOT / valid_data_path
    train_rows = read_jsonl(train_data_path)
    valid_rows = read_jsonl(valid_data_path)
    dataset_provenance_config = config.get("dataset_provenance", {})
    if not isinstance(dataset_provenance_config, dict):
        raise ValueError("dataset_provenance must be a JSON object")  # noqa: TRY004 -- preserve the established config-validation API.
    manifest_value = dataset_provenance_config.get("manifest")
    if manifest_value is None:
        dataset_manifest_validation = {"status": "not_configured"}
    else:
        if not isinstance(manifest_value, str) or not manifest_value.strip():
            raise ValueError("dataset_provenance.manifest must be a non-empty path")
        manifest_path = Path(manifest_value).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = ROOT / manifest_path
        dataset_manifest_validation = validate_dataset_manifest(
            manifest_path, train_data_path, valid_data_path,
        )
        print(
            f"Dataset manifest: {dataset_manifest_validation['status']} "
            f"(hashes={dataset_manifest_validation.get('hashes_checked', 0)}, "
            f"counts={dataset_manifest_validation.get('counts_checked', 0)})",
            flush=True,
        )
    teacher_dataset = None
    if args.include_approved_teachers:
        from src.ai.native.teacher_data import (
            TeacherDataset,
            merge_approved_teacher_rows,
        )
        teacher_dataset = TeacherDataset(ROOT / "data" / "teacher_candidates.jsonl")
        teacher_rows = teacher_dataset.approved_training_pairs()
        train_rows, appended = merge_approved_teacher_rows(train_rows, teacher_rows)
        print(f"Approved teacher rows included: {appended} / {len(teacher_rows)} (duplicates omitted)", flush=True)

    tool_demo_summary: dict[str, Any] = {
        "enabled": bool(args.include_tool_demos),
        "generator": None,
        "train_added": 0,
        "valid_added": 0,
        "test_split_used": False,
        "promotion_status": "candidate_only",
    }
    if args.include_tool_demos:
        demo_train, demo_valid, loaded_demo_summary = load_tool_demo_candidate_splits(
            args.tool_demo_dir, repository_root=ROOT,
        )
        train_rows, train_added = merge_candidate_rows(train_rows, demo_train)
        valid_rows, valid_added = merge_candidate_rows(valid_rows, demo_valid)
        tool_demo_summary.update(loaded_demo_summary)
        tool_demo_summary.update({"train_added": train_added, "valid_added": valid_added})
        print(
            f"Tool demos included: train={train_added}, valid={valid_added}; "
            "test split held out; no candidate promotion performed",
            flush=True,
        )

    # Load externally verified corrections before tokenizer construction and
    # budget validation, so corrected targets are represented end-to-end.
    external_feedback_config = config.get("external_evaluation", {})
    if not isinstance(external_feedback_config, dict):
        raise TypeError("external_evaluation must be a JSON object")
    external_config_enabled = external_feedback_config.get("enabled", False)
    if not isinstance(external_config_enabled, bool):
        raise TypeError("external_evaluation.enabled must be a boolean")
    external_feedback_enabled = bool(
        args.external_feedback_weighting or external_config_enabled
    )
    external_feedback_store = None
    external_feedback_summary = {
        "enabled": external_feedback_enabled,
        "annotated_rows": 0,
        "verified_records": 0,
        "unverified_records": 0,
        "priority_only": True,
        "store_path": None,
        "corrections_applied": 0,
        "correction_conflicts": 0,
        "unmatched_correction_subjects": 0,
    }
    if external_feedback_enabled:
        feedback_path_value = external_feedback_config.get(
            "path", "data/external_evaluation/feedback.jsonl"
        )
        if not isinstance(feedback_path_value, str) or not feedback_path_value.strip():
            raise ValueError("external_evaluation.path must be a non-empty string")
        feedback_path = Path(feedback_path_value).expanduser()
        if not feedback_path.is_absolute():
            feedback_path = ROOT / feedback_path
        external_feedback_store = ExternalFeedbackStore(feedback_path)
        train_rows, correction_summary = (
            external_feedback_store.apply_verified_corrections(train_rows)
        )
        external_feedback_summary.update({
            "store_path": str(feedback_path),
            "corrections_applied": correction_summary["applied"],
            "correction_conflicts": correction_summary["conflicts"],
            "unmatched_correction_subjects": correction_summary["unmatched_subjects"],
        })
        print(
            f"External corrections: applied={correction_summary['applied']}; "
            f"conflicts={correction_summary['conflicts']}; "
            f"unmatched={correction_summary['unmatched_subjects']}",
            flush=True,
        )

    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    original_torch_threads = torch.get_num_threads()
    try:
        original_cpu_affinity = tuple(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        original_cpu_affinity = None
    configured_cpu_threads = 2
    cpu_core_policy = plan_cpu_core_policy(
        allowed_cpus=original_cpu_affinity,
        allocation_ratio=0.25,
        distribution_ratio=0.75,
        max_worker_slots=configured_cpu_threads,
    )
    cpu_threads = min(configured_cpu_threads, int(cpu_core_policy["active_slots"]))
    initial_affinity_applied, initial_affinity_error = set_process_thread_affinity(
        tuple(cpu_core_policy["distribution_cpus"]),
    )
    torch.set_num_threads(cpu_threads)
    last_thermal_adjustment = apply_training_load_policy(
        resource_guard(base_cpu_threads=cpu_threads),
        cpu_threads,
        base_core_policy=cpu_core_policy,
    )

    from src.ai.native.token_candidates import TokenCandidateStore
    approved_token_candidates = TokenCandidateStore(ROOT / "data" / "token_candidates.jsonl").approved_tokens()
    retained_vocab = initial_checkpoint.get("tokenizer_vocab") if initial_checkpoint is not None else None
    tokenizer = build_tokenizer(
        train_rows,
        retained_vocab=retained_vocab,
        tokenizer_kind=config.get("tokenizer_kind"),
        hybrid_char_min_frequency=config.get("hybrid_char_min_frequency", 0),
        hybrid_char_max_tokens=config.get("hybrid_char_max_tokens", 0),
        manual_tokens=approved_token_candidates,
        tokenizer_vocab_size=config.get("tokenizer_vocab_size", 512),
    )
    used_manual_tokens = list(getattr(tokenizer, "manual_tokens_used", []))
    manual_token_summary = {
        "approved_count": len(approved_token_candidates),
        "used": used_manual_tokens,
        "unused": [token for token in approved_token_candidates if token not in used_manual_tokens],
        "policy": "approved_only_and_must_occur_in_training_split",
    }
    print(
        f"Manual token candidates: approved={len(approved_token_candidates)}, "
        f"used={len(used_manual_tokens)}, unused={len(manual_token_summary['unused'])}",
        flush=True,
    )
    initial_model_config = initial_checkpoint.get("model_config", {}) if initial_checkpoint is not None else {}
    embedding_dim = int(config.get("embedding_dim", initial_model_config.get("embedding_dim", 32)))
    hidden_dim = int(config.get("hidden_dim", initial_model_config.get("hidden_dim", 64)))
    attention_io_mode = bool(config.get("attention_io_mode", initial_model_config.get("attention_io_mode", False)))
    latent_moe_config = config.get("latent_moe", {})
    if not isinstance(latent_moe_config, dict):
        raise TypeError("latent_moe must be a JSON object")
    latent_moe_enabled = latent_moe_config.get("enabled", initial_model_config.get("latent_moe_enabled", False))
    if not isinstance(latent_moe_enabled, bool):
        raise TypeError("latent_moe.enabled must be a boolean")
    expert_count = latent_moe_config.get(
        "expert_count", initial_model_config.get("expert_count", 4)
    )
    expert_top_k = latent_moe_config.get(
        "top_k", initial_model_config.get("expert_top_k", 2)
    )
    for name, value in (("expert_count", expert_count), ("top_k", expert_top_k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"latent_moe.{name} must be a positive integer")
    if expert_top_k > expert_count:
        raise ValueError("latent_moe.top_k cannot exceed latent_moe.expert_count")
    auxiliary_loss_coefficient = float(
        latent_moe_config.get("auxiliary_loss_coefficient", 0.01)
    )
    if (
        not math.isfinite(auxiliary_loss_coefficient)
        or auxiliary_loss_coefficient < 0.0
    ):
        raise ValueError("latent_moe.auxiliary_loss_coefficient must be finite and non-negative")
    runtime_config_path = ROOT / "configs" / "runtime.json"
    runtime_config = (
        json.loads(runtime_config_path.read_text(encoding="utf-8"))
        if runtime_config_path.is_file() else {}
    )
    context_budget_values = config.get(
        "context_budget", runtime_config.get("context_budget", {})
    )
    context_budget = ContextBudgetSettings.from_mapping(context_budget_values)
    budget_validation = validate_prompt_completion_budgets(
        train_rows, tokenizer, context_budget
    )
    if not budget_validation["valid"]:
        first_violation = budget_validation["violations"][0]
        raise ValueError(
            f"training row {first_violation['row']} exceeds "
            f"{first_violation['limit']} ({first_violation[first_violation['limit']]} > "
            f"{first_violation['maximum']}); tokenizer={budget_validation['tokenizer']}"
        )
    if initial_checkpoint is not None:
        source_embedding = int(initial_model_config.get("embedding_dim", -1))
        source_hidden = int(initial_model_config.get("hidden_dim", -1))
        if (embedding_dim, hidden_dim) != (source_embedding, source_hidden):
            if not allow_width_expansion:
                raise ValueError("training config embedding_dim/hidden_dim require checkpoint_transfer.allow_width_expansion")
            if embedding_dim < source_embedding or hidden_dim < source_hidden:
                raise ValueError("checkpoint transfer cannot shrink embedding_dim or hidden_dim")
        source_attention = bool(initial_model_config.get("attention_io_mode", False))
        if attention_io_mode != source_attention and not (
            source_attention and not attention_io_mode and allow_attention_disable
        ):
            raise ValueError("training config attention_io_mode requires checkpoint_transfer.allow_attention_disable")
    batch_size = max(1, int(args.batch_size if args.batch_size is not None else config.get("batch_size", 2)))
    length_bucket_multiplier = config.get("length_bucket_multiplier", 1)
    if isinstance(length_bucket_multiplier, bool) or not isinstance(length_bucket_multiplier, int) or not 1 <= length_bucket_multiplier <= 128:
        raise ValueError("length_bucket_multiplier must be an integer in [1, 128]")
    epochs = max(1, args.epochs or int(config.get("epochs", 120)))
    learning_rate = float(args.learning_rate if args.learning_rate is not None else config.get("learning_rate", 0.003))

    adaptive_width_selection = None
    adaptive_width_config = config.get("adaptive_width", {})
    if not isinstance(adaptive_width_config, dict):
        raise TypeError("adaptive_width must be a JSON object")
    adaptive_width_enabled = adaptive_width_config.get("enabled", False)
    if not isinstance(adaptive_width_enabled, bool):
        raise TypeError("adaptive_width.enabled must be a boolean")
    if adaptive_width_enabled:
        allowed_width_options = {
            "enabled", "candidate_widths", "max_latency_ms", "max_memory_bytes",
            "repeats", "warmup_steps", "calibration_max_tokens",
        }
        unknown_width_options = set(adaptive_width_config) - allowed_width_options
        if unknown_width_options:
            raise ValueError(f"unsupported adaptive_width options: {sorted(unknown_width_options)}")
        candidate_widths = adaptive_width_config.get("candidate_widths")
        if (not isinstance(candidate_widths, list) or not candidate_widths
                or len(candidate_widths) > 12
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                       for value in candidate_widths)
                or len(set(candidate_widths)) != len(candidate_widths)):
            raise ValueError("adaptive_width.candidate_widths must be 1..12 unique positive integers")
        if latent_moe_enabled:
            raise ValueError("adaptive_width currently excludes latent_moe because its memory cost is not yet modeled")
        if initial_checkpoint is not None and not allow_width_expansion:
            raise ValueError("adaptive_width with an active checkpoint requires explicit checkpoint_transfer.allow_width_expansion")
        if initial_checkpoint is not None:
            source_hidden = int(initial_model_config.get("hidden_dim", -1))
            candidate_widths = [width for width in candidate_widths if width >= source_hidden]
            if not candidate_widths:
                raise ValueError("adaptive_width candidates cannot shrink an active checkpoint")
        calibration_max_tokens = adaptive_width_config.get("calibration_max_tokens", 64)
        if (isinstance(calibration_max_tokens, bool) or not isinstance(calibration_max_tokens, int)
                or not 1 <= calibration_max_tokens <= context_budget.context_tokens):
            raise ValueError("adaptive_width.calibration_max_tokens must be within the context budget")
        calibration_batch_size = min(batch_size, len(train_rows))
        calibration_inputs, calibration_targets, calibration_mask = batch_examples(
            train_rows, tokenizer, list(range(calibration_batch_size)),
        )
        calibration_inputs = calibration_inputs[:, :calibration_max_tokens]
        calibration_targets = calibration_targets[:, :calibration_max_tokens]
        calibration_mask = calibration_mask[:, :calibration_max_tokens]
        from src.foundations.compute.adaptive_width import (
            benchmark_gru_width_candidates,
        )
        def width_model_factory(candidate_width: int):
            return TinyCharGRU(
                tokenizer.vocab_size, embedding_dim, candidate_width,
                attention_io_mode=attention_io_mode,
                latent_moe_enabled=False,
            )
        adaptive_width_selection = benchmark_gru_width_candidates(
            model_factory=width_model_factory,
            widths=candidate_widths,
            inputs=calibration_inputs,
            targets=calibration_targets,
            mask=calibration_mask,
            vocab_size=tokenizer.vocab_size,
            embedding_dim=embedding_dim,
            batch_size=calibration_batch_size,
            max_latency_ms=adaptive_width_config.get("max_latency_ms"),
            max_memory_bytes=adaptive_width_config.get("max_memory_bytes"),
            repeats=adaptive_width_config.get("repeats", 3),
            warmup_steps=adaptive_width_config.get("warmup_steps", 1),
        )
        hidden_dim = int(adaptive_width_selection["selected_hidden_dim"])
        print(
            "Adaptive width selected: "
            f"hidden={hidden_dim}; latency_p50={adaptive_width_selection['selected_latency_ms']:.2f}ms; "
            f"memory={adaptive_width_selection['selected_peak_memory_bytes']}B",
            flush=True,
        )

    generation_eval_samples = config.get("generation_eval_samples")
    if generation_eval_samples is not None and (
        isinstance(generation_eval_samples, bool)
        or not isinstance(generation_eval_samples, int)
        or generation_eval_samples < 1
    ):
        raise ValueError("generation_eval_samples must be a positive integer or null")
    full_exact_interval = config.get("full_exact_evaluation_interval", 0)
    if isinstance(full_exact_interval, bool) or not isinstance(full_exact_interval, int) or full_exact_interval < 0:
        raise ValueError("full_exact_evaluation_interval must be a non-negative integer")
    target_exact_matches = config.get("target_valid_exact_matches", 0)
    if isinstance(target_exact_matches, bool) or not isinstance(target_exact_matches, int) or target_exact_matches < 0:
        raise ValueError("target_valid_exact_matches must be a non-negative integer")
    elite_capacity = max(1, int(config.get("elite_snapshot_capacity", 5)))
    qat_config = config.get("qat", {})
    qat_stage = args.qat_stage if args.qat_stage is not None else (
        int(qat_config.get("stage", 4)) if qat_config.get("enabled", False) else None
    )
    qat_controller = None
    if qat_stage is not None:
        qat_controller = ChunkedQATController(
            stage=qat_stage,
            chunk_size=args.qat_chunk_size if args.qat_chunk_size is not None else int(qat_config.get("chunk_size", 256)),
            chunks_per_step=args.qat_chunks_per_step if args.qat_chunks_per_step is not None else int(qat_config.get("chunks_per_step", 1)),
        )

    model = TinyCharGRU(
        tokenizer.vocab_size,
        embedding_dim,
        hidden_dim,
        attention_io_mode=attention_io_mode,
        latent_moe_enabled=latent_moe_enabled,
        expert_count=expert_count,
        expert_top_k=expert_top_k,
    )
    initialization_report = {"mode": "random_initialization"}
    if init_checkpoint is not None:
        from src.ai.native.checkpoint_transfer import transfer_checkpoint
        initialization_report = transfer_checkpoint(
            model,
            tokenizer,
            init_checkpoint,
            expected_attention_io_mode=None if allow_attention_disable else attention_io_mode,
            allow_width_expansion=allow_width_expansion,
            allow_attention_disable=allow_attention_disable,
        )
        print(
            f"Initialized from active checkpoint: retained={initialization_report['shared_token_count']} "
            f"new_tokens={initialization_report['new_token_count']}", flush=True
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    checkpoint_dir = Path(args.checkpoint_dir).expanduser() if args.checkpoint_dir else ROOT / "checkpoints"
    logs_dir = Path(args.logs_dir).expanduser() if args.logs_dir else ROOT / "logs"
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = ROOT / checkpoint_dir
    if not logs_dir.is_absolute():
        logs_dir = ROOT / logs_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "dc_m01_tiny.pt"
    best_checkpoint_path = checkpoint_dir / "dc_m01_tiny_best.pt"
    history_path = logs_dir / "train_history.jsonl"
    elite_pool = EliteSnapshotPool(checkpoint_dir / "elite", capacity=elite_capacity)

    evidence_config = config.get("evidence_weighting", {})
    if not isinstance(evidence_config, dict):
        raise TypeError("evidence_weighting must be a JSON object")
    config_evidence_enabled = evidence_config.get("enabled", False)
    if not isinstance(config_evidence_enabled, bool):
        raise TypeError("evidence_weighting.enabled must be a boolean")
    evidence_weighting_enabled = bool(args.evidence_weighting or config_evidence_enabled)
    source_reliability_ledger = None
    dataset_evidence_weighting = None
    source_sync_summary = {"observations_synced": 0, "rows_skipped": 0}
    source_ledger_path = None
    if evidence_weighting_enabled:
        configured_ledger_path = evidence_config.get(
            "ledger_path", str(logs_dir / "source_reliability.json")
        )
        if not isinstance(configured_ledger_path, str) or not configured_ledger_path.strip():
            raise ValueError("evidence_weighting.ledger_path must be a non-empty string")
        source_ledger_path = Path(configured_ledger_path).expanduser()
        if not source_ledger_path.is_absolute():
            source_ledger_path = ROOT / source_ledger_path
        source_reliability_ledger = SourceReliabilityLedger(source_ledger_path)
        if teacher_dataset is not None:
            source_sync_summary = teacher_dataset.sync_source_reliability(
                source_reliability_ledger
            )
        dataset_evidence_weighting = build_dataset_evidence_weights(
            train_rows,
            source_reliability_ledger,
            minimum_weight=float(evidence_config.get("minimum_weight", 0.25)),
            maximum_weight=float(evidence_config.get("maximum_weight", 2.0)),
        )
        print(
            f"Evidence weighting: enabled; source history synced="
            f"{source_sync_summary['observations_synced']}; "
            f"skipped={source_sync_summary['rows_skipped']}; "
            f"ledger={source_ledger_path}",
            flush=True,
        )

    dataset_external_weights = None
    if external_feedback_enabled:
        external_result = external_feedback_store.weights_for_rows(train_rows)
        dataset_external_weights = external_result["weights"]
        external_feedback_summary.update({
            "annotated_rows": external_result["annotated_rows"],
            "verified_records": external_result["verified_records"],
            "unverified_records": external_result["unverified_records"],
            "normalization_mean": external_result["normalization_mean"],
        })
        print(
            f"External feedback: enabled; verified annotations="
            f"{external_result['verified_records']}; "
            f"rows={external_result['annotated_rows']}; "
            f"store={external_feedback_summary['store_path']}",
            flush=True,
        )

    dataset_fingerprint = _dataset_fingerprint(train_rows, valid_rows)
    dataset_sample_weights = combine_priority_sources(
        dataset_external_weights,
        dataset_evidence_weighting["weights"] if dataset_evidence_weighting is not None else None,
    )
    context_memory_estimate, train_sequence_lengths = estimate_training_context_memory(
        model,
        train_rows,
        tokenizer,
        batch_size=batch_size,
        configured_context_capacity=context_budget.context_tokens,
        total_memory_bytes=_total_memory_bytes(),
    )
    reward_control_config = config.get("reward_control", {})
    if not isinstance(reward_control_config, dict):
        raise ValueError("reward_control must be a JSON object")
    attainment_feedback_config = reward_control_config.get("attainment_feedback", {})
    if not isinstance(attainment_feedback_config, dict):
        raise ValueError("reward_control.attainment_feedback must be a JSON object")
    attainment_feedback_enabled = attainment_feedback_config.get("enabled", True)
    if not isinstance(attainment_feedback_enabled, bool):
        raise ValueError("reward_control.attainment_feedback.enabled must be a boolean")
    dataset_provenance = config.get("dataset_provenance", {})
    if not isinstance(dataset_provenance, dict):
        raise ValueError("dataset_provenance must be a JSON object")  # noqa: TRY004 -- preserve established ValueError validation API.
    curve_controller = RewardCurveController(
        logs_dir / "reward_curve_state.json",
        dataset_fingerprint=dataset_fingerprint,
        ema_alpha=float(reward_control_config.get("ema_alpha", 0.2)),
        variance_alpha=float(reward_control_config.get("variance_alpha", 0.2)),
        warmup=int(reward_control_config.get("warmup", 4)),
        sigma_threshold=float(reward_control_config.get("sigma_threshold", 2.5)),
        absolute_drop_floor=float(reward_control_config.get("absolute_drop_floor", 0.025)),
        minimum_lr_scale=float(reward_control_config.get("minimum_lr_scale", 0.25)),
        recovery_step=float(reward_control_config.get("recovery_step", 0.05)),
        max_progress_keys=int(reward_control_config.get("max_progress_keys", 128)),
    )
    reward_reserve = RewardReserve(
        checkpoint_dir / "reward_reserve",
        dataset_fingerprint=dataset_fingerprint,
    )
    prior_candidates = snapshot_existing_successes(
        [best_checkpoint_path, checkpoint_path],
        valid_rows,
        tokenizer,
        batch_size,
        elite_pool,
        dataset_fingerprint=dataset_fingerprint,
    )
    # Seed the durable reward reserve from compatible pre-existing checkpoints.
    # This repairs older runs where a best checkpoint existed before the reserve.
    for item in prior_candidates:
        evaluation = item.get("evaluation")
        checkpoint_file = item.get("checkpoint_path")
        if (isinstance(evaluation, dict)
                and int(evaluation.get("valid_exact_matches", 0)) >= 1
                and isinstance(checkpoint_file, str)):
            existing_checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
            reward_reserve.consider(existing_checkpoint, evaluation)

    if prior_candidates:
        print("Existing checkpoint selection:")
        for item in prior_candidates:
            print(
                f"  {item['file']}: exact={item.get('exact_matches', 0)}/"
                f"{len(valid_rows)} selected={item.get('selected', False)} "
                f"reason={item.get('reason', 'unknown')}"
            )

    initial_train_loss = evaluate_loss(model, train_rows, tokenizer, batch_size)
    initial_valid_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
    reserve_state = reward_reserve.summary()
    best_validation_rank: tuple[int, float, float, float] | None = None
    prior_rank_candidates = [
        item["evaluation"] for item in prior_candidates
        if isinstance(item.get("evaluation"), dict)
    ]
    if reserve_state["available"]:
        prior_rank_candidates.append(reserve_state["evaluation"])
    if prior_rank_candidates:
        best_validation_rank = max(
            (
                int(metrics["valid_exact_matches"]),
                float(metrics.get("valid_smoothed_reward", metrics["valid_total_reward"])),
                float(metrics["valid_total_reward"]),
                -float(metrics["valid_loss"]),
            )
            for metrics in prior_rank_candidates
        )
    print("Device: cpu")
    print(f"Train records: {len(train_rows)} | validation records: {len(valid_rows)}")
    print(f"Vocabulary size: {tokenizer.vocab_size} | parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Initial completion loss: train={initial_train_loss:.4f}, valid={initial_valid_loss:.4f}")
    print(f"Elite snapshot pool: capacity={elite_capacity}, initial_count={elite_pool.summary()['count']}")
    print("QAT: disabled (baseline float SFT)" if qat_controller is None else f"QAT: {qat_controller.summary()}")

    training_stop_reason: str | None = None
    with history_path.open("a", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            model.train()
            order = list(range(len(train_rows)))
            random.shuffle(order)
            if length_bucket_multiplier > 1:
                epoch_batches = build_length_bucket_batches(
                    order, train_sequence_lengths, batch_size=batch_size,
                    bucket_multiplier=length_bucket_multiplier,
                )
            else:
                epoch_batches = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
            epoch_completion_loss_sum = 0.0
            epoch_total_loss_sum = 0.0
            epoch_auxiliary_loss_sum = 0.0
            epoch_tokens = 0
            gradient_norm_sum = 0.0
            gradient_norm_max = 0.0
            gradient_steps = 0
            evidence_weighted_batches = 0
            evidence_weighted_examples = 0
            evidence_weight_spread_total = 0.0
            context_phase_summary = {
                "enabled": context_budget.phase_weighting_enabled,
                "weighted_rows": 0,
                "phases": 5,
                "priorities": [1, 1, 1, 3, 2],
            }
            last_expert_stats = None
            expert_stats_batches: list[dict[str, Any]] = []
            for batch_index, indices in enumerate(epoch_batches, start=1):
                if batch_index == 1 or batch_index % 5 == 0:
                    try:
                        last_thermal_adjustment = apply_training_load_policy(
                            resource_guard(base_cpu_threads=cpu_threads),
                            cpu_threads,
                            base_core_policy=cpu_core_policy,
                        )
                    except TrainingSafetyStop as exc:
                        training_stop_reason = str(exc)
                        print(f"Training safety stop: {training_stop_reason}", flush=True)
                        break
                inputs, targets, mask = batch_examples(train_rows, tokenizer, indices)
                max_length = int((inputs != PAD_ID).sum(dim=1).max().item())
                if max_length > context_budget.context_tokens:
                    raise ValueError(
                        f"training sample uses {max_length} model tokens, exceeding "
                        f"context budget {context_budget.context_tokens}"
                    )
                context_weights, batch_phase_summary = build_context_phase_weights(
                    inputs,
                    enabled=context_budget.phase_weighting_enabled,
                    smoothing_fraction=context_budget.phase_smoothing_fraction,
                )
                if batch_phase_summary["enabled"]:
                    context_phase_summary["weighted_rows"] += batch_phase_summary["weighted_rows"]
                optimizer.zero_grad(set_to_none=True)
                attention_context_weights = (
                    context_weights if model.attention_io_mode else None
                )
                phase_token_weights = (
                    context_weights if not model.attention_io_mode else None
                )
                call_kwargs = (
                    {"context_weights": attention_context_weights}
                    if attention_context_weights is not None else {}
                )
                logits = (
                    qat_controller.forward(model, inputs, **call_kwargs)
                    if qat_controller is not None
                    else model(inputs, **call_kwargs)
                )
                if not mask.any():
                    continue
                if dataset_sample_weights is None and phase_token_weights is None:
                    completion_loss = F.cross_entropy(logits[mask], targets[mask])
                elif dataset_sample_weights is None:
                    token_losses = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        targets.reshape(-1),
                        reduction="none",
                    ).reshape_as(targets)
                    mask_values = mask.to(dtype=token_losses.dtype)
                    completion_loss = (
                        token_losses
                        * mask_values
                        * phase_token_weights.to(dtype=token_losses.dtype)
                    ).sum() / mask_values.sum().clamp_min(1.0)
                else:
                    batch_weights = [
                        dataset_sample_weights[index]
                        for index in indices
                    ]
                    completion_loss = weighted_completion_loss(
                        logits, targets, mask, batch_weights,
                        token_weights=phase_token_weights,
                    )
                    evidence_weighted_batches += 1
                    evidence_weighted_examples += len(indices)
                    evidence_weight_spread_total += (
                        max(batch_weights) - min(batch_weights)
                    )
                auxiliary_loss_value = 0.0
                total_loss = completion_loss
                if model.last_auxiliary_loss is not None:
                    last_expert_stats = model.last_expert_stats
                    if last_expert_stats is not None:
                        expert_stats_batches.append(last_expert_stats)
                    auxiliary_loss_value = float(model.last_auxiliary_loss.detach().item())
                    total_loss = completion_loss + auxiliary_loss_coefficient * model.last_auxiliary_loss
                total_loss.backward()
                gradient_norm = clip_gradients_safely(model.parameters(), max_norm=1.0)
                optimizer.step()
                token_count = int(mask.sum().item())
                epoch_completion_loss_sum += float(completion_loss.detach().item()) * token_count
                epoch_total_loss_sum += float(total_loss.detach().item()) * token_count
                epoch_auxiliary_loss_sum += auxiliary_loss_value * auxiliary_loss_coefficient * token_count
                epoch_tokens += token_count
                gradient_norm_sum += gradient_norm
                gradient_norm_max = max(gradient_norm_max, gradient_norm)
                gradient_steps += 1

            if training_stop_reason is not None:
                break
            loss_summary = summarize_epoch_losses(
                completion_loss_sum=epoch_completion_loss_sum,
                total_loss_sum=epoch_total_loss_sum,
                auxiliary_loss_sum=epoch_auxiliary_loss_sum,
                token_count=epoch_tokens,
            )
            train_loss = loss_summary["train_loss"]
            valid_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
            sampled_scores = score_validation(
                model, valid_rows, tokenizer, max_examples=generation_eval_samples,
                diagnostics_path=logs_dir / "generation_diagnostics.jsonl",
                diagnostic_metadata={"epoch": epoch, "phase": "stratified_sample"},
            )
            run_full_exact_check = (
                full_exact_interval > 0
                and (epoch % full_exact_interval == 0 or epoch == epochs)
            )
            full_scores = (
                score_validation(
                    model, valid_rows, tokenizer,
                    diagnostics_path=logs_dir / "generation_diagnostics.jsonl",
                    diagnostic_metadata={"epoch": epoch, "phase": "full_exact"},
                )
                if run_full_exact_check and not sampled_scores["full_evaluation"]
                else (sampled_scores if sampled_scores["full_evaluation"] else None)
            )
            scores = full_scores if full_scores is not None else sampled_scores
            target_exact_reached = bool(
                full_scores is not None
                and target_exact_matches > 0
                and full_scores["exact"] >= target_exact_matches
            )
            attainment_state = None
            curve_reward_input = float(scores["total"])
            if attainment_feedback_enabled:
                achievement_rate = float(scores["exact"]) / max(1, int(scores["count"]))
                attainment_state = curve_controller.observe_attainment(
                    achievement_rate,
                    key="validation_exact_rate",
                    observation_id=f"{run_id}:epoch:{epoch}",
                    change_tolerance=float(attainment_feedback_config.get("change_tolerance", 0.002)),
                    reward_exponent=float(attainment_feedback_config.get("reward_exponent", 1.5)),
                    penalty_exponent=float(attainment_feedback_config.get("penalty_exponent", 1.5)),
                    progress_scale=float(attainment_feedback_config.get("progress_scale", 0.05)),
                    regression_scale=float(attainment_feedback_config.get("regression_scale", 0.25)),
                    stagnation_decay_rate=float(attainment_feedback_config.get("stagnation_decay_rate", 0.10)),
                    terminal_success_reward=float(attainment_feedback_config.get("terminal_success_reward", 0.05)),
                )
                curve_reward_input += float(attainment_state["reward_delta"])
            curve_state = curve_controller.observe(curve_reward_input, epoch=epoch, sample_count=scores["count"])
            curve_state["unshaped_validation_reward"] = float(scores["total"])
            if attainment_state is not None:
                curve_state["attainment_feedback"] = attainment_state
            progress_state = curve_controller.observe_progress(
                1.0 / (1.0 + max(0.0, valid_loss)),
                key="validation_loss_potential",
                gamma=float(reward_control_config.get("progress_gamma", 1.0)),
                scale=float(reward_control_config.get("progress_reward_scale", 0.05)),
            )
            curve_state["progress"] = progress_state
            effective_learning_rate = learning_rate * float(curve_state["learning_rate_scale"])
            for group in optimizer.param_groups:
                group["lr"] = effective_learning_rate
            if qat_controller is not None:
                quantized_model = quantized_model_copy(model, group_size=qat_controller.chunk_size)
                qat_valid_loss = evaluate_loss(quantized_model, valid_rows, tokenizer, batch_size)
                qat_scores = score_validation(quantized_model, valid_rows, tokenizer)
                # QAT is a diagnostic proxy; the deployable checkpoint keeps float master weights.
                selection_scores, selection_valid_loss = scores, valid_loss
            else:
                qat_valid_loss, qat_scores = None, None
                selection_scores, selection_valid_loss = scores, valid_loss
            record: dict[str, Any] = {
                "run_id": run_id,
                "epoch": epoch, "dataset_fingerprint": dataset_fingerprint,
                "cpu_core_policy": {
                    **cpu_core_policy,
                    "configured_cpu_threads": configured_cpu_threads,
                    "effective_cpu_threads": cpu_threads,
                    "initial_affinity_applied_threads": initial_affinity_applied,
                    "initial_affinity_error": initial_affinity_error,
                    "last_thermal_adjustment": last_thermal_adjustment,
                },
                "adaptive_width_selection": adaptive_width_selection,
                **loss_summary,
                "valid_loss": valid_loss,
                "gradient_norm_mean": gradient_norm_sum / max(gradient_steps, 1),
                "gradient_norm_max": gradient_norm_max,
                "gradient_steps": gradient_steps,
                "training_tokens": epoch_tokens,
                "valid_micro_reward": scores["micro"], "valid_correct_reward": scores["correct"],
                "valid_total_reward": scores["total"],
                "valid_smoothed_reward": curve_state["smoothed_reward"],
                "valid_unshaped_smoothed_reward_input": curve_state["unshaped_validation_reward"],
                "attainment_feedback": attainment_state,
                "valid_far_error_penalty": scores["far_penalty"],
                "valid_repeat_penalty": scores["repeat_penalty"], "valid_exact_matches": scores["exact"],
                "valid_examples": scores["count"],
                "valid_generation_evaluation": {
                    "scope": "full" if scores["full_evaluation"] else "stratified_sample",
                    "examples_evaluated": scores["count"],
                    "examples_total": len(valid_rows),
                    "full_exact_check_performed": full_scores is not None,
                    "full_exact_matches": full_scores["exact"] if full_scores is not None else None,
                    "target_exact_matches": target_exact_matches,
                    "target_reached": target_exact_reached,
                },
                "dataset_provenance": dataset_provenance,
                "dataset_manifest_validation": dataset_manifest_validation,
                "dataset_provenance_status": "provided" if dataset_provenance else "not_provided",
                "tool_demo_data": tool_demo_summary,
                "manual_token_candidates": manual_token_summary,
                "reward_curve": curve_state,
                "progress_reward": progress_state["progress_reward"],
                "progress_reward_delta": progress_state["progress_reward_delta"],
                "effective_learning_rate": effective_learning_rate,
                "external_evaluation": external_feedback_summary,
                "context_budget": context_budget.to_dict(),
                "context_budget_validation": budget_validation,
                "context_phase_weighting": context_phase_summary,
                "context_memory_estimate": context_memory_estimate,
                "latent_moe": {
                    "enabled": latent_moe_enabled,
                    "expert_count": expert_count if latent_moe_enabled else 0,
                    "top_k": expert_top_k if latent_moe_enabled else 0,
                    "auxiliary_loss_coefficient": auxiliary_loss_coefficient if latent_moe_enabled else 0.0,
                    "last_batch_stats": last_expert_stats,
                    "epoch_stats": aggregate_expert_stats(expert_stats_batches),
                },
                "evidence_weighting": {
                    "enabled": evidence_weighting_enabled,
                    "method": "fast_correlation_aware_bayesian_evidence",
                    "weighted_batches": evidence_weighted_batches,
                    "weighted_examples": evidence_weighted_examples,
                    "mean_batch_weight_spread": (
                        evidence_weight_spread_total / evidence_weighted_batches
                        if evidence_weighted_batches else 0.0
                    ),
                    "corpus_weight_spread": (
                        max(dataset_evidence_weighting["weights"])
                        - min(dataset_evidence_weighting["weights"])
                        if dataset_evidence_weighting is not None else 0.0
                    ),
                    "source_history_synced": source_sync_summary["observations_synced"],
                    "source_history_skipped": source_sync_summary["rows_skipped"],
                    "ledger_path": str(source_ledger_path) if source_ledger_path else None,
                },
                "qat": qat_controller.summary() if qat_controller is not None else {"enabled": False},
                "qat_validation": {
                    "enabled": qat_controller is not None,
                    "valid_loss": qat_valid_loss,
                    "valid_total_reward": qat_scores["total"] if qat_scores is not None else None,
                    "valid_exact_matches": qat_scores["exact"] if qat_scores is not None else None,
                    "selection_basis": "float_master",
                },
            }
            checkpoint = {
                "format_version": 1, "model_type": "tiny_char_gru",
                "run_id": run_id,
                "adaptive_width_selection": adaptive_width_selection,
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                    "attention_io_mode": attention_io_mode,
                    "latent_moe_enabled": latent_moe_enabled,
                    "expert_count": expert_count if latent_moe_enabled else 4,
                    "expert_top_k": expert_top_k if latent_moe_enabled else 2,
                },
                "tokenizer_vocab": tokenizer.id_to_char,
                "tokenizer_algorithm": getattr(tokenizer, "algorithm", "hybrid_byte" if isinstance(tokenizer, HybridByteTokenizer) else "byte" if isinstance(tokenizer, ByteTokenizer) else "char"),
                "tokenizer_vocab_sha256": hashlib.sha256(json.dumps(tokenizer.id_to_char, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
                "dataset_fingerprint": dataset_fingerprint,
                "dataset_provenance": dataset_provenance,
                "dataset_manifest_validation": dataset_manifest_validation,
                "tool_demo_data": tool_demo_summary,
                "manual_token_candidates": manual_token_summary,
                "evidence_weighting": record["evidence_weighting"],
                "external_evaluation": record["external_evaluation"],
                "context_budget": record["context_budget"],
                "context_budget_validation": budget_validation,
                "context_phase_weighting": record["context_phase_weighting"],
                "context_memory_estimate": record["context_memory_estimate"],
                "latent_moe": record["latent_moe"],
                "initialization": initialization_report,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "cpu_core_policy": record["cpu_core_policy"],
                "epoch": epoch, "metrics": record,
                "initial_metrics": {"train_loss": initial_train_loss, "valid_loss": initial_valid_loss},
                "experiment_name": config.get("experiment_name", "DC-M01"),
                "qat_config": qat_controller.summary() if qat_controller is not None else {"enabled": False},
                "tq4_state_dict": pack_model_state_dict(model.state_dict(), group_size=qat_controller.chunk_size) if qat_controller is not None else None,
            }
            reserve_outcome = reward_reserve.consider(
                checkpoint, _elite_metrics(selection_scores, selection_valid_loss, progress_state, curve_state)
            )
            record["reward_reserve_selected"] = bool(reserve_outcome["selected"])
            record["reward_reserve_reason"] = reserve_outcome["reason"]
            checkpoint["metrics"] = record
            temporary_path = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)
            candidate_rank = (
                int(selection_scores["exact"]),
                float(curve_state["smoothed_reward"]),
                float(selection_scores["total"]),
                -float(selection_valid_loss),
            )
            if best_validation_rank is None or candidate_rank > best_validation_rank:
                best_validation_rank = candidate_rank
                best_temporary_path = best_checkpoint_path.with_suffix(".pt.tmp")
                torch.save(checkpoint, best_temporary_path)
                best_temporary_path.replace(best_checkpoint_path)

            elite_outcome = elite_pool.add(
                checkpoint,
                _elite_metrics(selection_scores, selection_valid_loss, progress_state, curve_state),
                source=f"epoch:{epoch}",
            )
            record["elite_selected"] = bool(elite_outcome["selected"])
            record["elite_selection_reason"] = elite_outcome["reason"]
            record["elite_pool_size"] = elite_outcome.get("pool_size", 0)
            history.write(json.dumps(record, ensure_ascii=False) + "\n")
            history.flush()

            log_interval = max(1, int(config.get("log_interval", 10)))
            should_log = epoch == 1 or epoch % log_interval == 0 or epoch == epochs
            if elite_outcome["selected"]:
                print(
                    f"Elite snapshot: {elite_outcome.get('file', 'existing')}; "
                    f"exact={selection_scores['exact']}/{selection_scores['count']}; "
                    f"basis=float master; "
                    f"pool={elite_pool.summary()['count']}/{elite_capacity}"
                )
            if should_log:
                print(
                    f"Epoch {epoch:>3}/{epochs}: train_loss={train_loss:.4f} "
                    f"valid_loss={valid_loss:.4f} reward={scores['total']:.4f} "
                    f"(micro={scores['micro']:.4f}, far_penalty={scores['far_penalty']:.3f}, "
                    f"repeat_penalty={scores['repeat_penalty']:.3f}, "
                    f"成功目標回数 / 成功回数={scores['count']}/{scores['exact']}, "
                    f"elite_pool={elite_pool.summary()['count']}/{elite_capacity})"
                )
                if qat_scores is not None:
                    print(
                        f"QAT4 proxy evaluation: loss={qat_valid_loss:.4f} "
                        f"reward={qat_scores['total']:.4f} "
                        f"exact={qat_scores['exact']}/{qat_scores['count']} "
                        f"active_chunks={qat_controller.summary()['active_quantized_chunks']}/"
                        f"{qat_controller.summary()['total_chunks']}"
                    )
            if target_exact_reached:
                print(
                    f"Early stop: full validation reached {full_scores['exact']}/"
                    f"{full_scores['count']} exact matches (target={target_exact_matches}).",
                    flush=True,
                )
                break

    rl_steps = max(0, int(args.rl_steps if args.rl_steps is not None else config.get("rl_steps", 0)))
    if training_stop_reason is not None:
        rl_steps = 0
    if rl_steps > 0:
        reserve_state = reward_reserve.summary()
        if reserve_state["available"]:
            reserved_checkpoint = torch.load(reserve_state["checkpoint"], map_location="cpu", weights_only=False)
            if (reserved_checkpoint.get("dataset_fingerprint") == dataset_fingerprint
                    and reserved_checkpoint.get("tokenizer_vocab") == tokenizer.id_to_char):
                model.load_state_dict(reserved_checkpoint["model_state_dict"])
                if isinstance(reserved_checkpoint.get("optimizer_state_dict"), dict):
                    optimizer.load_state_dict(reserved_checkpoint["optimizer_state_dict"])
                reference_metrics = dict(reserve_state["evaluation"])
            else:
                reference_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
                reference_scores = score_validation(model, valid_rows, tokenizer)
                reference_metrics = _elite_metrics(reference_scores, reference_loss)
        elif best_checkpoint_path.is_file():
            best_checkpoint = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
            if (best_checkpoint.get("dataset_fingerprint") == dataset_fingerprint
                    and best_checkpoint.get("tokenizer_vocab") == tokenizer.id_to_char):
                model.load_state_dict(best_checkpoint["model_state_dict"])
                if isinstance(best_checkpoint.get("optimizer_state_dict"), dict):
                    optimizer.load_state_dict(best_checkpoint["optimizer_state_dict"])
                reference_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
                reference_scores = score_validation(model, valid_rows, tokenizer)
                reference_metrics = _elite_metrics(reference_scores, reference_loss)
            else:
                reference_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
                reference_scores = score_validation(model, valid_rows, tokenizer)
                reference_metrics = _elite_metrics(reference_scores, reference_loss)
        else:
            reference_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
            reference_scores = score_validation(model, valid_rows, tokenizer)
            reference_metrics = _elite_metrics(reference_scores, reference_loss)
        sample_count = max(1, int(config.get("rl_samples_per_step", 4)))
        temperature = float(config.get("rl_temperature", 1.0))
        entropy_coefficient = float(config.get("rl_entropy_coefficient", 0.01))
        reward_baseline = curve_controller.rollout_baseline()
        repeat_history: dict[tuple[str, str], tuple[str, int]] = {}
        print(f"\nOptional REINFORCE phase: steps={rl_steps}, samples_per_step={sample_count}, temperature={temperature:.3f}")
        for rl_step in range(1, rl_steps + 1):
            try:
                last_thermal_adjustment = apply_training_load_policy(
                    resource_guard(base_cpu_threads=cpu_threads),
                    cpu_threads,
                    base_core_policy=cpu_core_policy,
                )
            except TrainingSafetyStop as exc:
                training_stop_reason = str(exc)
                print(f"REINFORCE safety stop: {training_stop_reason}", flush=True)
                break
            sample_rows = random.sample(train_rows, k=min(sample_count, len(train_rows)))
            max_new_tokens = max(8, min(24, max(len(row["completion"]) for row in sample_rows) + 2))
            pre_update_model_state = copy.deepcopy(model.state_dict())
            pre_update_optimizer_state = copy.deepcopy(optimizer.state_dict())
            # Environment/task adapters may attach a bounded state potential to
            # each sample. The persistent high-water reserve emits only the new
            # non-negative increment; rows without it receive exactly 0.00.
            progress_rewards = build_progress_rewards(sample_rows, curve_controller, reward_control_config)
            # Validation token-loss improvement is a separate success bonus.
            # It is gated by exact-match status inside compute_reward_advantages,
            # so it can strengthen successful rollouts but never relabel failures.
            progress_reward_scale = float(reward_control_config.get("progress_reward_scale", 0.05))
            loss_progress_reward = min(progress_reward_scale, max(0.0, float(progress_state["progress_reward_delta"])))
            progress_rewards = [min(progress_reward_scale, value + loss_progress_reward) for value in progress_rewards]
            rl_result = reinforce_step(
                model,
                optimizer,
                sample_rows,
                tokenizer,
                reward_baseline=reward_baseline,
                temperature=temperature,
                entropy_coefficient=entropy_coefficient,
                max_new_tokens=max_new_tokens,
                repeat_history=repeat_history,
                progress_rewards=progress_rewards,
                progress_reward_scale=progress_reward_scale,
            )
            reward_baseline = curve_controller.update_rollout_baseline(
                float(rl_result.get("mean_base_reward", rl_result["mean_reward"])),
                alpha=float(reward_control_config.get("rollout_ema_alpha", 0.1))
            )
            model.eval()
            valid_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
            scores = score_validation(model, valid_rows, tokenizer)
            if qat_controller is not None:
                quantized_model = quantized_model_copy(model, group_size=qat_controller.chunk_size)
                qat_valid_loss = evaluate_loss(quantized_model, valid_rows, tokenizer, batch_size)
                qat_scores = score_validation(quantized_model, valid_rows, tokenizer)
                # QAT is a diagnostic proxy; the deployable checkpoint keeps float master weights.
                selection_scores, selection_valid_loss = scores, valid_loss
            else:
                qat_valid_loss, qat_scores = None, None
                selection_scores, selection_valid_loss = scores, valid_loss

            candidate_metrics = _elite_metrics(
                selection_scores,
                selection_valid_loss,
                stable_reward=curve_controller.preview_reward(selection_scores["total"]),
            )
            update_decision = conservative_update_decision(
                reference_metrics,
                candidate_metrics,
                reward_tolerance=float(reward_control_config.get("conservative_reward_tolerance", 0.02)),
                loss_tolerance=float(reward_control_config.get("conservative_loss_tolerance", 0.05)),
            )
            if update_decision["accepted"]:
                reference_metrics = candidate_metrics
                rl_result["update_accepted"] = True
            else:
                model.load_state_dict(pre_update_model_state)
                optimizer.load_state_dict(pre_update_optimizer_state)
                valid_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
                scores = score_validation(model, valid_rows, tokenizer)
                selection_scores, selection_valid_loss = scores, valid_loss
                if qat_controller is not None:
                    quantized_model = quantized_model_copy(model, group_size=qat_controller.chunk_size)
                    qat_valid_loss = evaluate_loss(quantized_model, valid_rows, tokenizer, batch_size)
                    qat_scores = score_validation(quantized_model, valid_rows, tokenizer)
                rl_result["update_accepted"] = False
                rl_result["update_rejection_reason"] = update_decision["reason"]
            curve_state = curve_controller.observe(scores["total"], epoch=epochs + rl_step, sample_count=scores["count"])
            if not update_decision["accepted"]:
                curve_state["learning_rate_scale"] = curve_controller.register_rejected_update()
                curve_state["policy_update_rejected"] = True
            else:
                curve_state["policy_update_rejected"] = False
            progress_state = curve_controller.observe_progress(
                1.0 / (1.0 + max(0.0, valid_loss)),
                key="validation_loss_potential",
                gamma=float(reward_control_config.get("progress_gamma", 1.0)),
                scale=float(reward_control_config.get("progress_reward_scale", 0.05)),
            )
            curve_state["progress"] = progress_state
            effective_learning_rate = learning_rate * float(curve_state["learning_rate_scale"])
            for group in optimizer.param_groups:
                group["lr"] = effective_learning_rate
            epoch_id = epochs + rl_step
            record: dict[str, Any] = {
                "run_id": run_id,
                "epoch": epoch_id,
                "cpu_core_policy": {
                    **cpu_core_policy,
                    "configured_cpu_threads": configured_cpu_threads,
                    "effective_cpu_threads": cpu_threads,
                    "initial_affinity_applied_threads": initial_affinity_applied,
                    "initial_affinity_error": initial_affinity_error,
                    "last_thermal_adjustment": last_thermal_adjustment,
                },
                "adaptive_width_selection": adaptive_width_selection,
                "dataset_fingerprint": dataset_fingerprint,
                "phase": "reinforce",
                "policy_loss": rl_result["policy_loss"],
                "policy_entropy": rl_result["entropy"],
                "rollout_mean_reward": rl_result["mean_reward"],
                "valid_smoothed_reward": curve_state["smoothed_reward"],
                "rollout_min_reward": rl_result["min_reward"],
                "rollout_max_reward": rl_result["max_reward"],
                "reward_baseline": reward_baseline,
                "mean_progress_reward": rl_result.get("mean_progress_reward", 0.0),
                "validation_loss_progress_reward": loss_progress_reward,
                "conservative_update": update_decision,
                "reward_curve": curve_state,
                "progress_reward": progress_state["progress_reward"],
                "progress_reward_delta": progress_state["progress_reward_delta"],
                "dataset_provenance": dataset_provenance,
                "dataset_manifest_validation": dataset_manifest_validation,
                "dataset_provenance_status": "provided" if dataset_provenance else "not_provided",
                "tool_demo_data": tool_demo_summary,
                "manual_token_candidates": manual_token_summary,
                "effective_learning_rate": effective_learning_rate,
                "valid_loss": valid_loss,
                "valid_micro_reward": scores["micro"],
                "valid_correct_reward": scores["correct"],
                "valid_total_reward": scores["total"],
                "valid_far_error_penalty": scores["far_penalty"],
                "valid_repeat_penalty": scores["repeat_penalty"],
                "valid_exact_matches": scores["exact"],
                "valid_examples": scores["count"],
                "qat": qat_controller.summary() if qat_controller is not None else {"enabled": False},
                "qat_validation": {
                    "enabled": qat_controller is not None,
                    "valid_loss": qat_valid_loss,
                    "valid_total_reward": qat_scores["total"] if qat_scores is not None else None,
                    "valid_exact_matches": qat_scores["exact"] if qat_scores is not None else None,
                    "selection_basis": "float_master",
                },
            }
            checkpoint = {
                "format_version": 1,
                "model_type": "tiny_char_gru",
                "run_id": run_id,
                "adaptive_width_selection": adaptive_width_selection,
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                    "attention_io_mode": attention_io_mode,
                    "latent_moe_enabled": latent_moe_enabled,
                    "expert_count": expert_count if latent_moe_enabled else 4,
                    "expert_top_k": expert_top_k if latent_moe_enabled else 2,
                },
                "context_budget": context_budget.to_dict(),
                "context_phase_weighting": record.get("context_phase_weighting"),
                "external_evaluation": external_feedback_summary,
                "latent_moe": record.get("latent_moe"),
                "tokenizer_vocab": tokenizer.id_to_char,
                "tokenizer_algorithm": getattr(tokenizer, "algorithm", "hybrid_byte" if isinstance(tokenizer, HybridByteTokenizer) else "byte" if isinstance(tokenizer, ByteTokenizer) else "char"),
                "tokenizer_vocab_sha256": hashlib.sha256(json.dumps(tokenizer.id_to_char, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
                "dataset_fingerprint": dataset_fingerprint,
                "dataset_provenance": dataset_provenance,
                "dataset_manifest_validation": dataset_manifest_validation,
                "tool_demo_data": tool_demo_summary,
                "manual_token_candidates": manual_token_summary,
                "initialization": initialization_report,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch_id,
                "phase": "reinforce",
                "metrics": record,
                "experiment_name": config.get("experiment_name", "DC-M01"),
                "qat_config": qat_controller.summary() if qat_controller is not None else {"enabled": False},
                "tq4_state_dict": pack_model_state_dict(model.state_dict(), group_size=qat_controller.chunk_size) if qat_controller is not None else None,
            }
            temporary_path = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)
            candidate_rank = (
                int(selection_scores["exact"]),
                float(curve_state["smoothed_reward"]),
                float(selection_scores["total"]),
                -float(selection_valid_loss),
            )
            if best_validation_rank is None or candidate_rank > best_validation_rank:
                best_validation_rank = candidate_rank
                best_temporary_path = best_checkpoint_path.with_suffix(".pt.tmp")
                torch.save(checkpoint, best_temporary_path)
                best_temporary_path.replace(best_checkpoint_path)
            if update_decision["accepted"]:
                reserve_outcome = reward_reserve.consider(
                    checkpoint, _elite_metrics(selection_scores, selection_valid_loss, progress_state, curve_state)
                )
            else:
                reserve_outcome = {"selected": False, "reason": "conservative_update_rejected"}
            record["reward_reserve_selected"] = bool(reserve_outcome["selected"])
            record["reward_reserve_reason"] = reserve_outcome["reason"]
            checkpoint["metrics"] = record
            elite_outcome = elite_pool.add(
                checkpoint,
                _elite_metrics(selection_scores, selection_valid_loss, progress_state, curve_state),
                source=f"reinforce-step:{rl_step}",
            )
            record["elite_selected"] = bool(elite_outcome["selected"])
            record["elite_selection_reason"] = elite_outcome["reason"]
            record["elite_pool_size"] = elite_outcome.get("pool_size", 0)
            with history_path.open("a", encoding="utf-8") as history:
                history.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"RL step {rl_step}/{rl_steps}: rollout_reward={rl_result['mean_reward']:.4f} "
                f"policy_loss={rl_result['policy_loss']:.4f} baseline={reward_baseline:.4f}; "
                f"update={update_decision['accepted']} ({update_decision['reason']}); "
                f"validation reward={scores['total']:.4f}; "
                f"成功目標回数 / 成功回数={scores['count']}/{scores['exact']}; "
                f"elite={elite_outcome['selected']} ({elite_outcome['reason']})"
            )
            if qat_scores is not None:
                print(
                    f"QAT4 REINFORCE evaluation: loss={qat_valid_loss:.4f} "
                    f"reward={qat_scores['total']:.4f} "
                    f"exact={qat_scores['exact']}/{qat_scores['count']}"
                )

    if training_stop_reason is not None:
        rl_steps = 0
    restore_process_thread_affinity(original_cpu_affinity)
    torch.set_num_threads(original_torch_threads)
    if training_stop_reason is not None:
        print(f"Training ended safely before completing the interrupted epoch: {training_stop_reason}", flush=True)
    elite_summary = elite_pool.summary()
    elite_best_path = elite_pool.best_checkpoint_path()
    if args.promote_best:
        reserve_state = reward_reserve.summary()
        chosen_path = (
            elite_best_path if elite_best_path is not None else
            (Path(reserve_state["checkpoint"]) if reserve_state["available"] else best_checkpoint_path)
        )
        if chosen_path.is_file():
            promoted = checkpoint_path.with_suffix(".promote.tmp")
            best_state = torch.load(chosen_path, map_location="cpu", weights_only=False)
            torch.save(best_state, promoted)
            promoted.replace(checkpoint_path)
            reason = (
                "top-ranked exact-success elite" if elite_best_path is not None else
                ("persistent reward reserve" if reserve_state["available"] else "best validation checkpoint (no verified reserve available)")
            )
            print(f"Promoted {reason}: {chosen_path.name}, epoch={best_state.get('epoch')}")
    print(f"Latest checkpoint: {checkpoint_path}")
    print(f"Best reward checkpoint (tie-break: validation loss): {best_checkpoint_path}")
    print(f"Elite pool: {checkpoint_dir / 'elite'}")
    print(f"Reward reserve: {checkpoint_dir / 'reward_reserve'} ({'available' if reward_reserve.summary()['available'] else 'empty/unverified'})")
    print(f"Reward curve state: {logs_dir / 'reward_curve_state.json'}")
    print(f"Elite snapshots selected: {elite_summary['count']}/{elite_capacity}")
    if elite_summary["count"] == 0:
        print("Elite pool empty: no checkpoint achieved even one exact validation answer; no false success snapshot was created.")
    else:
        print(f"Selected elite: {elite_summary['files']}")
    print(f"Training history: {history_path}")
    print(f"Tokenization cache: {tokenization_cache_stats(tokenizer)}")
    print(f"Length bucketing multiplier: {length_bucket_multiplier}")
    if rl_steps > 0:
        print("Training method: supervised cross-entropy + optional REINFORCE policy-gradient updates; reward also guides validation and elite selection.")
    else:
        print("Training method: supervised cross-entropy; reward guides validation and elite selection, not gradients (use --rl-steps N to enable REINFORCE).")
    print("Next: python src/evaluate.py")


if __name__ == "__main__":
    main()
