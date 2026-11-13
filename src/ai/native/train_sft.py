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
from pathlib import Path
from typing import Any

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
    TinyCharGRU,
)
from src.elite_snapshots import EliteSnapshotPool
from src.foundations.evaluation.external_feedback import ExternalFeedbackStore
from src.foundations.evaluation.model_evaluator import evaluate_model_candidate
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


def build_tokenizer(
    train_rows: list[dict[str, Any]],
    retained_vocab: list[str] | None = None,
    *,
    tokenizer_kind: str | None = None,
):
    """Fit a legacy character or UTF-8 byte vocabulary on training rows."""
    if tokenizer_kind not in (None, "char", "byte"):
        raise ValueError("tokenizer_kind must be 'char' or 'byte'")
    if retained_vocab is not None:
        is_byte_vocab = retained_vocab == ByteTokenizer().id_to_char
        if tokenizer_kind == "byte":
            return ByteTokenizer.from_vocab(retained_vocab) if is_byte_vocab else ByteTokenizer()
        if tokenizer_kind == "char" and is_byte_vocab:
            raise ValueError("requested tokenizer_kind conflicts with the initial checkpoint")
        if is_byte_vocab:
            return ByteTokenizer.from_vocab(retained_vocab)
        from src.ai.native.checkpoint_transfer import extend_tokenizer
        return extend_tokenizer(train_rows, retained_vocab)
    if tokenizer_kind == "byte":
        return ByteTokenizer()
    texts = [text for row in train_rows for text in (row["prompt"], row["completion"])]
    return CharTokenizer.from_texts(texts)


def build_example(row: dict[str, Any], tokenizer: CharTokenizer):
    prompt_ids = tokenizer.encode(row["prompt"])
    completion_ids = tokenizer.encode(row["completion"])
    prefix_ids = prompt_ids + [SEP_ID]
    all_ids = prefix_ids + completion_ids + [EOS_ID]
    inputs = torch.tensor(all_ids[:-1], dtype=torch.long)
    targets = torch.tensor(all_ids[1:], dtype=torch.long)
    first_completion_target = len(prefix_ids) - 1
    loss_mask = torch.arange(targets.numel()) >= first_completion_target
    return inputs, targets, loss_mask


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


def score_validation(model, rows, tokenizer):
    predictions = [
        model.generate(
            row["prompt"], tokenizer,
            max_new_tokens=max(8, len(row["completion"]) + 2),
        ).strip()
        for row in rows
    ]
    # Repetition is tracked per identical prompt/expected pair, not across
    # unrelated validation rows that happen to receive the same wrong output.
    repeated_counts = compute_repeated_wrong_counts(predictions, rows)
    reward_rows = [
        evaluate_model_candidate(prediction, row["completion"].strip(), repeated_wrong_count=repeated)
        for prediction, row, repeated in zip(predictions, rows, repeated_counts)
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
    train_rows = read_jsonl(ROOT / config.get("train_data", "data/train.jsonl"))
    valid_rows = read_jsonl(ROOT / config.get("valid_data", "data/valid.jsonl"))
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
    torch.set_num_threads(1)

    retained_vocab = initial_checkpoint.get("tokenizer_vocab") if initial_checkpoint is not None else None
    tokenizer = build_tokenizer(
        train_rows,
        retained_vocab=retained_vocab,
        tokenizer_kind=config.get("tokenizer_kind"),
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
        if embedding_dim != int(initial_model_config.get("embedding_dim", -1)) or hidden_dim != int(initial_model_config.get("hidden_dim", -1)):
            raise ValueError("training config embedding_dim/hidden_dim must match --init-checkpoint")
        if attention_io_mode != bool(initial_model_config.get("attention_io_mode", False)):
            raise ValueError("training config attention_io_mode must match --init-checkpoint")
    batch_size = max(1, int(args.batch_size if args.batch_size is not None else config.get("batch_size", 2)))
    epochs = max(1, args.epochs or int(config.get("epochs", 120)))
    learning_rate = float(args.learning_rate if args.learning_rate is not None else config.get("learning_rate", 0.003))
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
            model, tokenizer, init_checkpoint, expected_attention_io_mode=attention_io_mode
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
    context_memory_estimate = estimate_memory_usage(
        model,
        context_tokens=context_budget.context_tokens,
        batch_size=batch_size,
        total_memory_bytes=_total_memory_bytes(),
    )
    reward_control_config = config.get("reward_control", {})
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

    with history_path.open("a", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            model.train()
            order = list(range(len(train_rows)))
            random.shuffle(order)
            epoch_loss_sum, epoch_tokens = 0.0, 0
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
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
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
                    loss = F.cross_entropy(logits[mask], targets[mask])
                elif dataset_sample_weights is None:
                    token_losses = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        targets.reshape(-1),
                        reduction="none",
                    ).reshape_as(targets)
                    mask_values = mask.to(dtype=token_losses.dtype)
                    loss = (
                        token_losses
                        * mask_values
                        * phase_token_weights.to(dtype=token_losses.dtype)
                    ).sum() / mask_values.sum().clamp_min(1.0)
                else:
                    batch_weights = [
                        dataset_sample_weights[index]
                        for index in indices
                    ]
                    loss = weighted_completion_loss(
                        logits, targets, mask, batch_weights,
                        token_weights=phase_token_weights,
                    )
                    evidence_weighted_batches += 1
                    evidence_weighted_examples += len(indices)
                    evidence_weight_spread_total += (
                        max(batch_weights) - min(batch_weights)
                    )
                if model.last_auxiliary_loss is not None:
                    last_expert_stats = model.last_expert_stats
                    if last_expert_stats is not None:
                        expert_stats_batches.append(last_expert_stats)
                    loss = loss + auxiliary_loss_coefficient * model.last_auxiliary_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                token_count = int(mask.sum().item())
                epoch_loss_sum += float(loss.item()) * token_count
                epoch_tokens += token_count

            train_loss = epoch_loss_sum / max(epoch_tokens, 1)
            valid_loss = evaluate_loss(model, valid_rows, tokenizer, batch_size)
            scores = score_validation(model, valid_rows, tokenizer)
            curve_state = curve_controller.observe(scores["total"], epoch=epoch, sample_count=scores["count"])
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
                "train_loss": train_loss, "valid_loss": valid_loss,
                "valid_micro_reward": scores["micro"], "valid_correct_reward": scores["correct"],
                "valid_total_reward": scores["total"],
                "valid_smoothed_reward": curve_state["smoothed_reward"],
                "valid_far_error_penalty": scores["far_penalty"],
                "valid_repeat_penalty": scores["repeat_penalty"], "valid_exact_matches": scores["exact"],
                "valid_examples": scores["count"],
                "dataset_provenance": dataset_provenance,
                "dataset_provenance_status": "provided" if dataset_provenance else "not_provided",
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
                "model_config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embedding_dim": embedding_dim,
                    "hidden_dim": hidden_dim,
                    "attention_io_mode": attention_io_mode,
                    "latent_moe_enabled": latent_moe_enabled,
                    "expert_count": expert_count if latent_moe_enabled else 4,
                    "expert_top_k": expert_top_k if latent_moe_enabled else 2,
                },
                "tokenizer_vocab": tokenizer.id_to_char, "dataset_fingerprint": dataset_fingerprint,
                "dataset_provenance": dataset_provenance,
                "evidence_weighting": record["evidence_weighting"],
                "external_evaluation": record["external_evaluation"],
                "context_budget": record["context_budget"],
                "context_budget_validation": budget_validation,
                "context_phase_weighting": record["context_phase_weighting"],
                "context_memory_estimate": record["context_memory_estimate"],
                "latent_moe": record["latent_moe"],
                "initialization": initialization_report,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch, "metrics": record,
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

    rl_steps = max(0, int(args.rl_steps if args.rl_steps is not None else config.get("rl_steps", 0)))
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
            sample_rows = random.sample(train_rows, k=min(sample_count, len(train_rows)))
            max_new_tokens = max(8, min(24, max(len(row["completion"]) for row in sample_rows) + 2))
            pre_update_model_state = copy.deepcopy(model.state_dict())
            pre_update_optimizer_state = copy.deepcopy(optimizer.state_dict())
            # Environment/task adapters may attach a bounded state potential to
            # each sample. The persistent high-water reserve emits only the new
            # non-negative increment; rows without it receive exactly 0.00.
            progress_rewards = build_progress_rewards(sample_rows, curve_controller, reward_control_config)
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
                progress_reward_scale=float(reward_control_config.get("progress_reward_scale", 0.05)),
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
                "conservative_update": update_decision,
                "reward_curve": curve_state,
                "progress_reward": progress_state["progress_reward"],
                "progress_reward_delta": progress_state["progress_reward_delta"],
                "dataset_provenance": dataset_provenance,
                "dataset_provenance_status": "provided" if dataset_provenance else "not_provided",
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
                "dataset_fingerprint": dataset_fingerprint,
                "dataset_provenance": dataset_provenance,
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
    if rl_steps > 0:
        print("Training method: supervised cross-entropy + optional REINFORCE policy-gradient updates; reward also guides validation and elite selection.")
    else:
        print("Training method: supervised cross-entropy; reward guides validation and elite selection, not gradients (use --rl-steps N to enable REINFORCE).")
    print("Next: python src/evaluate.py")


if __name__ == "__main__":
    main()
