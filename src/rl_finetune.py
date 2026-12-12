"""Small, opt-in REINFORCE fine-tuning for DC-M01's verifiable answer task."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch.distributions import Categorical

from src.ai.native.model import EOS_ID, PAD_ID, SEP_ID, CharTokenizer, TinyCharGRU
from src.foundations.evaluation.model_evaluator import evaluate_model_candidate
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.reward_control import progress_reward_from_potential


def sample_rollout(
    model: TinyCharGRU,
    prompt: str,
    tokenizer: CharTokenizer,
    *,
    max_new_tokens: int = 12,
    temperature: float = 1.0,
) -> tuple[str, torch.Tensor, torch.Tensor]:
    """Sample an answer while retaining differentiable token log-probabilities."""
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    model.train()
    token_ids = tokenizer.encode(prompt) + [SEP_ID]
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    selected_ids: list[int] = []
    log_probabilities: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []

    for _ in range(max(1, int(max_new_tokens))):
        logits = model(input_ids)[:, -1, :].clone()
        logits[:, PAD_ID] = -1.0e9
        logits[:, SEP_ID] = -1.0e9
        distribution = Categorical(logits=logits / temperature)
        selected = distribution.sample()
        token_id = int(selected.item())
        log_probabilities.append(distribution.log_prob(selected).squeeze(0))
        entropies.append(distribution.entropy().squeeze(0))
        if token_id == EOS_ID:
            break
        selected_ids.append(token_id)
        next_token = torch.tensor([[token_id]], dtype=torch.long)
        input_ids = torch.cat((input_ids, next_token), dim=1)

    return (
        tokenizer.decode(selected_ids),
        torch.stack(log_probabilities),
        torch.stack(entropies),
    )


def compute_repeated_wrong_counts(
    predictions: list[str],
    rows: list[dict[str, str]],
    history: dict[tuple[str, str], tuple[str, int]] | None = None,
) -> list[int]:
    """Count consecutive identical wrong outputs independently for each prompt."""
    if len(predictions) != len(rows):
        raise ValueError("predictions and rows must have the same length")
    repeat_history = history if history is not None else {}
    counts: list[int] = []
    for prediction, row in zip(predictions, rows):
        key = (str(row["prompt"]), str(row["completion"]).strip())
        expected = key[1]
        candidate = str(prediction).strip()
        if candidate == expected:
            repeat_history.pop(key, None)
            counts.append(0)
            continue
        previous_candidate, previous_count = repeat_history.get(key, ("", -1))
        repeat_count = previous_count + 1 if previous_candidate == candidate else 0
        repeat_history[key] = (candidate, repeat_count)
        counts.append(repeat_count)
    return counts


def compute_reward_advantages(
    rewards: list[float],
    exact_matches: list[bool],
    reward_baseline: float,
    progress_rewards: list[float] | None = None,
    attainment_adjustments: list[float] | None = None,
) -> torch.Tensor:
    """Center outcomes; only verified attainment may shape a non-exact partial result.

    Legacy progress_rewards remain gated on exact success. Signed attainment
    adjustments are trusted host-evaluator outputs and may reward verified partial
    progress or penalize plateau/regression independently of string exact-match.
    """
    if len(rewards) != len(exact_matches) or not rewards:
        raise ValueError("rewards and exact_matches must have the same non-zero length")
    if progress_rewards is not None and attainment_adjustments is not None:
        raise ValueError("provide progress_rewards or attainment_adjustments, not both")
    if progress_rewards is None:
        progress_rewards = [0.0] * len(rewards)
    if len(progress_rewards) != len(rewards):
        raise ValueError("progress_rewards must match rewards")
    if attainment_adjustments is None:
        attainment_adjustments = [0.0] * len(rewards)
    if len(attainment_adjustments) != len(rewards):
        raise ValueError("attainment_adjustments must match rewards")
    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    baseline_tensor = torch.tensor(float(reward_baseline), dtype=torch.float32)
    if not bool(torch.isfinite(reward_tensor).all().item()) or not bool(torch.isfinite(baseline_tensor).item()):
        raise ValueError("rewards and baseline must be finite")
    advantages = torch.clamp(reward_tensor - baseline_tensor, min=-1.0, max=1.0)
    exact_mask = torch.tensor(exact_matches, dtype=torch.bool)
    advantages = torch.where(exact_mask, advantages, torch.minimum(advantages, torch.zeros_like(advantages)))
    progress_tensor = torch.tensor(progress_rewards, dtype=torch.float32)
    if (not bool(torch.isfinite(progress_tensor).all().item())
            or bool((progress_tensor < 0).any().item())
            or bool((progress_tensor > 0.25).any().item())):
        raise ValueError("progress_rewards must be finite and in [0, 0.25]")
    # Progress bonuses and positive attainment shaping apply only to successful
    # rollouts. Negative attainment adjustments (plateau/regression) remain active
    # for every rollout, so a failed answer cannot earn a bonus but can be penalized.
    attainment_tensor = torch.tensor(attainment_adjustments, dtype=torch.float32)
    if (not bool(torch.isfinite(attainment_tensor).all().item())
            or bool((attainment_tensor < -0.5).any().item())
            or bool((attainment_tensor > 0.5).any().item())):
        raise ValueError("attainment_adjustments must be finite and in [-0.5, 0.5]")
    if bool((progress_tensor > 0).any().item()) and bool((attainment_tensor != 0).any().item()):
        raise ValueError("progress and attainment shaping cannot be combined")
    success_progress = torch.where(exact_mask, progress_tensor, torch.zeros_like(progress_tensor))
    positive_attainment = torch.clamp(attainment_tensor, min=0.0)
    negative_attainment = torch.clamp(attainment_tensor, max=0.0)
    return torch.clamp(
        advantages + success_progress + positive_attainment + negative_attainment,
        min=-1.5,
        max=1.25,
    )


def reinforce_step(
    model: TinyCharGRU,
    optimizer: torch.optim.Optimizer,
    rows: list[dict[str, str]],
    tokenizer: CharTokenizer,
    *,
    reward_baseline: float = 0.0,
    temperature: float = 1.0,
    entropy_coefficient: float = 0.01,
    max_new_tokens: int = 12,
    repeat_history: dict[tuple[str, str], tuple[str, int]] | None = None,
    progress_potentials: list[tuple[float | None, float]] | None = None,
    progress_rewards: list[float] | None = None,
    attainment_adjustments: list[float] | None = None,
    progress_reward_scale: float = 0.05,
    freeze_policy: FeatureFreezeController | None = None,
) -> dict[str, Any]:
    """Perform one clipped REINFORCE update.

    Progress potentials/rewards are optional evaluator measurements and only
    increase successful-rollout reward. Signed attainment adjustments must come
    from the host-evaluated RewardCurveController: verified partial progress and
    terminal success can reward non-exact strings, while plateau/regression penalties
    apply to any rollout.
    """
    if not rows:
        raise ValueError("at least one rollout row is required")
    if (not math.isfinite(float(progress_reward_scale))
            or not 0.0 <= float(progress_reward_scale) <= 0.25):
        raise ValueError("progress_reward_scale must be in [0, 0.25]")
    if progress_potentials is not None and len(progress_potentials) != len(rows):
        raise ValueError("progress_potentials must match rollout rows")
    if progress_rewards is not None and len(progress_rewards) != len(rows):
        raise ValueError("progress_rewards must match rollout rows")
    if attainment_adjustments is not None and len(attainment_adjustments) != len(rows):
        raise ValueError("attainment_adjustments must match rollout rows")
    if attainment_adjustments is not None:
        for adjustment in attainment_adjustments:
            if (isinstance(adjustment, bool) or not isinstance(adjustment, (int, float))
                    or not math.isfinite(float(adjustment))
                    or not -0.5 <= float(adjustment) <= 0.5):
                raise ValueError("each attainment adjustment must be finite and in [-0.5, 0.5]")
    if progress_potentials is not None and progress_rewards is not None:
        raise ValueError("provide progress_potentials or progress_rewards, not both")
    if attainment_adjustments is not None and (
        progress_potentials is not None or progress_rewards is not None
    ):
        raise ValueError("attainment_adjustments cannot be combined with progress shaping")

    rollouts = [
        sample_rollout(
            model,
            row["prompt"],
            tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        for row in rows
    ]

    rewards: list[float] = []
    base_rewards: list[float] = []
    applied_progress_rewards: list[float] = []
    applied_attainment_adjustments: list[float] = []
    repeat_counts = compute_repeated_wrong_counts([item[0] for item in rollouts], rows, repeat_history)
    for index, ((prediction, _, _), row, repeated_wrong_count) in enumerate(zip(rollouts, rows, repeat_counts)):
        base_reward = float(evaluate_model_candidate(
            prediction, row["completion"].strip(), repeated_wrong_count=repeated_wrong_count
        )["total_reward"])
        progress = 0.0
        if progress_rewards is not None:
            progress = float(progress_rewards[index])
            if (not torch.isfinite(torch.tensor(progress)).item()
                    or not 0.0 <= progress <= float(progress_reward_scale)):
                raise ValueError("progress_rewards must be finite, non-negative, and within the configured cap")
        elif progress_potentials is not None:
            previous, current = progress_potentials[index]
            progress = progress_reward_from_potential(
                previous, current, scale=progress_reward_scale
            )["progress_reward"]
        exact = prediction.strip() == row["completion"].strip()
        shaped = 1.0 if exact else min(0.0, base_reward)
        applied_progress_rewards.append(progress if exact else 0.0)
        attainment_adjustment = 0.0
        if attainment_adjustments is not None:
            raw_adjustment = attainment_adjustments[index]
            if (isinstance(raw_adjustment, bool) or not isinstance(raw_adjustment, (int, float))
                    or not math.isfinite(float(raw_adjustment))
                    or not -0.5 <= float(raw_adjustment) <= 0.5):
                raise ValueError("each attainment adjustment must be finite and in [-0.5, 0.5]")
            attainment_adjustment = float(raw_adjustment)
        applied_attainment_adjustments.append(attainment_adjustment)
        base_rewards.append(base_reward)
        rewards.append(max(-1.0, min(1.0, shaped)))

    exact_matches = [prediction.strip() == row["completion"].strip()
                     for (prediction, _, _), row in zip(rollouts, rows)]
    advantages = compute_reward_advantages(
        base_rewards,
        exact_matches,
        reward_baseline,
        progress_rewards=None if attainment_adjustments is not None else applied_progress_rewards,
        attainment_adjustments=applied_attainment_adjustments if attainment_adjustments is not None else None,
    )
    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    policy_terms = []
    entropy_terms = []
    for advantage, (_, log_probs, entropies) in zip(advantages, rollouts):
        # Mean token log-probability keeps long sampled strings from dominating solely by length.
        policy_terms.append(-advantage.detach() * log_probs.mean())
        entropy_terms.append(entropies.mean())

    policy_loss = torch.stack(policy_terms).mean()
    entropy = torch.stack(entropy_terms).mean()
    loss = policy_loss - float(entropy_coefficient) * entropy
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("REINFORCE loss became non-finite")

    policy = freeze_policy or FeatureFreezeController()
    policy.require_enabled("model.student_training")
    policy.require_enabled("model.weight_mutation")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    mean_reward = float(reward_tensor.mean().item())
    updated_baseline = 0.9 * float(reward_baseline) + 0.1 * mean_reward
    return {
        "policy_loss": float(policy_loss.detach().item()),
        "entropy": float(entropy.detach().item()),
        "mean_reward": mean_reward,
        "mean_base_reward": sum(base_rewards) / len(base_rewards),
        "min_reward": float(reward_tensor.min().item()),
        "max_reward": float(reward_tensor.max().item()),
        "reward_baseline": updated_baseline,
        "mean_progress_reward": sum(applied_progress_rewards) / len(applied_progress_rewards),
        "mean_attainment_adjustment": sum(applied_attainment_adjustments) / len(applied_attainment_adjustments),
        "mean_attainment_penalty": sum(max(0.0, -value) for value in applied_attainment_adjustments) / len(applied_attainment_adjustments),
        "mean_attainment_bonus": sum(max(0.0, value) for value in applied_attainment_adjustments) / len(applied_attainment_adjustments),
        "rollouts": len(rollouts),
        "exact_matches": sum(exact_matches),
        "predictions": [prediction for prediction, _, _ in rollouts],
        "exact_match_flags": exact_matches,
        "positive_advantage_non_exact": sum(
            1 for advantage, exact in zip(advantages.tolist(), exact_matches)
            if not exact and advantage > 0.0
        ),
    }
