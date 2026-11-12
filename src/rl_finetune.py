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
) -> torch.Tensor:
    """Center outcome rewards; only an explicit non-negative progress signal can lift a wrong answer's advantage."""
    if len(rewards) != len(exact_matches) or not rewards:
        raise ValueError("rewards and exact_matches must have the same non-zero length")
    if progress_rewards is None:
        progress_rewards = [0.0] * len(rewards)
    if len(progress_rewards) != len(rewards):
        raise ValueError("progress_rewards must match rewards")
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
    # A verified environment-progress signal may contribute a small positive
    # advantage even while the final answer remains wrong. The answer reward
    # itself stays non-positive for incorrect outputs.
    return torch.clamp(advantages + progress_tensor, min=-1.0, max=1.0)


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
    progress_reward_scale: float = 0.05,
    freeze_policy: FeatureFreezeController | None = None,
) -> dict[str, Any]:
    """Perform one clipped REINFORCE update.

    Progress potentials/rewards are optional environment-state measurements,
    not target answers. The final outcome reward for a wrong answer remains
    non-positive; verified progress may add a bounded policy advantage.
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
    if progress_potentials is not None and progress_rewards is not None:
        raise ValueError("provide progress_potentials or progress_rewards, not both")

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
        shaped = base_reward + progress
        if prediction.strip() != row["completion"].strip():
            shaped = min(0.0, shaped)
        else:
            shaped = 1.0
        applied_progress_rewards.append(progress)
        base_rewards.append(base_reward)
        rewards.append(max(-1.0, min(1.0, shaped)))

    exact_matches = [prediction.strip() == row["completion"].strip()
                     for (prediction, _, _), row in zip(rollouts, rows)]
    advantages = compute_reward_advantages(
        base_rewards, exact_matches, reward_baseline, progress_rewards=applied_progress_rewards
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
        "rollouts": len(rollouts),
        "exact_matches": sum(exact_matches),
        "predictions": [prediction for prediction, _, _ in rollouts],
        "exact_match_flags": exact_matches,
        "positive_advantage_non_exact": sum(
            1 for advantage, exact in zip(advantages.tolist(), exact_matches)
            if not exact and advantage > 0.0
        ),
    }
