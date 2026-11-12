"""Model-output evaluation channel; never represents tool or external review."""
from __future__ import annotations

from typing import Any

from src.reward import reward_level_for_outcome, score_answer


def evaluate_model_candidate(
    predicted: str, expected: str, *, repeated_wrong_count: int = 0,
) -> dict[str, Any]:
    """Score the model's own proposed answer, before any tool correction."""
    return {
        **score_answer(predicted, expected, repeated_wrong_count=repeated_wrong_count),
        "evaluation_channel": "model_candidate",
        "evaluator_role": "model_output_diagnostic",
        "authority": "model_action_only",
    }


def evaluate_model_outcome(
    predicted: str, expected: str, *, execution_ok: bool = True,
    verified_partial: bool = False, repeated_wrong_count: int = 0,
) -> dict[str, Any]:
    """Create the bounded learning outcome for a model-generated answer."""
    return {
        "reward_level": reward_level_for_outcome(
            predicted, expected, execution_ok=execution_ok,
            verified_partial=verified_partial,
            repeated_wrong_count=repeated_wrong_count,
        ),
        "evaluation_channel": "model_candidate",
        "evaluator_role": "model_output_diagnostic",
        "authority": "model_action_only",
    }
