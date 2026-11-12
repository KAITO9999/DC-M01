"""Deterministic tool-result verification, separate from model-output reward."""
from __future__ import annotations

from typing import Any

from src.reward import score_answer


def verify_tool_result(predicted: str, expected: str) -> dict[str, Any]:
    """Verify only a tool-produced result against the independently held target."""
    return {
        **score_answer(predicted, expected),
        "evaluation_channel": "tool_result_verification",
        "evaluator_role": "deterministic_tool_verifier",
        "authority": "tool_result_only",
        "model_reward_authoritative": False,
    }
