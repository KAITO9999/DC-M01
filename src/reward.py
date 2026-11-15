"""Outcome-first reward with bounded, precision-safe answer scoring."""
from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, localcontext
from difflib import SequenceMatcher

MICRO_REWARD_WEIGHT = 0.05
EXACT_ANSWER_REWARD = 1.0
FAR_ERROR_PENALTY_MAX = 0.85
REPEAT_PENALTY_STEP = 0.05
REPEAT_PENALTY_MAX = 0.2
MAX_ANSWER_CHARS = 2048
SUCCESS_LATENCY_MULTIPLIER_POINTS_MS = (
    (0, 1.0),
    (10_000, 1.0),
    (30_000, 0.8),
    (60_000, 0.6),
    (600_000, 0.5),
    (1_200_000, 0.4),
    (2_400_000, 0.3),
    (3_600_000, 0.2),
)


def apply_success_latency_decay(reward: float, *, elapsed_ms: float) -> dict[str, float]:
    """Apply the user-defined piecewise-linear efficiency schedule to positive reward only.

    The multiplier is 100% through 10 seconds, interpolates linearly between
    the configured anchors, and stays at 20% from 60 minutes onward. Failure
    and neutral reward values are returned unchanged.
    """
    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(float(reward)):
        raise ValueError("reward must be a finite number")
    if (isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float))
            or not math.isfinite(float(elapsed_ms)) or elapsed_ms < 0.0):
        raise ValueError("elapsed_ms must be a finite non-negative number")
    raw = float(reward)
    elapsed = float(elapsed_ms)
    points = SUCCESS_LATENCY_MULTIPLIER_POINTS_MS
    if elapsed <= points[0][0]:
        multiplier = points[0][1]
    elif elapsed >= points[-1][0]:
        multiplier = points[-1][1]
    else:
        multiplier = points[-1][1]
        for index in range(len(points) - 1):
            left_ms, left_value = points[index]
            right_ms, right_value = points[index + 1]
            if left_ms <= elapsed <= right_ms:
                fraction = (elapsed - left_ms) / (right_ms - left_ms)
                multiplier = left_value + (right_value - left_value) * fraction
                break
    adjusted = raw * multiplier if raw > 0.0 else raw
    return {
        "raw_reward": raw,
        "latency_multiplier": multiplier if raw > 0.0 else 1.0,
        "adjusted_reward": adjusted,
    }


def _edit_distance(left: str, right: str) -> int:
    # Keep only one DP row; answer length is capped before this is called.
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, start=1):
        current = [row]
        for column, char_right in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def _numeric_pair(prediction: str, target: str) -> tuple[Decimal, Decimal] | None:
    try:
        left, right = Decimal(prediction), Decimal(target)
    except (InvalidOperation, ValueError):
        return None
    if not left.is_finite() or not right.is_finite():
        return None
    return left, right


def _distance(prediction: str, target: str) -> float:
    """Relative numeric error; otherwise normalized Levenshtein distance.

    Decimal avoids float64 aliases such as 9007199254740992 == 9007199254740993.
    """
    pair = _numeric_pair(prediction, target)
    if pair is not None:
        left, right = pair
        try:
            with localcontext() as context:
                context.prec = 64
                value = abs(left - right) / max(abs(right), Decimal(1))
                return float(min(Decimal(1), value))
        except (InvalidOperation, ArithmeticError, OverflowError):
            return 1.0
    denominator = max(len(prediction), len(target), 1)
    return min(1.0, _edit_distance(prediction, target) / denominator)


def answer_error_key(answer: str) -> str:
    """Canonical key for detecting recurrence of the same wrong answer.

    Numeric formatting differences (for example, 12 vs 12.0) and harmless
    whitespace/case differences do not create a new error category.
    """
    normalized = " ".join(str(answer).casefold().split())
    try:
        numeric = Decimal(normalized)
    except (InvalidOperation, ValueError):
        numeric = None
    if numeric is not None and numeric.is_finite():
        if numeric == 0:
            return "number:0"
        with localcontext() as context:
            context.prec = max(64, len(numeric.as_tuple().digits) + 8)
            return "number:" + str(numeric.normalize())
    return "text:" + normalized


def progress_between_answers(previous: str | None, current: str, expected: str) -> float:
    """Return normalized error reduction; positive means closer to ground truth.

    This is an auxiliary within-task progress signal. It is not an outcome reward
    and cannot turn an incorrect terminal answer into a positive result.
    """
    if previous is None:
        return 0.0
    before = _distance(str(previous).strip(), str(expected).strip())
    after = _distance(str(current).strip(), str(expected).strip())
    return max(-1.0, min(1.0, before - after))


def score_answer(predicted: str, expected: str, *, repeated_wrong_count: int = 0) -> dict[str, float | bool | int]:
    """Exact answer is the only positive outcome reward.

    repeated_wrong_count must count repeats of the same wrong answer for the same
    task, not unrelated mistakes. Progress between distinct guesses is reported
    separately by progress_between_answers.
    """
    prediction, target = str(predicted).strip(), str(expected).strip()
    if len(prediction) > MAX_ANSWER_CHARS or len(target) > MAX_ANSWER_CHARS:
        raise ValueError(f"answers may not exceed {MAX_ANSWER_CHARS} characters")
    if isinstance(repeated_wrong_count, bool) or not isinstance(repeated_wrong_count, int):
        raise ValueError("repeated_wrong_count must be an integer")  # noqa: TRY004 -- preserve established ValueError validation API.
    if repeated_wrong_count < 0:
        raise ValueError("repeated_wrong_count must be non-negative")
    repeat_count = repeated_wrong_count
    similarity = SequenceMatcher(a=prediction, b=target, autojunk=False).ratio()
    exact = prediction == target
    pair = _numeric_pair(prediction, target)
    numeric_equivalent = bool(pair is not None and pair[0] == pair[1])
    distance = _distance(prediction, target)
    correct_reward = float(exact)
    far_penalty = 0.0 if exact else FAR_ERROR_PENALTY_MAX * distance
    effective_repeat_count = 0 if exact else repeat_count
    repeat_penalty = min(REPEAT_PENALTY_MAX, effective_repeat_count * REPEAT_PENALTY_STEP)
    # Similarity is a progress signal relative to a zero ceiling, not a positive
    # reward by itself. This prevents REINFORCE from reinforcing a wrong answer.
    total_reward = (
        EXACT_ANSWER_REWARD if exact else
        MICRO_REWARD_WEIGHT * (similarity - 1.0) - far_penalty - repeat_penalty
    )
    return {
        "micro_reward": similarity,
        "character_similarity": similarity,
        "correct_reward": correct_reward,
        "distance": distance,
        "numeric_equivalent_non_exact": numeric_equivalent and not exact,
        "far_error_penalty": far_penalty,
        "repeated_wrong_count": effective_repeat_count,
        "repeat_penalty": repeat_penalty,
        "total_reward": total_reward,
        "exact_match": exact,
    }


def reward_level_for_outcome(
    predicted: str, expected: str, *, execution_ok: bool = True, verified_partial: bool = False,
    repeated_wrong_count: int = 0,
) -> float:
    """Return the four-level agent-facing reward without rewarding mere similarity.

    +1 is exact verification; +0.5 requires an explicit external partial-success
    verifier; wrong answers map to -0.5/-1 by bounded score severity; execution
    failures are -1. Similarity alone can never create positive reward.
    """
    if not execution_ok:
        return -1.0
    if not isinstance(verified_partial, bool):
        raise ValueError("verified_partial must be boolean")  # noqa: TRY004 -- preserve established ValueError validation API.
    result = score_answer(predicted, expected, repeated_wrong_count=repeated_wrong_count)
    if result["exact_match"]:
        return 1.0
    if verified_partial:
        return 0.5
    from src.foundations.learning.memory import quantize_feedback_level
    return quantize_feedback_level(max(-1.0, min(0.0, float(result["total_reward"]))))
