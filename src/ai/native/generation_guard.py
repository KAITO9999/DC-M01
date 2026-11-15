"""Emergency-only detection of exact short-period generation loops.

This is deliberately not a repetition penalty: it never changes logits or
probabilities. It only terminates an output after a long, exact, non-newline
cycle is detected, leaving normal code and intentional repetition untouched.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from typing import Any

DEFAULT_MIN_GENERATED_TOKENS = 256
DEFAULT_MIN_CYCLES = 24
DEFAULT_MAX_PERIOD_TOKENS = 10


def _validate_threshold(name: str, value: int, lower: int, upper: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")


def _validate_window(min_generated_tokens: int, min_cycles: int, max_period_tokens: int) -> None:
    _validate_threshold("min_generated_tokens", min_generated_tokens, 1, 65_536)
    _validate_threshold("min_cycles", min_cycles, 2, 10_000)
    _validate_threshold("max_period_tokens", max_period_tokens, 1, 256)
    if min_cycles * max_period_tokens > 65_536:
        raise ValueError("min_cycles * max_period_tokens cannot exceed 65536 retained tokens")


def detect_pathological_cycle(
    token_ids: Iterable[int],
    *,
    line_break_token_ids: AbstractSet[int] | None = None,
    min_generated_tokens: int = DEFAULT_MIN_GENERATED_TOKENS,
    min_cycles: int = DEFAULT_MIN_CYCLES,
    max_period_tokens: int = DEFAULT_MAX_PERIOD_TOKENS,
    generated_token_count: int | None = None,
) -> dict[str, Any] | None:
    """Return evidence for a long exact token cycle, otherwise None.

    Only the recent bounded suffix is inspected. Any candidate period that
    contains a line-break token is ignored, protecting repeated multiline code.
    """
    if isinstance(token_ids, (str, bytes)):
        raise TypeError("token_ids must be an iterable of integer token IDs")
    _validate_window(min_generated_tokens, min_cycles, max_period_tokens)
    if generated_token_count is not None:
        _validate_threshold("generated_token_count", generated_token_count, 0, 10_000_000)
    values: deque[int] = deque(maxlen=max_period_tokens * min_cycles)
    observed_count = 0
    try:
        for value in token_ids:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("token_ids must contain non-negative integers")
            values.append(value)
            observed_count += 1
    except TypeError as exc:
        raise TypeError("token_ids must be an iterable of integer token IDs") from exc
    if generated_token_count is not None and generated_token_count < observed_count:
        raise ValueError("generated_token_count cannot be smaller than the supplied token sequence")
    line_breaks = set(line_break_token_ids or ())
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in line_breaks):
        raise ValueError("line_break_token_ids must contain non-negative integers")

    total_count = observed_count if generated_token_count is None else generated_token_count
    if total_count < min_generated_tokens:
        return None

    suffix = list(values)
    for period in range(1, min(max_period_tokens, len(suffix) // min_cycles) + 1):
        window_size = period * min_cycles
        candidate = suffix[-window_size:]
        pattern = candidate[:period]
        if line_breaks.intersection(pattern):
            continue
        if all(candidate[index] == pattern[index % period] for index in range(window_size)):
            return {
                "reason": "pathological_exact_token_cycle",
                "period_tokens": period,
                "cycles": min_cycles,
                "window_tokens": window_size,
                "generated_tokens": total_count,
                "logit_penalty_applied": False,
            }
    return None


class GenerationCycleGuard:
    """Incremental bounded-memory wrapper for use inside token generation loops."""

    def __init__(
        self,
        *,
        line_break_token_ids: AbstractSet[int] | None = None,
        min_generated_tokens: int = DEFAULT_MIN_GENERATED_TOKENS,
        min_cycles: int = DEFAULT_MIN_CYCLES,
        max_period_tokens: int = DEFAULT_MAX_PERIOD_TOKENS,
    ) -> None:
        _validate_window(min_generated_tokens, min_cycles, max_period_tokens)
        self.line_break_token_ids = set(line_break_token_ids or ())
        self.min_generated_tokens = min_generated_tokens
        self.min_cycles = min_cycles
        self.max_period_tokens = max_period_tokens
        self.generated_count = 0
        self._recent: deque[int] = deque(
            maxlen=max(min_generated_tokens, min_cycles * max_period_tokens)
        )

    def push(self, token_id: int) -> dict[str, Any] | None:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("token_id must be a non-negative integer")
        self.generated_count += 1
        self._recent.append(token_id)
        return detect_pathological_cycle(
            self._recent,
            line_break_token_ids=self.line_break_token_ids,
            min_generated_tokens=self.min_generated_tokens,
            min_cycles=self.min_cycles,
            max_period_tokens=self.max_period_tokens,
            generated_token_count=self.generated_count,
        )


__all__ = [
    "DEFAULT_MAX_PERIOD_TOKENS",
    "DEFAULT_MIN_CYCLES",
    "DEFAULT_MIN_GENERATED_TOKENS",
    "GenerationCycleGuard",
    "detect_pathological_cycle",
]
