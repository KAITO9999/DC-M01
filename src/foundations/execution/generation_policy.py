"""Model-selectable response repetition policy with no token-level penalties.

The mode only conditions the next turn's output strategy. The independent
emergency exact-cycle guard remains active in every mode.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

GENERATION_MODES = frozenset({"balanced", "allow_repetition", "prefer_progress"})


class GenerationPolicyController:
    """Session-scoped policy state; it cannot disable the emergency guard."""

    def __init__(self, mode: str = "balanced") -> None:
        if mode not in GENERATION_MODES:
            raise ValueError("unsupported generation mode")
        self._mode = mode
        self._revision = 0

    @staticmethod
    def _validate_evidence(
        justification: str, evidence: Sequence[str], expected_effect: str
    ) -> None:
        for name, value in (("justification", justification), ("expected_effect", expected_effect)):
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError(f"{name} must be non-empty text up to 512 characters")
        if not isinstance(evidence, (list, tuple)) or not 1 <= len(evidence) <= 5:
            raise ValueError("evidence must contain 1..5 entries")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 512 for item in evidence):
            raise ValueError("evidence entries must be non-empty text up to 512 characters")

    def set_mode(
        self, mode: str, *, justification: str, evidence: Sequence[str], expected_effect: str
    ) -> dict[str, Any]:
        if not isinstance(mode, str) or mode not in GENERATION_MODES:
            raise ValueError("generation mode must be balanced, allow_repetition, or prefer_progress")
        self._validate_evidence(justification, evidence, expected_effect)
        previous = self._mode
        self._mode = mode
        self._revision += 1
        return {
            "status": "ok",
            "previous_mode": previous,
            "mode": self._mode,
            "revision": self._revision,
            "applies_to": "subsequent_turns",
            "logit_penalty_applied": False,
            "sampling_penalty_applied": False,
            "hard_guard": "emergency_exact_cycle_only",
            "guard_can_be_disabled": False,
        }

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "revision": self._revision,
            "available_modes": sorted(GENERATION_MODES),
            "logit_penalty_applied": False,
            "sampling_penalty_applied": False,
            "hard_guard": "emergency_exact_cycle_only",
            "scope": "session; next turn after model proposal",
        }

    def instruction(self) -> str:
        guidance = {
            "balanced": "Use repetition only when the task or code requires it; otherwise make useful progress.",
            "allow_repetition": "Exact repetition is permitted when required by the task; do not invent a repetition merely because it is permitted.",
            "prefer_progress": "Prefer new, non-duplicated information or code steps unless exact repetition is explicitly required.",
        }[self._mode]
        return (
            "\n[DC-M01 CURRENT GENERATION MODE]\n"
            f"Current generation mode: {self._mode}. {guidance} "
            "This is a planning preference only: no token/logit repetition penalty is applied. "
            "The host's emergency exact-cycle guard cannot be disabled.\n"
        )


__all__ = ["GENERATION_MODES", "GenerationPolicyController"]
