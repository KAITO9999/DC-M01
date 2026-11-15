"""Bounded model-proposed logical-memory actions.

Model output is untrusted. This gateway accepts only a tiny allowlist and
routes every mutation through MemoryReallocationController's host validation.
It never exposes shell, filesystem, network, or physical-memory operations.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from src.foundations.execution.generation_policy import (
    GENERATION_MODES,
    GenerationPolicyController,
)
from src.foundations.memory.workspace import LAYOUTS
from src.memory_reallocation import MemoryReallocationController

_OPEN = "<dcm_memory_actions>"
_CLOSE = "</dcm_memory_actions>"
_MAX_BLOCK_BYTES = 8 * 1024
_MAX_ACTIONS = 3
_ALLOWED = {"inspect_state", "reconfigure_layout", "write_slot", "clear_scratch", "set_generation_policy"}


def memory_action_instruction(current_generation_mode: str = "balanced") -> str:
    if current_generation_mode not in GENERATION_MODES:
        raise ValueError("current_generation_mode is unsupported")
    example = {
        "actions": [{
            "action": "write_slot",
            "key": "scratch",
            "value": {
                "content": "temporary note",
                "ephemeral": True,
                "expires_after_turns": 1,
            },
            "justification": "Keep a short-lived intermediate result.",
            "evidence": ["The model_scratch slot is empty."],
            "expected_effect": "Store a bounded temporary note without overwriting existing memory.",
        }]
    }
    return (
        "\n[DC-M01 MEMORY ACTION CHANNEL] Optional: when a temporary logical-memory "
        "operation is necessary, append one <dcm_memory_actions> JSON block with "
        "an actions array. Allowed actions: inspect_state, reconfigure_layout, "
        "write_slot (key plan or scratch only), clear_scratch, set_generation_policy "
        "(mode balanced, allow_repetition, prefer_progress). Current generation mode: "
        f"{current_generation_mode}. A generation policy affects subsequent turns only. "
        "It never applies repetition penalties and cannot disable the emergency exact-cycle guard. "
        "Use inspect_state to retrieve the host-provided capability and safety contract. "
        "For self-improvement, record a plan with hypothesis, baseline, measurable metric, "
        "test procedure, and rollback condition; plan-slot writes require those five fields. "
        "Wait for host-measured results before claiming an improvement. "
        "Model scratch is stored in a separate host-owned model_scratch slot, not the runtime scratch slot. "
        "Scratch writes require an empty model_scratch slot and a value object with content, "
        "ephemeral=true, and expires_after_turns from 1 to 3; overwriting occupied scratch is forbidden. "
        "clear_scratch maps only to the model_scratch slot and must be a standalone action after a separate inspect_state confirms "
        "scratch_clear_allowed=true. The model cannot directly mutate active weights or promote checkpoints. "
        "Every mutation must include justification, evidence, expected_effect. Example: "
        f"<dcm_memory_actions>{json.dumps(example, ensure_ascii=False, separators=(',', ':'))}</dcm_memory_actions>. "
        "Do not emit a block when no memory operation is needed. These actions never access OS RAM."
    )



def parse_model_memory_actions(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Remove one structured control block and return its validated JSON actions."""
    if not isinstance(text, str):
        raise TypeError("model output must be a string")
    if _OPEN not in text:
        return text.strip(), []
    if text.count(_OPEN) != 1 or text.count(_CLOSE) != 1:
        raise ValueError("model output must contain exactly one complete memory-action block")
    start = text.index(_OPEN)
    end = text.index(_CLOSE, start + len(_OPEN))
    if end < start:
        raise ValueError("memory-action block is malformed")
    payload_text = text[start + len(_OPEN):end].strip()
    if len(payload_text.encode("utf-8")) > _MAX_BLOCK_BYTES:
        raise ValueError("memory-action block exceeds 8 KiB")
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"memory-action block contains invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or set(payload) != {"actions"}:
        raise ValueError("memory-action payload must contain only the actions field")
    actions = payload.get("actions")
    if not isinstance(actions, list) or len(actions) > _MAX_ACTIONS:
        raise ValueError("memory-action payload must contain at most three actions")
    for action in actions:
        if not isinstance(action, dict) or action.get("action") not in _ALLOWED:
            raise ValueError("memory-action payload contains an unsupported action")
    answer = (text[:start] + text[end + len(_CLOSE):]).strip()
    return answer, actions


class ModelMemoryActionGateway:
    """Validate and execute model actions against the logical workspace only."""

    def __init__(
        self,
        controller: MemoryReallocationController,
        *,
        generation_policy_controller: GenerationPolicyController | None = None,
    ) -> None:
        if not isinstance(controller, MemoryReallocationController):
            raise TypeError("controller must be a MemoryReallocationController")
        if generation_policy_controller is not None and not isinstance(
            generation_policy_controller, GenerationPolicyController
        ):
            raise TypeError("generation_policy_controller must be a GenerationPolicyController or None")
        self.controller = controller
        self.generation_policy_controller = generation_policy_controller

    @staticmethod
    def _validate(action: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(action, Mapping) or action.get("action") not in _ALLOWED:
            raise ValueError("model memory action is not permitted")
        normalized = dict(action)
        kind = normalized["action"]
        if kind == "inspect_state" and set(normalized) != {"action"}:
            raise ValueError("inspect_state does not accept additional fields")
        if kind == "reconfigure_layout" and normalized.get("layout") not in LAYOUTS:
            raise ValueError("model memory layout is not permitted")
        if kind == "set_generation_policy":
            if normalized.get("mode") not in GENERATION_MODES:
                raise ValueError("model generation policy mode is not permitted")
            allowed_fields = {"action", "mode", "justification", "evidence", "expected_effect"}
            if set(normalized) - allowed_fields:
                raise ValueError("generation policy action contains unexpected fields")
        if kind == "write_slot" and normalized.get("key") not in {"plan", "scratch"}:
            raise ValueError("model write_slot key is not permitted")
        if kind == "write_slot" and normalized.get("key") == "plan":
            plan = normalized.get("value")
            required = {"hypothesis", "baseline", "metric", "test", "rollback"}
            if not isinstance(plan, dict) or not required.issubset(plan):
                raise ValueError("model plan writes require a structured plan with hypothesis, baseline, metric, test, and rollback")
            if any(not isinstance(plan[field], str) or not plan[field].strip() or len(plan[field]) > 512 for field in required):
                raise ValueError("model structured plan fields must be non-empty strings of at most 512 characters")
        if kind == "write_slot" and normalized.get("key") == "scratch":
            scratch = normalized.get("value")
            if not isinstance(scratch, dict) or scratch.get("ephemeral") is not True:
                raise ValueError("model scratch writes require an explicitly ephemeral value object")
            ttl = scratch.get("expires_after_turns")
            content = scratch.get("content")
            if isinstance(ttl, bool) or not isinstance(ttl, int) or not 1 <= ttl <= 3:
                raise ValueError("ephemeral scratch requires expires_after_turns between 1 and 3")
            if not isinstance(content, str) or not content.strip() or len(content) > 512:
                raise ValueError("ephemeral scratch content must be a non-empty string of at most 512 characters")
        if kind == "clear_scratch":
            normalized.pop("key", None)
            normalized.pop("value", None)
        return normalized

    @staticmethod
    def _scratch_is_clearable(value: Any) -> bool:
        if not isinstance(value, dict) or value.get("ephemeral") is not True:
            return False
        ttl = value.get("expires_after_turns")
        content = value.get("content")
        return (
            isinstance(ttl, int)
            and not isinstance(ttl, bool)
            and 1 <= ttl <= 3
            and isinstance(content, str)
            and bool(content.strip())
            and len(content) <= 512
        )

    def apply(self, actions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(actions, (list, tuple)) or len(actions) > _MAX_ACTIONS:
            raise ValueError("actions must contain at most three items")
        normalized = [self._validate(action) for action in actions]
        # Validate the complete proposal set before the first mutation.
        scratch_writes = [
            action for action in normalized
            if action["action"] == "write_slot" and action.get("key") == "scratch"
        ]
        if len(scratch_writes) > 1:
            raise ValueError("a model action block may contain at most one scratch write")
        if scratch_writes and self.controller.workspace.read("model_scratch") is not None:
            raise PermissionError("model_scratch is occupied; inspect and clear eligible ephemeral scratch in a separate turn")
        if any(action["action"] == "clear_scratch" for action in normalized):
            if len(normalized) != 1:
                raise ValueError("clear_scratch must be a standalone action after a separate inspect_state")
            scratch = self.controller.workspace.read("model_scratch")
            if not self._scratch_is_clearable(scratch):
                raise PermissionError("scratch is not explicitly marked ephemeral with an eligible TTL")
        for action in normalized:
            if action["action"] != "inspect_state":
                required = ("justification", "evidence", "expected_effect")
                if any(key not in action for key in required):
                    raise ValueError("mutating model actions require justification, evidence, and expected_effect")
        results = []
        for action in normalized:
            if action["action"] == "set_generation_policy":
                if self.generation_policy_controller is None:
                    raise PermissionError("model generation policy control is not configured")
                results.append(self.generation_policy_controller.set_mode(
                    action["mode"],
                    justification=action["justification"],
                    evidence=action["evidence"],
                    expected_effect=action["expected_effect"],
                ))
            elif action["action"] == "inspect_state":
                result = self.controller.apply_action(action, actor="model")
                result["system_capabilities"] = {
                    "memory_actions": ["inspect_state", "reconfigure_layout", "write_slot", "clear_scratch"],
                    "generation_policy": {
                        "available": self.generation_policy_controller is not None,
                        "modes": sorted(GENERATION_MODES),
                        "effect": "subsequent_turn_prompt_conditioning_only",
                        "logit_or_sampling_penalty": False,
                    },
                    "hard_guards": {
                        "exact_cycle_guard": "host_controlled_emergency_only",
                        "model_can_disable": False,
                    },
                    "scratch_write_allowed": self.controller.workspace.read("model_scratch") is None,
                    "scratch_clear_allowed": self._scratch_is_clearable(
                        self.controller.workspace.read("model_scratch")
                    ),
                    "weight_control": {
                        "direct_model_weight_mutation": False,
                        "checkpoint_promotion": "host_controlled",
                    },
                    "self_improvement_protocol": [
                        "state a falsifiable hypothesis",
                        "record a baseline and held-out metric",
                        "request a bounded host-executed experiment",
                        "compare quality, latency, resource use, and regressions",
                        "rollback unless the measured result improves the target without violating invariants",
                    ],
                }
                if self.generation_policy_controller is not None:
                    result["generation_policy"] = self.generation_policy_controller.describe()
                results.append(result)
            else:
                controller_action = dict(action)
                if controller_action["action"] == "write_slot" and controller_action.get("key") == "scratch":
                    controller_action["key"] = "model_scratch"
                elif controller_action["action"] == "clear_scratch":
                    controller_action["action"] = "clear_model_scratch"
                results.append(self.controller.apply_action(controller_action, actor="model"))
        return results


def record_model_memory_plan(memory_core: Any, actions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Persist model proposals as unverified plan entries before host execution."""
    checklist = []
    for index, action in enumerate(actions):
        kind = str(action.get("action", "unknown"))
        is_generation_policy = kind == "set_generation_policy"
        success_criteria = {"host_validation": True, "execution_audited": True}
        if is_generation_policy:
            success_criteria.update({
                "no_logit_penalty": True,
                "emergency_guard_remains_enabled": True,
            })
        checklist.append({
            "title": f"Model {'generation policy' if is_generation_policy else 'memory'} proposal: {kind} #{index + 1}",
            "action": {"op": "generation.set_mode" if is_generation_policy else f"memory.{kind}", "arguments": dict(action)},
            "success_criteria": success_criteria,
            "stage": "EXECUTE",
        })
    return memory_core.record_model_plan(
        decomposition_required=bool(checklist),
        interpretation="The model proposed bounded logical-memory and/or generation-policy operations." if checklist else None,
        checklist=checklist,
        metadata_received=True,
    )


__all__ = [
    "ModelMemoryActionGateway", "memory_action_instruction",
    "parse_model_memory_actions", "record_model_memory_plan",
]
