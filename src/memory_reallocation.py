"""Auditable, bounded control plane for model-directed logical memory placement.

This module controls DC-M01's application-level MemoryWorkspace. It does not
claim to move OS-managed physical RAM pages or PyTorch tensor allocations.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, ClassVar

from src.foundations.memory.workspace import LAYOUTS, MemoryWorkspace


class MemoryReallocationController:
    """Execute a narrow action protocol against a mutable memory workspace.

    A future model action decoder can call ``apply_action`` with validated JSON.
    Today the TinyCharGRU does not emit structured tool actions, so runtime policy
    actions must be labelled as ``policy`` rather than misrepresented as model-led.
    """

    ALLOWED_ACTIONS: ClassVar[set[str]] = {"inspect_state", "reconfigure_layout", "write_slot", "clear_scratch", "clear_model_scratch"}
    WRITABLE_SLOTS: ClassVar[set[str]] = {"context", "plan", "scratch", "model_scratch", "metadata", "history"}
    MAX_VALUE_BYTES = 16_384

    def __init__(self, workspace: MemoryWorkspace, audit_path: str | Path):
        self.workspace = workspace
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.audit_path.parent.chmod(0o700)
            if self.audit_path.exists():
                self.audit_path.chmod(0o600)
        except OSError:
            pass

    def inspect_state(self) -> dict[str, Any]:
        slots = {
            str(item["key"]): item["value"]
            for item in self.workspace.slots if item is not None
        }
        return {
            "layout_name": self.workspace.layout_name,
            "slot_order": list(self.workspace.slot_order),
            "occupied": len(slots),
            "capacity": self.workspace.capacity,
            "slot_keys": sorted(slots),
            "reset_count": self.workspace.reset_count,
        }

    def _audit(self, row: dict[str, Any]) -> None:
        payload = {"timestamp": time.time(), **row}
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        try:
            self.audit_path.chmod(0o600)
        except OSError:
            pass

    def apply_action(self, action: dict[str, Any], *, actor: str) -> dict[str, Any]:
        """Apply one schema-limited action; retain state if a layout change fails.

        ``actor`` is explicit for provenance: ``model`` is reserved for a genuine
        model-emitted action, ``policy`` for deterministic selection, and ``runtime``
        for orchestration. This method does not claim the current model can call it.
        """
        if actor not in {"model", "policy", "runtime"}:
            raise ValueError("actor must be model, policy, or runtime")
        if not isinstance(action, dict) or not isinstance(action.get("action"), str):
            raise ValueError("action must be an object with a string action field")  # noqa: TRY004 -- preserve established ValueError validation API.
        kind = action["action"]
        if kind not in self.ALLOWED_ACTIONS:
            raise ValueError(f"unsupported memory action: {kind}")
        if kind != "inspect_state":
            justification = action.get("justification")
            evidence = action.get("evidence")
            expected_effect = action.get("expected_effect")
            if not isinstance(justification, str) or not justification.strip() or len(justification) > 1000:
                raise ValueError("mutating actions require a non-empty justification of at most 1000 characters")
            if not isinstance(evidence, list) or not 1 <= len(evidence) <= 8 or any(
                not isinstance(item, str) or not item.strip() or len(item) > 512 for item in evidence
            ):
                raise ValueError("mutating actions require 1-8 concise evidence strings")
            if not isinstance(expected_effect, str) or not expected_effect.strip() or len(expected_effect) > 512:
                raise ValueError("mutating actions require a bounded expected_effect")
        before = self.inspect_state()
        result: dict[str, Any]
        if kind == "inspect_state":
            result = {"status": "ok", "state": before}
        elif kind == "reconfigure_layout":
            layout = action.get("layout")
            if not isinstance(layout, str) or layout not in LAYOUTS:
                raise ValueError("layout must name a supported layout")
            old_layout = self.workspace.layout_name
            old_values = {
                str(item["key"]): item["value"]
                for item in self.workspace.slots if item is not None
            }
            try:
                self.workspace.reconfigure(layout)
                for key, value in old_values.items():
                    if self.workspace.read(key) != value:
                        raise RuntimeError(f"slot verification failed after reconfiguration: {key}")
            except Exception:
                self.workspace.reconfigure(old_layout)
                raise
            result = {"status": "ok", "layout": layout, "preserved_slot_count": len(old_values)}
        elif kind == "write_slot":
            key = action.get("key")
            if not isinstance(key, str) or key not in self.WRITABLE_SLOTS:
                raise ValueError(f"key must be one of {sorted(self.WRITABLE_SLOTS)}")
            value = action.get("value")
            try:
                encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("slot value must be finite JSON-compatible data") from exc
            if len(encoded.encode("utf-8")) > self.MAX_VALUE_BYTES:
                raise ValueError("slot value exceeds the 16 KiB limit")
            self.workspace.write(key, value)
            result = {"status": "ok", "key": key, "value_bytes": len(encoded.encode("utf-8"))}
        elif kind == "clear_model_scratch":
            result = {
                "status": "ok",
                "scratch_cleared": self.workspace.clear_slot("model_scratch"),
                "slot": "model_scratch",
            }
        else:  # clear_scratch: preserve prompt, answer, context, and all other slots.
            cleared = self.workspace.clear_slot("scratch")
            self.workspace.reset_count += 1
            result = {"status": "ok", "reset_count": self.workspace.reset_count,
                      "scratch_cleared": cleared}
        self._audit({
            "actor": actor, "action": kind, "before": before, "result": result,
            "justification": action.get("justification"),
            "evidence": action.get("evidence", []),
            "expected_effect": action.get("expected_effect"),
        })
        return result

    def select_context(
        self,
        policy: Any,
        region: Any,
        task_family: str,
        current_prompt: str,
        *,
        immediate_penalty: float,
        difficulty: float,
        current_record_id: str | None,
        expected_reuse_value: float = 0.0,
        allow_high_difficulty_exploration: bool = False,
        max_context_records: int = 2,
    ) -> dict[str, Any]:
        decision = policy.select_context(
            region, task_family, current_prompt,
            immediate_penalty=immediate_penalty,
            expected_reuse_value=expected_reuse_value,
            difficulty=difficulty,
            allow_high_difficulty_exploration=allow_high_difficulty_exploration,
            current_record_id=current_record_id,
            max_context_records=max_context_records,
        )
        if decision["context_selected_count"]:
            self.apply_action({
                "action": "reconfigure_layout",
                "layout": "context_first",
                "justification": "The context policy selected at least one prior record for this task.",
                "evidence": [
                    f"selection_mode={decision['mode']}",
                    f"selected_context_count={decision['context_selected_count']}",
                    f"feedback_level={decision['feedback_level']}",
                ],
                "expected_effect": "Place context-related logical slots first while preserving all slot values.",
            }, actor="policy")
        self._audit({
            "actor": "policy",
            "action": "select_context",
            "decision": {
                key: decision[key] for key in (
                    "use_context", "mode", "context_selected_count", "context_record_ids",
                    "realized_access_penalty", "feedback_level",
                )
            },
        })
        return decision
