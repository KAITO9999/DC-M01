"""Strict allow-list gateway for low-risk model-facing runtime controls.

This is an action API boundary, not an autonomous action decoder. It intentionally
has no shell, arbitrary file, Python, network, or unchecked weight-edit actions.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.capability_routing import (
    TASK_CAPABILITIES,
    BackendCapabilityRegistry,
    BackendRewardRouter,
)
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.state_observation import SnapshotPolicy, StateResponseService


class SafeAgentActionGateway:
    ALLOWED = frozenset({"state.inspect", "capabilities.inspect", "snapshot.set_count", "route.choose"})
    MAX_JUSTIFICATION = 512
    MAX_EVIDENCE_ITEMS = 8
    MAX_ARGUMENT_BYTES = 4096
    PROPOSAL_SCHEMA_VERSION = 1
    PROPOSAL_FIELDS = frozenset({"schema_version", "proposal_id", "action", "arguments", "justification", "evidence"})
    PROPOSAL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")

    @classmethod
    def action_catalog(cls) -> list[dict[str, Any]]:
        """Return the exact model-facing allow-list and its argument constraints."""
        return [
            {"action": "state.inspect", "arguments": {}, "effect": "read_only",
             "description": "Read model/runtime state; does not capture snapshots."},
            {"action": "capabilities.inspect", "arguments": {}, "effect": "read_only",
             "description": "Read verified backend and task capability availability."},
            {"action": "snapshot.set_count", "arguments": {
                "count": {"type": "integer", "minimum": SnapshotPolicy.MIN_COUNT,
                          "maximum": SnapshotPolicy.MAX_COUNT}},
             "effect": "bounded_config_write", "description": "Set independent snapshot acquisition count only."},
            {"action": "route.choose", "arguments": {
                "task_family": {"type": "enum", "values": sorted(TASK_CAPABILITIES)}},
             "effect": "runtime_policy_query", "description": "Select an available route using verified measurements; does not launch an inference by itself."},
        ]

    @classmethod
    def proposal_schema(cls) -> dict[str, Any]:
        """Return a JSON Schema contract suitable for constrained model decoding."""
        empty_arguments = {
            "type": "object", "properties": {}, "required": [], "additionalProperties": False,
            "maxProperties": 0,
        }
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": sorted(cls.PROPOSAL_FIELDS),
            "properties": {
                "schema_version": {"const": cls.PROPOSAL_SCHEMA_VERSION},
                "proposal_id": {"type": "string", "pattern": cls.PROPOSAL_ID_PATTERN.pattern, "maxLength": 64},
                "action": {"type": "string", "enum": sorted(cls.ALLOWED)},
                "arguments": {"type": "object"},
                "justification": {"type": "string", "minLength": 1, "maxLength": cls.MAX_JUSTIFICATION},
                "evidence": {
                    "type": "array", "minItems": 1, "maxItems": cls.MAX_EVIDENCE_ITEMS,
                    "items": {"type": "string", "minLength": 1, "maxLength": 512},
                },
            },
            "allOf": [
                {"if": {"properties": {"action": {"const": "state.inspect"}}, "required": ["action"]},
                 "then": {"properties": {"arguments": dict(empty_arguments)}}},
                {"if": {"properties": {"action": {"const": "capabilities.inspect"}}, "required": ["action"]},
                 "then": {"properties": {"arguments": dict(empty_arguments)}}},
                {"if": {"properties": {"action": {"const": "snapshot.set_count"}}, "required": ["action"]},
                 "then": {"properties": {"arguments": {
                     "type": "object", "required": ["count"], "additionalProperties": False,
                     "properties": {"count": {"type": "integer", "minimum": SnapshotPolicy.MIN_COUNT,
                                                   "maximum": SnapshotPolicy.MAX_COUNT}},
                 }}}},
                {"if": {"properties": {"action": {"const": "route.choose"}}, "required": ["action"]},
                 "then": {"properties": {"arguments": {
                     "type": "object", "required": ["task_family"], "additionalProperties": False,
                     "properties": {"task_family": {"type": "string", "enum": sorted(TASK_CAPABILITIES)}},
                 }}}},
            ],
        }

    @classmethod
    def validate_proposal(cls, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a model-facing typed proposal without executing or authorizing it."""
        if not isinstance(payload, Mapping):
            raise TypeError("action proposal must be an object")
        if any(not isinstance(key, str) for key in payload):
            raise ValueError("action proposal keys must be strings")
        fields = set(payload)
        if fields != cls.PROPOSAL_FIELDS:
            raise ValueError(
                f"action proposal fields must be exactly {sorted(cls.PROPOSAL_FIELDS)}; "
                f"missing={sorted(cls.PROPOSAL_FIELDS - fields)}, extra={sorted(fields - cls.PROPOSAL_FIELDS)}"
            )
        version = payload["schema_version"]
        if (isinstance(version, bool) or not isinstance(version, int)
                or version != cls.PROPOSAL_SCHEMA_VERSION):
            raise ValueError("unsupported action proposal schema version")
        proposal_id = payload["proposal_id"]
        if not isinstance(proposal_id, str) or not cls.PROPOSAL_ID_PATTERN.fullmatch(proposal_id):
            raise ValueError("proposal_id must be 1-64 safe ASCII identifier characters")
        action = payload["action"]
        if not isinstance(action, str) or action not in cls.ALLOWED:
            raise ValueError("action is not in the registered action allow-list")
        arguments = payload["arguments"]
        if not isinstance(arguments, Mapping):
            raise TypeError("action proposal arguments must be an object")
        if any(not isinstance(key, str) for key in arguments):
            raise ValueError("action argument keys must be strings")
        try:
            normalized_arguments = json.loads(json.dumps(dict(arguments), ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("action proposal arguments must be finite JSON data") from exc
        if len(json.dumps(normalized_arguments, ensure_ascii=False, allow_nan=False).encode("utf-8")) > cls.MAX_ARGUMENT_BYTES:
            raise ValueError("action arguments exceed size limit")
        justification = payload["justification"]
        if (not isinstance(justification, str) or not justification.strip()
                or len(justification) > cls.MAX_JUSTIFICATION):
            raise ValueError("a bounded non-empty justification is required")
        evidence = payload["evidence"]
        if (not isinstance(evidence, list) or not 1 <= len(evidence) <= cls.MAX_EVIDENCE_ITEMS
                or any(not isinstance(item, str) or not item.strip() or len(item) > 512 for item in evidence)):
            raise ValueError("one to eight bounded evidence strings are required")
        cls._validate_action_arguments(action, normalized_arguments)
        return {
            "schema_version": cls.PROPOSAL_SCHEMA_VERSION,
            "proposal_id": proposal_id,
            "action": action,
            "arguments": normalized_arguments,
            "justification": justification.strip(),
            "evidence": list(evidence),
        }

    @classmethod
    def _validate_action_arguments(cls, action: str, args: Mapping[str, Any]) -> None:
        if action in {"state.inspect", "capabilities.inspect"}:
            cls._only_keys(args, set())
        elif action == "snapshot.set_count":
            cls._only_keys(args, {"count"})
            count = args["count"]
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("count must be an integer")
            if not SnapshotPolicy.MIN_COUNT <= count <= SnapshotPolicy.MAX_COUNT:
                raise ValueError("count is outside the approved snapshot range")
        elif action == "route.choose":
            cls._only_keys(args, {"task_family"})
            family = args["task_family"]
            if not isinstance(family, str) or family not in TASK_CAPABILITIES:
                raise ValueError("task_family is not in the registered task allow-list")
        else:
            raise KeyError(f"action is not allow-listed: {action}")

    def execute_proposal(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a complete proposal and hand it to the same frozen host gateway."""
        proposal = self.validate_proposal(payload)
        result = self.execute(
            proposal["action"], proposal["arguments"],
            justification=proposal["justification"], evidence=proposal["evidence"],
            proposal_id=proposal["proposal_id"],
        )
        return {**result, "proposal_id": proposal["proposal_id"]}

    def __init__(self, state_service: StateResponseService, capability_registry: BackendCapabilityRegistry,
                 route_router: BackendRewardRouter, snapshot_policy: SnapshotPolicy, audit_path: str | Path,
                 *, backend_status_provider=None, profile_id_provider=None, freeze_policy=None):
        self.state_service, self.capability_registry = state_service, capability_registry
        self.route_router, self.snapshot_policy = route_router, snapshot_policy
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self.backend_status_provider = backend_status_provider or (lambda: {
            "Termux_CPU": "OK",
            "Vulkan_GPU": "404_error",
            "OpenCL_Compute": "404_error",
            "NPU_Runtime": "NOT_INTEGRATED",
            "OpenCL_NPU": "DEPRECATED_NOT_AN_NPU_INDICATOR",
        })
        self.profile_id_provider = profile_id_provider or (lambda _task_family: "")

    def _audit(self, action: str, args: Mapping[str, Any], justification: str, evidence: Sequence[str], outcome: str, detail: str = "", proposal_id: str | None = None) -> None:
        event = {"timestamp": time.time(), "proposal_id": proposal_id, "action": str(action)[:100], "arguments": dict(args),
                 "justification": str(justification)[:self.MAX_JUSTIFICATION],
                 "evidence": list(evidence)[:self.MAX_EVIDENCE_ITEMS], "outcome": outcome, "detail": str(detail)[:512]}
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    @staticmethod
    def _only_keys(args: Mapping[str, Any], allowed: set[str]) -> None:
        extra = set(args) - allowed
        missing = allowed - set(args)
        if extra or missing:
            raise ValueError(f"invalid action arguments; extra={sorted(extra)}, missing={sorted(missing)}")

    def execute(self, action: str, args: Mapping[str, Any], *, justification: str, evidence: Sequence[str], proposal_id: str | None = None) -> dict[str, Any]:
        safe_args = dict(args) if isinstance(args, Mapping) else {}
        safe_justification = justification if isinstance(justification, str) else ""
        safe_evidence = list(evidence) if isinstance(evidence, (list, tuple)) else []
        rollback_action = None
        try:
            if not isinstance(args, Mapping): raise TypeError("arguments must be an object")
            encoded_size = len(json.dumps(safe_args, ensure_ascii=False, allow_nan=False).encode("utf-8"))
            if encoded_size > self.MAX_ARGUMENT_BYTES: raise ValueError("action arguments exceed size limit")
            if not safe_justification.strip() or len(safe_justification) > self.MAX_JUSTIFICATION:
                raise ValueError("a bounded non-empty justification is required")
            if not safe_evidence or len(safe_evidence) > self.MAX_EVIDENCE_ITEMS or any(not isinstance(item, str) or not item.strip() or len(item) > 512 for item in safe_evidence):
                raise ValueError("one to eight bounded evidence strings are required")
            if action not in self.ALLOWED: raise KeyError(f"action is not allow-listed: {action}")
            if proposal_id is not None and (not isinstance(proposal_id, str) or not self.PROPOSAL_ID_PATTERN.fullmatch(proposal_id)):
                raise ValueError("proposal_id must be a 1-64 character safe identifier")
            self._validate_action_arguments(action, safe_args)
            self.freeze_policy.require_enabled("agent.autonomous_tools")
            if action == "state.inspect":
                self._only_keys(safe_args, set())
                state = self.state_service.respond()
                state["available_actions"] = self.action_catalog()
                result = {"status": "ok", "state": state}
            elif action == "capabilities.inspect":
                self._only_keys(safe_args, set())
                result = {"status": "ok", "capabilities": self.capability_registry.describe(self.backend_status_provider())}
            elif action == "snapshot.set_count":
                self._only_keys(safe_args, {"count"})
                previous_count = self.snapshot_policy.count
                count = self.snapshot_policy.set_count(safe_args["count"])
                rollback_action = lambda: self.snapshot_policy.set_count(previous_count)
                result = {"status": "ok", "count": count, "minimum": self.snapshot_policy.MIN_COUNT, "maximum": self.snapshot_policy.MAX_COUNT}
            else:
                self._only_keys(safe_args, {"task_family"})
                family = safe_args["task_family"]
                if not isinstance(family, str) or family not in TASK_CAPABILITIES:
                    raise ValueError("task_family is not in the registered task allow-list")
                status = self.backend_status_provider()
                available = self.capability_registry.available_backends(family, status)
                selected = self.route_router.choose(family, available, profile_id=self.profile_id_provider(family))
                result = {"status": "ok", "task_family": family, "available_backends": available,
                          "selected_backend": selected, "decision_maker": "measured_runtime_policy",
                          "model_action_decoder_connected": False}
            self._audit(action, safe_args, safe_justification, safe_evidence, "accepted", proposal_id=proposal_id)
            return result
        except Exception as exc:
            rollback_error = None
            if rollback_action is not None:
                try:
                    rollback_action()
                except Exception as rollback_exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                    rollback_error = rollback_exc
            try:
                detail = f"{type(exc).__name__}: {exc}"
                if rollback_error is not None:
                    detail += f"; rollback failed: {type(rollback_error).__name__}: {rollback_error}"
                self._audit(action, safe_args, safe_justification, safe_evidence, "rejected", detail, proposal_id=proposal_id)
            except Exception:  # noqa: BLE001, S110 -- best-effort cleanup/audit must not mask the primary result.
                pass
            if rollback_error is not None:
                raise RuntimeError(f"action failed and rollback failed: {rollback_error}") from exc
            raise
