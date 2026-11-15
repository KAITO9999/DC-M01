"""Read-only runtime, cognition, memory, model and device awareness snapshots.

This exposes structured observable state. It deliberately never captures private
chain-of-thought or treats unavailable telemetry as a measured zero.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from typing import Any

SCHEMA_VERSION = 1
DOMAINS = ("thinking", "cognition", "memory", "model", "device")
MAX_DOMAIN_ITEMS = 96
MAX_CONTEXT_CHARS = 8192


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    if depth > 5:
        return "<depth_limit>"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        result = {}
        for key, item in list(value.items())[:MAX_DOMAIN_ITEMS]:
            if isinstance(key, str):
                result[key[:128]] = _json_safe(item, depth=depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth=depth + 1) for item in list(value)[:MAX_DOMAIN_ITEMS]]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _json_safe(value.item(), depth=depth + 1)
        except Exception:  # noqa: BLE001 - telemetry is best-effort and read-only.
            return None
    return str(value)[:256]


def build_runtime_awareness(
    *,
    thinking: Mapping[str, Any] | None = None,
    cognition: Mapping[str, Any] | None = None,
    memory: Mapping[str, Any] | None = None,
    model: Mapping[str, Any] | None = None,
    device: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a bounded snapshot with explicit availability for each state domain."""
    supplied = {
        "thinking": thinking,
        "cognition": cognition,
        "memory": memory,
        "model": model,
        "device": device,
    }
    snapshot: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "observed_at": time.time(),
        "state_provenance": "host_observed_or_explicitly_unavailable",
    }
    for domain in DOMAINS:
        raw = supplied[domain]
        values = _json_safe(raw) if isinstance(raw, Mapping) else {}
        observed = bool(values)
        if domain == "device":
            # Keep the device schema stable without fabricating unavailable counters.
            values.setdefault("cpu_count", None)
        snapshot[domain] = {
            "status": "observed" if observed else "unavailable",
            **values,
        }
    snapshot["thinking"].update({
        "private_chain_of_thought_collected": False,
        "trace_policy": "structured_task_and_decision_state_only",
    })
    return snapshot


def format_awareness_context(snapshot: Mapping[str, Any]) -> str:
    """Render a bounded, deterministic context block for compatible model tokenizers."""
    if not isinstance(snapshot, Mapping) or snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported runtime awareness snapshot")
    payload = {domain: _json_safe(snapshot.get(domain, {})) for domain in DOMAINS}
    rendered = "[DCM_RUNTIME_STATE]\n" + json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    if len(rendered) > MAX_CONTEXT_CHARS:
        raise ValueError("runtime awareness context exceeds the configured size limit")
    return rendered


def model_context_compatibility(snapshot: Mapping[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Check whether the active checkpoint vocabulary can represent the full state block."""
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        return {
            "ready": False,
            "status": "tokenizer_unavailable",
            "coverage": None,
            "unknown_characters": None,
        }
    context = format_awareness_context(snapshot)
    token_ids = tokenizer.encode(context)
    if not isinstance(token_ids, (list, tuple)):
        return {
            "ready": False,
            "status": "invalid_tokenizer_output",
            "coverage": None,
            "unknown_characters": None,
        }
    unknown_id = getattr(tokenizer, "unk_id", 3)
    unknown = sum(token_id == unknown_id for token_id in token_ids)
    total = len(token_ids)
    coverage = 1.0 if total == 0 else max(0.0, (total - unknown) / total)
    return {
        "ready": unknown == 0,
        "status": "ready" if unknown == 0 else "checkpoint_vocabulary_insufficient",
        "coverage": round(coverage, 6),
        "unknown_characters": int(unknown),
        "total_tokens": int(total),
        "context_characters": len(context),
    }


__all__ = [
    "DOMAINS", "SCHEMA_VERSION", "build_runtime_awareness",
    "format_awareness_context", "model_context_compatibility",
]
