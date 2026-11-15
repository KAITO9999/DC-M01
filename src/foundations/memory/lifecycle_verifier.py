"""Independent, read-only checks for typed MemoryWorkbench lifecycle events."""
from __future__ import annotations

import json
from datetime import date
from typing import Any

from src.foundations.memory.workbench import MemoryWorkbench

VERIFIED_STATUSES = frozenset({"SUPPORTED", "CONFIRMED"})


def verify_memory_identity(
    workbench: MemoryWorkbench,
    placement_id: str,
    expected_payload: Any,
) -> dict[str, Any]:
    """Check exact placement identity and payload without selecting a similar record."""
    try:
        record = workbench.read(placement_id)
    except (KeyError, TypeError, ValueError):
        return {
            "status": "FAIL",
            "placement_id": placement_id,
            "evidence": ["exact placement ID was not found"],
        }
    matches = record.get("id") == placement_id and record.get("payload") == expected_payload
    return {
        "status": "PASS" if matches else "FAIL",
        "placement_id": placement_id,
        "verification": record.get("verification"),
        "evidence": [
            "exact placement ID matched" if record.get("id") == placement_id else "placement ID mismatch",
            "payload exact match" if record.get("payload") == expected_payload else "payload mismatch",
        ],
    }


def verify_memory_freshness(record: dict[str, Any], *, as_of: date) -> dict[str, Any]:
    """Evaluate explicit valid_until metadata; never infer expiry from record age."""
    if not isinstance(as_of, date):
        raise TypeError("as_of must be a date")
    source = record.get("source") if isinstance(record, dict) else None
    valid_until = source.get("valid_until") if isinstance(source, dict) else None
    if valid_until is None:
        return {
            "status": "UNKNOWN",
            "usable_as_current": False,
            "evidence": ["no explicit valid_until value is recorded"],
        }
    if not isinstance(valid_until, str):
        return {
            "status": "INVALID_METADATA",
            "usable_as_current": False,
            "evidence": ["valid_until is not an ISO date string"],
        }
    try:
        expiry = date.fromisoformat(valid_until)
    except ValueError:
        return {
            "status": "INVALID_METADATA",
            "usable_as_current": False,
            "evidence": ["valid_until is not a valid ISO date"],
        }
    stale = as_of > expiry
    return {
        "status": "STALE" if stale else "CURRENT",
        "usable_as_current": not stale,
        "valid_until": expiry.isoformat(),
        "as_of": as_of.isoformat(),
        "evidence": [
            "explicit validity window has expired" if stale else "explicit validity window has not expired",
        ],
    }


def detect_memory_conflicts(workbench: MemoryWorkbench, *, topic: str) -> dict[str, Any]:
    """Report conflicting verified original facts without choosing a winner."""
    if not isinstance(topic, str) or not topic.strip() or len(topic) > 160:
        raise ValueError("topic must be non-empty text up to 160 characters")
    candidates = []
    values: dict[str, list[str]] = {}
    for record in workbench.list_placements():
        payload = record.get("payload")
        if (
            record.get("reality") != "FACT"
            or record.get("interpretation") != "ORIGINAL"
            or record.get("verification") not in VERIFIED_STATUSES
            or not isinstance(payload, dict)
            or payload.get("topic") != topic
            or "value" not in payload
        ):
            continue
        value_key = json.dumps(payload["value"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        values.setdefault(value_key, []).append(record["id"])
        candidates.append(record["id"])
    conflict = len(values) > 1
    return {
        "status": "CONFLICT" if conflict else "NO_CONFLICT",
        "topic": topic,
        "candidate_ids": sorted(candidates),
        "candidate_value_count": len(values),
        "selected_id": None,
        "evidence": [
            "multiple verified original values exist" if conflict else "no contradictory verified original values found",
            "no automatic winner selected",
        ],
    }


def verify_memory_correction(
    workbench: MemoryWorkbench,
    previous_id: str,
    replacement_id: str,
) -> dict[str, Any]:
    """Verify a correction pair and require independent source identifiers."""
    try:
        previous = workbench.read(previous_id)
        replacement = workbench.read(replacement_id)
    except (KeyError, TypeError, ValueError):
        return {
            "status": "FAIL",
            "independent_sources": False,
            "evidence": ["one or both exact placement IDs could not be read"],
        }
    old_payload = previous.get("payload")
    new_payload = replacement.get("payload")
    old_source = previous.get("source") if isinstance(previous.get("source"), dict) else {}
    new_source = replacement.get("source") if isinstance(replacement.get("source"), dict) else {}
    independent = bool(
        old_source.get("id") and new_source.get("id") and old_source.get("id") != new_source.get("id")
    )
    same_subject = (
        isinstance(old_payload, dict)
        and isinstance(new_payload, dict)
        and old_payload.get("topic") == new_payload.get("topic")
        and old_payload.get("value") != new_payload.get("value")
    )
    old_refuted = previous.get("verification") == "REFUTED"
    new_supported = replacement.get("verification") in VERIFIED_STATUSES
    original_fact_pair = (
        previous.get("reality") == "FACT"
        and previous.get("interpretation") == "ORIGINAL"
        and replacement.get("reality") == "FACT"
        and replacement.get("interpretation") == "ORIGINAL"
    )
    passed = independent and same_subject and old_refuted and new_supported and original_fact_pair
    return {
        "status": "PASS" if passed else "FAIL",
        "previous_id": previous_id,
        "replacement_id": replacement_id,
        "independent_sources": independent,
        "evidence": [
            "previous fact is explicitly REFUTED" if old_refuted else "previous fact is not REFUTED",
            "replacement is SUPPORTED or CONFIRMED" if new_supported else "replacement is not independently verified",
            "same topic with a changed value" if same_subject else "topic/value relationship does not form a correction",
            "both records are original facts" if original_fact_pair else "one or both records are not original facts",
            "source IDs differ" if independent else "source IDs are missing or identical",
        ],
    }


__all__ = [
    "detect_memory_conflicts",
    "verify_memory_correction",
    "verify_memory_freshness",
    "verify_memory_identity",
]
