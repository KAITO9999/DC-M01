"""Language-independent placement memory for staged, evidence-aware work.

Dynamic placements are scratch state. Static placements are reusable knowledge and
pay an occupancy cost. The store persists only explicitly saved static placements.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from src.foundations.memory.store import MemoryStore
from src.foundations.memory.typed_state import (
    CONTENT_TYPES,
    EPISTEMIC_STATUSES,
    EXECUTION_STATUSES,
    SOURCES,
    TEMPORAL_STATUSES,
    infer_typed_state,
    validate_typed_state,
)

REALITIES = frozenset({"FACT", "INTENT", "HYPOTHETICAL"})
INTERPRETATIONS = frozenset({"ORIGINAL", "PREDICTED"})
VERIFICATIONS = frozenset({"UNVERIFIED", "SUPPORTED", "CONFIRMED", "REFUTED"})
DESKS = frozenset({"DYNAMIC", "STATIC"})
CHECKLIST_STATUSES = frozenset({"TODO", "ACTIVE", "COMPLETED", "BLOCKED"})
DEFAULT_STAGES = ("INGEST", "CLASSIFY", "DECOMPOSE", "EXECUTE", "VERIFY", "COMMIT")


def _json_copy(value: Any, *, name: str) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return json.loads(encoded)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite JSON-compatible data") from exc


def _encoded_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))


class MemoryWorkbench:
    """Store facts, intent, predictions, checklists and relations as typed placements."""

    SNAPSHOT_NAME = "workbench_static_v1"
    MAX_PENDING_MODEL_PROPOSALS = 8
    HISTORY_FILE = "workbench_history.jsonl"
    HISTORY_SCHEMA_VERSION = 1
    MAX_HISTORY_EVENTS = 1_000_000
    MAX_HISTORY_BYTES = 256 * 1024 * 1024
    MAX_HISTORY_SNAPSHOT_BYTES = 4096
    HISTORY_MEMORY_WINDOW = 256

    def __init__(
        self,
        *,
        store: MemoryStore | None = None,
        static_budget_bytes: int = 4 * 1024 * 1024,
        dynamic_budget_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        for name, value in (("static_budget_bytes", static_budget_bytes),
                            ("dynamic_budget_bytes", dynamic_budget_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.store = store
        self.static_budget_bytes = static_budget_bytes
        self.dynamic_budget_bytes = dynamic_budget_bytes
        self._placements: dict[str, dict[str, Any]] = {}
        self._next_id = 1
        self._active_task_id: str | None = None
        self._latency_samples: dict[str, deque[float]] = {
            desk: deque(maxlen=64) for desk in DESKS
        }
        self._history_events: deque[dict[str, Any]] = deque(maxlen=self.HISTORY_MEMORY_WINDOW)
        self._history_count = 0
        self._history_tail_hash = "0" * 64
        self._history_path = self.store.root / self.HISTORY_FILE if self.store is not None else None
        self._load_history()
        if self.store is not None:
            try:
                snapshot = self.store.load_snapshot(self.SNAPSHOT_NAME)
            except FileNotFoundError:
                snapshot = {"schema_version": 1, "placements": []}
            if snapshot.get("schema_version") != 1 or not isinstance(snapshot.get("placements", []), list):
                raise ValueError("invalid static workbench snapshot")
            for record in snapshot.get("placements", []):
                restored = copy.deepcopy(record)
                if "typed_state" not in restored:
                    restored["typed_state"] = infer_typed_state(
                        kind=restored.get("kind", ""),
                        reality=restored.get("reality", "HYPOTHETICAL"),
                        verification=restored.get("verification", "UNVERIFIED"),
                        source=restored.get("source", {}),
                    )
                self._validate_record(restored)
                if restored.get("address", {}).get("desk") != "STATIC":
                    raise ValueError("static snapshot contains a non-static placement")
                self._placements[restored["id"]] = restored
            self._next_id = max(
                self._next_id,
                max((int(key[1:]) + 1 for key in self._placements if key.startswith("W") and key[1:].isdigit()), default=1),
            )
            if self.desk_costs()["static_usage_bytes"] > self.static_budget_bytes:
                raise MemoryError("restored static placements exceed the configured static budget")

    @staticmethod
    def _canonical_json(value: Mapping[str, Any]) -> bytes:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")

    def _scan_history(
        self,
        *,
        limit: int,
        placement_id: str | None = None,
        event_sha256: str | None = None,
    ) -> tuple[int, str, list[dict[str, Any]]]:
        if self._history_path is None or not self._history_path.exists():
            return 0, "0" * 64, []
        if self._history_path.stat().st_size > self.MAX_HISTORY_BYTES:
            raise ValueError("workbench history exceeds the configured integrity-scan limit")
        previous_hash = "0" * 64
        selected: deque[dict[str, Any]] = deque(maxlen=limit)
        count = 0
        try:
            with self._history_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    count += 1
                    if count > self.MAX_HISTORY_EVENTS:
                        raise ValueError("event limit exceeded")
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise TypeError("event must be an object")
                    supplied_hash = event.pop("event_sha256", None)
                    if event.get("schema_version") != self.HISTORY_SCHEMA_VERSION:
                        raise ValueError("unsupported schema version")
                    if event.get("sequence") != count or event.get("previous_event_sha256") != previous_hash:
                        raise ValueError("sequence or previous hash mismatch")
                    expected_hash = hashlib.sha256(self._canonical_json(event)).hexdigest()
                    if supplied_hash != expected_hash:
                        raise ValueError("event hash mismatch")
                    event["event_sha256"] = supplied_hash
                    previous_hash = supplied_hash
                    if event_sha256 is not None:
                        matches = event.get("event_sha256") == event_sha256
                    elif placement_id is not None:
                        matches = (
                            event.get("placement_id") == placement_id
                            or placement_id in event.get("details", {}).get("placement_ids", [])
                        )
                    else:
                        matches = True
                    if matches:
                        selected.append(event)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"workbench history integrity error: {exc}") from exc
        return count, previous_hash, list(selected)

    def _load_history(self) -> None:
        if self._history_path is None or not self._history_path.exists():
            return
        count, tail_hash, recent = self._scan_history(limit=self.HISTORY_MEMORY_WINDOW)
        self._history_count = count
        self._history_tail_hash = tail_hash
        self._history_events = deque(recent, maxlen=self.HISTORY_MEMORY_WINDOW)

    def _find_history_event(self, placement_id: str, event_sha256: str) -> dict[str, Any] | None:
        if self._history_path is None:
            return next((
                event for event in self._history_events
                if event.get("placement_id") == placement_id
                and event.get("event_sha256") == event_sha256
            ), None)
        _, _, events = self._scan_history(limit=1, event_sha256=event_sha256)
        if events and events[0].get("placement_id") == placement_id:
            return events[0]
        return None

    def _history_snapshot(self, record: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if record is None:
            return None
        snapshot = _json_copy(dict(record), name="history snapshot")
        if len(self._canonical_json(snapshot)) <= self.MAX_HISTORY_SNAPSHOT_BYTES:
            return snapshot
        payload = snapshot.get("payload")
        payload_hash = hashlib.sha256(self._canonical_json(payload) if isinstance(payload, dict)
                                      else json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                                      separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        return {
            key: snapshot.get(key) for key in (
                "id", "kind", "reality", "interpretation", "verification", "typed_state", "source",
                "confidence", "reusable", "links", "address", "created_at", "updated_at",
            )
        } | {
            "payload_omitted": True,
            "payload_sha256": payload_hash,
            "record_snapshot_truncated": True,
        }

    def _append_history(
        self,
        operation: str,
        *,
        placement_id: str | None,
        before: Mapping[str, Any] | None,
        after: Mapping[str, Any] | None,
        details: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._history_count >= self.MAX_HISTORY_EVENTS:
            raise MemoryError("workbench history event limit reached; archive history before continuing")
        before_full = _json_copy(dict(before), name="history before") if before is not None else None
        after_full = _json_copy(dict(after), name="history after") if after is not None else None
        before_copy = self._history_snapshot(before_full)
        after_copy = self._history_snapshot(after_full)
        event: dict[str, Any] = {
            "schema_version": self.HISTORY_SCHEMA_VERSION,
            "sequence": self._history_count + 1,
            "timestamp": time.time(),
            "operation": operation,
            "placement_id": placement_id,
            "previous_sha256": self._record_fingerprint(before_full) if before_full is not None else None,
            "current_sha256": self._record_fingerprint(after_full) if after_full is not None else None,
            "before": before_copy,
            "after": after_copy,
            "details": _json_copy(dict(details or {}), name="history details"),
            "previous_event_sha256": self._history_tail_hash,
        }
        event_hash = hashlib.sha256(self._canonical_json(event)).hexdigest()
        persisted = {**event, "event_sha256": event_hash}
        line = json.dumps(persisted, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if self._history_path is not None:
            current_size = self._history_path.stat().st_size if self._history_path.exists() else 0
            if current_size + len(line.encode("utf-8")) + 1 > self.MAX_HISTORY_BYTES:
                raise MemoryError("workbench history storage limit reached; archive history before continuing")
            with self._history_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                import os
                os.fsync(handle.fileno())
        self._history_events.append(persisted)
        self._history_count += 1
        self._history_tail_hash = event_hash
        return copy.deepcopy(persisted)

    def history(self, *, limit: int = 20, placement_id: str | None = None) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("history limit must be an integer between 1 and 1000")
        if placement_id is not None and (not isinstance(placement_id, str) or not placement_id):
            raise ValueError("placement_id must be a non-empty identifier or None")
        if self._history_path is not None:
            _, _, selected = self._scan_history(limit=limit, placement_id=placement_id)
        else:
            selected = [
                event for event in self._history_events
                if placement_id is None
                or event.get("placement_id") == placement_id
                or placement_id in event.get("details", {}).get("placement_ids", [])
            ][-limit:]
        return copy.deepcopy(selected)

    def _record_latency(self, desk: str, elapsed_ns: int) -> None:
        self._latency_samples[desk].append(max(0.0, elapsed_ns / 1_000_000.0))

    def _latency_summary(self, desk: str) -> dict[str, Any]:
        samples = sorted(self._latency_samples[desk])
        if not samples:
            return {
                "sample_count": 0, "last_ms": None, "mean_ms": None,
                "p50_ms": None, "p95_ms": None, "measurement": "exact_read_wall_clock",
            }
        def percentile(fraction: float) -> float:
            index = min(len(samples) - 1, max(0, math.ceil(fraction * len(samples)) - 1))
            return round(samples[index], 4)
        return {
            "sample_count": len(samples),
            "last_ms": round(self._latency_samples[desk][-1], 4),
            "mean_ms": round(sum(samples) / len(samples), 4),
            "p50_ms": percentile(0.50),
            "p95_ms": percentile(0.95),
            "measurement": "exact_read_wall_clock",
        }

    @staticmethod
    def _validate_record(record: Any) -> None:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise TypeError("placement record is invalid")
        if record.get("reality") not in REALITIES or record.get("interpretation") not in INTERPRETATIONS:
            raise ValueError("placement reality or interpretation is invalid")
        if record.get("verification") not in VERIFICATIONS:
            raise ValueError("placement verification is invalid")
        address = record.get("address")
        if not isinstance(address, dict) or address.get("desk") not in DESKS or not isinstance(address.get("bucket"), str):
            raise ValueError("placement address is invalid")
        _json_copy(record.get("payload"), name="payload")
        if "typed_state" in record:
            validate_typed_state(record["typed_state"])

    def _new_id(self) -> str:
        identifier = f"W{self._next_id:08d}"
        self._next_id += 1
        return identifier

    def _usage(self, desk: str) -> int:
        return sum(_encoded_size(row["payload"]) for row in self._placements.values()
                   if row["address"]["desk"] == desk)

    def put(
        self,
        payload: Any,
        *,
        kind: str,
        reality: str = "HYPOTHETICAL",
        interpretation: str = "PREDICTED",
        verification: str = "UNVERIFIED",
        source: Mapping[str, Any] | None = None,
        confidence: float | None = None,
        reusable: bool = False,
        desk: str = "DYNAMIC",
        links: Sequence[Mapping[str, str]] = (),
        typed_state: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(kind, str) or not kind.strip() or len(kind) > 80:
            raise ValueError("kind must be a non-empty identifier up to 80 characters")
        kind = kind.strip().upper()
        if reality not in REALITIES or interpretation not in INTERPRETATIONS:
            raise ValueError("reality and interpretation must use the registered categories")
        if verification not in VERIFICATIONS:
            raise ValueError("verification must use a registered status")
        if desk not in DESKS:
            raise ValueError("desk must be DYNAMIC or STATIC")
        if not isinstance(reusable, bool):
            raise TypeError("reusable must be boolean")
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)) or not 0 <= confidence <= 1:
                raise ValueError("confidence must be a finite number in [0, 1]")
            confidence = round(float(confidence), 4)
        if source is not None and not isinstance(source, Mapping):
            raise TypeError("source must be an object")
        payload_copy = _json_copy(payload, name="payload")
        source_copy = _json_copy(dict(source or {}), name="source")
        inferred_state = infer_typed_state(
            kind=kind, reality=reality, verification=verification, source=source_copy,
        )
        typed_state_copy = (
            validate_typed_state(typed_state) if typed_state is not None else inferred_state
        )
        if inferred_state["source"] != "UNKNOWN" and typed_state_copy["source"] != inferred_state["source"]:
            raise ValueError("typed_state.source must match immutable placement provenance")
        resolved_links: list[dict[str, str]] = []
        if not isinstance(links, (list, tuple)):
            raise TypeError("links must be a sequence")
        for link in links:
            if not isinstance(link, Mapping) or set(link) != {"relation", "target"}:
                raise ValueError("each link requires exactly relation and target")
            relation, target = link["relation"], link["target"]
            if not isinstance(relation, str) or not relation or len(relation) > 80:
                raise ValueError("link relation must be a bounded non-empty string")
            if not isinstance(target, str) or target not in self._placements:
                raise KeyError(f"link target does not exist: {target!r}")
            resolved_links.append({"relation": relation, "target": target})
        identifier = self._new_id()
        record = {
            "id": identifier,
            "kind": kind,
            "payload": payload_copy,
            "reality": reality,
            "interpretation": interpretation,
            "verification": verification,
            "typed_state": typed_state_copy,
            "source": source_copy,
            "confidence": confidence,
            "reusable": reusable,
            "reuse_count": 0,
            "links": resolved_links,
            "address": {
                "desk": desk,
                "bucket": kind,
                "offset": self._next_id - 2,
            },
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        projected = self._usage(desk) + _encoded_size(payload_copy)
        budget = self.static_budget_bytes if desk == "STATIC" else self.dynamic_budget_bytes
        if projected > budget:
            raise MemoryError(f"{desk.lower()} desk budget exceeded: {projected}>{budget} bytes")
        self._placements[identifier] = record
        try:
            self._append_history("put", placement_id=identifier, before=None, after=record)
        except BaseException:
            del self._placements[identifier]
            self._next_id -= 1
            raise
        return copy.deepcopy(record)

    def read(self, placement_id: str) -> dict[str, Any]:
        started_ns = time.perf_counter_ns()
        try:
            record = copy.deepcopy(self._placements[placement_id])
        except KeyError:
            raise KeyError(f"unknown placement: {placement_id}") from None
        finally:
            row = self._placements.get(placement_id)
            if row is not None:
                self._record_latency(row["address"]["desk"], time.perf_counter_ns() - started_ns)
        return record

    @staticmethod
    def _record_fingerprint(record: Mapping[str, Any]) -> str:
        stable = {key: value for key, value in record.items() if key not in {"created_at", "updated_at"}}
        encoded = json.dumps(
            stable, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def fingerprint(self, placement_id: str) -> str:
        """Return a stable optimistic-concurrency token for one exact placement."""
        return self._record_fingerprint(self.read(placement_id))

    def update_typed_state(
        self,
        placement_id: str,
        typed_state: Mapping[str, Any],
        *,
        expected_sha256: str,
        evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Apply an evidence-backed host transition without changing provenance.

        This method is intentionally not exposed as a model tool. Callers must supply
        an optimistic-concurrency token and a typed evidence record for each changed axis.
        """
        if not isinstance(placement_id, str) or not placement_id:
            raise ValueError("placement_id must be a non-empty identifier")
        row = self._placements.get(placement_id)
        if row is None:
            raise KeyError(f"unknown placement: {placement_id}")
        previous_fingerprint = self._require_current_fingerprint(row, expected_sha256)
        current = validate_typed_state(row.get("typed_state") or infer_typed_state(
            kind=row["kind"], reality=row["reality"], verification=row["verification"],
            source=row.get("source", {}),
        ))
        target = validate_typed_state(typed_state)
        if target["source"] != current["source"] or target["scope"] != current["scope"]:
            raise ValueError("typed-state provenance and scope are immutable")
        if target["content_type"] != current["content_type"] and not (
            current["content_type"] == "UNKNOWN"
            and target["content_type"] != "UNKNOWN"
        ):
            raise ValueError("content_type can only be resolved from UNKNOWN")
        changed = {key for key in target if target[key] != current[key]}
        if not changed:
            raise ValueError("typed_state transition must change at least one axis")
        if not isinstance(evidence, Mapping):
            raise TypeError("typed-state transition evidence must be a mapping")
        if not isinstance(evidence.get("kind"), str) or not evidence["kind"]:
            raise ValueError("typed-state transition evidence requires a non-empty kind")
        evidence_copy = _json_copy(dict(evidence), name="typed-state transition evidence")
        evidence_kind = evidence_copy["kind"]

        epistemic_transitions = {
            "UNKNOWN": {"UNVERIFIED", "SUPPORTED", "CONFIRMED", "CORROBORATED", "CONTRADICTED"},
            "UNVERIFIED": {"SUPPORTED", "CONFIRMED", "CORROBORATED", "CONTRADICTED", "UNKNOWN"},
            "SUPPORTED": {"CONFIRMED", "CORROBORATED", "CONTRADICTED", "UNVERIFIED", "UNKNOWN"},
            "CONFIRMED": {"CORROBORATED", "CONTRADICTED", "UNVERIFIED"},
            "CORROBORATED": {"CONTRADICTED", "UNVERIFIED"},
            "CONTRADICTED": {"SUPPORTED", "CONFIRMED", "CORROBORATED", "UNVERIFIED"},
        }
        execution_transitions = {
            "NOT_APPLICABLE": set(),
            "PROPOSED": {"APPROVED", "INTERRUPTED"},
            "APPROVED": {"EXECUTED", "FAILED", "INTERRUPTED"},
            "EXECUTED": {"VERIFIED", "FAILED", "INTERRUPTED"},
            "FAILED": set(), "INTERRUPTED": set(), "VERIFIED": set(),
        }
        temporal_transitions = {
            "CURRENT": {"HISTORICAL", "EXPIRED", "SUPERSEDED"},
            "HISTORICAL": {"EXPIRED", "SUPERSEDED"},
            "EXPIRED": {"SUPERSEDED"}, "SUPERSEDED": set(),
        }
        if "content_type" in changed and evidence_kind not in {"human_review", "deterministic_check"}:
            raise PermissionError("resolving UNKNOWN content_type requires host review or deterministic evidence")
        if "epistemic_status" in changed:
            if target["epistemic_status"] not in epistemic_transitions[current["epistemic_status"]]:
                raise ValueError("invalid epistemic-state transition")
            if evidence_kind not in {"human_review", "tool_result", "external_source", "deterministic_check", "cross_source"}:
                raise PermissionError("epistemic transition requires independent or host evidence")
        if "execution_status" in changed:
            if target["execution_status"] not in execution_transitions[current["execution_status"]]:
                raise ValueError("invalid execution-state transition")
            if evidence_kind not in {"human_approval", "tool_result", "deterministic_check"}:
                raise PermissionError("execution transition requires host approval or execution evidence")
        if "temporal_status" in changed:
            if target["temporal_status"] not in temporal_transitions[current["temporal_status"]]:
                raise ValueError("invalid temporal-state transition")
            if evidence_kind not in {"clock", "supersession", "human_review"}:
                raise PermissionError("temporal transition requires clock or host supersession evidence")

        previous = copy.deepcopy(row)
        row["typed_state"] = target
        row["verification"] = {
            "UNVERIFIED": "UNVERIFIED", "SUPPORTED": "SUPPORTED",
            "CONFIRMED": "CONFIRMED", "CORROBORATED": "CONFIRMED",
            "CONTRADICTED": "REFUTED", "UNKNOWN": "UNVERIFIED",
        }[target["epistemic_status"]]
        row["updated_at"] = time.time()
        desk = row["address"]["desk"]
        try:
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            self._append_history(
                "typed_state_transition", placement_id=placement_id,
                before=previous, after=row,
                details={"evidence": evidence_copy, "changed_axes": sorted(changed)},
            )
        except BaseException:
            self._placements[placement_id] = previous
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            raise
        updated = copy.deepcopy(row)
        updated["previous_sha256"] = previous_fingerprint
        updated["current_sha256"] = self._record_fingerprint(row)
        return updated

    def _require_current_fingerprint(self, row: Mapping[str, Any], expected_sha256: str) -> str:
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_sha256)
        ):
            raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
        current = self._record_fingerprint(row)
        if current != expected_sha256:
            raise RuntimeError("memory_conflict: placement changed since it was read")
        return current

    def edit(
        self,
        placement_id: str,
        payload: Any,
        *,
        source: Mapping[str, Any],
        expected_sha256: str,
    ) -> dict[str, Any]:
        """Replace one placement payload using exact-ID optimistic concurrency.

        A content edit invalidates prior verification, confidence and reuse eligibility.
        The caller must provide new provenance; verification must be earned again.
        """
        if not isinstance(placement_id, str) or not placement_id:
            raise ValueError("placement_id must be a non-empty exact identifier")
        if not isinstance(source, Mapping) or not source:
            raise ValueError("source provenance is required for a memory edit")
        row = self._placements.get(placement_id)
        if row is None:
            raise KeyError(f"unknown placement: {placement_id}")
        previous_fingerprint = self._require_current_fingerprint(row, expected_sha256)
        payload_copy = _json_copy(payload, name="payload")
        source_copy = _json_copy(dict(source), name="source")
        desk = row["address"]["desk"]
        projected = self._usage(desk) - _encoded_size(row["payload"]) + _encoded_size(payload_copy)
        budget = self.static_budget_bytes if desk == "STATIC" else self.dynamic_budget_bytes
        if projected > budget:
            raise MemoryError(f"{desk.lower()} desk budget exceeded: {projected}>{budget} bytes")

        previous = copy.deepcopy(row)
        row["payload"] = payload_copy
        row["source"] = source_copy
        row["verification"] = "UNVERIFIED"
        if "typed_state" in row:
            row["typed_state"] = dict(
                row["typed_state"], epistemic_status="UNVERIFIED", temporal_status="CURRENT",
            )
        row["confidence"] = None
        row["reusable"] = False
        row["updated_at"] = time.time()
        if desk == "STATIC" and self.store is not None:
            try:
                self.save_static()
            except BaseException:
                self._placements[placement_id] = previous
                raise
        try:
            self._append_history("edit", placement_id=placement_id, before=previous, after=row)
        except BaseException:
            self._placements[placement_id] = previous
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            raise
        edited = copy.deepcopy(row)
        edited["previous_sha256"] = previous_fingerprint
        edited["current_sha256"] = self._record_fingerprint(row)
        return edited

    def forget(
        self,
        placement_id: str,
        *,
        expected_sha256: str,
        allow_static: bool = False,
    ) -> dict[str, Any]:
        """Forget one exact placement without cascading through references."""
        if not isinstance(placement_id, str) or not placement_id:
            raise ValueError("placement_id must be a non-empty exact identifier")
        if not isinstance(allow_static, bool):
            raise TypeError("allow_static must be boolean")
        row = self._placements.get(placement_id)
        if row is None:
            raise KeyError(f"unknown placement: {placement_id}")
        current_fingerprint = self._require_current_fingerprint(row, expected_sha256)
        desk = row["address"]["desk"]
        if desk == "STATIC" and not allow_static:
            raise PermissionError("forgetting static memory requires explicit allow_static=True")
        incoming = sorted(
            source_id for source_id, source in self._placements.items()
            if source_id != placement_id
            and any(link.get("target") == placement_id for link in source.get("links", []))
        )
        if incoming:
            raise PermissionError(f"placement is referenced by other memory: {', '.join(incoming[:8])}")

        previous = copy.deepcopy(row)
        del self._placements[placement_id]
        if desk == "STATIC" and self.store is not None:
            try:
                self.save_static()
            except BaseException:
                self._placements[placement_id] = previous
                raise
        try:
            self._append_history("forget", placement_id=placement_id, before=previous, after=None)
        except BaseException:
            self._placements[placement_id] = previous
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            raise
        return {
            "forgotten": True,
            "placement_id": placement_id,
            "desk": desk,
            "record_sha256": current_fingerprint,
        }

    def list_placements(
        self,
        *,
        desk: str | None = None,
        source_type: str | None = None,
        content_type: str | None = None,
        epistemic_status: str | None = None,
        execution_status: str | None = None,
        temporal_status: str | None = None,
    ) -> list[dict[str, Any]]:
        filters = {
            "source_type": (source_type, SOURCES),
            "content_type": (content_type, CONTENT_TYPES),
            "epistemic_status": (epistemic_status, EPISTEMIC_STATUSES),
            "execution_status": (execution_status, EXECUTION_STATUSES),
            "temporal_status": (temporal_status, TEMPORAL_STATUSES),
        }
        if desk is not None and desk not in DESKS:
            raise ValueError("desk must be DYNAMIC or STATIC")
        for name, (value, allowed) in filters.items():
            if value is not None and (not isinstance(value, str) or value not in allowed):
                raise ValueError(f"{name} must use a registered typed-state value")
        state_filters = (
            ("source", source_type),
            ("content_type", content_type),
            ("epistemic_status", epistemic_status),
            ("execution_status", execution_status),
            ("temporal_status", temporal_status),
        )
        selected = []
        for row in self._placements.values():
            if desk is not None and row["address"]["desk"] != desk:
                continue
            state = row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            )
            if any(value is not None and state[field] != value for field, value in state_filters):
                continue
            selected.append(copy.deepcopy(row))
        return selected

    def desk_costs(self) -> dict[str, Any]:
        static_bytes = self._usage("STATIC")
        dynamic_bytes = self._usage("DYNAMIC")
        occupancy = min(1.0, static_bytes / self.static_budget_bytes)
        dynamic_occupancy = min(1.0, dynamic_bytes / self.dynamic_budget_bytes)
        return {
            "static_usage_bytes": static_bytes,
            "static_budget_bytes": self.static_budget_bytes,
            "static_remaining_bytes": max(0, self.static_budget_bytes - static_bytes),
            "static_occupancy": round(occupancy, 6),
            "static_read_latency": self._latency_summary("STATIC"),
            "static_storage_cost": round(occupancy * (0.25 + 1.75 * occupancy * occupancy), 6),
            "static_reward_multiplier": round(max(0.1, 1.0 - 0.9 * occupancy * occupancy), 6),
            "dynamic_usage_bytes": dynamic_bytes,
            "usage_measurement": "payload_json_bytes_only",
            "dynamic_occupancy": round(dynamic_occupancy, 6),
            "dynamic_remaining_bytes": max(0, self.dynamic_budget_bytes - dynamic_bytes),
            "dynamic_budget_bytes": self.dynamic_budget_bytes,
            "dynamic_read_latency": self._latency_summary("DYNAMIC"),
            "dynamic_storage_cost": 0.0,
            "dynamic_reward_multiplier": 1.0,
        }

    def update_verification(
        self,
        placement_id: str,
        verification: str,
        *,
        expected_sha256: str,
        evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compatibility wrapper that updates legacy verification through typed evidence."""
        if verification not in VERIFICATIONS:
            raise ValueError("verification must use a registered status")
        row = self._placements.get(placement_id)
        if row is None:
            raise KeyError(f"unknown placement: {placement_id}")
        current = validate_typed_state(row.get("typed_state") or infer_typed_state(
            kind=row["kind"], reality=row["reality"], verification=row["verification"],
            source=row.get("source", {}),
        ))
        target_epistemic = {
            "UNVERIFIED": "UNVERIFIED", "SUPPORTED": "SUPPORTED",
            "CONFIRMED": "CONFIRMED", "REFUTED": "CONTRADICTED",
        }[verification]
        if current["epistemic_status"] == target_epistemic:
            self._require_current_fingerprint(row, expected_sha256)
            return copy.deepcopy(row)
        target = dict(current, epistemic_status=target_epistemic)
        return self.update_typed_state(
            placement_id, target, expected_sha256=expected_sha256, evidence=evidence,
        )

    def mark_reused(self, placement_id: str) -> dict[str, Any]:
        row = self._placements[placement_id]
        previous = copy.deepcopy(row)
        row["reuse_count"] += 1
        row["updated_at"] = time.time()
        desk = row["address"]["desk"]
        try:
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            self._append_history("mark_reused", placement_id=placement_id, before=previous, after=row)
        except BaseException:
            self._placements[placement_id] = previous
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            raise
        return copy.deepcopy(row)

    def promotion_candidate(self, placement_id: str) -> dict[str, Any]:
        row = self._placements[placement_id]
        state = validate_typed_state(row.get("typed_state") or infer_typed_state(
            kind=row["kind"], reality=row["reality"], verification=row["verification"],
            source=row.get("source", {}),
        ))
        eligible = (
            row["address"]["desk"] == "DYNAMIC"
            and row["reusable"]
            and row["verification"] in {"SUPPORTED", "CONFIRMED"}
            and state["epistemic_status"] in {"SUPPORTED", "CONFIRMED", "CORROBORATED"}
            and state["execution_status"] in {"NOT_APPLICABLE", "VERIFIED"}
            and state["temporal_status"] == "CURRENT"
            and state["scope"] == "record"
            and row["reuse_count"] >= 2
        )
        return {
            "placement_id": placement_id,
            "eligible": eligible,
            "requirements": {
                "reusable": row["reusable"],
                "verification": row["verification"],
                "reuse_count": row["reuse_count"],
                "minimum_reuse_count": 2,
            },
            "auto_promoted": False,
        }

    def move(self, placement_id: str, desk: str) -> dict[str, Any]:
        if desk not in DESKS:
            raise ValueError("desk must be DYNAMIC or STATIC")
        row = self._placements[placement_id]
        if desk == "STATIC" and not self.promotion_candidate(placement_id)["eligible"]:
            raise PermissionError("only verified, reusable placements with repeated use can enter STATIC")
        if desk == "STATIC":
            transient_links = [
                link["target"] for link in row["links"]
                if self._placements[link["target"]]["address"]["desk"] == "DYNAMIC"
            ]
            if transient_links:
                raise PermissionError("static placements cannot retain links to dynamic memory")
        previous = row["address"]["desk"]
        previous_updated = row["updated_at"]
        current_size = _encoded_size(row["payload"])
        projected = self._usage(desk) + (current_size if previous != desk else 0)
        budget = self.static_budget_bytes if desk == "STATIC" else self.dynamic_budget_bytes
        if projected > budget:
            raise MemoryError(f"{desk.lower()} desk budget exceeded: {projected}>{budget} bytes")
        row["address"]["desk"] = desk
        row["updated_at"] = time.time()
        if desk == "STATIC" and self.store is not None:
            try:
                self.save_static()
            except BaseException:
                row["address"]["desk"] = previous
                row["updated_at"] = previous_updated
                raise
        before_record = copy.deepcopy(row)
        before_record["address"]["desk"] = previous
        before_record["updated_at"] = previous_updated
        try:
            self._append_history("move", placement_id=placement_id, before=before_record, after=row)
        except BaseException:
            row["address"]["desk"] = previous
            row["updated_at"] = previous_updated
            if desk == "STATIC" and self.store is not None:
                self.save_static()
            raise
        return copy.deepcopy(row)

    def clear_dynamic(self) -> dict[str, int]:
        """Discard ephemeral placements without invalidating static references."""
        pending = {
            key for key, row in self._placements.items()
            if row["address"]["desk"] == "DYNAMIC"
            and row["source"].get("kind") == "model_proposal"
            and row["payload"].get("review_status", "PENDING_REVIEW") == "PENDING_REVIEW"
        }
        removed = {
            key for key, row in self._placements.items()
            if row["address"]["desk"] == "DYNAMIC" and key not in pending
        }
        for row in self._placements.values():
            if row["address"]["desk"] != "STATIC":
                continue
            dangling = [link["target"] for link in row["links"] if link["target"] in removed]
            if dangling:
                raise RuntimeError("dynamic placements are still referenced by static memory")
        if removed:
            self._append_history(
                "clear_dynamic", placement_id=None, before=None, after=None,
                details={"placement_ids": sorted(removed), "reason": "turn_reset"},
            )
        for key in removed:
            del self._placements[key]
        self._active_task_id = None
        return {"removed": len(removed), "static_retained": len(self._placements)}

    def model_context(self, *, workflow_state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return memory/evidence context; optional workflow projection is read-only and TaskTree-owned."""
        if workflow_state is not None and not isinstance(workflow_state, Mapping):
            raise TypeError("workflow_state must be a mapping or None")
        static_schemas = [
            {"kind": row["kind"], "payload": copy.deepcopy(row["payload"]),
             "id": row["id"], "verification": row["verification"]}
            for row in self._placements.values()
            if row["address"]["desk"] == "STATIC"
            and (row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            ))["epistemic_status"] in {"SUPPORTED", "CONFIRMED", "CORROBORATED"}
            and (row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            ))["temporal_status"] == "CURRENT"
            and (row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            ))["scope"] == "record"
            and row["kind"] in {
                "EPISTEMIC_SCHEMA", "INTERPRETATION_SCHEMA", "WORKSPACE_POLICY",
                "TYPE_RELATION_SCHEMA", "SPATIAL_SCHEMA", "COST_COMPUTE_SCHEMA",
                "SOURCE_CATALOG_SCHEMA", "LOGICAL_VIRTUAL_LINUX_SCHEMA",
            }
        ]
        current_task = None
        current_workflow = None
        if workflow_state is not None:
            workflow_nodes = workflow_state.get("nodes")
            if not isinstance(workflow_nodes, list):
                raise ValueError("workflow_state must contain a nodes list")
            current_workflow = {
                "root_id": workflow_state.get("root_id"),
                "revision": workflow_state.get("revision"),
                "node_count": len(workflow_nodes),
                "pending_count": sum(
                    isinstance(node, Mapping) and node.get("status") not in {"COMPLETED", "SKIPPED", "CANCELLED"}
                    for node in workflow_nodes
                ),
                "execution_authorized": False,
            }
        if workflow_state is None and self._active_task_id is not None and self._active_task_id in self._placements:
            task_record = self._placements[self._active_task_id]
            task_payload = task_record["payload"]
            current_task = {
                "id": self._active_task_id,
                "title": task_payload["title"],
                "stages": copy.deepcopy(task_payload["stages"]),
                "checklist": [
                    {"id": item_id, **copy.deepcopy(self._placements[item_id]["payload"])}
                    for item_id in task_payload["checklist"]["items"]
                ],
            }
        proposals = [
            {"id": row["id"], "kind": row["kind"], **copy.deepcopy(row["payload"]),
             "reality": row["reality"], "interpretation": row["interpretation"],
             "verification": row["verification"]}
            for row in self._placements.values()
            if row["address"]["desk"] == "DYNAMIC"
            and row["source"].get("kind") == "model_proposal"
            and row["payload"].get("review_status", "PENDING_REVIEW") == "PENDING_REVIEW"
            and (row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            ))["epistemic_status"] in {"UNVERIFIED", "UNKNOWN"}
            and (row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            ))["execution_status"] == "PROPOSED"
            and (row.get("typed_state") or infer_typed_state(
                kind=row["kind"], reality=row["reality"], verification=row["verification"],
                source=row.get("source", {}),
            ))["temporal_status"] == "CURRENT"
        ]
        current_turn = []
        for row in self._placements.values():
            if row["address"]["desk"] != "DYNAMIC" or row["kind"] not in {
                "USER_INPUT", "REQUEST_INTENT", "INTERPRETATION_SLOT",
            }:
                continue
            payload = copy.deepcopy(row["payload"])
            if row["kind"] in {"USER_INPUT", "REQUEST_INTENT"}:
                payload.pop("text", None)
                payload["text_location"] = "current_prompt"
            current_record = {
                "id": row["id"], "kind": row["kind"], "reality": row["reality"],
                "interpretation": row["interpretation"], "verification": row["verification"],
                "payload": payload, "source": copy.deepcopy(row["source"]),
                "links": copy.deepcopy(row["links"]),
            }
            if row.get("typed_state", {}).get("scope") == "receipt_event_only":
                current_record["typed_state_scope"] = "receipt_event_only"
            current_turn.append(current_record)
        costs = self.desk_costs()
        return {
            "schema_version": 1,
            "axes": {"reality": sorted(REALITIES), "interpretation": sorted(INTERPRETATIONS),
                     "verification": sorted(VERIFICATIONS)},
            "typed_state_scope_rule": "receipt_event_only means CONFIRMED records input receipt, not truth of claims inside user text",
            "stage_order": list(DEFAULT_STAGES),
            "desks": {
                "default": "DYNAMIC",
                "dynamic_soft_cost": 0,
                "static_occupancy_cost": costs["static_storage_cost"],
                "dynamic": {
                    "usage_bytes": costs["dynamic_usage_bytes"],
                    "budget_bytes": costs["dynamic_budget_bytes"],
                    "remaining_bytes": costs["dynamic_remaining_bytes"],
                    "occupancy": costs["dynamic_occupancy"],
                    "storage_cost": costs["dynamic_storage_cost"],
                    "latency": costs["dynamic_read_latency"],
                },
                "static": {
                    "usage_bytes": costs["static_usage_bytes"],
                    "budget_bytes": costs["static_budget_bytes"],
                    "remaining_bytes": costs["static_remaining_bytes"],
                    "occupancy": costs["static_occupancy"],
                    "storage_cost": costs["static_storage_cost"],
                    "reward_multiplier": costs["static_reward_multiplier"],
                    "latency": costs["static_read_latency"],
                },
                "selection_guidance": {
                    "dynamic": "preferred for temporary hypotheses and active work; occupancy is a capacity signal, not a zero-latency guarantee",
                    "static": "use for verified reusable knowledge; account for persistent occupancy cost and measured read latency",
                    "latency_is_measured_not_predicted": True,
                    "latency_sample_window": 64,
                    "no_samples_means_unknown": True,
                },
            },
            "static_schemas": static_schemas,
            "current_turn": current_turn,
            "drives": self.drive_signals(workflow_state=workflow_state),
            "current_task": current_task,
            "current_workflow": current_workflow,
            "model_proposals": proposals,
            "drive_semantics": {
                "reward_is_event_local_not_a_cumulative_balance": True,
                "previous_reward_never_reduces_future_costs": True,
                "static_storage_cost_is_always_a_cost": True,
                "reward_and_cost_are_reported_separately": True,
                "curiosity_tracks_unresolved_hypotheses": True,
                "skepticism_tracks_unverified_predictions": True,
                "completion_drive_tracks_pending_work_not_reward_debt": True,
                "drives_are_bounded_control_signals_not_emotions": True,
            },
            "policy": {
                "original_source_is_immutable": True,
                "predicted_interpretation_is_not_fact": True,
                "unverified_prediction_is_not_actionable": True,
                "checklist_is_plan_not_execution": True,
                "tool_execution_requires_host_authorization": True,
            },
        }

    def add_model_proposals(
        self,
        *,
        interpretation: str | None = None,
        checklist: Sequence[Mapping[str, Any]] = (),
        source_task_id: str | None = None,
        related_placement_ids: Sequence[str] = (),
        related_history_refs: Sequence[Mapping[str, str]] = (),
    ) -> dict[str, Any]:
        """Accept optional model proposals as unverified placements; never execute them."""
        if interpretation is not None and (not isinstance(interpretation, str) or not interpretation.strip() or len(interpretation) > 1024):
            raise ValueError("predicted interpretation must be a non-empty string up to 1024 characters")
        if not isinstance(checklist, (list, tuple)) or len(checklist) > 8:
            raise ValueError("model checklist proposals must be a sequence of at most 8 items")
        if not isinstance(related_placement_ids, (list, tuple)) or len(related_placement_ids) > 8:
            raise ValueError("related_placement_ids must be a sequence of at most 8 exact IDs")
        if len(set(related_placement_ids)) != len(related_placement_ids):
            raise ValueError("related_placement_ids must not contain duplicates")
        if any(not isinstance(key, str) or key not in self._placements for key in related_placement_ids):
            raise KeyError("related placement does not exist")
        if not isinstance(related_history_refs, (list, tuple)) or len(related_history_refs) > 8:
            raise ValueError("related_history_refs must be a sequence of at most 8 verified references")
        normalized_history_refs: list[dict[str, str]] = []
        for reference in related_history_refs:
            if not isinstance(reference, Mapping) or set(reference) != {"placement_id", "event_sha256"}:
                raise ValueError("each history reference requires exactly placement_id and event_sha256")
            placement_id = reference["placement_id"]
            event_sha256 = reference["event_sha256"]
            if (not isinstance(placement_id, str) or not placement_id
                    or not isinstance(event_sha256, str) or len(event_sha256) != 64
                    or any(char not in "0123456789abcdef" for char in event_sha256)):
                raise ValueError("history reference identity or SHA-256 is invalid")
            matching_event = self._find_history_event(placement_id, event_sha256)
            if matching_event is not None and matching_event.get("before") is None and matching_event.get("after") is None:
                matching_event = None
            if matching_event is None:
                raise ValueError("history reference does not match a verified workbench history event")
            normalized_history_refs.append({
                "placement_id": placement_id,
                "event_sha256": event_sha256,
            })
        pending_count = sum(
            row["address"]["desk"] == "DYNAMIC"
            and row["source"].get("kind") == "model_proposal"
            and row["payload"].get("review_status", "PENDING_REVIEW") == "PENDING_REVIEW"
            for row in self._placements.values()
        )
        if pending_count + len(checklist) + (1 if interpretation is not None else 0) > self.MAX_PENDING_MODEL_PROPOSALS:
            raise MemoryError("pending model proposal limit reached; review existing proposals first")
        normalized = []
        for index, item in enumerate(checklist):
            if not isinstance(item, Mapping):
                raise TypeError("each proposed checklist item must be an object")
            allowed = {"title", "action", "success_criteria", "stage"}
            if set(item) - allowed or not {"action", "success_criteria"}.issubset(item):
                raise ValueError("proposed checklist items contain missing or unsupported fields")
            stage = item.get("stage", "DECOMPOSE")
            if stage not in DEFAULT_STAGES:
                raise ValueError("proposed checklist item has an unknown stage")
            title = item.get("title", f"Model proposal {index + 1}")
            if not isinstance(title, str) or not title.strip() or len(title) > 160:
                raise ValueError("proposed checklist title must be a non-empty string up to 160 characters")
            action = _json_copy(item["action"], name="action")
            criteria = _json_copy(item["success_criteria"], name="success_criteria")
            if not isinstance(action, dict) or not isinstance(action.get("op"), str) or not action["op"].strip():
                raise ValueError("proposed action must be a typed object with a non-empty op")
            if not isinstance(criteria, dict) or not criteria:
                raise ValueError("proposed success_criteria must be a non-empty object")
            normalized.append({"title": title.strip(), "action": action,
                               "success_criteria": criteria, "stage": stage,
                               "status": "TODO", "evidence": None,
                               "execution_state": "NOT_EXECUTED",
                               "review_status": "PENDING_REVIEW"})
        predicted_payload = None
        if interpretation is not None:
            predicted_payload = {"candidate": interpretation.strip(),
                                 "source_task_id": source_task_id,
                                 "actionable": False, "review_status": "PENDING_REVIEW"}
            if normalized_history_refs:
                predicted_payload["related_history_refs"] = normalized_history_refs
        added_payloads = ([predicted_payload] if predicted_payload is not None else []) + normalized
        required = sum(_encoded_size(payload) for payload in added_payloads)
        if self._usage("DYNAMIC") + required > self.dynamic_budget_bytes:
            raise MemoryError("dynamic desk budget exceeded while adding model proposals")
        predicted_record = None
        if predicted_payload is not None:
            predicted_record = self.put(
                predicted_payload, kind="MODEL_INTERPRETATION",
                reality="HYPOTHETICAL", interpretation="PREDICTED",
                verification="UNVERIFIED", confidence=None, reusable=False,
                source={"kind": "model_proposal", "task_id": source_task_id},
                links=[{"relation": "challenges", "target": key} for key in related_placement_ids],
            )
        checklist_records = [
            self.put(
                payload, kind="CHECKLIST_ITEM", reality="INTENT", interpretation="ORIGINAL",
                verification="UNVERIFIED", reusable=False,
                source={"kind": "model_proposal", "task_id": source_task_id},
            )
            for payload in normalized
        ]
        return {"interpretation": predicted_record, "checklist": checklist_records,
                "executed_actions": 0}

    def review_model_proposal(
        self, placement_id: str, decision: str, *, evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        if decision not in {"ACCEPTED", "REJECTED", "DEFERRED"}:
            raise ValueError("decision must be ACCEPTED, REJECTED, or DEFERRED")
        row = self._placements[placement_id]
        if row["address"]["desk"] != "DYNAMIC" or row["source"].get("kind") != "model_proposal":
            raise PermissionError("only dynamic model proposals can be reviewed")
        if row["payload"].get("review_status", "PENDING_REVIEW") != "PENDING_REVIEW":
            raise ValueError("model proposal has already been reviewed")
        if not isinstance(evidence, Mapping) or not evidence:
            raise ValueError("review decision requires non-empty evidence")
        previous = copy.deepcopy(row)
        row["payload"]["review_status"] = decision
        row["payload"]["review_evidence"] = _json_copy(dict(evidence), name="review evidence")
        if decision == "ACCEPTED" and "typed_state" in row:
            row["typed_state"] = dict(row["typed_state"], execution_status="APPROVED")
        row["updated_at"] = time.time()
        try:
            self._append_history("review_model_proposal", placement_id=placement_id, before=previous, after=row)
        except BaseException:
            self._placements[placement_id] = previous
            raise
        return copy.deepcopy(row)

    def summary(self) -> dict[str, Any]:
        costs = self.desk_costs()
        kinds: dict[str, int] = {}
        for row in self._placements.values():
            key = f"{row['address']['desk']}:{row['kind']}"
            kinds[key] = kinds.get(key, 0) + 1
        return {"placement_count": len(self._placements), "kind_counts": kinds, "desk_costs": costs}

    def drive_signals(self, *, workflow_state: Mapping[str, Any] | None = None) -> dict[str, float]:
        """Derive bounded control signals from current work and epistemic uncertainty.

        Earned balance is supplied by the host evaluator, bounded to a maximum
        50% reduction in operating penalties, and never offsets storage cost.
        """
        unresolved = sum(
            row["reality"] == "HYPOTHETICAL" and row["verification"] == "UNVERIFIED"
            for row in self._placements.values()
        )
        unverified_predictions = sum(
            row["interpretation"] == "PREDICTED" and row["verification"] == "UNVERIFIED"
            for row in self._placements.values()
        )
        pending_work = 0
        if workflow_state is not None:
            nodes = workflow_state.get("nodes")
            if not isinstance(nodes, list):
                raise ValueError("workflow_state must contain a nodes list")
            pending_work = sum(
                isinstance(node, Mapping) and node.get("status") not in {"COMPLETED", "SKIPPED", "CANCELLED"}
                for node in nodes
            )
        elif self._active_task_id is not None and self._active_task_id in self._placements:
            task = self._placements[self._active_task_id]["payload"]
            pending_stages = sum(stage["status"] == "PENDING" for stage in task["stages"])
            pending_items = sum(
                self._placements[item_id]["payload"]["status"] in {"TODO", "ACTIVE", "BLOCKED"}
                for item_id in task["checklist"]["items"]
            )
            pending_work = pending_stages + pending_items
        return WorkspaceEconomics.drive_signals(
            unresolved_hypotheses=unresolved,
            unverified_predictions=unverified_predictions,
            pending_work=pending_work,
        )

    def score_activity(self, *, reward_ledger: Any | None = None, **measurements: Any) -> dict[str, Any]:
        """Score an event using verified credit read from a host-owned ledger.

        Callers cannot supply a numeric credit balance directly: only the
        ledger's accessor may provide it. Resource/idle/storage costs remain
        outside the credit-relief channel.
        """
        if "verified_earned_credit" in measurements:
            raise TypeError("verified_earned_credit must come from a host reward ledger")
        credit = 0.0
        if reward_ledger is not None:
            getter = getattr(reward_ledger, "verified_earned_credit", None)
            if not callable(getter):
                raise TypeError("reward_ledger must expose verified_earned_credit()")
            credit = getter()
        return WorkspaceEconomics.score(
            **measurements,
            verified_earned_credit=credit,
            static_occupancy=float(self.desk_costs()["static_occupancy"]),
        )

    def create_task(
        self,
        title: str,
        *,
        steps: Sequence[Mapping[str, Any]] = (),
        stages: Sequence[str] = DEFAULT_STAGES,
    ) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("task title must be non-empty")
        if not isinstance(stages, (list, tuple)) or not stages or any(
            not isinstance(stage, str) or stage not in DEFAULT_STAGES for stage in stages
        ):
            raise ValueError("stages must be a non-empty ordered subset of registered stages")
        if len(set(stages)) != len(stages):
            raise ValueError("stages must not contain duplicates")
        stage_positions = [DEFAULT_STAGES.index(stage) for stage in stages]
        if stage_positions != sorted(stage_positions):
            raise ValueError("stages must preserve the registered stage order")
        if not isinstance(steps, (list, tuple)):
            raise TypeError("steps must be a sequence")

        normalized_steps = []
        estimated_bytes = 0
        for index, step in enumerate(steps):
            if not isinstance(step, Mapping):
                raise TypeError("each step must be an object")
            if "action" not in step or "success_criteria" not in step:
                raise ValueError("each step requires action and success_criteria")
            stage = step.get("stage", "EXECUTE")
            if stage not in stages:
                raise ValueError(f"checklist stage is not part of this task: {stage!r}")
            payload = {
                "title": str(step.get("title", f"Step {index + 1}")),
                "action": _json_copy(step["action"], name="action"),
                "success_criteria": _json_copy(step["success_criteria"], name="success_criteria"),
                "status": "TODO", "evidence": None, "stage": stage,
            }
            normalized_steps.append(payload)
            estimated_bytes += _encoded_size(payload)
        task_payload = {
            "title": title.strip(),
            "stages": [{"id": stage, "status": "PENDING", "completed_at": None} for stage in stages],
            "checklist": {"items": [], "status": "TODO"},
        }
        estimated_bytes += _encoded_size(task_payload)
        if self._usage("DYNAMIC") + estimated_bytes > self.dynamic_budget_bytes:
            raise MemoryError("dynamic desk budget exceeded while creating task")

        task_offset = self._next_id - 1
        task_id = self._new_id()
        checklist_ids: list[str] = []
        for payload in normalized_steps:
            item = self.put(
                payload, kind="CHECKLIST_ITEM", reality="INTENT", interpretation="ORIGINAL",
                verification="UNVERIFIED", reusable=False,
            )
            checklist_ids.append(item["id"])
        task_payload["checklist"]["items"] = checklist_ids
        record = {
            "id": task_id,
            "kind": "TASK",
            "payload": task_payload,
            "reality": "INTENT",
            "interpretation": "ORIGINAL",
            "verification": "UNVERIFIED",
            "typed_state": {
                "source": "SYSTEM", "content_type": "PLAN",
                "epistemic_status": "UNVERIFIED", "execution_status": "PROPOSED",
                "temporal_status": "CURRENT", "scope": "record",
            },
            "source": {"kind": "host_runtime"},
            "confidence": None,
            "reusable": False,
            "reuse_count": 0,
            "links": [{"relation": "checklist_item", "target": key} for key in checklist_ids],
            "address": {"desk": "DYNAMIC", "bucket": "TASK", "offset": task_offset},
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        self._placements[task_id] = record
        self._active_task_id = task_id
        return copy.deepcopy(record["payload"] | {"id": task_id})

    def complete_stage(
        self,
        task_id: str,
        stage_id: str,
        *,
        evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        task = self._placements[task_id]
        if task["kind"] != "TASK":
            raise ValueError("placement is not a task")
        stages = task["payload"]["stages"]
        positions = [index for index, row in enumerate(stages) if row["id"] == stage_id]
        if not positions:
            raise KeyError(f"unknown task stage: {stage_id}")
        index = positions[0]
        if index and stages[index - 1]["status"] not in {"COMPLETED", "SKIPPED"}:
            raise ValueError(f"previous stage {stages[index - 1]['id']} is not complete")
        if stages[index]["status"] != "PENDING":
            raise ValueError(f"stage {stage_id} is not pending")
        checklist_ids = task["payload"]["checklist"]["items"]
        incomplete = [
            self._placements[item_id]["payload"]["title"]
            for item_id in checklist_ids
            if self._placements[item_id]["payload"]["stage"] == stage_id
            and self._placements[item_id]["payload"]["status"] != "COMPLETED"
        ]
        if incomplete:
            raise ValueError(f"stage {stage_id} has incomplete checklist items: {incomplete}")
        evidence_data = _json_copy(dict(evidence or {}), name="stage evidence")
        if not evidence_data:
            evidence_data = {
                "host_completed": True,
                "completed_checklist_ids": [
                    item_id for item_id in checklist_ids
                    if self._placements[item_id]["payload"]["stage"] == stage_id
                ],
            }
        stages[index]["status"] = "COMPLETED"
        stages[index]["completed_at"] = time.time()
        stages[index]["evidence"] = evidence_data
        task["updated_at"] = time.time()
        return copy.deepcopy(task["payload"])

    def skip_stage(
        self,
        task_id: str,
        stage_id: str,
        *,
        reason: str,
        evidence: Mapping[str, Any],
    ) -> dict[str, Any]:
        task = self._placements[task_id]
        if task["kind"] != "TASK":
            raise ValueError("placement is not a task")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("skip reason must be a non-empty string up to 500 characters")
        if not isinstance(evidence, Mapping) or not evidence:
            raise ValueError("skipping a stage requires evidence")
        stages = task["payload"]["stages"]
        positions = [index for index, row in enumerate(stages) if row["id"] == stage_id]
        if not positions:
            raise KeyError(f"unknown task stage: {stage_id}")
        index = positions[0]
        if index and stages[index - 1]["status"] not in {"COMPLETED", "SKIPPED"}:
            raise ValueError(f"previous stage {stages[index - 1]['id']} is not complete")
        if stages[index]["status"] != "PENDING":
            raise ValueError(f"stage {stage_id} is not pending")
        checklist_ids = task["payload"]["checklist"]["items"]
        blocking = [
            self._placements[item_id]["payload"]["title"]
            for item_id in checklist_ids
            if self._placements[item_id]["payload"]["stage"] == stage_id
            and self._placements[item_id]["payload"]["status"] not in {"COMPLETED", "BLOCKED"}
        ]
        if blocking:
            raise ValueError(f"stage {stage_id} cannot be skipped with active checklist items: {blocking}")
        stages[index]["status"] = "SKIPPED"
        stages[index]["completed_at"] = time.time()
        stages[index]["skip_reason"] = reason.strip()
        stages[index]["evidence"] = _json_copy(dict(evidence), name="stage evidence")
        task["updated_at"] = time.time()
        return copy.deepcopy(task["payload"])

    def update_checklist_item(
        self,
        placement_id: str,
        status: str,
        *,
        evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if status not in CHECKLIST_STATUSES:
            raise ValueError("invalid checklist status")
        row = self._placements[placement_id]
        if row["kind"] != "CHECKLIST_ITEM":
            raise ValueError("placement is not a checklist item")
        if evidence is not None and not isinstance(evidence, Mapping):
            raise TypeError("evidence must be an object")
        if status == "COMPLETED" and not evidence:
            raise ValueError("completed checklist items require non-empty evidence")
        row["payload"]["status"] = status
        row["payload"]["evidence"] = _json_copy(dict(evidence), name="evidence") if evidence is not None else None
        row["updated_at"] = time.time()
        if status == "COMPLETED":
            row["verification"] = "SUPPORTED"
        for task in self._placements.values():
            if task["kind"] != "TASK" or placement_id not in task["payload"]["checklist"]["items"]:
                continue
            checklist_rows = [self._placements[key]["payload"] for key in task["payload"]["checklist"]["items"]]
            statuses = {item["status"] for item in checklist_rows}
            task["payload"]["checklist"]["status"] = (
                "COMPLETED" if statuses == {"COMPLETED"}
                else "BLOCKED" if "BLOCKED" in statuses
                else "ACTIVE" if "ACTIVE" in statuses or "COMPLETED" in statuses
                else "TODO"
            )
            task["updated_at"] = time.time()
        return copy.deepcopy(row)

    def save_static(self) -> dict[str, Any]:
        if self.store is None:
            raise RuntimeError("a MemoryStore is required to persist static placements")
        rows = self.list_placements(desk="STATIC")
        snapshot = {"schema_version": 1, "placements": rows, "saved_at": time.time()}
        self.store.save_snapshot(self.SNAPSHOT_NAME, snapshot)
        return {"status": "saved", "placement_count": len(rows), "bytes": _encoded_size(rows)}


class WorkspaceEconomics:
    """Event-local positive reward and independent cost channels."""

    @staticmethod
    def drive_signals(
        *,
        unresolved_hypotheses: int = 0,
        unverified_predictions: int = 0,
        pending_work: int = 0,
    ) -> dict[str, float]:
        for name, value in (("unresolved_hypotheses", unresolved_hypotheses),
                            ("unverified_predictions", unverified_predictions),
                            ("pending_work", pending_work)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        return {
            "completion_drive": round(1.0 - math.exp(-0.25 * pending_work), 6),
            "curiosity_drive": round(1.0 - math.exp(-0.35 * unresolved_hypotheses), 6),
            "skepticism_drive": round(1.0 - math.exp(-0.55 * unverified_predictions), 6),
            "pending_work": float(pending_work),
            "unresolved_hypotheses": float(unresolved_hypotheses),
            "unverified_predictions": float(unverified_predictions),
            "reward_is_event_local": True,
            "previous_reward_offsets_cost": False,
        }

    @staticmethod
    def score(
        *,
        usefulness: float,
        work_product_units: int,
        resource_units: float,
        progress_units: float,
        state_changes: int,
        elapsed_seconds: float,
        static_occupancy: float = 0.0,
        execution_occupancy: float = 0.0,
        non_resource_penalty: float = 0.0,
        verified_earned_credit: float = 0.0,
    ) -> dict[str, Any]:
        """Score one event with a bounded relief channel for non-resource penalties.

        Credit is supplied by the host-evaluated ledger. It is not spent or
        accumulated here. It cannot discount resource, idle, storage, or future
        costs. The maximum relief is 20% of the current non-resource penalty.
        """
        numeric = {
            "usefulness": usefulness,
            "resource_units": resource_units,
            "progress_units": progress_units,
            "elapsed_seconds": elapsed_seconds,
            "static_occupancy": static_occupancy,
            "execution_occupancy": execution_occupancy,
            "non_resource_penalty": non_resource_penalty,
            "verified_earned_credit": verified_earned_credit,
        }
        for name, value in numeric.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if usefulness > 1 or static_occupancy > 1 or execution_occupancy > 1:
            raise ValueError("usefulness and occupancy ratios must be in [0, 1]")
        if isinstance(work_product_units, bool) or not isinstance(work_product_units, int) or work_product_units < 0:
            raise ValueError("work_product_units must be a non-negative integer")
        if isinstance(state_changes, bool) or not isinstance(state_changes, int) or state_changes < 0:
            raise ValueError("state_changes must be a non-negative integer")

        output_reward = float(usefulness) * math.log1p(min(work_product_units, 64)) / math.log1p(64)
        progress_reward = min(0.5, float(progress_units) * 0.05)
        activity_units = float(progress_units) + state_changes + work_product_units / 64.0
        efficiency_reward = min(
            0.25,
            activity_units / (1.0 + float(resource_units) + float(elapsed_seconds)) * 0.25,
        )
        occupancy = float(static_occupancy)
        static_reward_multiplier = max(0.1, 1.0 - 0.9 * occupancy * occupancy)
        static_storage_cost = occupancy * (0.25 + 1.75 * occupancy * occupancy)
        exclusive = float(execution_occupancy)
        execution_exclusivity_multiplier = (1.0 - exclusive) ** 2
        positive_reward = ((output_reward + progress_reward + efficiency_reward)
                           * static_reward_multiplier * execution_exclusivity_multiplier)

        resource_cost = min(1.0, float(resource_units) * 0.025)
        idle_cost = 0.0
        if resource_units > 0 and progress_units == 0 and state_changes == 0:
            idle_cost = min(1.0, float(resource_units) * 0.08 + float(elapsed_seconds) * 0.01)
        penalty = float(non_resource_penalty)
        penalty_relief = min(penalty * 0.20, float(verified_earned_credit) * 0.01)
        remaining_penalty = penalty - penalty_relief
        total_cost = resource_cost + idle_cost + static_storage_cost + remaining_penalty
        return {
            "reward": round(positive_reward, 4),
            "positive_reward": round(positive_reward, 4),
            "cost": round(total_cost, 4),
            "net_score": round(positive_reward - total_cost, 4),
            "output_reward": round(output_reward, 4),
            "progress_reward": round(progress_reward, 4),
            "efficiency_reward": round(efficiency_reward, 4),
            "resource_cost": round(resource_cost, 4),
            "idle_cost": round(idle_cost, 4),
            "static_storage_cost": round(static_storage_cost, 4),
            "non_resource_penalty": round(penalty, 4),
            "penalty_relief": round(penalty_relief, 4),
            "non_resource_penalty_cost": round(remaining_penalty, 4),
            "verified_earned_credit": round(float(verified_earned_credit), 4),
            "cost_breakdown": {
                "resource": round(resource_cost, 4),
                "idle": round(idle_cost, 4),
                "static_storage": round(static_storage_cost, 4),
                "non_resource_penalty_after_relief": round(remaining_penalty, 4),
            },
            "static_reward_multiplier": round(static_reward_multiplier, 4),
            "execution_occupancy": round(exclusive, 4),
            "execution_exclusivity_multiplier": round(execution_exclusivity_multiplier, 6),
            "execution_occupancy_scope": "host-measured or externally measured 0..1 share; unknown must be passed as zero only for compatibility and annotated unavailable by caller",
            "reward_accumulated": False,
            "reward_offsets_future_costs": False,
            "reward_offsets_resource_costs": False,
        }
