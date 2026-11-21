"""Bounded same-model peer slots, host admission, occupancy and typed inbox state."""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.foundations.execution.curve_policy import resolve_occupancy


def _number(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return parsed


def _json_value(value: Any, name: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite JSON-compatible data") from exc


class PeerSlotRegistry:
    """Logical slots share one injected model; slot count never creates model copies.

    Two idle, unassigned slots are reserved in addition to active work. Host
    capacity is the hard ceiling; model requests are proposals, never authority.
    """

    VERSION = 1
    MAX_EVENTS = 512
    MAX_INBOX = 128
    MAX_PROPOSALS = 64

    def __init__(
        self,
        *,
        baseline_pool: int = 2,
        minimum_idle: int = 2,
        max_slots: int = 8,
        path: str | Path | None = None,
        hard_ceilings: Mapping[str, float] | None = None,
    ) -> None:
        for name, value in (
            ("baseline_pool", baseline_pool), ("minimum_idle", minimum_idle),
            ("max_slots", max_slots),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if max_slots < baseline_pool + 1:
            raise ValueError("max_slots must leave room for baseline slots plus active work")
        if baseline_pool < minimum_idle:
            raise ValueError("baseline_pool cannot be smaller than minimum_idle")
        self.baseline_pool = baseline_pool
        self.minimum_idle = minimum_idle
        self.max_slots = max_slots
        self.path = Path(path) if path is not None else None
        self.hard_ceilings = {}
        for key, value in (hard_ceilings or {}).items():
            if not isinstance(key, str) or not key or len(key) > 64:
                raise ValueError("hard-ceiling metric names must be non-empty and bounded")
            ceiling = _number(value, f"hard_ceilings.{key}")
            if ceiling > 1.0:
                raise ValueError("normalized hard ceilings must be within [0, 1]")
            self.hard_ceilings[key] = ceiling
        self._lock = threading.RLock()
        self._state = self._empty()
        if self.path is not None and self.path.is_file():
            self._state = self._load()
        else:
            for index in range(baseline_pool):
                self._create_slot(baseline=True)
            self._save()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "revision": 0,
            "next_slot": 1,
            "slots": {},
            "proposals": {},
            "events": [],
        }

    def _event(self, name: str, *, slot_id: str | None = None, details: Mapping[str, Any] | None = None) -> None:
        self._state["revision"] += 1
        self._state["events"].append({
            "revision": self._state["revision"],
            "event": name,
            "slot_id": slot_id,
            "details": _json_value(dict(details or {}), "event details"),
            "at_unix": time.time(),
        })
        self._state["events"] = self._state["events"][-self.MAX_EVENTS:]

    def _create_slot(self, *, baseline: bool = False, state: str = "idle") -> str:
        if len(self._state["slots"]) >= self.max_slots:
            raise RuntimeError("host slot ceiling reached")
        slot_id = f"peer-{self._state['next_slot']:04d}"
        self._state["next_slot"] += 1
        self._state["slots"][slot_id] = {
            "slot_id": slot_id,
            "state": state,
            "baseline": bool(baseline),
            "task_id": None,
            "cancel_requested": False,
            "assigned_intervals": {},
            "occupancy": {},
            "inbox": [],
            "created_at": time.time(),
            "last_active_at": None,
            "last_duration_seconds": 0.0,
        }
        self._event("slot_created", slot_id=slot_id, details={"baseline": bool(baseline), "state": state})
        return slot_id

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".peer-slots-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self._state, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _load(self) -> dict[str, Any]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"peer-slot state is unreadable; preserved at {self.path}: {exc}") from exc
        if not isinstance(value, dict) or value.get("version") != self.VERSION:
            raise ValueError("unsupported peer-slot state schema")
        slots, proposals, events = value.get("slots"), value.get("proposals"), value.get("events")
        revision, next_slot = value.get("revision"), value.get("next_slot")
        if (not isinstance(slots, dict) or len(slots) > self.max_slots
                or not isinstance(proposals, dict) or len(proposals) > self.MAX_PROPOSALS
                or not isinstance(events, list) or len(events) > self.MAX_EVENTS
                or isinstance(revision, bool) or not isinstance(revision, int) or revision < 0
                or isinstance(next_slot, bool) or not isinstance(next_slot, int) or next_slot < 1):
            raise ValueError("peer-slot state has invalid collections or counters")
        for slot_id, slot in slots.items():
            if not isinstance(slot_id, str) or not isinstance(slot, dict) or slot.get("slot_id") != slot_id:
                raise ValueError("invalid peer-slot identity")
            if slot.get("state") not in {"ready", "idle", "active", "draining", "failed"}:
                raise ValueError(f"invalid peer-slot state: {slot_id}")
            if not isinstance(slot.get("baseline"), bool) or not isinstance(slot.get("cancel_requested"), bool):
                raise ValueError(f"invalid peer-slot flags: {slot_id}")
            if not isinstance(slot.get("assigned_intervals"), dict) or not isinstance(slot.get("occupancy"), dict):
                raise ValueError(f"invalid peer-slot occupancy: {slot_id}")
            if not isinstance(slot.get("inbox"), list) or len(slot["inbox"]) > self.MAX_INBOX:
                raise ValueError(f"invalid peer-slot inbox: {slot_id}")
        if sum(1 for slot in slots.values() if slot["state"] == "idle") < self.minimum_idle:
            raise ValueError("restored peer-slot state violates the minimum idle-slot floor")
        if sum(1 for slot in slots.values() if slot["baseline"]) < self.baseline_pool:
            raise ValueError("restored peer-slot state violates the baseline pool")
        return value

    def _ensure_idle_floor(self) -> None:
        idle = sum(1 for slot in self._state["slots"].values() if slot["state"] == "idle")
        while idle <= self.minimum_idle:
            self._create_slot(baseline=False)
            idle += 1

    def reserve(
        self,
        task_id: str,
        *,
        assigned_intervals: Mapping[str, Sequence[float]] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 160:
            raise ValueError("task_id must be a non-empty bounded string")
        intervals: dict[str, list[float]] = {}
        for metric, interval in (assigned_intervals or {}).items():
            if not isinstance(metric, str) or not metric or len(metric) > 64:
                raise ValueError("resource metric name is invalid")
            if not isinstance(interval, Sequence) or isinstance(interval, (str, bytes)) or len(interval) != 2:
                raise ValueError(f"assigned interval for {metric} must be [minimum, maximum]")
            lower, upper = _number(interval[0], f"{metric}.minimum"), _number(interval[1], f"{metric}.maximum")
            if lower > upper or upper > self.hard_ceilings.get(metric, 1.0):
                raise ValueError(f"assigned interval for {metric} exceeds its host ceiling")
            intervals[metric] = [lower, upper]
        with self._lock:
            if any(slot.get("task_id") == task_id for slot in self._state["slots"].values()):
                raise ValueError("task already has a peer-slot lease")
            self._ensure_idle_floor()
            idle = sorted(
                (slot for slot in self._state["slots"].values() if slot["state"] == "idle"),
                key=lambda slot: slot["created_at"],
            )
            slot = idle[0]
            slot.update(
                state="active", task_id=task_id, cancel_requested=False,
                assigned_intervals=intervals,
                occupancy={name: bounds[0] for name, bounds in intervals.items()},
                last_active_at=time.time(),
            )
            self._event("slot_reserved", slot_id=slot["slot_id"], details={"task_id": task_id})
            self._save()
            return {"slot_id": slot["slot_id"], "task_id": task_id, "remaining_idle": len(idle) - 1}

    def release(self, slot_id: str, task_id: str, *, outcome: str = "completed",
                duration_seconds: float = 0.0) -> dict[str, Any]:
        duration = _number(duration_seconds, "duration_seconds")
        if outcome not in {"completed", "failed", "cancelled"}:
            raise ValueError("outcome must be completed, failed or cancelled")
        with self._lock:
            slot = self._get_slot(slot_id)
            if slot["state"] not in {"active", "draining"} or slot.get("task_id") != task_id:
                raise ValueError("slot/task lease does not match an active peer-slot assignment")
            draining = slot["state"] == "draining"
            slot["last_duration_seconds"] = duration
            slot["task_id"] = None
            slot["cancel_requested"] = False
            if draining:
                del self._state["slots"][slot_id]
                event = "slot_drained"
            else:
                slot["state"] = "idle"
                event = "slot_released"
            self._event(event, slot_id=slot_id, details={"task_id": task_id, "outcome": outcome,
                                                          "duration_seconds": duration})
            self._save()
            return {"slot_id": slot_id, "outcome": outcome, "removed": draining}

    def _get_slot(self, slot_id: str) -> dict[str, Any]:
        if not isinstance(slot_id, str) or slot_id not in self._state["slots"]:
            raise KeyError(f"unknown peer slot: {slot_id}")
        return self._state["slots"][slot_id]

    def request_cancel(self, task_id: str) -> bool:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be non-empty")
        with self._lock:
            for slot in self._state["slots"].values():
                if slot.get("task_id") == task_id and slot["state"] in {"active", "draining"}:
                    slot["cancel_requested"] = True
                    self._event("task_cancel_requested", slot_id=slot["slot_id"], details={"task_id": task_id})
                    self._save()
                    return True
            return False

    def fail_slot(self, slot_id: str, *, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 240:
            raise ValueError("failure reason must be a non-empty bounded string")
        with self._lock:
            slot = self._get_slot(slot_id)
            if slot["state"] != "idle":
                raise ValueError("only an idle slot can be marked failed")
            slot["state"] = "failed"
            self._event("slot_failed", slot_id=slot_id, details={"reason": reason})
            self._save()

    def recover_slot(self, slot_id: str) -> None:
        with self._lock:
            slot = self._get_slot(slot_id)
            if slot["state"] != "failed":
                raise ValueError("only a failed slot can be recovered")
            slot["state"] = "idle"
            self._event("slot_recovered", slot_id=slot_id)
            self._save()

    def propose(self, action: str, *, slot_id: str | None = None, proposer: str = "model") -> dict[str, Any]:
        if action not in {"add", "remove", "drain"}:
            raise ValueError("unsupported peer-slot proposal")
        if proposer not in {"model", "host"}:
            raise ValueError("proposer must be model or host")
        with self._lock:
            if len(self._state["proposals"]) >= self.MAX_PROPOSALS:
                raise RuntimeError("peer-slot proposal capacity is full")
            if action in {"remove", "drain"}:
                self._get_slot(slot_id or "")
            proposal_id = uuid.uuid4().hex
            self._state["proposals"][proposal_id] = {
                "proposal_id": proposal_id, "action": action, "slot_id": slot_id,
                "proposer": proposer, "status": "pending", "created_at": time.time(),
            }
            self._event("slot_proposed", slot_id=slot_id, details={"proposal_id": proposal_id, "action": action})
            self._save()
            return dict(self._state["proposals"][proposal_id])

    def resolve_proposal(self, proposal_id: str, *, accepted_by_host: bool) -> dict[str, Any]:
        if not isinstance(accepted_by_host, bool):
            raise TypeError("accepted_by_host must be boolean")
        with self._lock:
            proposal = self._state["proposals"].get(proposal_id)
            if proposal is None or proposal["status"] != "pending":
                raise ValueError("peer-slot proposal is missing or already resolved")
            action, slot_id = proposal["action"], proposal.get("slot_id")
            result: dict[str, Any] = {"proposal_id": proposal_id, "accepted": accepted_by_host}
            if accepted_by_host:
                if action == "add":
                    new_id = self._create_slot(baseline=False, state="ready")
                    self._state["slots"][new_id]["state"] = "idle"
                    result["slot_id"] = new_id
                elif action == "remove":
                    slot = self._get_slot(slot_id)
                    if slot["state"] != "idle" or slot["baseline"]:
                        raise ValueError("only idle non-baseline slots can be removed")
                    remaining = len(self._state["slots"]) - 1
                    baseline_remaining = sum(
                        1 for item in self._state["slots"].values()
                        if item["baseline"] and item["slot_id"] != slot_id
                    )
                    idle_after = sum(
                        1 for item in self._state["slots"].values()
                        if item["state"] == "idle"
                    ) - 1
                    if (remaining < self.baseline_pool or baseline_remaining < self.baseline_pool
                            or idle_after < self.minimum_idle):
                        raise ValueError("proposal would violate baseline pool or idle-slot floor")
                    del self._state["slots"][slot_id]
                    self._event("slot_removed", slot_id=slot_id)
                else:
                    slot = self._get_slot(slot_id)
                    if slot["state"] != "active" or slot["baseline"]:
                        raise ValueError("only active non-baseline slots can be drained")
                    if sum(1 for item in self._state["slots"].values()
                           if item["state"] == "idle") < self.minimum_idle:
                        raise ValueError("drain would violate the idle-slot floor")
                    slot["state"] = "draining"
                    self._event("slot_draining", slot_id=slot_id)
            proposal["status"] = "accepted" if accepted_by_host else "rejected"
            self._event("slot_proposal_resolved", slot_id=slot_id,
                        details={"proposal_id": proposal_id, "status": proposal["status"]})
            self._save()
            return result

    def update_occupancy(
        self,
        slot_id: str,
        metric: str,
        requested: float,
        *,
        emergency: bool = False,
        emergency_ceiling: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            slot = self._get_slot(slot_id)
            if metric not in slot["assigned_intervals"]:
                raise ValueError("occupancy can only move inside a pre-assigned metric interval")
            resolved = resolve_occupancy(
                requested, slot["assigned_intervals"][metric],
                hard_ceiling=self.hard_ceilings.get(metric, 1.0),
                emergency=emergency, emergency_ceiling=emergency_ceiling,
            )
            slot["occupancy"][metric] = resolved["applied"]
            self._event("occupancy_updated", slot_id=slot_id, details={"metric": metric, **resolved})
            self._save()
            return resolved

    def enqueue(
        self,
        slot_id: str,
        content: Any,
        *,
        content_type: str,
        source: str,
        provenance: Mapping[str, Any],
        sender_role: str = "model",
        trust: str = "untrusted",
        task_id: str | None = None,
        ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        if content_type not in {"FACT", "OBSERVATION", "HYPOTHESIS", "NOTE", "INSTRUCTION"}:
            raise ValueError("unsupported typed inbox content_type")
        if sender_role not in {"model", "host"}:
            raise ValueError("sender_role must be model or host")
        if trust not in {"untrusted", "host_verified"}:
            raise ValueError("unsupported inbox trust class")
        if sender_role == "model":
            trust = "untrusted"
        if not isinstance(source, str) or not source.strip() or len(source) > 512:
            raise ValueError("inbox source must be a non-empty bounded string")
        if not isinstance(provenance, Mapping):
            raise TypeError("inbox provenance must be a mapping")
        ttl = None if ttl_seconds is None else _number(ttl_seconds, "ttl_seconds")
        message = {
            "message_id": uuid.uuid4().hex,
            "content": _json_value(content, "inbox content"),
            "content_type": content_type,
            "source": source,
            "provenance": _json_value(dict(provenance), "inbox provenance"),
            "sender_role": sender_role,
            "trust": trust,
            "task_id": task_id,
            "created_at": time.time(),
            "expires_at": None if ttl is None else time.time() + ttl,
            "status": "pending",
        }
        with self._lock:
            slot = self._get_slot(slot_id)
            if len(slot["inbox"]) >= self.MAX_INBOX:
                raise RuntimeError("peer-slot inbox is full")
            slot["inbox"].append(message)
            self._event("inbox_message_added", slot_id=slot_id,
                        details={"message_id": message["message_id"], "trust": trust,
                                 "content_type": content_type})
            self._save()
            return dict(message)

    def read_inbox(self, slot_id: str, *, consume: bool = False) -> list[dict[str, Any]]:
        if not isinstance(consume, bool):
            raise TypeError("consume must be boolean")
        now = time.time()
        with self._lock:
            slot = self._get_slot(slot_id)
            available = []
            for message in slot["inbox"]:
                if message["status"] != "pending":
                    continue
                expiry = message.get("expires_at")
                if expiry is not None and now >= float(expiry):
                    message["status"] = "expired"
                    continue
                available.append(_json_value(message, "inbox message"))
                if consume:
                    message["status"] = "consumed"
            if consume or any(item["status"] == "expired" for item in slot["inbox"]):
                self._event("inbox_read", slot_id=slot_id,
                            details={"returned": len(available), "consumed": consume})
                self._save()
            return available

    def holding_cost(self, elapsed_seconds: float, *, cost_per_extra_slot_second: float) -> dict[str, float]:
        elapsed = _number(elapsed_seconds, "elapsed_seconds")
        rate = _number(cost_per_extra_slot_second, "cost_per_extra_slot_second")
        with self._lock:
            extra = max(0, len(self._state["slots"]) - self.baseline_pool)
            return {
                "resident_slots": float(len(self._state["slots"])),
                "billable_extra_slots": float(extra),
                "elapsed_seconds": elapsed,
                "holding_cost": float(extra) * rate * elapsed,
            }

    def failure_cost(
        self,
        base_penalty: float,
        *,
        slot_id: str,
        independently_verified: bool,
        attributable_to_extra_slot: bool,
    ) -> dict[str, float | bool]:
        base = _number(base_penalty, "base_penalty")
        if not isinstance(independently_verified, bool) or not isinstance(attributable_to_extra_slot, bool):
            raise TypeError("failure evidence flags must be boolean")
        with self._lock:
            slot = self._get_slot(slot_id)
            applies = independently_verified and attributable_to_extra_slot and not slot["baseline"]
            multiplier = 1.05 if applies else 1.0
            return {
                "base_penalty": base,
                "multiplier": multiplier,
                "penalty": base * multiplier,
                "extra_slot_penalty_applied": applies,
            }

    def inspect(self) -> dict[str, Any]:
        with self._lock:
            counts = {state: 0 for state in ("ready", "idle", "active", "draining", "failed")}
            for slot in self._state["slots"].values():
                counts[slot["state"]] += 1
            return {
                "revision": self._state["revision"],
                "baseline_pool": self.baseline_pool,
                "minimum_idle": self.minimum_idle,
                "max_slots": self.max_slots,
                "total_slots": len(self._state["slots"]),
                "counts": counts,
                "minimum_idle_satisfied": counts["idle"] >= self.minimum_idle,
                "slots": _json_value(self._state["slots"], "slots"),
                "pending_proposals": sum(1 for item in self._state["proposals"].values()
                                         if item["status"] == "pending"),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return _json_value(self._state, "peer-slot state")


__all__ = ["PeerSlotRegistry"]
