"""Adaptive self-state, bounded memory, expert routing and utility-based retention.

This is a controlled software-level prototype. It does not relocate OS physical
RAM pages or magically add reasoning abilities to TinyCharGRU. Model tensors and
state are exposed through explicit, validated APIs rather than arbitrary writes.
"""
from __future__ import annotations

import base64
import json
import math
import os
import zlib
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class MemoryRecord:
    key: str
    value: Any
    timestamp: float
    work_units: int
    importance: float
    reward: float
    accesses: int = 0
    last_access: float = 0.0
    retention_class: str = "normal"


class AdaptiveMemory:
    """Inspectable self-memory with bounded active slots and compressed archive."""

    def __init__(self, capacity: int = 64, archive_capacity: int = 256):
        if capacity < 1 or archive_capacity < 1:
            raise ValueError("memory capacities must be positive")
        self.capacity = int(capacity)
        self.archive_capacity = int(archive_capacity)
        self._records: OrderedDict[str, MemoryRecord] = OrderedDict()
        self._archive: OrderedDict[str, bytes] = OrderedDict()

    @property
    def size(self) -> int:
        return len(self._records)

    @property
    def archive_size(self) -> int:
        return len(self._archive)

    def reconfigure_capacity(self, *, capacity: int, archive_capacity: int, now: float | None = None) -> None:
        """Change bounded memory capacities and immediately enforce the new limits."""
        if not 1 <= int(capacity) <= 4096 or not 1 <= int(archive_capacity) <= 16384:
            raise ValueError("memory capacities are outside supported bounds")
        old_capacity, old_archive_capacity = self.capacity, self.archive_capacity
        old_records, old_archive = self._records.copy(), self._archive.copy()
        self.capacity = int(capacity)
        self.archive_capacity = int(archive_capacity)
        try:
            if now is not None and (not math.isfinite(float(now)) or float(now) < 0.0):
                raise ValueError("now must be finite and non-negative")
            self._evict_if_needed()
            self._trim_archive()
        except Exception:
            self.capacity, self.archive_capacity = old_capacity, old_archive_capacity
            self._records, self._archive = old_records, old_archive
            raise

    def save(self, path: str | Path) -> None:
        """Persist bounded self-memory atomically; archive payloads remain compressed."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "capacity": self.capacity,
            "archive_capacity": self.archive_capacity,
            "records": [asdict(record) for record in self._records.values()],
            "archive": {key: base64.b64encode(value).decode("ascii") for key, value in self._archive.items()},
        }
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, target)

    @classmethod
    def load(cls, path: str | Path, *, capacity: int = 64, archive_capacity: int = 256) -> AdaptiveMemory:
        target = Path(path)
        memory = cls(capacity=capacity, archive_capacity=archive_capacity)
        if not target.is_file():
            return memory
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("adaptive memory payload must be an object")
            if payload.get("schema_version") != 1:
                raise ValueError(f"unsupported adaptive memory schema: {payload.get('schema_version')!r}")
            records_payload = payload.get("records", [])
            if not isinstance(records_payload, list):
                raise TypeError("adaptive memory records must be a list")
            memory = cls(
                capacity=max(1, min(4096, int(payload.get("capacity", capacity)))),
                archive_capacity=max(1, min(16384, int(payload.get("archive_capacity", archive_capacity)))),
            )
            for item in records_payload:
                if not isinstance(item, dict):
                    raise TypeError("adaptive memory record must be an object")
                record = MemoryRecord(**item)
                if not isinstance(record.key, str) or not record.key.strip():
                    raise ValueError("adaptive memory record key must be non-empty")
                record.value = memory._validate_value(record.value)
                memory._records[record.key] = record

            archive_payload = payload.get("archive", {})
            if isinstance(archive_payload, dict):
                for key, value in archive_payload.items():
                    memory._archive[str(key)] = base64.b64decode(value, validate=True)
            elif isinstance(archive_payload, list):
                # Legacy schema-v1 files used a list of MemoryRecord objects;
                # the current format stores compressed records as a key->base64 map.
                for item in archive_payload:
                    if not isinstance(item, dict):
                        raise TypeError("legacy archive entries must be memory-record objects")
                    record = MemoryRecord(**item)
                    if not isinstance(record.key, str) or not record.key.strip():
                        raise ValueError("legacy archive record key must be non-empty")
                    record.value = memory._validate_value(record.value)
                    raw = json.dumps(asdict(record), ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")
                    memory._archive[record.key] = zlib.compress(raw, level=6)
            else:
                raise TypeError("archive must be a mapping or legacy record list")

            memory._evict_if_needed()
            memory._trim_archive()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"failed to load adaptive memory from {target}: {exc}") from exc
        return memory

    def _validate_value(self, value: Any) -> Any:
        cloned = deepcopy(value)
        try:
            encoded = json.dumps(cloned, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("memory values must be JSON-serializable") from exc
        if len(encoded.encode("utf-8")) > 65_536:
            raise ValueError("a memory value may not exceed 64 KiB")
        return cloned

    def write(self, key: str, value: Any, *, importance: float = 0.5, reward: float = 0.0,
              work_units: int = 1, timestamp: float = 0.0,
              retention_class: str = "normal") -> None:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("memory key must be a non-empty string")
        if retention_class not in {"transient", "normal", "core"}:
            raise ValueError("retention_class must be transient, normal, or core")
        now = float(timestamp)
        importance_value, reward_value = float(importance), float(reward)
        if not math.isfinite(now) or not math.isfinite(importance_value) or not 0.0 <= importance_value <= 1.0:
            raise ValueError("timestamp must be finite and importance must be in [0, 1]")
        if not math.isfinite(reward_value) or not -1.0 <= reward_value <= 1.0:
            raise ValueError("reward must be finite and in [-1, 1]")
        if isinstance(work_units, bool) or not isinstance(work_units, int) or work_units < 0:
            raise ValueError("work_units must be a non-negative integer")
        record = MemoryRecord(key, self._validate_value(value), now, work_units,
                              importance_value, reward_value, 0, now, retention_class)
        old_records, old_archive = self._records.copy(), self._archive.copy()
        self._records[key] = record
        self._records.move_to_end(key)
        self._archive.pop(key, None)
        try:
            self._evict_if_needed()
        except Exception:
            self._records, self._archive = old_records, old_archive
            raise

    def mutate(self, key: str, value: Any, *, timestamp: float = 0.0) -> None:
        """Replace a record's value without silently resetting its importance/reward."""
        if key not in self._records:
            if key in self._archive:
                self.restore(key, timestamp=timestamp)
            if key not in self._records:
                raise KeyError(key)
        record = self._records[key]
        record.value = self._validate_value(value)
        record.last_access = float(timestamp)
        self._records.move_to_end(key)

    def read(self, key: str, *, timestamp: float | None = None) -> Any | None:
        record = self._records.get(key)
        if record is None:
            return None
        record.accesses += 1
        if timestamp is not None:
            record.last_access = float(timestamp)
        self._records.move_to_end(key)
        return deepcopy(record.value)

    def inspect(self, key: str) -> dict[str, Any] | None:
        record = self._records.get(key)
        return deepcopy(asdict(record)) if record is not None else None

    @staticmethod
    def _record_utility(record: MemoryRecord) -> float:
        workload = math.log1p(max(0, record.work_units)) / 10.0
        # Zero means "not yet verified", not a neutral outcome that earns
        # retention credit. Negative feedback stays negative; positive feedback
        # alone contributes a retention bonus.
        positive_reward = max(0.0, min(1.0, float(record.reward)))
        reuse_value = min(1.0, math.log1p(max(0, record.accesses)) / 5.0)
        return (0.50 * record.importance + 0.30 * positive_reward
                + 0.12 * min(1.0, workload) + 0.08 * reuse_value)

    @staticmethod
    def _decode_archived_record(key: str, packed: bytes) -> MemoryRecord:
        data = json.loads(zlib.decompress(packed).decode("utf-8"))
        record = MemoryRecord(**data)
        if record.key != key:
            raise ValueError("archive key does not match the compressed record")
        return record

    def _trim_archive(self) -> None:
        while len(self._archive) > self.archive_capacity:
            candidates = []
            for archive_order, (key, packed) in enumerate(self._archive.items()):
                record = self._decode_archived_record(key, packed)
                if record.retention_class != "core":
                    candidates.append((self._record_utility(record), archive_order, key))
            if not candidates:
                raise MemoryError("archive capacity is exhausted by core memories")
            _, _, key = min(candidates, key=lambda item: (item[0], item[1]))
            self._archive.pop(key)

    def retrieve(self, *, now: float | None = None, top_k: int = 5,
                 include_archive: bool = True) -> list[dict[str, Any]]:
        """Rank active and archived memories by utility, reuse and stable insertion order."""
        if now is not None and (
            isinstance(now, bool) or not isinstance(now, (int, float))
            or not math.isfinite(float(now)) or now < 0.0
        ):
            raise ValueError("now must be finite and non-negative")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        ranked = [(self._record_utility(record), record, False)
                  for record in self._records.values()]
        if include_archive:
            for key, packed in self._archive.items():
                try:
                    record = self._decode_archived_record(key, packed)
                except (ValueError, TypeError, zlib.error, json.JSONDecodeError):
                    continue
                ranked.append((self._record_utility(record), record, True))
        ranked.sort(key=lambda item: (
            item[0], item[1].importance, item[1].accesses
        ), reverse=True)
        return [
            {**asdict(record), "retrieval_score": score, "archived": archived}
            for score, record, archived in ranked[:top_k]
        ]

    def compress(self, key: str) -> bool:
        record = self._records.get(key)
        if record is None:
            return False
        payload = json.dumps(asdict(record), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        previous_archive = self._archive.copy()
        self._archive[key] = zlib.compress(payload, level=6)
        self._archive.move_to_end(key)
        try:
            self._trim_archive()
        except Exception:
            self._archive = previous_archive
            raise
        if key not in self._archive:
            self._archive = previous_archive
            return False
        del self._records[key]
        return True

    def consolidate(self, *, stage: str, now: float | None = None, max_actions: int = 32,
                    early_age_seconds: float = 0.0, middle_score_threshold: float = 0.25,
                    late_score_threshold: float = 0.55, min_savings_bytes: int = 64) -> dict[str, Any]:
        """Reduce context by utility, not chronological age; preserve recoverable archives.
        early_age_seconds is retained for API compatibility and intentionally ignored.
        """
        if stage not in {"initial", "middle", "late"}:
            raise ValueError("stage must be initial, middle, or late")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        if now is not None and (
            isinstance(now, bool) or not isinstance(now, (int, float))
            or not math.isfinite(float(now)) or now < 0.0
        ):
            raise ValueError("now must be finite and non-negative")
        if (isinstance(early_age_seconds, bool) or not math.isfinite(float(early_age_seconds))
                or early_age_seconds < 0 or min_savings_bytes < 0):
            raise ValueError("legacy age and compression thresholds must be non-negative and finite")
        threshold = 0.0 if stage == "initial" else (middle_score_threshold if stage == "middle" else late_score_threshold)
        actions = []
        for key, record in list(self._records.items()):
            if len(actions) >= max_actions or record.retention_class == "core":
                continue
            utility = self._record_utility(record)
            if (stage == "initial" and record.retention_class == "transient"
                    and record.accesses == 0 and record.importance <= 0.1
                    and record.reward <= 0.0):
                del self._records[key]
                actions.append({"key": key, "action": "discard_transient", "utility": utility})
                continue
            if stage == "initial" or utility >= threshold or record.retention_class == "transient":
                continue
            raw = json.dumps(asdict(record), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            packed = zlib.compress(raw, level=6)
            savings = len(raw) - len(packed)
            if savings >= min_savings_bytes and self.compress(key):
                actions.append({"key": key, "action": "archive_compressed", "utility": utility,
                                "raw_bytes": len(raw), "compressed_bytes": len(packed), "saved_bytes": savings})
        return {"stage": stage, "actions": actions,
                "discarded": sum(a["action"] == "discard_transient" for a in actions),
                "archived": sum(a["action"] == "archive_compressed" for a in actions),
                "active_count": self.size, "archive_count": self.archive_size}

    def restore(self, key: str, *, timestamp: float | None = None) -> bool:
        packed = self._archive.get(key)
        if packed is None:
            return False
        try:
            data = json.loads(zlib.decompress(packed).decode("utf-8"))
            record = MemoryRecord(**data)
        except (ValueError, TypeError, zlib.error, json.JSONDecodeError):
            return False
        if timestamp is not None:
            record.last_access = float(timestamp)
        old_records, old_archive = self._records.copy(), self._archive.copy()
        self._records[key] = record
        self._records.move_to_end(key)
        self._archive.pop(key, None)
        try:
            self._evict_if_needed()
        except Exception:
            self._records, self._archive = old_records, old_archive
            raise
        return key in self._records

    def _evict_if_needed(self) -> None:
        while len(self._records) > self.capacity:
            candidates = [
                key for key, record in self._records.items()
                if record.retention_class != "core"
            ]
            if not candidates:
                raise MemoryError("active memory capacity is exhausted by core memories")
            key = min(
                candidates,
                key=lambda item: (
                    self._record_utility(self._records[item]),
                    self._records[item].importance,
                ),
            )
            if not self.compress(key):
                raise MemoryError(
                    "archive retention policy refused to evict the lowest-value active memory"
                )


class KVStateCache:
    """Bounded cache for reusable model states, invalidated by model revision."""

    def __init__(self, capacity: int = 32):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._items: OrderedDict[tuple[str, str], Any] = OrderedDict()

    @property
    def size(self) -> int:
        return len(self._items)

    def get(self, key: str, model_revision: str) -> Any | None:
        cache_key = (str(key), str(model_revision))
        value = self._items.get(cache_key)
        if value is None:
            return None
        self._items.move_to_end(cache_key)
        return deepcopy(value)

    def put(self, key: str, model_revision: str, state: Any) -> None:
        cache_key = (str(key), str(model_revision))
        self._items[cache_key] = deepcopy(state)
        self._items.move_to_end(cache_key)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def invalidate_revision(self, model_revision: str) -> int:
        stale = [key for key in self._items if key[1] != str(model_revision)]
        for key in stale:
            del self._items[key]
        return len(stale)

    def clear(self) -> None:
        self._items.clear()


class AdaptiveReasoningController:
    """Policy prototype for deciding whether to allocate a deliberation budget."""

    def __init__(self, uncertainty_threshold: float = 0.65, max_extra_tokens: int = 128):
        self.uncertainty_threshold = min(1.0, max(0.0, float(uncertainty_threshold)))
        self.max_extra_tokens = max(0, int(max_extra_tokens))

    def choose(self, *, uncertainty: float, recent_failures: int, budget_tokens: int) -> dict[str, Any]:
        uncertainty = min(1.0, max(0.0, float(uncertainty)))
        failures = max(0, int(recent_failures))
        budget = max(0, int(budget_tokens))
        enabled = budget > 0 and (uncertainty >= self.uncertainty_threshold or failures >= 2)
        extra = min(self.max_extra_tokens, budget) if enabled else 0
        return {"reasoning_on": enabled, "reason": "uncertainty_or_failures" if enabled else ("budget_exhausted" if budget == 0 else "confidence_sufficient"),
                "uncertainty": uncertainty, "recent_failures": failures, "extra_token_budget": extra}


class AdaptiveExpertRouter:
    """MoE-like routing scores over interchangeable strategy/expert adapters."""

    def __init__(self, experts: list[str], learning_rate: float = 0.1):
        if not experts or len(set(experts)) != len(experts):
            raise ValueError("experts must be a non-empty unique list")
        self.experts = tuple(experts)
        self.learning_rate = min(1.0, max(0.001, float(learning_rate)))
        self._scores: dict[tuple[str, str], float] = {}

    def score(self, context: str, expert: str) -> float:
        if expert not in self.experts:
            raise KeyError(expert)
        return self._scores.get((str(context), expert), 0.0)

    def choose(self, context: str) -> str:
        # Stable tie-breaking keeps routing deterministic and auditable.
        return max(self.experts, key=lambda expert: (self.score(context, expert), -self.experts.index(expert)))

    def observe(self, expert: str, *, reward: float, context: str = "numeric") -> None:
        if expert not in self.experts:
            raise KeyError(expert)
        key = (str(context), expert)
        old = self._scores.get(key, 0.0)
        target = min(1.0, max(-1.0, float(reward)))
        self._scores[key] = min(5.0, max(-5.0, old + self.learning_rate * (target - old)))

    def describe(self, context: str) -> dict[str, Any]:
        return {"context": str(context), "selected": self.choose(context),
                "scores": {expert: self.score(context, expert) for expert in self.experts}}


class ModelSelfAccess:
    """Bounded tool-facing interface for model self-inspection and controlled self-edits.

    A future action decoder can expose these methods as tools. TinyCharGRU itself
    does not yet emit autonomous tool calls, so this class is an API boundary,
    not evidence of independent agency.
    """

    def __init__(self, model: Any, memory: AdaptiveMemory | None = None,
                 state_cache: KVStateCache | None = None,
                 experts: list[str] | None = None, canonical_store: Any | None = None,
                 freeze_policy: Any | None = None):
        from src.foundations.runtime.feature_freeze import FeatureFreezeController
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self.model = model
        self.memory = memory or AdaptiveMemory()
        self.state_cache = state_cache or KVStateCache()
        self.canonical_store = canonical_store
        if self.canonical_store is not None:
            self.canonical_store.add_invalidation_listener(lambda _revision: self.state_cache.clear())
        self.reasoning = AdaptiveReasoningController()
        self.experts = AdaptiveExpertRouter(experts or ["fast", "deliberate", "memory"])
        self._undo_weights: dict[str, Any] = {}

    def inspect_body(self) -> dict[str, Any]:
        """Return model tensor layout/size summaries without exposing mutable tensors."""
        result = {}
        for name, parameter in self.model.named_parameters():
            data = parameter.detach()
            result[name] = {
                "shape": list(data.shape),
                "numel": int(data.numel()),
                "dtype": str(data.dtype),
                "device": str(data.device),
                "norm": float(data.float().norm().item()),
                "revision": int(parameter._version),
            }
        return {"parameter_count": len(result), "parameters": result}

    def inspect_memory(self, key: str) -> dict[str, Any] | None:
        return self.memory.inspect(key)

    def read_memory(self, key: str) -> Any | None:
        return self.memory.read(key)

    def write_memory(self, key: str, value: Any, *, importance: float = 0.5,
                     reward: float = 0.0, work_units: int = 1,
                     timestamp: float = 0.0) -> None:
        if self.memory.inspect(key) is None:
            self.memory.write(key, value, importance=importance, reward=reward,
                              work_units=work_units, timestamp=timestamp)
        else:
            self.memory.mutate(key, value, timestamp=timestamp)

    def retrieve_past(self, *, now: float | None = None, top_k: int = 5) -> list[dict[str, Any]]:
        return self.memory.retrieve(now=now, top_k=top_k)

    def decide_reasoning(self, *, uncertainty: float, recent_failures: int,
                         budget_tokens: int) -> dict[str, Any]:
        return self.reasoning.choose(uncertainty=uncertainty,
                                     recent_failures=recent_failures,
                                     budget_tokens=budget_tokens)

    def route_expert(self, context: str) -> str:
        return self.experts.choose(context)

    def observe_expert_reward(self, expert: str, *, context: str, reward: float) -> None:
        self.experts.observe(expert, context=context, reward=reward)

    def nudge_parameter(self, name: str, delta: float, *, max_abs_delta: float = 1e-4) -> dict[str, Any]:
        """Apply a deliberately tiny scalar edit; retain an in-process undo snapshot."""
        import math

        import torch
        self.freeze_policy.require_enabled("model.weight_mutation")
        parameters = dict(self.model.named_parameters())
        if name not in parameters:
            raise KeyError(name)
        change = float(delta)
        limit = float(max_abs_delta)
        if not math.isfinite(change) or not math.isfinite(limit) or limit <= 0:
            raise ValueError("delta and positive max_abs_delta must be finite")
        change = max(-limit, min(limit, change))
        parameter = parameters[name]
        before_norm = float(parameter.detach().float().norm().item())
        self._undo_weights[name] = parameter.detach().clone()
        with torch.no_grad():
            parameter.add_(change)
        after_norm = float(parameter.detach().float().norm().item())
        if self.canonical_store is not None:
            self.canonical_store.refresh()
        return {"parameter": name, "applied_delta": change, "clamped": change != float(delta),
                "before_norm": before_norm, "after_norm": after_norm,
                "revision": int(parameter._version), "undo_available": True}

    def apply_evaluated_edit(self, name: str, delta: float, evaluator: Any, *,
                            checkpoint_dir: str | Path, primary_metric: str = "exact_match",
                            higher_is_better: bool = True, metric_directions: Any = None,
                            max_abs_delta: float = 1e-4) -> dict[str, Any]:
        """Apply one bounded parameter edit under evaluation, checkpoint and rollback control."""
        from src.self_improvement import SelfImprovementManager
        manager = SelfImprovementManager(self.model, checkpoint_dir, freeze_policy=self.freeze_policy)
        result = manager.run_candidate(
            lambda: self.nudge_parameter(name, delta, max_abs_delta=max_abs_delta),
            evaluator, primary_metric=primary_metric, higher_is_better=higher_is_better,
            metric_directions=metric_directions, label=f"parameter:{name}",
        )
        if self.canonical_store is not None:
            self.canonical_store.refresh()
        if result["rolled_back"]:
            self._undo_weights.pop(name, None)
        return result

    def undo_parameter_edit(self, name: str) -> bool:
        import torch
        parameters = dict(self.model.named_parameters())
        if name not in parameters or name not in self._undo_weights:
            return False
        with torch.no_grad():
            parameters[name].copy_(self._undo_weights.pop(name))
        return True

    def apply_saved_weight_delta(self, delta_id: str, delta_dir: str | Path) -> dict[str, Any]:
        """Apply a persisted sparse patch directly to live model tensors after hash checks."""
        from src.weight_delta import WeightDeltaStore
        store = WeightDeltaStore(delta_dir, freeze_policy=self.freeze_policy)
        if self.canonical_store is not None:
            result = self.canonical_store.apply_delta(delta_id, store)
        else:
            result = store.apply_delta(delta_id, self.model)
        self.state_cache.clear()
        return result
