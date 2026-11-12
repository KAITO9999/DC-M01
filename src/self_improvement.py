"""Transactional self-edit evaluation, checkpointing, rollback and tunable runtime policy.

This is a callable control loop, not autonomous agency: a trusted caller supplies the
proposed edit and evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

from src.delta_progression import DeltaProgressionLedger
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.weight_delta import WeightDeltaStore


class SelfImprovementManager:
    """Keep auditable before/candidate/accepted snapshots and rollback regressions."""

    def __init__(self, model: Any, root: str | Path, *, tolerance: float = 1e-9,
                 freeze_policy: FeatureFreezeController | None = None):
        self.model = model
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tolerance = max(0.0, float(tolerance))
        self.history_path = self.root / "history.jsonl"
        self.delta_store = WeightDeltaStore(self.root / "weight_deltas", freeze_policy=self.freeze_policy)
        self.delta_progression = DeltaProgressionLedger(self.root / "delta_progression" / "evidence.jsonl")

    @staticmethod
    def _metrics(evaluator: Callable[[], Mapping[str, Any]]) -> dict[str, float]:
        raw = evaluator()
        if not isinstance(raw, Mapping) or not raw:
            raise ValueError("evaluator must return a non-empty mapping of numeric metrics")
        result = {}
        for key, value in raw.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            if math.isfinite(number):
                result[str(key)] = number
        if not result:
            raise ValueError("evaluator returned no finite numeric metrics")
        return result

    def _state(self) -> dict[str, Any]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self.model.load_state_dict(state, strict=True)

    @staticmethod
    def _atomic_torch_save(payload: Any, path: Path) -> None:
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)

    def _save_snapshot(self, path: Path, state: Mapping[str, Any], metadata: dict[str, Any]) -> None:
        self._atomic_torch_save({"schema_version": 1, "model_state_dict": dict(state),
                                 "metadata": metadata}, path)

    @staticmethod
    def _weight_diff(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
        import torch
        changed = {}
        total_l2_sq = 0.0
        total_changed = 0
        for name in before.keys() & after.keys():
            a, b = before[name].detach().float().cpu(), after[name].detach().float().cpu()
            delta = b - a
            count = int(torch.count_nonzero(delta).item())
            if count:
                norm = float(torch.linalg.vector_norm(delta).item())
                total_l2_sq += norm * norm
                total_changed += count
                changed[name] = {"shape": list(a.shape), "changed_values": count,
                                 "l2_delta": norm, "max_abs_delta": float(delta.abs().max().item())}
        return {"changed_tensor_count": len(changed), "changed_value_count": total_changed,
                "total_l2_delta": math.sqrt(total_l2_sq), "tensors": changed}

    def _append_history(self, record: dict[str, Any]) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def run_candidate(self, edit: Callable[[], Any], evaluator: Callable[[], Mapping[str, Any]], *,
                      primary_metric: str = "exact_match", higher_is_better: bool = True,
                      metric_directions: Mapping[str, bool] | None = None,
                      label: str = "self_edit",
                      condition_fingerprint: str | None = None,
                      condition_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Apply one edit, evaluate it, save the candidate, and rollback regressions."""
        self.freeze_policy.require_enabled("model.student_training")
        self.freeze_policy.require_enabled("model.weight_mutation")
        if not isinstance(primary_metric, str) or not primary_metric:
            raise ValueError("primary_metric must be a non-empty string")
        if condition_fingerprint is not None and condition_metadata is not None:
            raise ValueError("provide condition_fingerprint or condition_metadata, not both")
        if condition_fingerprint is not None and (
            not isinstance(condition_fingerprint, str) or not condition_fingerprint.strip()
        ):
            raise ValueError("condition_fingerprint must be a non-empty string")
        if condition_metadata is not None:
            required_condition_fields = (
                "task_input_family", "backend", "state_schema", "precision", "evaluator_revision"
            )
            if not isinstance(condition_metadata, Mapping):
                raise TypeError("condition_metadata must be a mapping")
            missing = [
                key for key in required_condition_fields
                if not isinstance(condition_metadata.get(key), str)
                or not condition_metadata.get(key, "").strip()
            ]
            if missing:
                raise ValueError(
                    "condition_metadata missing required non-empty fields: " + ", ".join(missing)
                )
            condition_fingerprint = "condition-v1:" + hashlib.sha256(
                json.dumps(
                    dict(condition_metadata), sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
            ).hexdigest()
        before_state = self._state()
        before_metrics = self._metrics(evaluator)
        if primary_metric not in before_metrics:
            raise KeyError(f"primary metric {primary_metric!r} missing from baseline metrics")
        attempt_id = str(time.time_ns())
        snapshots = self.root / "snapshots"
        before_path = snapshots / f"{attempt_id}-before.pt"
        candidate_path = snapshots / f"{attempt_id}-candidate.pt"
        accepted_path = snapshots / f"{attempt_id}-accepted.pt"
        rollback_path = snapshots / f"{attempt_id}-rollback.pt"
        base_meta = {"attempt_id": attempt_id, "label": label, "metrics": before_metrics,
                     "primary_metric": primary_metric, "phase": "before"}
        self._save_snapshot(before_path, before_state, base_meta)

        edit_result, evaluation_error = None, None
        candidate_metrics = None
        try:
            edit_result = edit()
            candidate_state = self._state()
            candidate_metrics = self._metrics(evaluator)
            if primary_metric not in candidate_metrics:
                raise KeyError(f"primary metric {primary_metric!r} missing from candidate metrics")
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            evaluation_error = f"{type(exc).__name__}: {exc}"
            candidate_state = self._state()

        diff = self._weight_diff(before_state, candidate_state)
        candidate_meta = {"attempt_id": attempt_id, "label": label, "metrics": candidate_metrics,
                          "baseline_metrics": before_metrics, "phase": "candidate",
                          "evaluation_error": evaluation_error, "edit_result": str(edit_result)[:1000],
                          "weight_diff": diff}
        # Persist the changed model before any rollback.
        self._save_snapshot(candidate_path, candidate_state, candidate_meta)
        delta_record = None
        try:
            delta_record = self.delta_store.save_delta(attempt_id, before_state, candidate_state)
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            evaluation_error = f"weight delta persistence failed: {type(exc).__name__}: {exc}"
            candidate_metrics = None

        if evaluation_error is None and candidate_metrics is not None:
            delta = candidate_metrics[primary_metric] - before_metrics[primary_metric]
            improved = delta > self.tolerance if higher_is_better else delta < -self.tolerance
            directions = dict(metric_directions or {})
            directions.setdefault(primary_metric, higher_is_better)
            guard_regressions = {}
            for metric in before_metrics.keys() & candidate_metrics.keys():
                direction = directions.get(metric, higher_is_better)
                metric_delta = candidate_metrics[metric] - before_metrics[metric]
                if (direction and metric_delta < -self.tolerance) or (not direction and metric_delta > self.tolerance):
                    guard_regressions[metric] = metric_delta
            # A gain in the primary score cannot hide a regression in another measured guard metric.
            worsened = bool(guard_regressions)
        else:
            delta, improved, worsened, guard_regressions = float("nan"), False, True, {"evaluation": float("nan")}
        rolled_back = bool(worsened)
        progression_record = None
        progression_status = None
        if delta_record is not None:
            if condition_fingerprint is None:
                # A generic evaluator signature is useful for traceability, but it
                # cannot prove independent execution conditions for promotion.
                condition_payload = {
                    "label": label,
                    "primary_metric": primary_metric,
                    "metric_names": sorted(set(before_metrics) | set(candidate_metrics or {})),
                    "metric_directions": {**(metric_directions or {}), primary_metric: higher_is_better},
                }
                condition_fingerprint = "incomplete:" + hashlib.sha256(
                    json.dumps(condition_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
            progression_id = "delta-" + hashlib.sha256(
                (delta_record["base_fingerprint"] + ":" + delta_record["target_fingerprint"]).encode("ascii")
            ).hexdigest()
            progression_record = self.delta_progression.record(
                delta_id=progression_id,
                base_fingerprint=delta_record["base_fingerprint"],
                target_fingerprint=delta_record["target_fingerprint"],
                condition_fingerprint=condition_fingerprint,
                success=bool(not rolled_back and evaluation_error is None and candidate_metrics is not None),
                metrics=candidate_metrics or {},
                evidence_id=attempt_id,
            )
            progression_status = self.delta_progression.promotion_status(progression_id)
        if rolled_back:
            self._load_state(before_state)
            self._save_snapshot(rollback_path, self._state(),
                                {**base_meta, "phase": "rollback",
                                 "reason": "candidate_worse_or_evaluation_failed"})
        else:
            self._save_snapshot(accepted_path, candidate_state,
                                {**candidate_meta, "phase": "accepted", "improved": improved})

        result = {
            "attempt_id": attempt_id, "label": label,
            "status": "rolled_back" if rolled_back else ("improved" if improved else "accepted_no_regression"),
            "primary_metric": primary_metric, "higher_is_better": higher_is_better,
            "baseline_metrics": before_metrics, "candidate_metrics": candidate_metrics,
            "metric_delta": delta if math.isfinite(delta) else None, "improved": improved,
            "rolled_back": rolled_back, "evaluation_error": evaluation_error,
            "guard_regressions": guard_regressions,
            "metric_directions": {**(metric_directions or {}), primary_metric: higher_is_better},
            "paths": {"before": str(before_path), "candidate": str(candidate_path),
                      "accepted": str(accepted_path) if not rolled_back else None,
                      "rollback": str(rollback_path) if rolled_back else None},
            "weight_diff": diff,
            "weight_delta": delta_record,
            "delta_progression_id": progression_status["delta_id"] if progression_status else None,
            "delta_progression_evidence": progression_record,
            "delta_progression": progression_status,
        }
        diff_path = self.root / "diffs" / f"{attempt_id}.json"
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = diff_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        os.replace(temporary, diff_path)
        self._append_history(result)
        return result


class SelfTuningConfig:
    """Validated persistent knobs for context pruning, compression and cache capacity."""

    DEFAULTS: ClassVar[dict[str, int]] = {
        "context_prune_every_n_turns": 8,
        "memory_active_capacity": 64,
        "memory_archive_capacity": 256,
        "state_cache_capacity": 32,
    }
    BOUNDS: ClassVar[dict[str, tuple[int, int]]] = {
        "context_prune_every_n_turns": (1, 1024),
        "memory_active_capacity": (1, 4096),
        "memory_archive_capacity": (1, 16384),
        "state_cache_capacity": (1, 4096),
    }

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> dict[str, int]:
        if not self.path.is_file():
            return dict(self.DEFAULTS)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("invalid self-tuning config schema")
        values = dict(self.DEFAULTS)
        for key in self.DEFAULTS:
            if key in payload:
                value = payload[key]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{key} must be an integer")
                low, high = self.BOUNDS[key]
                if not low <= value <= high:
                    raise ValueError(f"{key} must be between {low} and {high}")
                values[key] = value
        return values

    def update(self, patch: Mapping[str, Any]) -> dict[str, int]:
        current = self.load()
        unknown = set(patch) - set(self.DEFAULTS)
        if unknown:
            raise KeyError(f"unsupported self-tuning setting(s): {', '.join(sorted(unknown))}")
        merged = dict(current)
        for key, value in patch.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be an integer")  # noqa: TRY004 -- preserve established ValueError validation API.
            low, high = self.BOUNDS[key]
            if not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}")
            merged[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps({"schema_version": 1, **merged}, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        os.replace(temporary, self.path)
        return merged


def analyze_group_bias(group_scores: Mapping[str, float], *, disparity_threshold: float = 0.1) -> dict[str, Any]:
    """Report measured score gaps between named evaluation groups without guessing causes."""
    if not group_scores:
        raise ValueError("group_scores must not be empty")
    normalized = {}
    for group, score in group_scores.items():
        value = float(score)
        if not math.isfinite(value):
            raise ValueError(f"non-finite score for group {group!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError("group scores must be normalized to [0, 1]")
        normalized[str(group)] = value
    if not math.isfinite(float(disparity_threshold)) or disparity_threshold < 0:
        raise ValueError("disparity_threshold must be finite and non-negative")
    low_group = min(normalized, key=normalized.get)
    high_group = max(normalized, key=normalized.get)
    gap = normalized[high_group] - normalized[low_group]
    return {"group_scores": normalized, "lowest_group": low_group, "highest_group": high_group,
            "score_gap": gap, "disparity_threshold": float(disparity_threshold),
            "potential_bias_flag": gap > float(disparity_threshold),
            "interpretation": "measured_group_disparity_not_a_causal_finding"}
