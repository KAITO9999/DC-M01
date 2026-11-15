"""Workload-local heterogeneous placement using multidimensional verified evidence."""
from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import RLock
from typing import Any

from src.capability_routing import BackendCapabilityRegistry
from src.foundations.compute.workload import ExecutionMeasurement, WorkloadDescriptor
from src.foundations.execution.resource_governor import ResourceGovernor
from src.foundations.runtime.feature_freeze import FeatureFreezeController

_METRICS = ("end_to_end_ms", "startup_ms", "compute_ms", "transfer_ms", "sync_ms", "cpu_time_ms",
            "peak_host_memory_bytes", "peak_device_memory_bytes", "energy_mj",
            "cpu_utilization_pct", "device_utilization_pct", "temperature_c", "bytes_transferred")
_POLICIES = {
    "balanced": {"end_to_end_ms": .20, "compute_ms": .10, "transfer_ms": .12, "sync_ms": .08,
                 "cpu_time_ms": .09, "peak_host_memory_bytes": .07, "peak_device_memory_bytes": .07,
                 "energy_mj": .09, "cpu_utilization_pct": .05, "device_utilization_pct": .04,
                 "temperature_c": .05, "startup_ms": .04, "bytes_transferred": .04, "throughput_ops_s": .05,
                 "completion_rate": .06},
    "latency": {"end_to_end_ms": .60, "compute_ms": .15, "transfer_ms": .15, "sync_ms": .10},
    "throughput": {"throughput_ops_s": .65, "end_to_end_ms": .15, "compute_ms": .10, "transfer_ms": .10},
    "energy": {"energy_mj": .60, "end_to_end_ms": .15, "cpu_utilization_pct": .10,
               "peak_host_memory_bytes": .075, "peak_device_memory_bytes": .075},
    "memory": {"peak_host_memory_bytes": .40, "peak_device_memory_bytes": .40, "end_to_end_ms": .10, "transfer_ms": .10},
    "thermal": {"temperature_c": .50, "energy_mj": .20, "end_to_end_ms": .20, "cpu_utilization_pct": .10},
}
_LIMITS = {"max_end_to_end_ms": "end_to_end_ms", "max_compute_ms": "compute_ms",
           "max_peak_host_memory_bytes": "peak_host_memory_bytes",
           "max_peak_device_memory_bytes": "peak_device_memory_bytes", "max_energy_mj": "energy_mj",
           "max_temperature_c": "temperature_c", "max_cpu_utilization_pct": "cpu_utilization_pct"}


class WorkloadPerformanceLedger:
    SCHEMA_VERSION = 1
    MAX_SAMPLES = 64

    def __init__(self, state_path: str | Path):
        self.state_path = Path(state_path)
        if self.state_path.is_file():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION or not isinstance(payload.get("profiles"), dict):
                raise ValueError("invalid workload performance ledger schema")
            self._state = payload
        else:
            self._state = {"schema_version": self.SCHEMA_VERSION, "profiles": {}}
        self._lock = RLock()

    def _profile(self, workload: WorkloadDescriptor) -> dict[str, Any]:
        return self._state["profiles"].setdefault(workload.profile_id, {
            "workload": workload.describe(),
            "backends": {b: {"samples": [], "failed_count": 0, "unverified_count": 0, "parity_failures": 0}
                         for b in ("CPU", "GPU", "NPU")},
        })

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".workload-ledger-", suffix=".tmp", dir=self.state_path.parent)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(self._state, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.state_path)

    def observe(self, workload: WorkloadDescriptor, measurement: ExecutionMeasurement) -> dict[str, Any]:
        if not isinstance(workload, WorkloadDescriptor) or not isinstance(measurement, ExecutionMeasurement):
            raise TypeError("observe requires WorkloadDescriptor and ExecutionMeasurement")
        with self._lock:
            record = self._profile(workload)["backends"][measurement.backend]
            if not measurement.completed:
                record["failed_count"] += 1
            elif measurement.output_equivalent is False:
                record["parity_failures"] += 1
            elif measurement.output_equivalent is None:
                record["unverified_count"] += 1
            else:
                record["samples"].append(measurement.as_dict())
                del record["samples"][:-self.MAX_SAMPLES]
            self._save()
            return self.describe(workload)["backends"][measurement.backend]

    @staticmethod
    def _summary(record: Mapping[str, Any]) -> dict[str, Any]:
        samples = record["samples"]
        medians = {key: statistics.median(values) for key in _METRICS
                   if (values := [sample[key] for sample in samples if sample.get(key) is not None])}
        failed_count = int(record["failed_count"])
        unverified_count = int(record["unverified_count"])
        parity_failures = int(record["parity_failures"])
        attempts = len(samples) + failed_count + unverified_count + parity_failures
        completed = len(samples) + unverified_count + parity_failures
        return {"verified_samples": len(samples), "failed_count": failed_count,
                "unverified_count": unverified_count, "parity_failures": parity_failures,
                "failure_rate": failed_count / attempts if attempts else 0.0,
                "completion_rate": completed / attempts if attempts else 0.0,
                "verified_success_rate": len(samples) / attempts if attempts else 0.0,
                "eligible": bool(samples) and parity_failures == 0, "median": medians}

    def describe(self, workload: WorkloadDescriptor) -> dict[str, Any]:
        with self._lock:
            profile = self._profile(workload)
            return {"profile_id": workload.profile_id, "workload": workload.describe(),
                    "backends": {b: self._summary(r) for b, r in profile["backends"].items()}}


class WorkloadAwareScheduler:
    """Choose independently for each workload/subgraph and constrain model proposals."""

    def __init__(self, ledger: WorkloadPerformanceLedger,
                 registry: BackendCapabilityRegistry | None = None,
                 freeze_policy: FeatureFreezeController | None = None, *,
                 resource_governor: ResourceGovernor | None = None,
                 min_verified_samples: int = 3, min_completion_rate: float = 0.8):
        if isinstance(min_verified_samples, bool) or not isinstance(min_verified_samples, int) or min_verified_samples < 1:
            raise ValueError("min_verified_samples must be a positive integer")
        if isinstance(min_completion_rate, bool) or not isinstance(min_completion_rate, (int, float)) or not 0 < min_completion_rate <= 1:
            raise ValueError("min_completion_rate must be in (0, 1]")
        self.ledger = ledger
        self.registry = registry or BackendCapabilityRegistry()
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self.resource_governor = resource_governor or ResourceGovernor()
        self.min_verified_samples = min_verified_samples
        self.min_completion_rate = float(min_completion_rate)

    @staticmethod
    def _normalize(values: Mapping[str, float], higher_is_better: bool = False) -> dict[str, float]:
        low, high = min(values.values()), max(values.values())
        if math.isclose(low, high):
            return {key: 1.0 for key in values}
        return {key: ((v - low) / (high - low) if higher_is_better else (high - v) / (high - low))
                for key, v in values.items()}

    def _scores(self, workload: WorkloadDescriptor, records: Mapping[str, Mapping[str, Any]], policy: str) -> tuple[dict[str, float], list[str]]:
        weights = _POLICIES[policy]
        totals = {backend: 0.0 for backend in records}
        scores = {backend: 0.0 for backend in records}
        dimensions = []
        for metric, weight in weights.items():
            if metric == "throughput_ops_s":
                values = {b: workload.operation_count * 1000 / float(r["median"]["end_to_end_ms"])
                          for b, r in records.items() if r["median"].get("end_to_end_ms", 0) > 0}
            elif metric == "completion_rate":
                values = {b: float(r["completion_rate"]) for b, r in records.items()}
            else:
                if not all(r["median"].get(metric) is not None for r in records.values()):
                    continue
                values = {b: float(r["median"][metric]) for b, r in records.items()}
            if not values:
                continue
            normalized = self._normalize(values, higher_is_better=(metric in {"throughput_ops_s", "completion_rate"}))
            dimensions.append(metric)
            for backend, value in normalized.items():
                scores[backend] += value * weight
                totals[backend] += weight
        return ({b: scores[b] / totals[b] for b in records if totals[b] > 0}, dimensions)

    @staticmethod
    def _within_limits(record: Mapping[str, Any], limits: Mapping[str, float], *, backend: str | None = None) -> bool:
        unknown = set(limits) - set(_LIMITS)
        if unknown:
            raise KeyError(f"unknown resource limits: {sorted(unknown)}")
        for name, metric in _LIMITS.items():
            if name not in limits:
                continue
            limit = limits[name]
            if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(float(limit)) or limit < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            value = record["median"].get(metric)
            if value is None and backend == "CPU" and metric == "peak_device_memory_bytes":
                value = 0
            if value is None or value > limit:
                return False
        return True

    def choose(self, workload: WorkloadDescriptor, available_backends: Sequence[str], *,
               model_choice: str | None = None, policy: str = "balanced",
               resource_limits: Mapping[str, float] | None = None) -> dict[str, Any]:
        if policy not in _POLICIES:
            raise ValueError(f"unknown placement policy: {policy}")
        available = list(dict.fromkeys(available_backends))
        if any(b not in {"CPU", "GPU", "NPU"} for b in available):
            raise KeyError("available_backends contains an unknown backend")
        if model_choice is not None and model_choice not in {"CPU", "GPU", "NPU"}:
            raise ValueError("model_choice must be CPU, GPU, NPU, or None")
        if not available:
            return self._unavailable(workload, "no_capability_qualified_backend")
        report = self.ledger.describe(workload)
        limits = dict(resource_limits or {})
        unknown_limits = set(limits) - set(_LIMITS)
        if unknown_limits:
            raise KeyError(f"unknown resource limits: {sorted(unknown_limits)}")
        for name, value in limits.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        qualified = {b: report["backends"][b] for b in available
                     if report["backends"][b]["eligible"]
                     and report["backends"][b]["verified_samples"] >= self.min_verified_samples
                     and report["backends"][b]["completion_rate"] >= self.min_completion_rate
                     and self._within_limits(report["backends"][b], limits, backend=b)}
        scores, dimensions = self._scores(workload, qualified, policy)
        selected, source, rejection = None, "evidence_policy", None
        if model_choice is not None:
            if model_choice in qualified:
                selected, source = model_choice, "model_proposal"
            else:
                rejection = "not_available_or_not_qualified_or_resource_limited"
        if selected is None and scores:
            priority = {"CPU": 0, "GPU": 1, "NPU": 2}
            selected = max(scores, key=lambda b: (scores[b], -priority[b]))
        cpu_fallback_allowed = "CPU" in available and not limits
        if "CPU" in available and limits:
            cpu_record = report["backends"]["CPU"]
            cpu_fallback_allowed = (cpu_record["eligible"]
                                    and cpu_record["verified_samples"] >= self.min_verified_samples
                                    and cpu_record["completion_rate"] >= self.min_completion_rate
                                    and self._within_limits(cpu_record, limits, backend="CPU"))
        if selected is None and cpu_fallback_allowed:
            selected, source, reason = "CPU", "cpu_reference_fallback", "no_qualified_measurements_cpu_reference"
        elif selected is None:
            reason = "no_qualified_measurements_and_no_cpu_reference"
        else:
            reason = "model_selected_qualified_local_backend" if source == "model_proposal" else "multidimensional_verified_evidence"
        return {"status": "available" if selected else "unavailable", "selected_backend": selected,
                "reason": reason, "selection_source": source, "model_choice_rejection": rejection,
                "profile_id": workload.profile_id,
                "workload_classes": {"complexity": workload.complexity_class, "volume": workload.volume_class,
                                     "compute_pattern": workload.compute_pattern, "dtype": workload.dtype,
                                     "operation_type": workload.operation_type},
                "available_backends": available, "eligible_backends": list(qualified),
                "backend_scores": scores, "scored_dimensions": dimensions, "policy": policy,
                "evidence": {b: report["backends"][b] for b in available}, "physical_memory_moved": False}

    def execute_and_observe(self, workload: WorkloadDescriptor, backend: str, execute: Any, *,
                            telemetry: Any = None, output_equivalent: Any = None) -> dict[str, Any]:
        from src.foundations.compute.workload import measure_execution

        output, measurement = measure_execution(backend, execute, telemetry=telemetry,
                                                output_equivalent=output_equivalent)
        observation = self.ledger.observe(workload, measurement)
        return {"output": output, "measurement": measurement.as_dict(), "observation": observation}

    def dispatch(self, workload: WorkloadDescriptor, executors: Mapping[str, Any], *,
                 model_choice: str | None = None, policy: str = "balanced",
                 resource_limits: Mapping[str, float] | None = None,
                 telemetry: Mapping[str, Any] | None = None,
                 output_equivalent: Mapping[str, Any] | None = None,
                 backend_status: Mapping[str, str] | None = None,
                 commit: Mapping[str, Any] | None = None,
                 rollback: Mapping[str, Any] | None = None,
                 resource_snapshot: Mapping[str, Any] | None = None,
                 resource_now: float | None = None) -> dict[str, Any]:
        """Select and invoke a capability-qualified executor under optional live resource limits."""
        available = self.registry.available_backends(workload.task_family, backend_status)
        resource_state = None
        if resource_snapshot is not None:
            resource_state = self.resource_governor.update_from_snapshot(
                resource_snapshot,
                now=time.monotonic() if resource_now is None else resource_now,
            )
            throttled = set(resource_state["throttled_backends"])
            available = [backend for backend in available if backend not in throttled]
        available = [backend for backend in available if backend in executors]
        for backend, feature in (("GPU", "compute.gpu.execute"), ("NPU", "compute.npu.execute")):
            if backend in available and self.freeze_policy.is_frozen(feature):
                available.remove(backend)
        decision = self.choose(workload, available, model_choice=model_choice,
                               policy=policy, resource_limits=resource_limits)
        if resource_state is not None:
            decision["resource_governor"] = resource_state
        selected = decision["selected_backend"]
        if selected is None:
            return {"decision": decision, "status": "unavailable", "output": None}
        comparisons = dict(output_equivalent or {})
        checks = dict(telemetry or {})
        committers = dict(commit or {})
        rollbackers = dict(rollback or {})
        check = (lambda _output: True) if selected == "CPU" else comparisons.get(selected)
        execution = self.execute_and_observe(workload, selected, executors[selected],
                                             telemetry=checks.get(selected), output_equivalent=check)
        measured = execution["measurement"]
        if selected != "CPU" and (not measured["completed"] or measured["output_equivalent"] is not True):
            rollback_fn = rollbackers.get(selected)
            if rollback_fn is None:
                return {"decision": decision, "status": "fallback_deferred_without_rollback",
                        "output": None, "measurement": measured, "attempted_accelerator": selected}
            try:
                rollback_fn()
            except Exception as exc:  # noqa: BLE001 -- a failed rollback must stop fallback.
                return {"decision": decision, "status": "rollback_failed", "output": None,
                        "rollback_error": f"{type(exc).__name__}: {exc}",
                        "measurement": measured, "attempted_accelerator": selected}
            if "CPU" not in executors or "CPU" not in available:
                return {"decision": decision, "status": "rolled_back_without_cpu_fallback",
                        "output": None, "measurement": measured, "attempted_accelerator": selected}
            fallback = self.execute_and_observe(workload, "CPU", executors["CPU"],
                                                telemetry=checks.get("CPU"), output_equivalent=lambda _output: True)
            if fallback["measurement"]["completed"] and "CPU" in committers:
                try:
                    committers["CPU"](fallback["output"])
                except Exception as exc:  # noqa: BLE001 -- do not expose uncommitted fallback output.
                    rollback_error = None
                    if "CPU" in rollbackers:
                        try:
                            rollbackers["CPU"]()
                        except Exception as rollback_exc:  # noqa: BLE001
                            rollback_error = f"{type(rollback_exc).__name__}: {rollback_exc}"
                    return {"decision": decision, "status": "fallback_commit_failed", "output": None,
                            "commit_error": f"{type(exc).__name__}: {exc}", "rollback_error": rollback_error,
                            "measurement": fallback["measurement"], "attempted_accelerator": selected}
            decision = {**decision, "selected_backend": "CPU", "selection_source": "verified_cpu_fallback",
                        "fallback_reason": "accelerator_execution_failed_or_output_unverified"}
            return {"decision": decision,
                    "status": "fallback" if fallback["measurement"]["completed"] else "fallback_failed",
                    **fallback, "attempted_accelerator": selected}
        if measured["completed"] and selected in committers:
            try:
                committers[selected](execution["output"])
            except Exception as exc:  # noqa: BLE001 -- failed commit is not a completed dispatch.
                rollback_error = None
                rollback_fn = rollbackers.get(selected)
                if rollback_fn is not None:
                    try:
                        rollback_fn()
                    except Exception as rollback_exc:  # noqa: BLE001
                        rollback_error = f"{type(rollback_exc).__name__}: {rollback_exc}"
                return {"decision": decision, "status": "commit_failed", "output": None,
                        "commit_error": f"{type(exc).__name__}: {exc}", "rollback_error": rollback_error,
                        "measurement": measured}
        return {"decision": decision, "status": "completed" if measured["completed"] else "failed", **execution}

    def plan_local(self, workload: WorkloadDescriptor, *, backend_status: Mapping[str, str] | None = None,
                   model_choice: str | None = None, policy: str = "balanced",
                   resource_limits: Mapping[str, float] | None = None,
                   resource_snapshot: Mapping[str, Any] | None = None,
                   resource_now: float | None = None) -> dict[str, Any]:
        available = self.registry.available_backends(workload.task_family, backend_status)
        resource_state = None
        if resource_snapshot is not None:
            resource_state = self.resource_governor.update_from_snapshot(
                resource_snapshot,
                now=time.monotonic() if resource_now is None else resource_now,
            )
            throttled = set(resource_state["throttled_backends"])
            available = [backend for backend in available if backend not in throttled]
        blocked = []
        for backend, feature in (("GPU", "compute.gpu.execute"), ("NPU", "compute.npu.execute")):
            if backend in available and self.freeze_policy.is_frozen(feature):
                available.remove(backend)
                blocked.append(backend)
        result = self.choose(workload, available, model_choice=model_choice, policy=policy, resource_limits=resource_limits)
        result["blocked_by_feature_freeze"] = blocked
        result["unavailable_backends"] = sorted({"CPU", "GPU", "NPU"} - set(available))
        if resource_state is not None:
            result["resource_governor"] = resource_state
        return result

    @staticmethod
    def _unavailable(workload: WorkloadDescriptor, reason: str) -> dict[str, Any]:
        return {"status": "unavailable", "selected_backend": None, "reason": reason,
                "profile_id": workload.profile_id, "eligible_backends": [], "backend_scores": {},
                "scored_dimensions": [], "physical_memory_moved": False}
