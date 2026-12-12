"""Measured capability registry and evidence-driven CPU/GPU/NPU route selection."""
from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.rust_core import RouteCandidate, RustControlCore

BACKEND_CODES = {"CPU": 1, "GPU": 2, "NPU": 3}
CODE_BACKENDS = {value: key for key, value in BACKEND_CODES.items()}
TASK_CAPABILITIES = {
    "model_inference": {"CPU", "GPU"},
    "compiled_tensor_graph": {"CPU", "GPU", "NPU"},
    "state_observation": {"CPU"},
    "snapshot_sampling": {"CPU"},
    "arithmetic_tool": {"CPU"},
    "video_analysis": set(),
    "gif_analysis": set(),
    "image_analysis": set(),
}

def make_route_profile_id(model_fingerprint: str, task_family: str, *, input_tokens: int,
                         max_new_tokens: int = 0, batch_size: int = 1) -> str:
    """Scope speed rewards to a model and approximate workload shape."""
    if not isinstance(model_fingerprint, str) or len(model_fingerprint) != 64:
        raise ValueError("model_fingerprint must be a 64-character SHA-256 hex digest")
    try:
        int(model_fingerprint, 16)
    except ValueError as exc:
        raise ValueError("model_fingerprint must be hexadecimal") from exc
    for name, value, low, high in (("input_tokens", input_tokens, 0, 1_000_000),
                                   ("max_new_tokens", max_new_tokens, 0, 4096),
                                   ("batch_size", batch_size, 1, 1024)):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer from {low} through {high}")
    if task_family not in TASK_CAPABILITIES:
        raise KeyError(f"unknown task family: {task_family}")
    if input_tokens <= 32:
        input_bucket = "0-32"
    elif input_tokens <= 128:
        input_bucket = "33-128"
    elif input_tokens <= 512:
        input_bucket = "129-512"
    elif input_tokens <= 2048:
        input_bucket = "513-2048"
    else:
        input_bucket = "2049+"
    return f"{model_fingerprint}:in{input_bucket}:out{max_new_tokens}:batch{batch_size}"

class BackendCapabilityRegistry:
    """Capabilities are declared separately from physical device detection.

    The legacy GRU model-inference route and LiteRT compiled-graph route are
    separate task families. LiteRT NPU readiness never promotes NPU to a
    general TinyCharGRU/Qwen model-inference backend.
    """

    def describe(self, status: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
        status = dict(status or {})
        cpu_detected = status.get("Termux_CPU", "OK") == "OK"
        gpu_detected = status.get("Vulkan_GPU", "404_error") == "OK"
        litert_cpu_ready = status.get("LiteRT_CPU") == "OK"
        litert_gpu_ready = status.get("LiteRT_GPU") == "OK"
        litert_npu_ready = status.get("LiteRT_NPU") == "OK"

        cpu_tasks = sorted(
            task for task, backends in TASK_CAPABILITIES.items()
            if "CPU" in backends and (
                (task == "compiled_tensor_graph" and litert_cpu_ready)
                or (task != "compiled_tensor_graph" and cpu_detected)
            )
        )
        gpu_tasks = sorted(
            task for task, backends in TASK_CAPABILITIES.items()
            if "GPU" in backends and (
                (task == "model_inference" and gpu_detected)
                or (task == "compiled_tensor_graph" and litert_gpu_ready)
            )
        )
        npu_tasks = ["compiled_tensor_graph"] if litert_npu_ready else []
        cpu_available = cpu_detected or litert_cpu_ready
        gpu_available = bool(gpu_tasks)
        npu_available = bool(npu_tasks)
        return [
            {
                "backend": "CPU",
                "code": BACKEND_CODES["CPU"],
                "available": cpu_available,
                "supports": cpu_tasks if cpu_available else [],
                "executor": "pytorch_cpu_gru" if cpu_detected else "litert_cpu_sidecar" if litert_cpu_ready else None,
                "executor_by_task": {
                    **({"model_inference": "pytorch_cpu_gru", "state_observation": "python_cpu",
                        "snapshot_sampling": "python_cpu", "arithmetic_tool": "python_cpu"}
                       if cpu_detected else {}),
                    **({"compiled_tensor_graph": "litert_cpu_sidecar"} if litert_cpu_ready else {}),
                },
                "reason": "ready" if cpu_available else "cpu_runtime_unavailable",
                "speed_evidence": "must_be_measured_per_task",
            },
            {
                "backend": "GPU",
                "code": BACKEND_CODES["GPU"],
                "available": gpu_available,
                "supports": gpu_tasks,
                "executor": "native_vulkan_gru" if gpu_detected else "litert_gpu_sidecar",
                "executor_by_task": {
                    **({"model_inference": "native_vulkan_gru"} if gpu_detected else {}),
                    **({"compiled_tensor_graph": "litert_gpu_sidecar"} if litert_gpu_ready else {}),
                },
                "reason": "ready_after_workload_specific_probe" if gpu_available else "no_verified_gpu_executor",
                "speed_evidence": "must_be_measured_per_task",
            },
            {
                "backend": "NPU",
                "code": BACKEND_CODES["NPU"],
                "available": npu_available,
                "supports": npu_tasks,
                "executor": "litert_npu_sidecar" if npu_available else None,
                "executor_by_task": {"compiled_tensor_graph": "litert_npu_sidecar"} if npu_available else {},
                "reason": (
                    "litert_npu_runtime_enumerated; workload execution and parity still required"
                    if npu_available
                    else "executor_not_integrated_for_this_task (legacy NPU_Runtime is not sufficient)"
                ),
                "detected_status": status.get("NPU_Runtime", "not_integrated"),
                "litert_status": status.get("LiteRT_NPU", "not_ready"),
                "speed_evidence": "unmeasured",
            },
        ]

    def available_backends(self, task_family: str, status: Mapping[str, str] | None = None) -> list[str]:
        if task_family not in TASK_CAPABILITIES:
            raise KeyError(f"unknown task family: {task_family}")
        supports = TASK_CAPABILITIES[task_family]
        return [row["backend"] for row in self.describe(status)
                if row["backend"] in supports and row["available"] and task_family in row["supports"]]


class BackendRewardRouter:
    """Persist speed rewards only for executions verified equivalent to a reference."""
    SCHEMA_VERSION = 1

    def __init__(self, state_path: str | Path, audit_path: str | Path, *, core: RustControlCore | None = None):
        self.state_path, self.audit_path = Path(state_path), Path(audit_path)
        self.core = core or RustControlCore()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        if self.state_path.is_file():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION or not isinstance(payload.get("tasks"), dict):
                raise ValueError("invalid backend reward table schema")
            self._state = payload
        else:
            self._state = {"schema_version": self.SCHEMA_VERSION, "tasks": {}}

    @staticmethod
    def _key(task_family: str, profile_id: str) -> str:
        if not isinstance(task_family, str) or not task_family or len(task_family) > 80:
            raise ValueError("task_family must be a non-empty string up to 80 characters")
        if not isinstance(profile_id, str) or len(profile_id) > 128:
            raise ValueError("profile_id must be a string up to 128 characters")
        return task_family if not profile_id else f"{task_family}@{profile_id}"

    def _task(self, task_family: str, profile_id: str = "") -> dict[str, Any]:
        key = self._key(task_family, profile_id)
        task = self._state["tasks"].setdefault(key, {"task_family": task_family, "profile_id": profile_id, "backends": {}})
        for backend in BACKEND_CODES:
            task["backends"].setdefault(backend, {"latency_samples_ms": [], "failure_count": 0,
                                                  "parity_failures": 0, "unverified_count": 0,
                                                  "speed_reward": 0.0, "last_reward": 0.0})
        return task

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".route-rewards-", suffix=".tmp", dir=self.state_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(self._state, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + chr(10))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.state_path)
        except BaseException:
            try: os.unlink(temporary)
            except FileNotFoundError: pass
            raise

    def _audit(self, payload: dict[str, Any]) -> None:
        payload = {"timestamp": time.time(), **payload}
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    @staticmethod
    def _median(record: Mapping[str, Any]) -> float | None:
        values = record.get("latency_samples_ms", [])
        return float(statistics.median(values)) if values else None

    def _recompute_rewards(self, task: dict[str, Any]) -> None:
        valid = []
        for backend, record in task["backends"].items():
            median = self._median(record)
            if median is not None and record["parity_failures"] == 0:
                valid.append((backend, median, record))
        if not valid:
            return
        fastest = min(value for _, value, _ in valid)
        max(value for _, value, _ in valid)
        for backend, median, record in valid:
            base_reward = self.core.speed_reward(median, fastest, verified=True)
            successful = len(record["latency_samples_ms"])
            attempts = successful + int(record["failure_count"])
            reliability = successful / attempts if attempts else 0.0
            record["speed_reward"] = max(0.0, min(1.0, base_reward * reliability))
            record["median_latency_ms"] = median
        # A demonstrated output mismatch disqualifies the route until its failure record is explicitly reset.
        for record in task["backends"].values():
            if record["parity_failures"] or (record["failure_count"] and not record["latency_samples_ms"]):
                record["speed_reward"] = -1.0

    def observe(self, task_family: str, backend: str, latency_ms: float, *, execution_ok: bool,
                output_equivalent: bool | None, profile_id: str = "") -> dict[str, Any]:
        if backend not in BACKEND_CODES:
            raise KeyError(f"unknown backend: {backend}")
        try: latency_ms = float(latency_ms)
        except (TypeError, ValueError) as exc: raise ValueError("latency_ms must be finite and positive") from exc
        if not math.isfinite(latency_ms) or latency_ms <= 0:
            raise ValueError("latency_ms must be finite and positive")
        task = self._task(task_family, profile_id)
        record = task["backends"][backend]
        if not execution_ok:
            record["failure_count"] += 1
            record["last_reward"] = -1.0
            record["speed_reward"] = -1.0
        elif output_equivalent is False:
            record["parity_failures"] += 1
            record["last_reward"] = -1.0
            record["speed_reward"] = -1.0
        elif output_equivalent is None:
            record["unverified_count"] += 1
            record["last_reward"] = 0.0
        else:
            values = record["latency_samples_ms"]
            values.append(round(latency_ms, 6))
            del values[:-64]
            record["last_reward"] = 0.0
        self._recompute_rewards(task)
        self._save()
        result = {"task_family": task_family, "profile_id": profile_id, "backend": backend,
                  "sample_count": len(record["latency_samples_ms"]), "median_latency_ms": self._median(record),
                  "speed_reward": float(record["speed_reward"]), "last_reward": float(record["last_reward"]),
                  "parity_failures": int(record["parity_failures"]), "rust_core": self.core.implementation}
        self._audit({"action": "observe", **result, "execution_ok": execution_ok, "output_equivalent": output_equivalent})
        return result

    def sample_count(self, task_family: str, backend: str, profile_id: str = "") -> int:
        return len(self._task(task_family, profile_id)["backends"][backend]["latency_samples_ms"])

    def needs_measurement(self, task_family: str, backend: str, profile_id: str = "") -> bool:
        """True only before this route has any result, failure, or unverified attempt."""
        if backend not in BACKEND_CODES:
            raise KeyError(f"unknown backend: {backend}")
        record = self._task(task_family, profile_id)["backends"][backend]
        return (
            not record["latency_samples_ms"]
            and int(record["failure_count"]) == 0
            and int(record["parity_failures"]) == 0
            and int(record["unverified_count"]) == 0
        )

    def score(self, task_family: str, backend: str, profile_id: str = "") -> float:
        return float(self._task(task_family, profile_id)["backends"][backend]["speed_reward"])

    def median_latency(self, task_family: str, backend: str, profile_id: str = "") -> float | None:
        return self._median(self._task(task_family, profile_id)["backends"][backend])

    def eligible_measured(self, task_family: str, backends: Sequence[str], profile_id: str = "") -> list[str]:
        task = self._task(task_family, profile_id)
        return [backend for backend in backends
                if self._median(task["backends"][backend]) is not None
                and task["backends"][backend]["parity_failures"] == 0]

    def choose(self, task_family: str, available_backends: Sequence[str], *, profile_id: str = "") -> str:
        available = list(dict.fromkeys(available_backends))
        if not available:
            raise RuntimeError(f"no available backend for task {task_family!r}")
        if any(backend not in BACKEND_CODES for backend in available):
            raise KeyError("available_backends contains an unknown backend")
        self._task(task_family, profile_id)
        # Unmeasured but physically supported routes are explored before reward exploitation.
        unexplored = [b for b in available if self.needs_measurement(task_family, b, profile_id)]
        if unexplored:
            selected = min(unexplored, key=lambda b: (self.sample_count(task_family, b, profile_id), BACKEND_CODES[b]))
            reason = "explore_unmeasured_backend"
        else:
            measured = self.eligible_measured(task_family, available, profile_id)
            candidates = [RouteCandidate(BACKEND_CODES[b], 1, self.sample_count(task_family, b, profile_id),
                                         float(self.median_latency(task_family, b, profile_id) or 0.0),
                                         self.score(task_family, b, profile_id)) for b in measured]
            code = self.core.choose_route(candidates)
            if code in CODE_BACKENDS and CODE_BACKENDS[code] in available:
                selected, reason = CODE_BACKENDS[code], "highest_measured_speed_reward"
            else:
                # If every route failed parity, use the trusted CPU executor rather than guessing.
                selected = "CPU" if "CPU" in available else available[0]
                reason = "no_verified_speed_samples_safe_fallback"
        self._audit({"action": "choose", "task_family": task_family, "profile_id": profile_id,
                     "available_backends": available, "selected": selected, "reason": reason,
                     "scores": {b: self.score(task_family, b, profile_id) for b in available},
                     "rust_core": self.core.implementation})
        return selected

    def describe(self, task_family: str, available_backends: Sequence[str], profile_id: str = "") -> dict[str, Any]:
        task = self._task(task_family, profile_id)
        return {"task_family": task_family, "profile_id": profile_id, "available_backends": list(available_backends),
                "routes": {b: {"sample_count": len(task["backends"][b]["latency_samples_ms"]),
                               "median_latency_ms": self._median(task["backends"][b]),
                               "speed_reward": task["backends"][b]["speed_reward"],
                               "failure_count": task["backends"][b]["failure_count"],
                               "parity_failures": task["backends"][b]["parity_failures"]} for b in BACKEND_CODES},
                "rust_core": self.core.implementation}


class RouteBenchmark:
    """Warm then interleave routes over identical prompts and reward only parity-verified samples."""
    def __init__(self, router: BackendRewardRouter): self.router = router

    def run(self, executors: Mapping[str, Callable[[str], str]], *, prompts: Sequence[str], repeats: int = 3,
            task_family: str = "model_inference", profile_id: str = "") -> dict[str, Any]:
        if not executors: raise ValueError("at least one executor is required")
        if any(name not in BACKEND_CODES for name in executors): raise KeyError("unknown executor backend")
        if not prompts or any(not isinstance(prompt, str) for prompt in prompts): raise ValueError("prompts must be non-empty strings")
        if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= 10:
            raise ValueError("repeats must be an integer from 1 through 10")
        names = sorted(executors, key=lambda b: BACKEND_CODES[b])
        warmups, errors = {}, {name: [] for name in names}
        for name in names:
            try: warmups[name] = str(executors[name](prompts[0]))
            except Exception as exc: errors[name].append(f"warmup:{type(exc).__name__}:{exc}")  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        latency_rows = {name: [] for name in names}
        parity_rows = {name: [] for name in names}
        total_trials = repeats * len(prompts)
        for trial in range(total_trials):
            prompt = prompts[trial % len(prompts)]
            rotation = trial % len(names)
            order = names[rotation:] + names[:rotation]
            outputs, times = {}, {}
            for name in order:
                if errors[name]: continue
                started = time.perf_counter()
                try:
                    outputs[name] = str(executors[name](prompt))
                    times[name] = (time.perf_counter() - started) * 1000.0
                except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                    errors[name].append(f"trial:{type(exc).__name__}:{exc}")
            reference_name = "CPU" if "CPU" in outputs else None
            reference = outputs.get(reference_name) if reference_name is not None else None
            for name in names:
                if name not in outputs:
                    self.router.observe(task_family, name, 1.0, execution_ok=False, output_equivalent=False, profile_id=profile_id)
                    continue
                equivalent = (outputs[name] == reference) if reference_name is not None else None
                if equivalent is not None:
                    latency_rows[name].append(times[name]); parity_rows[name].append(equivalent)
                self.router.observe(task_family, name, times[name], execution_ok=True, output_equivalent=equivalent, profile_id=profile_id)
        report = {"task_family": task_family, "profile_id": profile_id, "repeats": repeats,
                  "prompts": len(prompts), "schedule": "warmup_then_round_robin", "reference_backend": "CPU" if "CPU" in names else None,
                  "all_outputs_equivalent": ("CPU" in names and all(all(values) and not errors[name] for name, values in parity_rows.items())),
                  "results": {name: {"sample_count": len(latency_rows[name]),
                                     "median_latency_ms": round(statistics.median(latency_rows[name]), 4) if latency_rows[name] else None,
                                     "parity_rate": (sum(parity_rows[name]) / len(parity_rows[name])) if parity_rows[name] else 0.0,
                                     "errors": errors[name], "measured_speed_reward": self.router.score(task_family, name, profile_id)}
                              for name in names},
                  "selected_after_measurement": self.router.choose(task_family, names, profile_id=profile_id),
                  "reward_rule": "fastest parity-verified median receives 1.0; slower verified routes receive normalized 0..1; mismatch/error receives -1 and is ineligible",
                  "rust_core": self.router.core.implementation}
        return report
