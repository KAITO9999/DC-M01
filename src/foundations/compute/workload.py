"""Typed workload descriptions and measured execution facts for local placement."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

_OPERATION_TYPES = frozenset({"elementwise", "matrix", "convolution", "reduction", "sparse", "control", "lookup", "transfer", "mixed"})
_DTYPES = frozenset({"bool", "int8", "uint8", "int16", "int32", "int64", "fp16", "bf16", "fp32", "fp64"})
_LAYOUTS = frozenset({"contiguous", "strided", "sparse", "irregular", "blocked", "unknown"})


def _integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _number(name: str, value: float | None) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0):
        raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class WorkloadDescriptor:
    operation: str
    task_family: str
    operation_type: str
    operation_count: int
    estimated_flops: int
    input_bytes: int
    output_bytes: int
    temporary_bytes: int = 0
    dependency_depth: int = 1
    parallelism: int = 1
    dtype: str = "fp32"
    shape: tuple[int, ...] = ()
    layout: str = "unknown"
    sparsity: float = 0.0
    subgraph_id: str = ""
    stateful: bool = False

    def __post_init__(self) -> None:
        for key in ("operation", "task_family"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value or len(value) > 128:
                raise ValueError(f"{key} must be a non-empty string up to 128 characters")
        if self.operation_type not in _OPERATION_TYPES or self.dtype not in _DTYPES or self.layout not in _LAYOUTS:
            raise ValueError("unsupported operation_type, dtype, or layout")
        for key in ("operation_count", "estimated_flops", "input_bytes", "output_bytes", "temporary_bytes", "dependency_depth", "parallelism"):
            _integer(key, getattr(self, key))
        if self.dependency_depth < 1 or self.parallelism < 1:
            raise ValueError("dependency_depth and parallelism must be at least one")
        if not isinstance(self.shape, tuple) or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.shape):
            raise ValueError("shape must be a tuple of non-negative integers")
        _number("sparsity", self.sparsity)
        if self.sparsity > 1:
            raise ValueError("sparsity must be between 0 and 1")
        if not isinstance(self.subgraph_id, str) or len(self.subgraph_id) > 128 or not isinstance(self.stateful, bool):
            raise ValueError("invalid subgraph_id or stateful flag")

    @property
    def total_bytes(self) -> int:
        return self.input_bytes + self.output_bytes + self.temporary_bytes

    @property
    def arithmetic_intensity(self) -> float:
        return self.estimated_flops / max(1, self.input_bytes + self.output_bytes)

    @property
    def complexity_class(self) -> str:
        if self.operation_count >= 100_000 or self.estimated_flops >= 1_000_000_000 or self.dependency_depth >= 32:
            return "complex"
        if self.operation_count <= 128 and self.dependency_depth <= 4:
            return "simple"
        return "moderate"

    @property
    def volume_class(self) -> str:
        return "small" if self.total_bytes <= 64 * 1024 and self.operation_count <= 1024 else "large" if self.total_bytes >= 64 * 1024 * 1024 or self.operation_count >= 1_000_000 else "medium"

    @property
    def compute_pattern(self) -> str:
        if self.operation_type == "control":
            return "control_bound"
        if self.operation_type == "sparse" or self.layout in {"sparse", "irregular"}:
            return "irregular"
        if self.arithmetic_intensity <= 8:
            return "memory_bound"
        if self.arithmetic_intensity >= 32 and self.parallelism >= 8:
            return "compute_bound"
        return "mixed"

    @staticmethod
    def _magnitude_bucket(value: int) -> int:
        return 0 if value == 0 else 1 << (value.bit_length() - 1)

    @property
    def profile_id(self) -> str:
        import hashlib
        import json
        facts = {"family": self.task_family, "type": self.operation_type, "complexity": self.complexity_class,
                 "volume": self.volume_class, "pattern": self.compute_pattern, "dtype": self.dtype,
                 "shape": self.shape, "layout": self.layout, "sparsity": "sparse" if self.sparsity >= 0.1 else "dense",
                 "operation_count_bucket": self._magnitude_bucket(self.operation_count),
                 "flops_bucket": self._magnitude_bucket(self.estimated_flops),
                 "bytes_bucket": self._magnitude_bucket(self.total_bytes),
                 "dependency_depth_bucket": self._magnitude_bucket(self.dependency_depth),
                 "parallelism_bucket": self._magnitude_bucket(self.parallelism),
                 "subgraph": self.subgraph_id, "stateful": self.stateful}
        return hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {**asdict(self), "shape": list(self.shape), "profile_id": self.profile_id,
                "total_bytes": self.total_bytes, "arithmetic_intensity": self.arithmetic_intensity,
                "complexity_class": self.complexity_class, "volume_class": self.volume_class,
                "compute_pattern": self.compute_pattern}


@dataclass(frozen=True)
class ExecutionMeasurement:
    backend: str
    completed: bool
    output_equivalent: bool | None
    end_to_end_ms: float
    compute_ms: float | None
    transfer_ms: float | None
    sync_ms: float | None
    cpu_time_ms: float
    peak_host_memory_bytes: int | None
    peak_device_memory_bytes: int | None
    bytes_transferred: int | None
    startup_ms: float | None = None
    energy_mj: float | None = None
    cpu_utilization_pct: float | None = None
    device_utilization_pct: float | None = None
    temperature_c: float | None = None
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in {"CPU", "GPU", "NPU"} or not isinstance(self.completed, bool):
            raise ValueError("invalid backend or completion status")
        if self.output_equivalent is not None and not isinstance(self.output_equivalent, bool):
            raise ValueError("output_equivalent must be true, false, or None")
        for key in ("end_to_end_ms", "compute_ms", "transfer_ms", "sync_ms", "cpu_time_ms", "startup_ms", "energy_mj", "cpu_utilization_pct", "device_utilization_pct", "temperature_c"):
            _number(key, getattr(self, key))
        for key in ("peak_host_memory_bytes", "peak_device_memory_bytes", "bytes_transferred"):
            value = getattr(self, key)
            if value is not None:
                _integer(key, value)
        for key in ("cpu_utilization_pct", "device_utilization_pct"):
            value = getattr(self, key)
            if value is not None and value > 100:
                raise ValueError(f"{key} must not exceed 100")
        if self.completed and self.failure_reason:
            raise ValueError("completed measurements cannot have failure_reason")
        if not self.completed and not self.failure_reason:
            raise ValueError("incomplete measurements require failure_reason")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_execution(backend: str, execute: Callable[[], Any], *,
                      telemetry: Callable[[], Mapping[str, Any]] | None = None,
                      output_equivalent: Callable[[Any], bool | None] | None = None) -> tuple[Any | None, ExecutionMeasurement]:
    """Measure host timing and merge optional backend-provided device/load telemetry."""
    if backend not in {"CPU", "GPU", "NPU"}:
        raise ValueError("backend must be CPU, GPU, or NPU")
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    output, error = None, None
    try:
        output = execute()
    except Exception as exc:  # noqa: BLE001 -- failures are evidence for safe fallback.
        error = exc
    wall_ms = (time.perf_counter() - wall_start) * 1000
    cpu_ms = (time.process_time() - cpu_start) * 1000
    facts = dict(telemetry() if telemetry else {})
    completed = error is None
    equivalent = output_equivalent(output) if completed and output_equivalent else None
    transfer = facts.get("transfer_ms")
    sync = facts.get("sync_ms")
    startup = facts.get("startup_ms")
    compute = facts.get("compute_ms")
    if backend == "CPU":
        transfer = 0.0 if transfer is None else transfer
        sync = 0.0 if sync is None else sync
        compute = wall_ms if compute is None else compute
    measured = ExecutionMeasurement(
        backend=backend, completed=completed, output_equivalent=equivalent,
        end_to_end_ms=wall_ms,
        compute_ms=compute,
        transfer_ms=transfer,
        sync_ms=sync, cpu_time_ms=cpu_ms,
        peak_host_memory_bytes=facts.get("peak_host_memory_bytes"),
        peak_device_memory_bytes=facts.get("peak_device_memory_bytes"),
        bytes_transferred=(0 if backend == "CPU" and facts.get("bytes_transferred") is None
                           else facts.get("bytes_transferred")),
        startup_ms=startup,
        energy_mj=facts.get("energy_mj"), cpu_utilization_pct=facts.get("cpu_utilization_pct"),
        device_utilization_pct=facts.get("device_utilization_pct"), temperature_c=facts.get("temperature_c"),
        failure_reason=None if completed else f"{type(error).__name__}: {error}")
    return output, measured
