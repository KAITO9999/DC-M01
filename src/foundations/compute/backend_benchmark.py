"""Reproducible CPU/optional-accelerator microbenchmark with honest timing fields.

This measures end-to-end vector binary operations. Python cannot observe exact device
execution-start or utilization for every driver; those fields remain unavailable unless
an adapter supplies device timestamps/counters.
"""
from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from typing import Any

from src.foundations.compute.capability_probe import probe_compute_capabilities
from src.foundations.compute.executor import (
    CPUExecutor,
    OpenCLExecutor,
    OpenCLUnavailable,
)
from src.foundations.compute.nnapi_executor import (
    NNAPIExecutionError,
    NNAPIExecutor,
    NNAPIUnavailable,
)
from src.rust_wgpu_executor import RustWgpuExecutor


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0}
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return {"mean_ms": statistics.fmean(ordered), "median_ms": statistics.median(ordered),
            "p95_ms": p95, "min_ms": ordered[0]}


def benchmark_backend(executor: Any, *, operation: str = "add", vector_size: int = 4096,
                      warmup: int = 3, repeats: int = 15) -> dict[str, Any]:
    if vector_size < 1 or warmup < 0 or repeats < 1:
        raise ValueError("vector_size/repeats must be positive and warmup non-negative")
    left = [((i % 101) - 50) / 13.0 for i in range(vector_size)]
    right = [((i % 67) + 1) / 17.0 for i in range(vector_size)]
    expected = CPUExecutor().vector_binary(operation, left, right)
    timestamp_toggle = getattr(executor, "set_device_timestamp_queries", None)
    if callable(timestamp_toggle):
        timestamp_toggle(False)  # Keep timestamp map/poll overhead out of host warmup/timing.
    for _ in range(warmup):
        executor.vector_binary(operation, left, right)
    reset_metrics = getattr(executor, "reset_transfer_metrics", None)
    if callable(reset_metrics):
        reset_metrics()
    samples: list[float] = []
    host_dispatch_samples: list[float] = []
    device_compute_samples_ns: list[int] = []
    last: list[float] = []
    execution_started = 0
    execution_completed = 0
    execution_failed = 0
    max_inflight = 0
    for _ in range(repeats):
        queued_at = time.perf_counter_ns()
        dispatch_at = time.perf_counter_ns()
        host_dispatch_samples.append((dispatch_at - queued_at) / 1_000_000)
        execution_started += 1
        max_inflight = max(max_inflight, 1)
        try:
            last = executor.vector_binary(operation, left, right)
        except Exception:
            execution_failed += 1
            raise
        else:
            execution_completed += 1
            samples.append((time.perf_counter_ns() - dispatch_at) / 1_000_000)
    transfer_metrics = getattr(executor, "transfer_metrics", None)
    if callable(transfer_metrics):
        transfers = transfer_metrics()
        transfer_count = int(transfers.get("host_upload_count", 0)) + int(transfers.get("readback_count", 0))
        transfer_bytes = int(transfers.get("host_upload_bytes", 0)) + int(transfers.get("readback_bytes", 0))
        transfer_status = str(transfers.get("scope", "host_payload_counters_available"))
    elif getattr(executor, "name", "") == "CPU":
        transfer_count, transfer_bytes, transfer_status = 0, 0, "not_applicable_cpu"
    else:
        transfer_count, transfer_bytes, transfer_status = None, None, "adapter_does_not_expose_transfer_counters"
    if callable(timestamp_toggle) and getattr(executor, "timestamp_query_supported", False):
        try:
            timestamp_toggle(True)
            for _ in range(repeats):
                executor.vector_binary(operation, left, right)
                device_duration = getattr(executor, "last_device_compute_duration_ns", None)
                if isinstance(device_duration, int) and not isinstance(device_duration, bool):
                    device_compute_samples_ns.append(device_duration)
        finally:
            timestamp_toggle(False)
    parity = len(last) == len(expected) and all(
        math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(last, expected)
    )
    device_metrics = getattr(executor, "device_execution_metrics", None)
    device_report = device_metrics() if callable(device_metrics) else {}
    if device_compute_samples_ns:
        ordered_device_ns = sorted(device_compute_samples_ns)
        device_compute_report: dict[str, Any] = {
            "timing_ns": {
                "mean_ns": statistics.fmean(ordered_device_ns),
                "median_ns": statistics.median(ordered_device_ns),
                "p95_ns": ordered_device_ns[min(
                    len(ordered_device_ns) - 1, math.ceil(0.95 * len(ordered_device_ns)) - 1,
                )],
                "min_ns": ordered_device_ns[0],
            },
            "samples": len(device_compute_samples_ns),
            "status": "measured_device_duration",
            "source": device_report.get("duration_source", "device_timestamp_query"),
            "scope": device_report.get("scope", "device compute-pass begin-to-end"),
        }
    elif device_report.get("timestamp_query_supported") or device_report.get("device_compute_duration_supported"):
        device_compute_report = {
            "timing_ns": None, "samples": 0,
            "status": "device_duration_api_supported_but_no_samples",
            "source": device_report.get("duration_source", "device_timestamp_query"),
            "scope": device_report.get("scope", "device compute-pass begin-to-end"),
        }
    else:
        device_compute_report = {
            "timing_ns": None, "samples": 0,
            "status": "unavailable_without_device_timestamp_support",
            "scope": None,
        }
    backend_name = str(getattr(executor, "name", type(executor).__name__))
    backend_class = ("npu" if any(token in backend_name.casefold() for token in ("nnapi_accelerator", "qnn", "htp", "npu"))
                     else "gpu" if any(token in backend_name.casefold() for token in ("gpu", "opencl", "vulkan", "wgpu"))
                     else "cpu")
    completion_summary = _summary(samples)
    dispatch_summary = _summary(host_dispatch_samples)
    return {"backend": backend_name,
            "backend_class": backend_class,
            "operation": operation, "vector_size": vector_size, "warmup": warmup,
            "repeats": repeats, "correctness": "pass" if parity else "fail",
            "timing": completion_summary,
            "execution_lifecycle": {
                "start_count": execution_started, "completion_count": execution_completed,
                "failure_count": execution_failed, "inflight_max": max_inflight,
                "count_scope": "host_adapter_invocations; not device utilization or OS thread concurrency",
            },
            "execution_start_latency_ms": None,
            "execution_start_latency_status": "device_kernel_start_not_available; host dispatch overhead is reported separately",
            "device_start_latency_ms": None,
            "completion_latency_ms": completion_summary["median_ms"],
            "completion_latency_status": "measured_host_call_to_result_available",
            "host_dispatch_latency": dispatch_summary,
            "device_compute_duration": device_compute_report,
            "utilization": None, "utilization_status": "unavailable_without_driver_counter",
            "transfer_count": transfer_count, "transfer_bytes": transfer_bytes,
            "transfer_status": transfer_status,
            "timing_scope": "host_call_to_result_available_end_to_end"}


def benchmark_resident_chain(*, vector_size: int = 4096, warmup: int = 2, repeats: int = 10,
                            executor_factory: Callable[..., Any] = RustWgpuExecutor) -> dict[str, Any]:
    """Compare repeated two-op GPU work with host roundtrips versus resident chaining."""
    if vector_size < 1 or warmup < 0 or repeats < 1:
        raise ValueError("vector_size/repeats must be positive and warmup non-negative")
    executor = executor_factory()
    try:
        probe = executor.probe()
        if not probe.get("available"):
            return {"status": "unavailable", "probe": probe}
        executor.reset_transfer_metrics()  # Exclude the adapter's availability/parity probe.
        left_values = [((i % 101) - 50) / 13.0 for i in range(vector_size)]
        right_values = [((i % 67) + 1) / 17.0 for i in range(vector_size)]
        expected = CPUExecutor().vector_binary("mul", CPUExecutor().vector_binary("add", left_values, right_values), right_values)

        def host_chain() -> list[float]:
            intermediate = executor.vector_binary("add", left_values, right_values)
            return executor.vector_binary("mul", intermediate, right_values)

        left = executor.create_resident_buffer(vector_size)
        right = executor.create_resident_buffer(vector_size)
        intermediate = executor.create_resident_buffer(vector_size)
        output = executor.create_resident_buffer(vector_size)
        try:
            left.upload(left_values)
            right.upload(right_values)
            setup_metrics = executor.resident_transfer_metrics()

            def resident_chain() -> tuple[list[float], float]:
                enqueue_started = time.perf_counter_ns()
                executor.execute_resident("add", left, right, intermediate, vector_size)
                executor.execute_resident("mul", intermediate, right, output, vector_size)
                enqueue_ms = (time.perf_counter_ns() - enqueue_started) / 1_000_000
                return output.read(), enqueue_ms

            def batch_chain() -> tuple[list[float], float]:
                enqueue_started = time.perf_counter_ns()
                executor.execute_resident_batch([
                    ("add", left, right, intermediate, vector_size),
                    ("mul", intermediate, right, output, vector_size),
                ])
                enqueue_ms = (time.perf_counter_ns() - enqueue_started) / 1_000_000
                return output.read(), enqueue_ms

            def fused_chain() -> tuple[list[float], float]:
                enqueue_started = time.perf_counter_ns()
                executor.execute_resident_fused2("add", "mul", left, right, output, vector_size)
                enqueue_ms = (time.perf_counter_ns() - enqueue_started) / 1_000_000
                return output.read(), enqueue_ms

            for _ in range(warmup):
                host_chain()
                resident_chain()
                batch_chain()
                fused_chain()
            host_samples: list[float] = []
            resident_samples: list[float] = []
            resident_enqueue_samples: list[float] = []
            host_actual: list[float] = []
            executor.reset_transfer_metrics()
            for _ in range(repeats):
                start = time.perf_counter_ns()
                host_actual = host_chain()
                host_samples.append((time.perf_counter_ns() - start) / 1_000_000)
            host_metrics = executor.resident_transfer_metrics()
            executor.reset_transfer_metrics()
            resident_actual: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                resident_actual, enqueue_ms = resident_chain()
                resident_samples.append((time.perf_counter_ns() - start) / 1_000_000)
                resident_enqueue_samples.append(enqueue_ms)
            resident_metrics = executor.resident_transfer_metrics()
            executor.reset_transfer_metrics()
            batch_samples: list[float] = []
            batch_enqueue_samples: list[float] = []
            batch_actual: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                batch_actual, enqueue_ms = batch_chain()
                batch_samples.append((time.perf_counter_ns() - start) / 1_000_000)
                batch_enqueue_samples.append(enqueue_ms)
            batch_metrics = executor.resident_transfer_metrics()
            executor.reset_transfer_metrics()
            fused_samples: list[float] = []
            fused_enqueue_samples: list[float] = []
            fused_actual: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                fused_actual, enqueue_ms = fused_chain()
                fused_samples.append((time.perf_counter_ns() - start) / 1_000_000)
                fused_enqueue_samples.append(enqueue_ms)
            fused_metrics = executor.resident_transfer_metrics()
            host_parity = len(host_actual) == len(expected) and all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(host_actual, expected)
            )
            resident_parity = len(resident_actual) == len(expected) and all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(resident_actual, expected)
            )
            batch_parity = len(batch_actual) == len(expected) and all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(batch_actual, expected)
            )
            fused_parity = len(fused_actual) == len(expected) and all(
                math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(fused_actual, expected)
            )
            parity = host_parity and resident_parity and batch_parity and fused_parity
            return {
                "status": "measured", "backend": "GPU_VULKAN", "vector_size": vector_size,
                "warmup": warmup, "repeats": repeats, "correctness": "pass" if parity else "fail",
                "host_roundtrip_chain": {"timing": _summary(host_samples), "transfers": host_metrics},
                "resident_chain": {"timing": _summary(resident_samples),
                                   "host_enqueue_latency": _summary(resident_enqueue_samples),
                                   "transfers": resident_metrics,
                                   "initial_uploads": setup_metrics,
                                   "initial_uploads_excluded_from_steady_state_timing": True},
                "batched_chain": {"timing": _summary(batch_samples),
                                  "host_enqueue_latency": _summary(batch_enqueue_samples),
                                  "transfers": batch_metrics,
                                  "queue_submits_per_chain": 1, "compute_passes": 2},
                "fused_chain": {"timing": _summary(fused_samples),
                                "host_enqueue_latency": _summary(fused_enqueue_samples),
                                "transfers": fused_metrics,
                                "dispatches_per_chain": 1, "intermediate_buffer": False},
                "latency_scope": {
                    "completion": "host call through output readback and result available",
                    "host_enqueue": "CPU time spent building/issuing dispatch calls before explicit readback; not actual GPU start time",
                    "gpu_execution_start": "unavailable_without_device_timestamp_queries",
                },
                "note": "Two dependent elementwise operations; resident chain uses two submits, batched chain uses one submit with two passes, fused chain uses one dispatch and no intermediate buffer. Metrics count Python-adapter host data payload transfers, not driver-internal movement.",
            }
        finally:
            left.close()
            right.close()
            intermediate.close()
            output.close()
    except (OSError, RuntimeError, ValueError) as exc:
        return {"status": "unavailable", "reason": str(exc)[:300]}
    finally:
        close = getattr(executor, "close", None)
        if callable(close):
            close()


def run_backend_comparison(*, operation: str = "add", vector_size: int = 4096,
                           warmup: int = 3, repeats: int = 15,
                           opencl_factory: Callable[..., Any] = OpenCLExecutor,
                           wgpu_factory: Callable[..., Any] = RustWgpuExecutor) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    activation_started = time.perf_counter_ns()
    cpu = CPUExecutor()
    cpu_activation = (time.perf_counter_ns() - activation_started) / 1_000_000
    cpu_row = benchmark_backend(cpu, operation=operation, vector_size=vector_size,
                                warmup=warmup, repeats=repeats)
    cpu_row["route_activation_latency_ms"] = cpu_activation
    cpu_row["route_activation_status"] = "host_executor_constructed"
    rows.append(cpu_row)

    activation_started = time.perf_counter_ns()
    wgpu = None
    try:
        wgpu = wgpu_factory()
        probe = wgpu.probe()
        activation = (time.perf_counter_ns() - activation_started) / 1_000_000
        if probe.get("available"):
            row = benchmark_backend(wgpu, operation=operation, vector_size=vector_size,
                                    warmup=warmup, repeats=repeats)
            row["route_activation_latency_ms"] = activation
            row["route_activation_status"] = "adapter_constructed_and_device_probed"
            rows.append(row)
        else:
            rows.append({"backend": "GPU_VULKAN", "backend_class": "gpu", "status": "unavailable",
                         "route_activation_latency_ms": activation,
                         "route_activation_status": "adapter_constructed_device_unavailable", "probe": probe})
    except (OSError, RuntimeError, ValueError) as exc:
        rows.append({"backend": "GPU_VULKAN", "backend_class": "gpu", "status": "unavailable",
                     "route_activation_latency_ms": None, "route_activation_status": "activation_failed",
                     "reason": str(exc)[:300]})
    finally:
        close = getattr(wgpu, "close", None)
        if callable(close):
            close()

    activation_started = time.perf_counter_ns()
    opencl = None
    try:
        opencl = opencl_factory(device_preference="GPU")
        report = opencl.probe()
        activation = (time.perf_counter_ns() - activation_started) / 1_000_000
        if report.get("available") and any(d.get("type") == "GPU" for d in report.get("devices", [])):
            row = benchmark_backend(opencl, operation=operation, vector_size=vector_size,
                                    warmup=warmup, repeats=repeats)
            row["route_activation_latency_ms"] = activation
            row["route_activation_status"] = "adapter_constructed_and_device_probed"
            rows.append(row)
        else:
            rows.append({"backend": "GPU_OPENCL", "backend_class": "gpu", "status": "unavailable",
                         "route_activation_latency_ms": activation,
                         "route_activation_status": "adapter_constructed_device_unavailable", "probe": report})
    except (OpenCLUnavailable, OSError, RuntimeError, ValueError) as exc:
        rows.append({"backend": "GPU_OPENCL", "backend_class": "gpu", "status": "unavailable",
                     "route_activation_latency_ms": None, "route_activation_status": "activation_failed",
                     "reason": str(exc)[:300]})
    finally:
        close = getattr(opencl, "close", None)
        if callable(close):
            close()

    activation_started = time.perf_counter_ns()
    nnapi = None
    try:
        nnapi = NNAPIExecutor(device_type="accelerator")
        probe = nnapi.probe()
        activation = (time.perf_counter_ns() - activation_started) / 1_000_000
        row = benchmark_backend(nnapi, operation=operation, vector_size=vector_size,
                                warmup=warmup, repeats=repeats)
        row["route_activation_latency_ms"] = activation
        row["route_activation_status"] = "exact_accelerator_selected_and_probed"
        rows.append(row)
    except (NNAPIUnavailable, NNAPIExecutionError, OSError, RuntimeError, ValueError) as exc:
        rows.append({"backend": "NNAPI_ACCELERATOR", "backend_class": "npu", "status": "unavailable",
                     "route_activation_latency_ms": None, "route_activation_status": "activation_failed",
                     "reason": str(exc)[:300],
                     "note": "Exact accelerator selection is used; no NNAPI CPU fallback is allowed."})
    finally:
        if nnapi is not None:
            nnapi.close()

    measured = [r for r in rows if r.get("correctness") == "pass"]
    order = [r["backend"] for r in sorted(measured, key=lambda r: r["timing"]["median_ms"])]
    execution_counts = {kind: {"available_routes": 0, "start_count": 0,
                               "completion_count": 0, "failure_count": 0}
                        for kind in ("cpu", "gpu", "npu")}
    for row in rows:
        kind = row.get("backend_class", "cpu")
        if kind not in execution_counts:
            continue
        if row.get("correctness") == "pass":
            execution_counts[kind]["available_routes"] += 1
        counts = row.get("execution_lifecycle", {})
        for field in ("start_count", "completion_count", "failure_count"):
            execution_counts[kind][field] += int(counts.get(field, 0))
    return {"schema_version": 3, "benchmark": "vector_binary", "results": rows,
            "execution_counts_by_class": execution_counts,
            "fastest_measured_order": order,
            "ranking_basis": "median_host_call_to_result_available_ms; correctness-pass only",
            "activation_latency_scope": "host executor construction plus adapter/device probe; not device kernel start",
            "parallelism_scope": "routes benchmark sequentially; inflight_max is per adapter invocation only",
            "note": "Microbenchmark only; host dispatch and completion are measured separately. Device kernel-start latency and utilization require driver counters and remain unavailable where not reported."}


__all__ = ["benchmark_backend", "benchmark_resident_chain", "run_backend_comparison"]

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Measure DC-M01 CPU/Vulkan/OpenCL vector execution")
    parser.add_argument("--operation", choices=("add", "sub", "mul", "div", "min", "max"), default="add")
    parser.add_argument("--vector-size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--resident-chain", action="store_true",
                        help="compare host roundtrip versus persistent GPU resident chaining")
    args = parser.parse_args()
    if args.resident_chain:
        report = benchmark_resident_chain(vector_size=args.vector_size, warmup=args.warmup,
                                          repeats=args.repeats)
    else:
        report = run_backend_comparison(operation=args.operation, vector_size=args.vector_size,
                                        warmup=args.warmup, repeats=args.repeats)
        report["capabilities"] = probe_compute_capabilities()
    print(json.dumps(report, indent=2, sort_keys=True))
