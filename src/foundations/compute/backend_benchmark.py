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
)
from src.foundations.compute.nnapi_executor import (
    NNAPIExecutor,
)
from src.rust_wgpu_executor import RustWgpuExecutor


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0}
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return {"mean_ms": statistics.fmean(ordered), "median_ms": statistics.median(ordered),
            "p95_ms": p95, "min_ms": ordered[0]}


def _benchmark_summary(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {"sample_count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None}
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    return {"sample_count": len(ordered), "mean_ms": statistics.fmean(ordered),
            "median_ms": statistics.median(ordered), "p95_ms": p95, "min_ms": ordered[0]}


def _outputs_equivalent(actual: Any, expected: list[float]) -> bool:
    if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
        return False
    try:
        return all(math.isclose(float(value), target, rel_tol=1e-5, abs_tol=1e-6)
                   for value, target in zip(actual, expected))
    except (TypeError, ValueError, OverflowError):
        return False


def benchmark_backend(executor: Any, *, operation: str = "add", vector_size: int = 4096,
                      warmup: int = 3, repeats: int = 15) -> dict[str, Any]:
    if isinstance(vector_size, bool) or not isinstance(vector_size, int) or not 1 <= vector_size <= 1_048_576:
        raise ValueError("vector_size must be an integer from 1 to 1,048,576")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup <= 10_000:
        raise ValueError("warmup must be an integer from 0 to 10,000")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= 10_000:
        raise ValueError("repeats must be an integer from 1 to 10,000")
    if not isinstance(operation, str) or operation not in {"add", "sub", "mul", "div", "min", "max"}:
        raise ValueError("unsupported benchmark operation")
    run = getattr(executor, "vector_binary", None)
    if not callable(run):
        raise TypeError("executor must expose callable vector_binary")

    left = [((i % 101) - 50) / 13.0 for i in range(vector_size)]
    right = [((i % 67) + 1) / 17.0 for i in range(vector_size)]
    expected = CPUExecutor().vector_binary(operation, left, right)
    timestamp_toggle = getattr(executor, "set_device_timestamp_queries", None)
    failures: list[dict[str, Any]] = []
    samples: list[float] = []
    device_compute_samples_ns: list[int] = []
    correctness_samples = 0
    correctness_failures = 0
    timestamp_correctness_failures = 0
    warmup_started = warmup_completed = warmup_failure_count = 0
    execution_started = execution_completed = execution_failed = 0
    timestamp_enabled = False
    transfer_count: int | None = None
    transfer_bytes: int | None = None
    transfer_status = "unavailable"
    device_report: dict[str, Any] = {}

    def record_failure(phase: str, exc: Exception, sample: int | None = None) -> None:
        item = {"phase": phase, "error_type": type(exc).__name__, "message": str(exc)[:300]}
        if sample is not None:
            item["sample"] = sample
        failures.append(item)

    warmup_failed = False
    try:
        if callable(timestamp_toggle):
            try:
                timestamp_toggle(False)
            except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                record_failure("disable_device_timestamps", exc)

        for index in range(warmup):
            warmup_started += 1
            try:
                run(operation, left, right)
            except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                warmup_failure_count += 1
                record_failure("warmup", exc, index)
                warmup_failed = True
                break
            else:
                warmup_completed += 1

        if not warmup_failed:
            reset_metrics = getattr(executor, "reset_transfer_metrics", None)
            transfer_reset_succeeded = getattr(executor, "name", "") == "CPU"
            if callable(reset_metrics):
                try:
                    reset_metrics()
                    transfer_reset_succeeded = True
                except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                    record_failure("reset_transfer_metrics", exc)

            for index in range(repeats):
                dispatch_at = time.perf_counter_ns()
                execution_started += 1
                try:
                    output = run(operation, left, right)
                except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                    execution_failed += 1
                    record_failure("timed_execution", exc, index)
                    break
                samples.append((time.perf_counter_ns() - dispatch_at) / 1_000_000)
                execution_completed += 1
                correctness_samples += 1
                if not _outputs_equivalent(output, expected):
                    correctness_failures += 1

            transfer_metrics = getattr(executor, "transfer_metrics", None)
            if callable(transfer_metrics) and transfer_reset_succeeded:
                try:
                    transfers = transfer_metrics()
                    transfer_count = int(transfers.get("host_upload_count", 0)) + int(transfers.get("readback_count", 0))
                    transfer_bytes = int(transfers.get("host_upload_bytes", 0)) + int(transfers.get("readback_bytes", 0))
                    transfer_status = str(transfers.get("scope", "host_payload_counters_available"))
                except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                    record_failure("transfer_metrics", exc)
            elif callable(transfer_metrics):
                transfer_status = "unavailable_transfer_counters_not_reset"
            elif getattr(executor, "name", "") == "CPU":
                transfer_count, transfer_bytes, transfer_status = 0, 0, "not_applicable_cpu"
            else:
                transfer_status = "adapter_does_not_expose_transfer_counters"

            if callable(timestamp_toggle) and getattr(executor, "timestamp_query_supported", False) and samples:
                try:
                    timestamp_toggle(True)
                    timestamp_enabled = True
                    for index in range(len(samples)):
                        output = run(operation, left, right)
                        duration = getattr(executor, "last_device_compute_duration_ns", None)
                        if isinstance(duration, int) and not isinstance(duration, bool) and duration >= 0:
                            device_compute_samples_ns.append(duration)
                        if not _outputs_equivalent(output, expected):
                            timestamp_correctness_failures += 1
                            record_failure("timestamp_sample_parity", RuntimeError("output mismatch"), index)
                except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                    record_failure("device_timestamp_sampling", exc)
                finally:
                    try:
                        timestamp_toggle(False)
                    except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                        record_failure("disable_device_timestamps", exc)
                    timestamp_enabled = False

            device_metrics = getattr(executor, "device_execution_metrics", None)
            if callable(device_metrics):
                try:
                    candidate = device_metrics()
                    if isinstance(candidate, dict):
                        device_report = candidate
                except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                    record_failure("device_execution_metrics", exc)
    finally:
        if timestamp_enabled and callable(timestamp_toggle):
            try:
                timestamp_toggle(False)
            except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                record_failure("disable_device_timestamps", exc)

    parity = (correctness_samples > 0 and correctness_failures == 0
              and timestamp_correctness_failures == 0)
    if execution_failed or warmup_failed:
        status = "partial_failure" if samples else "failed"
    elif not parity:
        status = "correctness_failed"
    else:
        status = "measured"

    if device_compute_samples_ns:
        ordered = sorted(device_compute_samples_ns)
        device_compute_report: dict[str, Any] = {
            "timing_ns": {"mean_ns": statistics.fmean(ordered), "median_ns": statistics.median(ordered),
                          "p95_ns": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
                          "min_ns": ordered[0]},
            "samples": len(ordered), "status": "measured_device_duration",
            "source": device_report.get("duration_source", "device_timestamp_query"),
            "scope": device_report.get("scope", "device compute-pass begin-to-end"),
        }
    elif device_report.get("timestamp_query_supported") or device_report.get("device_compute_duration_supported"):
        device_compute_report = {"timing_ns": None, "samples": 0,
                                 "status": "device_duration_api_supported_but_no_samples",
                                 "source": device_report.get("duration_source", "device_timestamp_query"),
                                 "scope": device_report.get("scope", "device compute-pass begin-to-end")}
    else:
        device_compute_report = {"timing_ns": None, "samples": 0,
                                 "status": "unavailable_without_device_timestamp_support", "scope": None}

    backend_name = str(getattr(executor, "name", type(executor).__name__))
    backend_class = ("npu" if any(token in backend_name.casefold() for token in ("nnapi_accelerator", "qnn", "htp", "npu"))
                     else "gpu" if any(token in backend_name.casefold() for token in ("gpu", "opencl", "vulkan", "wgpu"))
                     else "cpu")
    timing = _benchmark_summary(samples)
    dispatch = _benchmark_summary([])
    return {
        "status": status, "backend": backend_name, "backend_class": backend_class,
        "operation": operation, "vector_size": vector_size, "warmup": warmup, "repeats": repeats,
        "correctness": "pass" if parity else "fail",
        "correctness_samples": correctness_samples, "correctness_failures": correctness_failures,
        "timestamp_correctness_failures": timestamp_correctness_failures,
        "timing": timing,
        "warmup_lifecycle": {"start_count": warmup_started, "completion_count": warmup_completed,
                             "failure_count": warmup_failure_count},
        "execution_lifecycle": {"start_count": execution_started, "completion_count": execution_completed,
                                "failure_count": execution_failed, "inflight_max": 1 if execution_started else 0,
                                "count_scope": "timed host adapter invocations; excludes warmup and device-timestamp samples"},
        "execution_start_latency_ms": None,
        "execution_start_latency_status": "device_kernel_start_not_available; host dispatch overhead is reported separately",
        "device_start_latency_ms": None, "completion_latency_ms": timing["median_ms"],
        "completion_latency_status": "measured_host_call_to_result_available" if samples else "unavailable_no_completed_samples",
        "host_dispatch_latency": dispatch,
        "host_dispatch_latency_status": "not_measured_no_explicit_host_queue",
        "device_compute_duration": device_compute_report,
        "utilization": None, "utilization_status": "unavailable_without_driver_counter",
        "transfer_count": transfer_count, "transfer_bytes": transfer_bytes, "transfer_status": transfer_status,
        "timing_scope": "host_call_to_result_available_end_to_end", "failures": failures,
    }


def benchmark_resident_chain(*, vector_size: int = 4096, warmup: int = 2, repeats: int = 10,
                            executor_factory: Callable[..., Any] = RustWgpuExecutor) -> dict[str, Any]:
    """Compare repeated two-op GPU work with host roundtrips versus resident chaining."""
    if (isinstance(vector_size, bool) or not isinstance(vector_size, int)
            or not 1 <= vector_size <= 1_048_576):
        raise ValueError("vector_size must be an integer from 1 to 1,048,576")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup <= 10_000:
        raise ValueError("warmup must be an integer from 0 to 10,000")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= 10_000:
        raise ValueError("repeats must be an integer from 1 to 10,000")
    executor = None
    buffers: list[Any] = []
    cleanup_warnings: list[str] = []
    try:
        executor = executor_factory()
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
        buffers.append(left)
        right = executor.create_resident_buffer(vector_size)
        buffers.append(right)
        intermediate = executor.create_resident_buffer(vector_size)
        buffers.append(intermediate)
        output = executor.create_resident_buffer(vector_size)
        buffers.append(output)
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
                "cleanup_warnings": cleanup_warnings,
            }
        finally:
            for buffer in buffers:
                close_buffer = getattr(buffer, "close", None)
                if callable(close_buffer):
                    try:
                        close_buffer()
                    except Exception as exc:  # noqa: BLE001 -- cleanup must not mask the benchmark result.
                        cleanup_warnings.append(f"buffer_cleanup:{type(exc).__name__}:{str(exc)[:120]}")
    except Exception as exc:  # noqa: BLE001 -- backend failures are reported as benchmark evidence.
        return {"status": "failed", "error_type": type(exc).__name__,
                "reason": str(exc)[:300], "cleanup_warnings": cleanup_warnings}
    finally:
        close = getattr(executor, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 -- cleanup must not mask the benchmark result.
                cleanup_warnings.append(f"executor_cleanup:{type(exc).__name__}:{str(exc)[:120]}")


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
    except Exception as exc:  # noqa: BLE001 -- optional backend failures must not abort other routes.
        rows.append({"backend": "GPU_VULKAN", "backend_class": "gpu", "status": "unavailable",
                     "route_activation_latency_ms": None, "route_activation_status": "activation_failed",
                     "reason": str(exc)[:300]})
    finally:
        close = getattr(wgpu, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 -- cleanup must not mask backend results.
                if rows:
                    rows[-1].setdefault("cleanup_warnings", []).append(
                        f"wgpu_cleanup:{type(exc).__name__}:{str(exc)[:120]}",
                    )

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
    except Exception as exc:  # noqa: BLE001 -- optional backend failures must not abort other routes.
        rows.append({"backend": "GPU_OPENCL", "backend_class": "gpu", "status": "unavailable",
                     "route_activation_latency_ms": None, "route_activation_status": "activation_failed",
                     "reason": str(exc)[:300]})
    finally:
        close = getattr(opencl, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 -- cleanup must not mask backend results.
                if rows:
                    rows[-1].setdefault("cleanup_warnings", []).append(
                        f"opencl_cleanup:{type(exc).__name__}:{str(exc)[:120]}",
                    )

    activation_started = time.perf_counter_ns()
    nnapi = None
    try:
        nnapi = NNAPIExecutor(device_type="accelerator")
        probe = nnapi.probe()
        activation = (time.perf_counter_ns() - activation_started) / 1_000_000
        if not isinstance(probe, dict) or not probe.get("available"):
            rows.append({
                "backend": "NNAPI_ACCELERATOR", "backend_class": "npu", "status": "unavailable",
                "route_activation_latency_ms": activation,
                "route_activation_status": "adapter_constructed_device_unavailable",
                "probe": probe,
                "note": "Exact accelerator selection is used; no NNAPI CPU fallback is allowed.",
            })
        else:
            row = benchmark_backend(nnapi, operation=operation, vector_size=vector_size,
                                    warmup=warmup, repeats=repeats)
            row["route_activation_latency_ms"] = activation
            row["route_activation_status"] = "exact_accelerator_selected_and_probed"
            rows.append(row)
    except Exception as exc:  # noqa: BLE001 -- optional backend failures must not abort other routes.
        rows.append({"backend": "NNAPI_ACCELERATOR", "backend_class": "npu", "status": "unavailable",
                     "route_activation_latency_ms": None, "route_activation_status": "activation_failed",
                     "reason": str(exc)[:300],
                     "note": "Exact accelerator selection is used; no NNAPI CPU fallback is allowed."})
    finally:
        if nnapi is not None:
            try:
                nnapi.close()
            except Exception as exc:  # noqa: BLE001 -- cleanup must not mask backend results.
                if rows:
                    rows[-1].setdefault("cleanup_warnings", []).append(
                        f"nnapi_cleanup:{type(exc).__name__}:{str(exc)[:120]}",
                    )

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



def _deep_python_size(value: Any, seen: set[int] | None = None) -> int:
    """Estimate resident Python payload object bytes without double-counting references."""
    import sys

    visited = seen if seen is not None else set()
    identity = id(value)
    if identity in visited:
        return 0
    visited.add(identity)
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(
            _deep_python_size(key, visited) + _deep_python_size(item, visited)
            for key, item in value.items()
        )
    elif isinstance(value, (list, tuple, set, frozenset)):
        size += sum(_deep_python_size(item, visited) for item in value)
    return size


def _resident_payload_object_bytes(memory: Any, keys: list[str]) -> int:
    entries = getattr(memory, "_entries", {})
    total = 0
    seen: set[int] = set()
    for key in keys:
        entry = entries.get(key)
        if entry is not None and entry.payload_resident and entry.value is not None:
            total += _deep_python_size(entry.value, seen)
    return total


def benchmark_memory_residency(
    *,
    vector_size: int = 4096,
    warmup: int = 3,
    repeats: int = 15,
    gpu_backup_mode: str = "disk",
    gpu_executor_factory: Callable[[], Any] = RustWgpuExecutor,
    max_gpu_bytes: int = 512 * 1024 * 1024,
) -> dict[str, Any]:
    """Compare CPU-RAM authority with hardware-Vulkan authority end-to-end.

    GPU timing includes checkpoint preparation, dispatch, queue-idle confirmation,
    readback and logical-store update. GPU reserved bytes are backend allocation
    bytes (storage + readback), not a driver-reported physical VRAM measurement.
    """
    if vector_size < 1 or vector_size > 1_048_576 or warmup < 0 or repeats < 1:
        raise ValueError("vector_size must be 1..1,048,576; warmup >= 0; repeats >= 1")
    if gpu_backup_mode not in {"host", "disk"}:
        raise ValueError("gpu_backup_mode must be 'host' or 'disk'")
    if isinstance(max_gpu_bytes, bool) or not isinstance(max_gpu_bytes, int) or max_gpu_bytes < 1:
        raise ValueError("max_gpu_bytes must be a positive integer")

    from pathlib import Path
    from tempfile import TemporaryDirectory

    from src.foundations.compute.memory_residency import MemoryResidencyRuntime
    from src.foundations.memory.disk_backed_tiered_store import (
        DiskBackedTieredCognitiveMemory,
    )
    from src.foundations.memory.tiered_store import TieredCognitiveMemory

    keys = ["left", "right", "output"]
    left = [((index % 101) - 50) / 13.0 for index in range(vector_size)]
    right = [((index % 67) + 1) / 17.0 for index in range(vector_size)]
    zeros = [0.0] * vector_size
    expected = CPUExecutor().vector_binary("add", left, right)

    cpu_setup_started = time.perf_counter_ns()
    cpu_memory = TieredCognitiveMemory()
    cpu_runtime = MemoryResidencyRuntime(cpu_memory)
    cpu_executor = CPUExecutor()
    for key, values in zip(keys, (left, right, zeros)):
        cpu_runtime.put_vector(key, values, prefer_gpu=False)
    cpu_setup_ms = (time.perf_counter_ns() - cpu_setup_started) / 1_000_000

    def cpu_step() -> list[float]:
        result = cpu_executor.vector_binary(
            "add", cpu_runtime.get_cpu("left"), cpu_runtime.get_cpu("right"),
        )
        cpu_runtime.put_vector("output", result, prefer_gpu=False)
        return cpu_runtime.get_cpu("output")

    cpu_last: list[float] = []
    for _ in range(warmup):
        cpu_last = cpu_step()
    cpu_samples: list[float] = []

    gpu_executor = None
    gpu_runtime = None
    temp_directory = None
    cleanup_warnings: list[str] = []
    try:
        gpu_setup_started = time.perf_counter_ns()
        gpu_executor = gpu_executor_factory()
        probe = gpu_executor.probe()
        adapter_info = getattr(gpu_executor, "adapter_info", {})
        device_type = adapter_info.get("device_type") if isinstance(adapter_info, dict) else None
        if (
            not isinstance(probe, dict) or not probe.get("available")
            or device_type not in {"IntegratedGpu", "DiscreteGpu"}
        ):
            return {
                "status": "unavailable",
                "vector_size": vector_size,
                "warmup": warmup,
                "repeats": repeats,
                "operation": "add",
                "gpu_backup_mode": gpu_backup_mode,
                "reason": "hardware_gpu_not_confirmed",
                "gpu_probe": probe,
                "gpu_device_type": device_type,
                "cpu": {
                    "setup_ms": cpu_setup_ms,
                    "timing": None,
                    "host_payload_python_bytes_estimate": _resident_payload_object_bytes(
                        cpu_memory, keys,
                    ),
                },
                "physical_owner_selected": None,
                "selection_policy": "no winner without paired hardware measurements",
            }

        if gpu_backup_mode == "disk":
            temp_directory = TemporaryDirectory(prefix="dc-m01-residency-bench-")
            gpu_memory = DiskBackedTieredCognitiveMemory(temp_directory.name)
        else:
            gpu_memory = TieredCognitiveMemory()
        gpu_runtime = MemoryResidencyRuntime(
            gpu_memory, gpu_executor=gpu_executor, max_gpu_bytes=max_gpu_bytes,
        )
        for key, values in zip(keys, (left, right, zeros)):
            result = gpu_runtime.put_vector(
                key, values, prefer_gpu=True, physical_owner="GPU",
            )
            if result["status"] != "resident_gpu":
                raise RuntimeError(
                    f"GPU residency setup failed for {key}: {result['reason']}",
                )
        gpu_setup_ms = (time.perf_counter_ns() - gpu_setup_started) / 1_000_000
        setup_transfers = (
            gpu_executor.resident_transfer_metrics()
            if callable(getattr(gpu_executor, "resident_transfer_metrics", None))
            else None
        )
        cache_metrics = getattr(gpu_executor, "resident_buffer_cache_metrics", None)
        cache_before = cache_metrics() if callable(cache_metrics) else None
        cache_reuse_samples: list[float] = []
        cache_reuse_cycles = min(3, repeats)
        for _ in range(cache_reuse_cycles):
            cache_started = time.perf_counter_ns()
            if not gpu_runtime.release_gpu("output"):
                raise RuntimeError("GPU cache probe could not release the output allocation")
            reused = gpu_runtime.put_vector(
                "output", expected, prefer_gpu=True, physical_owner="GPU",
            )
            if reused["status"] != "resident_gpu":
                raise RuntimeError(f"GPU cache probe reallocation failed: {reused['reason']}")
            cache_reuse_samples.append(
                (time.perf_counter_ns() - cache_started) / 1_000_000,
            )
        cache_after_reuse = cache_metrics() if callable(cache_metrics) else None

        def backend_allocated_bytes() -> int:
            description = gpu_runtime.describe()
            store = description.get("resident_store") or {}
            cache = store.get("buffer_cache") or {}
            return int(description["gpu_reserved_bytes"]) + int(cache.get("cached_bytes", 0))

        peak_backend_allocated_bytes = backend_allocated_bytes()
        gpu_last: list[float] = []
        gpu_dispatch_samples: list[float] = []
        gpu_queue_wait_samples: list[float] = []
        gpu_readback_samples: list[float] = []

        def gpu_step() -> tuple[list[float], float, float, float, float]:
            nonlocal peak_backend_allocated_bytes
            total_started = time.perf_counter_ns()
            reservation = gpu_runtime.begin_gpu_write("output")
            dispatch_started = time.perf_counter_ns()
            try:
                gpu_executor.execute_resident(
                    "add",
                    gpu_runtime.get_gpu("left"),
                    gpu_runtime.get_gpu("right"),
                    reservation["buffer"],
                    vector_size,
                )
            except Exception:
                gpu_runtime.complete_gpu_write(
                    "output", reservation["token"], success=False,
                )
                raise
            dispatch_ms = (time.perf_counter_ns() - dispatch_started) / 1_000_000
            wait_started = time.perf_counter_ns()
            committed = gpu_runtime.complete_gpu_write(
                "output", reservation["token"], success=True,
            )
            queue_wait_ms = (time.perf_counter_ns() - wait_started) / 1_000_000
            if committed["status"] != "committed":
                raise RuntimeError(
                    f"GPU write did not commit: {committed.get('operation_status')}",
                )
            readback_started = time.perf_counter_ns()
            actual = gpu_runtime.sync_to_cpu("output")
            readback_ms = (time.perf_counter_ns() - readback_started) / 1_000_000
            total_ms = (time.perf_counter_ns() - total_started) / 1_000_000
            # Allocation telemetry is intentionally outside the timed interval.
            peak_backend_allocated_bytes = max(
                peak_backend_allocated_bytes, backend_allocated_bytes(),
            )
            return actual, total_ms, dispatch_ms, queue_wait_ms, readback_ms

        for _ in range(warmup):
            cpu_last = cpu_step()
            gpu_last, _, _, _, _ = gpu_step()

        reset_metrics = getattr(gpu_executor, "reset_transfer_metrics", None)
        if callable(reset_metrics):
            reset_metrics()
        gpu_samples: list[float] = []
        for index in range(repeats):
            def measure_cpu() -> None:
                nonlocal cpu_last
                cpu_started = time.perf_counter_ns()
                cpu_last = cpu_step()
                cpu_samples.append((time.perf_counter_ns() - cpu_started) / 1_000_000)

            def measure_gpu() -> None:
                nonlocal gpu_last
                gpu_last, total_ms, dispatch_ms, queue_wait_ms, readback_ms = gpu_step()
                gpu_samples.append(total_ms)
                gpu_dispatch_samples.append(dispatch_ms)
                gpu_queue_wait_samples.append(queue_wait_ms)
                gpu_readback_samples.append(readback_ms)

            if index % 2 == 0:
                measure_cpu()
                measure_gpu()
            else:
                measure_gpu()
                measure_cpu()

        transfer_metrics = (
            gpu_executor.resident_transfer_metrics()
            if callable(getattr(gpu_executor, "resident_transfer_metrics", None))
            else None
        )
        gpu_description = gpu_runtime.describe()
        cache_after_steady_state = (
            cache_metrics() if callable(cache_metrics) else None
        )
        gpu_memory_bytes = 0
        if temp_directory is not None:
            gpu_memory_bytes = sum(
                path.stat().st_size
                for path in Path(temp_directory.name).rglob("*")
                if path.is_file()
            )
        cpu_memory_bytes = _resident_payload_object_bytes(cpu_memory, keys)
        gpu_host_payload_bytes = _resident_payload_object_bytes(gpu_memory, keys)
        cpu_logical_bytes = vector_size * 4 * len(keys)
        gpu_host_payload_records = sum(
            1 for key in keys if gpu_memory.payload_state(key)["resident"]
        )
        cpu_parity = len(cpu_last) == len(expected) and all(
            math.isclose(actual, target, rel_tol=1e-5, abs_tol=1e-6)
            for actual, target in zip(cpu_last, expected)
        )
        gpu_parity = len(gpu_last) == len(expected) and all(
            math.isclose(actual, target, rel_tol=1e-5, abs_tol=1e-6)
            for actual, target in zip(gpu_last, expected)
        )
        max_abs_error = max(
            (abs(actual - target) for actual, target in zip(gpu_last, expected)),
            default=0.0,
        )
        cpu_timing = _summary(cpu_samples)
        gpu_timing = _summary(gpu_samples)
        cpu_p50 = cpu_timing["median_ms"]
        gpu_p50 = gpu_timing["median_ms"]
        return {
            "status": "measured" if cpu_parity and gpu_parity else "correctness_failed",
            "vector_size": vector_size,
            "warmup": warmup,
            "repeats": repeats,
            "operation": "add",
            "correctness": "pass" if cpu_parity and gpu_parity else "fail",
            "max_abs_error": max_abs_error,
            "cpu": {
                "physical_owner": "CPU",
                "setup_ms": cpu_setup_ms,
                "end_to_end_timing": cpu_timing,
                "host_payload_python_bytes_estimate": cpu_memory_bytes,
                "logical_float32_payload_bytes": cpu_logical_bytes,
            },
            "gpu": {
                "physical_owner": "GPU",
                "backup_mode": gpu_backup_mode,
                "probe": probe,
                "adapter": dict(adapter_info),
                "setup_ms": gpu_setup_ms,
                "end_to_end_timing": gpu_timing,
                "dispatch_host_timing": _summary(gpu_dispatch_samples),
                "queue_wait_timing": _summary(gpu_queue_wait_samples),
                "readback_sync_timing": _summary(gpu_readback_samples),
                "host_payload_python_bytes_estimate": gpu_host_payload_bytes,
                "host_payload_resident_records": gpu_host_payload_records,
                "backend_reserved_bytes": gpu_description["gpu_reserved_bytes"],
                "backend_allocated_high_water_bytes": peak_backend_allocated_bytes,
                "logical_float32_payload_bytes": cpu_logical_bytes,
                "backend_allocation_budget_bytes": gpu_description["gpu_budget_bytes"],
                "disk_checkpoint_bytes": gpu_memory_bytes,
                "setup_transfers": setup_transfers,
                "steady_state_transfers": transfer_metrics,
                "buffer_cache": {
                    "before": cache_before,
                    "after_reuse_probe": cache_after_reuse,
                    "after_steady_state": cache_after_steady_state,
                    "reuse_cycles": cache_reuse_cycles,
                    "release_reallocate_timing": _summary(cache_reuse_samples),
                    "hits_during_probe": (
                        cache_after_reuse.get("hits", 0) - cache_before.get("hits", 0)
                        if cache_before is not None and cache_after_reuse is not None
                        else None
                    ),
                },
                "device_execution": (
                    gpu_executor.device_execution_metrics()
                    if callable(getattr(gpu_executor, "device_execution_metrics", None))
                    else None
                ),
            },
            "comparison": {
                "cpu_p50_over_gpu_p50": (
                    cpu_p50 / gpu_p50 if gpu_p50 > 0 else None
                ),
                "cpu_host_payload_over_gpu_host_payload": (
                    cpu_memory_bytes / gpu_host_payload_bytes
                    if gpu_host_payload_bytes > 0 else None
                ),
                "physical_vram_usage": "not exposed by the current wgpu adapter metrics",
                "energy_and_thermal": "unavailable in this benchmark",
                "fault_recovery": "not fault-injected by timing benchmark; covered by residency runtime contract tests",
                "winner": None,
                "selection_policy": "choose only after repeated target-device measurements and workload-specific memory accounting",
            },
            "timing_scope": {
                "cpu": "CPU vector operation plus logical memory update/read",
                "gpu": "checkpoint preparation, resident dispatch, queue-idle wait, readback and logical memory update",
                "gpu_dispatch": "host time issuing resident dispatch; not device execution duration",
                "cache_reuse": "release plus exact-capacity full-overwrite reallocation; separate from steady-state retained-buffer timing",
                "queue_wait": "time spent waiting for submitted device work to become idle",
                "readback_sync": "device buffer readback plus logical memory update and tier restoration",
            },
            "cleanup_warnings": cleanup_warnings,
        }
    except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
        return {
            "status": "unavailable",
            "error_type": type(exc).__name__,
            "vector_size": vector_size,
            "warmup": warmup,
            "repeats": repeats,
            "operation": "add",
            "gpu_backup_mode": gpu_backup_mode,
            "reason": str(exc)[:300],
            "cpu": {
                "setup_ms": cpu_setup_ms,
                "timing": _summary(cpu_samples) if cpu_samples else None,
                "host_payload_python_bytes_estimate": _resident_payload_object_bytes(
                    cpu_memory, keys,
                ),
            },
            "physical_owner_selected": None,
            "selection_policy": "no winner without paired hardware measurements",
        }
    finally:
        try:
            cpu_runtime.close()
        except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
            cleanup_warnings.append(f"cpu_cleanup:{type(exc).__name__}:{str(exc)[:120]}")
        if gpu_runtime is not None:
            try:
                gpu_runtime.close()
            except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                cleanup_warnings.append(f"gpu_runtime_cleanup:{type(exc).__name__}:{str(exc)[:120]}")
        if gpu_executor is not None:
            close = getattr(gpu_executor, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                    cleanup_warnings.append(f"gpu_executor_cleanup:{type(exc).__name__}:{str(exc)[:120]}")
        if temp_directory is not None:
            try:
                temp_directory.cleanup()
            except Exception as exc:  # noqa: BLE001 -- capture backend/telemetry failures without aborting the report.
                cleanup_warnings.append(f"temp_directory_cleanup:{type(exc).__name__}:{str(exc)[:120]}")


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
