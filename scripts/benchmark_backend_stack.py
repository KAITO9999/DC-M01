#!/usr/bin/env python3
"""Interleaved benchmark for Python, Rust FFI, Rust zero-copy, and wgpu Vulkan."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from array import array
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.backend_stack.benchmark import benchmark_executors
from src.backend_stack.environment import detect_environment
from src.compute_executor import CPUExecutor, RustCPUExecutor
from src.rust_wgpu_executor import RustWgpuExecutor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="16,256,4096,32768")
    parser.add_argument("--operations", default="add,mul")
    parser.add_argument("--repeats", type=int, default=17)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", default="reports/backend_benchmark_android.json")
    return parser.parse_args()


def equivalent(actual, expected) -> bool:
    try:
        if len(actual) != len(expected):
            return False
        return all(
            math.isfinite(float(a)) and math.isfinite(float(b))
            and math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6)
            for a, b in zip(actual, expected)
        )
    except (TypeError, ValueError):
        return False


def main() -> int:
    args = parse_args()
    sizes = [int(value) for value in args.sizes.split(",") if value]
    operations = [value.strip() for value in args.operations.split(",") if value.strip()]
    if not sizes or any(size < 1 or size > 1_048_576 for size in sizes):
        raise ValueError("sizes must be between 1 and 1,048,576")
    allowed = {"add", "sub", "mul", "div", "min", "max"}
    if not operations or any(operation not in allowed for operation in operations):
        raise ValueError(f"operations must be chosen from {sorted(allowed)}")

    python_executor = CPUExecutor()
    rust_executor = RustCPUExecutor()
    environment = detect_environment()
    wgpu_executor = None
    wgpu_init_ms = None
    wgpu_error = None
    if not args.cpu_only:
        started = time.perf_counter()
        candidate = RustWgpuExecutor()
        wgpu_init_ms = (time.perf_counter() - started) * 1000.0
        if candidate.available:
            wgpu_executor = candidate
        else:
            wgpu_error = candidate.error
            candidate.close()

    all_reports = []
    try:
        for size in sizes:
            left = array("d", (((index % 101) - 50) / 13.0 for index in range(size)))
            right = array("d", (((index % 79) + 1) / 17.0 for index in range(size)))
            output = array("d", [0.0]) * size
            payload = (left, right)
            for operation in operations:
                fingerprint = (
                    f"{environment.platform_id}-{environment.architecture}-"
                    f"memory_vector-{operation}-f64-shape{size}-"
                    "rust-list-v1-rust-buffer-v1-python-v1"
                )
                executors = {
                    "python_reference": lambda pair, op=operation: (
                        python_executor.vector_binary(op, *pair)
                    ),
                    "rust_native_list_ffi": lambda pair, op=operation: (
                        rust_executor.vector_binary(op, *pair)
                    ),
                    "rust_native_in_place": lambda pair, op=operation, out=output: (
                        rust_executor.vector_binary_into(op, pair[0], pair[1], out)
                    ),
                }
                if wgpu_executor is not None:
                    executors["wgpu_vulkan_f32"] = lambda pair, op=operation: (
                        wgpu_executor.vector_binary(op, pair[0], pair[1])
                    )
                report = benchmark_executors(
                    executors,
                    [payload],
                    reference_executor=lambda pair, op=operation: (
                        python_executor.vector_binary(op, *pair)
                    ),
                    workload_fingerprint=fingerprint,
                    repeats=args.repeats,
                    warmups=args.warmups,
                    equivalent=equivalent,
                )
                rows = report["results"]
                python_p50 = rows["python_reference"]["p50_ms"]
                speedups = {
                    name: (
                        python_p50 / rows[name]["p50_ms"]
                        if python_p50 is not None and rows[name]["p50_ms"] is not None
                        and rows[name]["p50_ms"] > 0 else None
                    )
                    for name in rows if name != "python_reference"
                }
                all_reports.append({
                    "operation": operation,
                    "vector_size": size,
                    "speedup_python_over_candidate": speedups,
                    **report,
                })
    finally:
        if wgpu_executor is not None:
            wgpu_executor.close()

    result = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "platform": environment.platform_id,
            "execution_layer": environment.execution_layer,
            "architecture": environment.architecture,
            "system_version": platform.version(),
            "python": sys.version,
            "rust_cpu_implementation": rust_executor.implementation,
            "rust_zero_copy_buffer": rust_executor.core.vector_available,
            "wgpu_adapter": (
                dict(wgpu_executor.adapter_info) if wgpu_executor is not None else None
            ),
            "wgpu_initialization_ms": wgpu_init_ms,
            "wgpu_unavailable_reason": wgpu_error,
            "thermal_state": "not instrumented in this microbenchmark",
            "power_state": "not controlled",
        },
        "method": (
            "interleaved round-robin; same deterministic array('d') inputs; Python CPU oracle; "
            "rust_native_list_ffi includes Python iterable conversion and result allocation; "
            "rust_native_in_place passes contiguous array('d') memory directly through "
            "ctypes without copying input/output buffers; wgpu Vulkan casts to f32 and "
            "includes host-to-device transfer, dispatch, sync and readback; device/pipeline "
            "initialization is timed separately"
        ),
        "repeats": args.repeats,
        "warmups": args.warmups,
        "results": all_reports,
        "interpretation_limits": [
            "This measures small vector primitives only, not Qwen3.5 inference.",
            "The current wgpu path allocates transient storage/readback buffers per dispatch.",
            "GPU timing includes host/device transfers and synchronization.",
            "The CPU/GPU comparison uses f64 CPU and f32 GPU, qualified by tolerance rather than bitwise identity.",
            "Rust in-place performance applies only when the caller already owns compatible contiguous f64 buffers.",
            "The measurements are specific to the current Android CPU/GPU, driver, runtime and load state.",
            "Thermal throttling, energy and sustained performance are not instrumented.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "rust_cpu_implementation": rust_executor.implementation,
        "rust_zero_copy_buffer": rust_executor.core.vector_available,
        "wgpu_adapter": result["environment"]["wgpu_adapter"],
        "wgpu_initialization_ms": wgpu_init_ms,
        "wgpu_unavailable_reason": wgpu_error,
        "results": [
            {
                "operation": row["operation"],
                "vector_size": row["vector_size"],
                "p50_ms": {
                    name: metrics["p50_ms"]
                    for name, metrics in row["results"].items()
                },
                "speedup_python_over_candidate": row["speedup_python_over_candidate"],
                "qualified": {
                    name: metrics["qualified"]
                    for name, metrics in row["results"].items()
                },
            }
            for row in all_reports
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
