#!/usr/bin/env python3
"""Compare explicit LiteRT NPU, GPU, and CPU inference requests."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foundations.compute.litert_npu_sidecar import (
    LiteRTNpuSidecarClient,
)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def compare_outputs(reference: list[float], candidate: list[float]) -> dict[str, float | int | None]:
    if len(reference) != len(candidate):
        return {
            "reference_elements": len(reference),
            "candidate_elements": len(candidate),
            "max_abs_error": None,
            "mean_abs_error": None,
        }
    errors = [abs(left - right) for left, right in zip(reference, candidate)]
    return {
        "reference_elements": len(reference),
        "candidate_elements": len(candidate),
        "max_abs_error": max(errors, default=0.0),
        "mean_abs_error": statistics.fmean(errors) if errors else 0.0,
    }


def run_backend(
    client: LiteRTNpuSidecarClient,
    model: bytes,
    inputs: list[float],
    backend: str,
    warmup: int,
    iterations: int,
    profile_npu: bool = False,
) -> dict[str, Any]:
    wall_times: list[float] = []
    output: list[float] | None = None
    try:
        for _ in range(warmup):
            output = client.infer(
                model,
                inputs,
                accelerator=backend,
                profile=profile_npu and backend == "NPU",
            )
        for _ in range(iterations):
            started = time.perf_counter()
            output = client.infer(
                model,
                inputs,
                accelerator=backend,
                profile=profile_npu and backend == "NPU",
            )
            wall_times.append((time.perf_counter() - started) * 1000.0)
        probe = client.probe()
        last_execution = probe.get("last_execution")
        runtime_ms = (
            last_execution.get("inference_ms")
            if isinstance(last_execution, dict)
            else None
        )
        return {
            "status": "ok",
            "requested_accelerator": backend,
            "median_wall_ms": statistics.median(wall_times),
            "p95_wall_ms": percentile(wall_times, 0.95),
            "last_runtime_inference_ms": runtime_ms,
            "output_elements": len(output or []),
            "output": output,
            "last_execution": last_execution,
        }
    except (OSError, TimeoutError, ValueError, TypeError, struct.error, OverflowError, RuntimeError) as error:
        return {
            "status": "failed",
            "requested_accelerator": backend,
            "error": f"{type(error).__name__}: {error}",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="TFLite model (max 8 MiB)")
    parser.add_argument("--input-elements", required=True, type=int, help="flattened float32 input element count")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--input-min", type=float, default=-1.0)
    parser.add_argument("--input-max", type=float, default=1.0)
    parser.add_argument("--backends", default="NPU,GPU,CPU")
    parser.add_argument(
        "--profile-npu",
        action="store_true",
        help="Enable Qualcomm OPTRACE for NPU requests (adds profiling overhead).",
    )
    arguments = parser.parse_args()

    if not 1 <= arguments.input_elements <= 1_048_576:
        parser.error("--input-elements must be between 1 and 1048576")
    if not 1 <= arguments.iterations <= 100:
        parser.error("--iterations must be between 1 and 100")
    if not 0 <= arguments.warmup <= 30:
        parser.error("--warmup must be between 0 and 30")
    if not math.isfinite(arguments.input_min) or not math.isfinite(arguments.input_max):
        parser.error("input bounds must be finite")
    if arguments.input_min > arguments.input_max:
        parser.error("--input-min must not exceed --input-max")

    model = arguments.model.expanduser().read_bytes()
    if not 1 <= len(model) <= 8 * 1024 * 1024:
        parser.error("TFLite model must be between 1 byte and 8 MiB")

    generator = random.Random(arguments.seed)
    inputs = [
        generator.uniform(arguments.input_min, arguments.input_max)
        for _ in range(arguments.input_elements)
    ]
    backends = [value.strip().upper() for value in arguments.backends.split(",") if value.strip()]
    if not backends or any(value not in {"NPU", "GPU", "CPU"} for value in backends):
        parser.error("--backends may contain only NPU, GPU, and CPU")

    client = LiteRTNpuSidecarClient(timeout=120)
    capability = client.probe()
    results: dict[str, Any] = {}
    for backend in backends:
        if backend == "NPU" and not capability.get("npu_available", False):
            results[backend] = {
                "status": "skipped",
                "reason": capability.get("npu_error", "NPU runtime is not ready"),
            }
            continue
        if backend == "GPU" and not capability.get("gpu_plugin_packaged", False):
            results[backend] = {
                "status": "skipped",
                "reason": "LiteRT GPU plugin is not packaged in this APK",
            }
            continue
        results[backend] = run_backend(
            client,
            model,
            inputs,
            backend,
            arguments.warmup,
            arguments.iterations,
            profile_npu=arguments.profile_npu,
        )

    cpu = results.get("CPU")
    if isinstance(cpu, dict) and cpu.get("status") == "ok":
        cpu_output = cpu.get("output")
        for backend, result in results.items():
            if backend == "CPU" or not isinstance(result, dict) or result.get("status") != "ok":
                continue
            output = result.pop("output", None)
            if isinstance(cpu_output, list) and isinstance(output, list):
                result["comparison_vs_cpu"] = compare_outputs(cpu_output, output)

    for result in results.values():
        if isinstance(result, dict):
            result.pop("output", None)

    npu_result = results.get("NPU")
    npu_execution = npu_result.get("last_execution") if isinstance(npu_result, dict) else None
    npu_confirmed = (
        isinstance(npu_result, dict)
        and npu_result.get("status") == "ok"
        and isinstance(npu_execution, dict)
        and npu_execution.get("npu_execution_confirmed") is True
    )
    gpu_result = results.get("GPU")
    gpu_execution = gpu_result.get("last_execution") if isinstance(gpu_result, dict) else None
    gpu_confirmed = (
        isinstance(gpu_result, dict)
        and gpu_result.get("status") == "ok"
        and isinstance(gpu_execution, dict)
        and gpu_execution.get("gpu_execution_confirmed") is True
    )
    report = {
        "model": str(arguments.model),
        "model_bytes": len(model),
        "input_elements": arguments.input_elements,
        "warmup": arguments.warmup,
        "iterations": arguments.iterations,
        "capability_probe": capability,
        "results": results,
        "hardware_execution_fully_confirmed": npu_confirmed or gpu_confirmed,
        "npu_execution_fully_confirmed": npu_confirmed,
        "gpu_execution_fully_confirmed": gpu_confirmed,
        "npu_optrace_enabled": arguments.profile_npu,
        "note": "The NPU request passes only Accelerator.NPU to LiteRT; CPU/GPU are not in that compiled-model accelerator set. OPTRACE adds profiling overhead when enabled.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if any(
        isinstance(result, dict) and result.get("status") == "ok"
        for result in results.values()
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
