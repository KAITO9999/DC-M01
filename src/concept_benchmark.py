"""Benchmark direct CPU/GPU inference against explicit memory-reallocation/tool trials."""
from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from typing import Any

import torch

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.runtime_backends import ROOT, detect_backends
from src.self_reflection import (
    SelfReflectionController,
    resource_status,
    safe_calculate,
)

TASKS = ("12 + 7", "35 + 8", "9 + 16", "104 + 27", "6 * 7", "81 - 19", "144 / 12", "17 + 28")


def _summary(samples_ms: list[float], values: list[dict[str, Any]]) -> dict[str, Any]:
    end_to_end = [float(item["end_to_end_ms"]) for item in values]
    return {
        "runs": len(samples_ms),
        "median_inference_ms": round(statistics.median(samples_ms), 3) if samples_ms else None,
        "mean_inference_ms": round(statistics.mean(samples_ms), 3) if samples_ms else None,
        "min_inference_ms": round(min(samples_ms), 3) if samples_ms else None,
        "max_inference_ms": round(max(samples_ms), 3) if samples_ms else None,
        "median_end_to_end_ms": round(statistics.median(end_to_end), 3) if end_to_end else None,
        "mean_end_to_end_ms": round(statistics.mean(end_to_end), 3) if end_to_end else None,
        "direct_exact_accuracy": round(sum(item["direct_exact"] for item in values) / len(values), 4) if values else None,
        "tool_corrected_accuracy": round(sum(item["tool_corrected"] for item in values) / len(values), 4) if values and any(item["uses_tools"] for item in values) else None,
        "memory_readback_accuracy": round(sum(item["memory_readback"] for item in values) / len(values), 4) if values and any(item["uses_reallocation"] for item in values) else None,
        "average_retries": round(statistics.mean(item["attempts"] for item in values), 3) if values else None,
        "total_penalty": round(sum(item["penalty"] for item in values), 4),
    }


def run(repeats: int = 2, *, include_gpu: bool = True) -> dict[str, Any]:
    repeats = max(1, min(int(repeats), 8))
    checkpoint = torch.load(ROOT / "checkpoints" / "dc_m01_tiny.pt", map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    status = detect_backends(run_compute_probe=True)
    gpu_generate: Callable[[str], str] | None = None
    gpu_init_ms = None
    gpu_error = None
    prompt = "Solve the arithmetic expression and output only the result: 12 + 7 ="

    # Explicit GPU initialization/warmup happens before steady-state timings.
    if include_gpu and status.get("Vulkan_GPU") == "OK":
        try:
            from src.vulkan_gru_backend import generate as vulkan_generate
            started = time.perf_counter()
            _warm_answer, _ = vulkan_generate(prompt, max_new_tokens=8)
            gpu_init_ms = round((time.perf_counter() - started) * 1000.0, 3)
            gpu_generate = lambda text: vulkan_generate(text, max_new_tokens=8)[0]
            gpu_generate(prompt)  # warm steady-state path; excluded from samples
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            gpu_error = f"{type(exc).__name__}: {exc}"
            gpu_generate = None

    # Warm the CPU path too, so first-call setup does not bias steady-state comparisons.
    with torch.inference_mode():
        model.generate(prompt, tokenizer, max_new_tokens=8)

    mode_defs: dict[str, dict[str, Any]] = {
        "native_cpu": {"cpu": True, "gpu": False, "reallocate": False, "tools": False},
        "native_gpu": {"cpu": False, "gpu": True, "reallocate": False, "tools": False},
        "native_cpu_tool": {"cpu": True, "gpu": False, "reallocate": False, "tools": True},
        "native_gpu_tool": {"cpu": False, "gpu": True, "reallocate": False, "tools": True},
        "reallocated_cpu": {"cpu": True, "gpu": False, "reallocate": True, "tools": True},
        "reallocated_gpu": {"cpu": False, "gpu": True, "reallocate": True, "tools": True},
        "reallocated_cpu_gpu_mixed": {"cpu": True, "gpu": True, "reallocate": True, "tools": True},
    }
    if gpu_generate is None:
        for name in ("native_gpu", "native_gpu_tool", "reallocated_gpu", "reallocated_cpu_gpu_mixed"):
            mode_defs[name]["available"] = False
        for name in ("native_cpu", "native_cpu_tool", "reallocated_cpu"):
            mode_defs[name]["available"] = True
    else:
        for item in mode_defs.values():
            item["available"] = True

    results: dict[str, Any] = {}
    detailed_trials: list[dict[str, Any]] = []
    max_working_set_bytes = 0
    for mode, config in mode_defs.items():
        if not config.get("available", True):
            results[mode] = {"available": False, "reason": gpu_error or status.get("Vulkan_GPU", "unavailable")}
            continue
        samples: list[float] = []
        values: list[dict[str, Any]] = []
        for trial in range(repeats):
            for expression in TASKS:
                total_started = time.perf_counter()
                expected_value = safe_calculate(expression)
                expected = str(int(expected_value)) if isinstance(expected_value, float) and expected_value.is_integer() else str(expected_value)
                task_prompt = f"Solve the arithmetic expression and output only the result: {expression} ="
                agent = SelfReflectionController()
                memory_ok = True
                if config["reallocate"]:
                    agent.write_memory("task_expression", expression, region="working")
                    agent.write_memory("task_kind", "arithmetic_addition_or_operation", region="working")
                    move1 = agent.reallocate("task_expression", source="working", destination="priority")
                    move2 = agent.reallocate("task_kind", source="working", destination="priority")
                    memory_ok = bool(move1["readback_verified"] and move2["readback_verified"] and
                                      agent.read_memory("task_expression", region="priority") == expression and
                                      agent.read_memory("task_kind", region="priority") == "arithmetic_addition_or_operation")
                    # Keep the actual model prompt byte-for-byte equivalent to the
                    # native route; only the path used to obtain the expression differs.
                    task_prompt = f"Solve the arithmetic expression and output only the result: {agent.read_memory('task_expression', region='priority')} ="
                started = time.perf_counter()
                candidates: list[str] = []
                if config["cpu"]:
                    with torch.inference_mode():
                        candidates.append(model.generate(task_prompt, tokenizer, max_new_tokens=8).strip())
                if config["gpu"] and gpu_generate is not None:
                    candidates.append(gpu_generate(task_prompt).strip())
                direct_ms = (time.perf_counter() - started) * 1000.0
                # The model never receives the expected answer as a selection oracle.
                direct_exact = bool(candidates and candidates[0] == expected)
                mixed_agreement = len(set(candidates)) <= 1
                chosen = candidates[0] if candidates else ""
                tool_verified = False
                penalty = 0.0
                attempts = 1
                if config["tools"]:
                    # A candidate is checked against a separately evaluated arithmetic tool.
                    expression_for_tool = agent.read_memory("task_expression", region="priority") if config["reallocate"] else expression
                    reflection = agent.solve_numeric(expression_for_tool, model_answer=chosen)
                    tool_verified = reflection["concept_verified"] and reflection["answer"] == expected
                    penalty = float(reflection["penalty"])
                    attempts = len(reflection["attempts"])
                else:
                    # Evaluation-only exactness; no correction is fed back to the model.
                    tool_verified = chosen == expected
                import json as _json
                working_set_bytes = len(_json.dumps(agent.regions, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) if config["reallocate"] else 0
                max_working_set_bytes = max(max_working_set_bytes, working_set_bytes)
                end_to_end_ms = (time.perf_counter() - total_started) * 1000.0
                samples.append(direct_ms)
                item = {
                    "mode": mode, "trial": trial, "expression": expression,
                    "expected": expected, "candidates": candidates,
                    "direct_exact": direct_exact,
                    "tool_corrected": tool_verified if config["tools"] else False,
                    "uses_tools": bool(config["tools"]),
                    "uses_reallocation": bool(config["reallocate"]),
                    "mixed_candidate_agreement": mixed_agreement,
                    "memory_readback": memory_ok if config["reallocate"] else True,
                    "attempts": attempts, "penalty": penalty,
                    "inference_ms": round(direct_ms, 3),
                    "end_to_end_ms": round(end_to_end_ms, 3),
                    "working_set_used_bytes": working_set_bytes,
                }
                values.append(item)
                detailed_trials.append(item)
        results[mode] = {"available": True, **_summary(samples, values),
                         "memory_reallocation": bool(config["reallocate"]),
                         "uses_cpu": bool(config["cpu"]), "uses_gpu": bool(config["gpu"]),
                         "uses_calculator_verification": bool(config["tools"])}

    resources = resource_status(memory_used_bytes=max_working_set_bytes, memory_budget_bytes=65_536)
    result = {
        "schema_version": 1,
        "benchmark": "DC-M01 self-reflection / memory-reallocation arithmetic trial",
        "model": "tiny-char-gru",
        "gpu_initialized_before_steady_state": gpu_generate is not None,
        "gpu_initialization_ms_excluded_from_steady_state": gpu_init_ms,
        "gpu_error": gpu_error,
        "backend_status": status,
        "task_count": len(TASKS),
        "repeats_per_task": repeats,
        "mode_results": results,
        "resource_status": resources,
        "trials": detailed_trials,
        "interpretation": {
            "logical_reallocation": "Explicitly moves records between priority/working/archive application-level regions and verifies readback. It does not relocate OS physical RAM pages or PyTorch tensor allocations.",
            "direct_accuracy": "Exact-match accuracy of the TinyCharGRU candidate before tool correction.",
            "tool_corrected_accuracy": "Fraction of tool-enabled trials where the bounded calculator independently returned the exact answer; this is not evidence the neural model learned arithmetic.",
            "gpu_timing": "GPU path is initialized and warmed before steady-state samples. Initialization latency is reported separately.",
            "comparison": "Compare native_cpu_tool vs reallocated_cpu and native_gpu_tool vs reallocated_gpu to isolate logical-reallocation overhead under the same tool policy. The model prompt is kept identical across native/reallocated routes. Inference-only and end-to-end latency are reported separately. Mixed mode runs CPU then GPU candidates; the first candidate is retained unless a separate tool corrects it, so expected labels are never used to choose the best candidate.",
        },
    }
    output = ROOT / "build" / "self_reflection_benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    run(args.repeats, include_gpu=not args.cpu_only)
