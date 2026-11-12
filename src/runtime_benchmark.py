"""Compare CPU inference, Vulkan inference, and logical workspace overhead."""
from __future__ import annotations

import json
import statistics
import time

import torch

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.foundations.memory.workspace import MemoryWorkspace
from src.runtime_backends import ROOT, detect_backends


def _timed(callable_, repeats: int) -> dict:
    samples = []
    answer = ""
    for _ in range(repeats):
        started = time.perf_counter()
        answer = callable_()
        samples.append(time.perf_counter() - started)
    median = statistics.median(samples)
    return {
        "runs": repeats,
        "median_ms": round(median * 1000, 3),
        "mean_ms": round(statistics.mean(samples) * 1000, 3),
        "throughput_per_second": round(1 / median, 3) if median else None,
        "last_answer": answer,
    }


def run(repeats: int = 20) -> dict:
    checkpoint = torch.load(ROOT / "checkpoints" / "dc_m01_tiny.pt", map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    prompt = "数値 7 に対して応答せよ。"

    with torch.inference_mode():
        cpu = _timed(lambda: model.generate(prompt, tokenizer, max_new_tokens=8), repeats)
        cached_state = _timed(lambda: model.generate_cached(prompt, tokenizer, max_new_tokens=8), repeats)
    cached_state["matches_full_prefix_cpu"] = cached_state["last_answer"] == cpu["last_answer"]
    cached_state["speedup_vs_full_prefix_cpu"] = round(cpu["median_ms"] / cached_state["median_ms"], 3) if cached_state["median_ms"] else None
    cached_state["scope"] = "incremental GRU hidden-state reuse; not physical RAM relocation"

    layouts = {}
    for layout in ("default", "answer_first", "context_first", "task_packed"):
        workspace = MemoryWorkspace(layout_name=layout)
        def memory_cycle(workspace=workspace, layout=layout):
            workspace.reset_scratch()
            workspace.write("prompt", prompt)
            workspace.write("context", {"layout": layout})
            answer = model.generate(workspace.read("prompt"), tokenizer, max_new_tokens=8)
            workspace.write("answer", answer)
            result = workspace.read("answer")
            workspace.reset_scratch()
            return result
        with torch.inference_mode():
            layouts[layout] = _timed(memory_cycle, repeats)
        layouts[layout]["scope"] = "logical workspace bookkeeping + same CPU model; not physical RAM/tensor relocation"

    baseline_ms = layouts["default"]["median_ms"]
    best_layout = min(layouts, key=lambda key: layouts[key]["median_ms"])
    layout_summary = {
        "baseline_layout": "default",
        "best_observed_layout": best_layout,
        "observed_speedup_vs_default": round(baseline_ms / layouts[best_layout]["median_ms"], 3) if layouts[best_layout]["median_ms"] else None,
        "interpretation": "Exploratory only: layouts do not relocate physical RAM or PyTorch tensors, and small differences may be timing noise.",
    }

    status = detect_backends(run_compute_probe=True)
    gpu = None
    gpu_error = None
    if status["Vulkan_GPU"] == "OK":
        try:
            from src.vulkan_gru_backend import generate as vulkan_generate
            gpu = _timed(lambda: vulkan_generate(prompt, max_new_tokens=8)[0], repeats)
            gpu["device"] = status["DC-M_backend"].split(";")[0]
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            gpu_error = f"{type(exc).__name__}: {exc}"
    if gpu is not None:
        gpu["matches_cpu"] = gpu["last_answer"] == cpu["last_answer"]
        gpu["speedup_vs_cpu"] = round(cpu["median_ms"] / gpu["median_ms"], 3) if gpu["median_ms"] else None

    result = {
        "schema_version": 1,
        "benchmark": "DC-M01 memory-first backend comparison",
        "model": "tiny-char-gru",
        "prompt": prompt,
        "repeats": repeats,
        "backend_status": status,
        "cpu_inference": cpu,
        "cached_state_cpu_inference": cached_state,
        "vulkan_inference": gpu,
        "vulkan_error": gpu_error,
        "logical_memory_layouts": layouts,
        "logical_memory_layout_summary": layout_summary,
        "interpretation": {
            "memory_layout": "Current layouts reorder logical workspace slots only; they do not move OS RAM pages or PyTorch tensors.",
            "state_reuse": "cached_state_cpu_inference retains GRU hidden state and avoids recomputing the entire prefix at every token; this is an inference algorithm optimization, not physical RAM relocation.",
            "comparison_rule": "Compare CPU and Vulkan only when the GPU backend is detected as OK and answers match. Logical-layout timings include bookkeeping and CPU inference, so they are not a pure model-layout speedup.",
        },
    }
    output = ROOT / "build" / "backend_benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    run(max(3, min(args.repeats, 100)))
