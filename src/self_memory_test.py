"""Run 5 smoke cases, adapt inference parallelism, then execute 1000 cases."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.ai.native.train_sft import read_jsonl
from src.foundations.memory.store import MemoryStore
from src.foundations.memory.workspace import (
    LayoutController,
    MemoryWorkspace,
    PromotionGate,
)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def load_model(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, checkpoint


def run_one(index: int, row: dict[str, str], model, tokenizer, layout_name: str = "default") -> dict[str, Any]:
    workspace = MemoryWorkspace(capacity=8, layout_name=layout_name)
    try:
        workspace.write("prompt", row["prompt"])
        prompt = workspace.read("prompt")
        if prompt is None:
            raise RuntimeError("prompt was lost during workspace placement")
        prediction = model.generate(prompt, tokenizer, max_new_tokens=8).strip()
        workspace.write("answer", prediction)
        answer = workspace.read("answer")
        expected = row["completion"].strip()
        result = {
            "index": index,
            "prompt": row["prompt"],
            "expected": expected,
            "predicted": answer,
            "exact_match": answer == expected,
            "layout": workspace.layout_name,
            "slot_order": workspace.slot_order,
            "reset_candidate": "remove_per_test_scratch_reset_after_isolation_tests",
            "error": None if answer == expected else "exact_match_mismatch",
            "exception": False,
        }
        workspace.reset_scratch()
        result["scratch_reset_verified"] = workspace.read("answer") is None
        return result
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        workspace.reset_scratch()
        return {
            "index": index,
            "prompt": row.get("prompt"),
            "expected": row.get("completion"),
            "predicted": None,
            "exact_match": False,
            "layout": workspace.layout_name,
            "slot_order": workspace.slot_order,
            "scratch_reset_verified": workspace.read("answer") is None,
            "error": f"{type(exc).__name__}: {exc}",
            "exception": True,
            "traceback": traceback.format_exc(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "dc_m01_tiny.pt"))
    args = parser.parse_args()
    if args.cases < 1 or args.max_workers < 1:
        parser.error("cases and max-workers must be positive")

    torch.set_num_threads(1)
    data_path = ROOT / "data" / "all_1_100.jsonl"
    if not data_path.exists():
        from src.numeric_data import write_numeric_dataset
        write_numeric_dataset(ROOT / "data/train.jsonl", ROOT / "data/valid.jsonl", data_path)
    rows = read_jsonl(data_path)
    if len(rows) < 5:
        raise RuntimeError("Need at least 5 examples for the behavior smoke test")

    model, tokenizer, checkpoint = load_model(Path(args.checkpoint))
    print(f"Checkpoint epoch={checkpoint.get('epoch')} | examples={len(rows)} | params={sum(p.numel() for p in model.parameters()):,}")

    # Stage 1: explicitly run and report five serial behavior tests before scaling up.
    smoke = []
    smoke_layouts = ["default", "answer_first", "context_first", "task_packed", "default"]
    for i, row in enumerate(rows[:5], 1):
        result = run_one(i, row, model, tokenizer, layout_name=smoke_layouts[i - 1])
        smoke.append(result)
        print(f"SMOKE {i}/5: layout={result['layout']} expected={result['expected']!r} predicted={result['predicted']!r} exact={result['exact_match']} reset={result['scratch_reset_verified']}")

    # Stage 2: measure actual inference throughput for safe candidate worker counts.
    # RAM headroom is best-effort on Android; cap workers conservatively because swap is busy.
    cpu_count = os.cpu_count() or 2
    max_workers = max(1, min(args.max_workers, cpu_count, 4))
    benchmark_rows = [rows[i % len(rows)] for i in range(20)]
    benchmark: list[dict[str, Any]] = []
    candidate_workers = sorted({1, min(2, max_workers), max_workers})
    for workers in candidate_workers:
        started = time.perf_counter()
        if workers == 1:
            measured = [run_one(i + 1, row, model, tokenizer) for i, row in enumerate(benchmark_rows)]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                measured = list(pool.map(lambda pair: run_one(pair[0] + 1, pair[1], model, tokenizer), enumerate(benchmark_rows)))
        elapsed = time.perf_counter() - started
        throughput = len(measured) / max(elapsed, 1e-9)
        failures = sum(not item["exact_match"] for item in measured)
        benchmark.append({"workers": workers, "elapsed_seconds": round(elapsed, 6), "cases_per_second": round(throughput, 3), "answer_failures": failures})
        print(f"BENCH workers={workers}: {throughput:.2f} cases/s, {elapsed:.3f}s, incorrect/exception={failures}")

    # Prefer measured throughput but reject a worker setting that generated exceptions.
    valid_bench = [item for item in benchmark if item["answer_failures"] == 0]
    chosen_workers = max(valid_bench or benchmark, key=lambda item: item["cases_per_second"])["workers"]
    print(f"ADAPTIVE PARALLELISM: cpu_count={cpu_count}, safety_cap=4, chosen_workers={chosen_workers} based on measured throughput")

    # Stage 3: exactly N independent test cases, balanced over the 1-100 set.
    test_rows = [rows[i % len(rows)] for i in range(args.cases)]
    random.Random(args.seed).shuffle(test_rows)
    started = time.perf_counter()
    if chosen_workers == 1:
        results = [run_one(i + 1, row, model, tokenizer) for i, row in enumerate(test_rows)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=chosen_workers) as pool:
            results = list(pool.map(lambda pair: run_one(pair[0] + 1, pair[1], model, tokenizer), enumerate(test_rows)))
    elapsed = time.perf_counter() - started

    gate = PromotionGate(required_consecutive=10)
    controller = LayoutController(MemoryStore(ROOT / "memory"))
    proposals = []
    for result in results:
        proposal = gate.observe(bool(result["exact_match"]), current_layout=result["layout"])
        if proposal:
            controller.record_candidate(proposal)
            proposals.append(proposal)
    audit_path = ROOT / "memory" / "self_memory_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        audit_state = MemoryStore(ROOT / "memory").load_snapshot("self_memory_audit")
    except FileNotFoundError:
        audit_state = {"schema_version": 1, "candidates": []}
    audit_state.update({
        "memory_reset_removal_candidate": True,
        "memory_reset_note": "Scratch memory is reset after every test; consider removing this reset only after isolation and recovery tests pass.",
        "last_test_run": {"requested_cases": args.cases, "chosen_workers": chosen_workers, "timestamp_note": "local test run", "candidate_count": len(audit_state.get("candidates", []))},
    })
    MemoryStore(ROOT / "memory").save_snapshot("self_memory_audit", audit_state)
    correct = sum(bool(result["exact_match"]) for result in results)
    exceptions = sum(bool(result.get("exception", False)) for result in results)
    wrong = len(results) - correct - exceptions
    result_path = ROOT / "logs" / "self_memory_1000_results.jsonl"
    error_path = ROOT / "logs" / "self_memory_1000_errors.jsonl"
    metrics_path = ROOT / "logs" / "self_memory_test_metrics.json"
    write_jsonl(result_path, results)
    write_jsonl(error_path, [r for r in results if not r["exact_match"]])
    metrics = {
        "requested_cases": args.cases,
        "completed_cases": len(results),
        "correct": correct,
        "wrong_answers": wrong,
        "exceptions": exceptions,
        "accuracy": correct / max(len(results), 1),
        "elapsed_seconds": round(elapsed, 4),
        "cases_per_second": round(len(results) / max(elapsed, 1e-9), 3),
        "benchmark": benchmark,
        "chosen_workers": chosen_workers,
        "cpu_count": cpu_count,
        "max_workers_safety_cap": 4,
        "consecutive_correct_at_end": gate.consecutive_correct,
        "max_consecutive_correct": gate.max_consecutive_correct,
        "layout_candidates_proposed": proposals,
        "candidate_gate": "10 consecutive exact numeric answers; proposals are not auto-applied",
        "memory_reset_each_test": True,
        "memory_reset_removal_candidate": True,
        "checkpoint_epoch": checkpoint.get("epoch"),
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== 1000-CASE RESULT ===")
    print(f"Completed: {len(results)}/{args.cases} | correct={correct} | wrong={wrong} | exceptions={exceptions}")
    print(f"Accuracy: {100*correct/max(len(results), 1):.2f}% | elapsed={elapsed:.3f}s | throughput={len(results)/max(elapsed, 1e-9):.2f} cases/s")
    print(f"Chosen parallel workers: {chosen_workers}")
    print(f"Maximum consecutive exact answers: {gate.max_consecutive_correct}/10 required")
    if proposals:
        print("SELF-MODIFICATION CANDIDATES:")
        for proposal in proposals:
            print(json.dumps(proposal, ensure_ascii=False))
    else:
        print("SELF-MODIFICATION CANDIDATES: none (10 consecutive exact answers not reached)")
    print("Memory reset: performed after every test; logged as a candidate for later removal.")
    print(f"Results: {result_path}")
    print(f"Errors/wrong answers: {error_path}")
    print(f"Metrics: {metrics_path}")
    return 0 if len(results) == args.cases and exceptions == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
