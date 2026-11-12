"""Paired baseline versus DC-M logical-memory external-inference benchmark."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.ai.external.memory_runtime import SmolMemoryRuntime


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    return {
        "task_count": count,
        "exact_match": sum(row["correct"] for row in rows) / count if count else 0.0,
        "mean_latency_ms": sum(row["latency_ms"] for row in rows) / count if count else 0.0,
        "tasks": rows,
    }


def run_memory_comparison(
    tasks: list[dict[str, Any]], *, infer: Callable[..., dict[str, Any]],
    memory_root: str | Path, model_id: str = "smollm2-360m-instruct-iq4_nl",
    max_new_tokens: int = 128, threads: int = 4,
) -> dict[str, Any]:
    if not isinstance(tasks, list):
        raise TypeError("tasks must be a list")
    if not tasks:
        raise ValueError("tasks must be a non-empty list")
    validated: list[dict[str, Any]] = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise TypeError(f"task {index} must be an object")
        for field in ("prompt", "expected"):
            if field not in task:
                raise ValueError(f"task {index} requires {field}")
            if not isinstance(task[field], str):
                raise TypeError(f"task {index} {field} must be a string")
            if not task[field].strip():
                raise ValueError(f"task {index} {field} cannot be empty")
        observed = task.get("observed_state", {})
        if not isinstance(observed, dict):
            raise TypeError(f"task {index} observed_state must be an object")
        validated.append({
            "id": str(task.get("id", f"task-{index + 1}")),
            "prompt": task["prompt"].strip(),
            "expected": task["expected"].strip(),
            "observed_state": observed,
        })

    root = Path(memory_root)
    root.mkdir(parents=True, exist_ok=True)
    assisted = SmolMemoryRuntime(
        infer=infer, memory_root=root / "assisted", model_id=model_id,
        backend="cpu", max_new_tokens=max_new_tokens, threads=threads,
    )
    baseline_rows: list[dict[str, Any]] = []
    assisted_rows: list[dict[str, Any]] = []
    for task in validated:
        start = time.perf_counter()
        baseline_generation = infer(task["prompt"], backend="cpu", max_new_tokens=max_new_tokens, threads=threads)
        baseline_ms = (time.perf_counter() - start) * 1000
        baseline_text = baseline_generation.get("text")
        if not isinstance(baseline_text, str) or not baseline_text.strip():
            raise RuntimeError(f"baseline inference returned empty text for {task['id']}")
        baseline_rows.append({
            "id": task["id"], "correct": _normalize(baseline_text) == _normalize(task["expected"]),
            "latency_ms": baseline_ms, "answer": baseline_text.strip(),
            "execution_verified": baseline_generation.get("execution_verified"),
        })

        start = time.perf_counter()
        assisted_report = assisted.respond(task["prompt"], observed_state=task["observed_state"])
        assisted_ms = (time.perf_counter() - start) * 1000
        assisted_text = assisted_report["answer"]
        assisted_rows.append({
            "id": task["id"], "correct": _normalize(assisted_text) == _normalize(task["expected"]),
            "latency_ms": assisted_ms, "answer": assisted_text,
            "selected_memory_count": assisted_report["selected_memory_count"],
            "execution_verified": assisted_report["generation"].get("execution_verified"),
        })

    task_fingerprint = hashlib.sha256(json.dumps(
        [{"id": row["id"], "prompt": row["prompt"], "expected": row["expected"]} for row in validated],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return {
        "schema_version": 1,
        "model_id": model_id,
        "task_set_sha256": task_fingerprint,
        "evidence_tier": "logical_memory_bridge",
        "claim_boundary": "This measures DC-M logical-memory context/state continuity around external inference; it does not import llama.cpp private KV cache, activations, or physical memory pages.",
        "baseline": _metrics(baseline_rows),
        "memory_assisted": _metrics(assisted_rows),
        "delta": {
            "exact_match": _metrics(assisted_rows)["exact_match"] - _metrics(baseline_rows)["exact_match"],
            "mean_latency_ms": _metrics(assisted_rows)["mean_latency_ms"] - _metrics(baseline_rows)["mean_latency_ms"],
        },
    }
