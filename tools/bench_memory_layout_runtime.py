"""Repeatable parity/latency comparison for DC-M01's bounded symbolic memory runtime.

This is a symbolic graph microbenchmark only. It is not an LLM inference benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.memory_compute import MemoryComputeSpace, MemoryRegionSpec
from src.memory_layout_reasoner import MemoryLayoutReasoner


def _summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    if not ordered:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
    return {
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)],
    }


def _reference_bfs(facts: list[dict[str, str]], query: dict[str, str], budget: int) -> bool | None:
    """Independent bounded BFS oracle: True=path, False=complete no-path, None=unknown."""
    selected = facts[:budget]
    adjacency: dict[str, list[str]] = {}
    for fact in selected:
        if fact["relation"] == query["via_relation"]:
            adjacency.setdefault(fact["subject"], []).append(fact["object"])
    queue = deque([query["subject"]])
    visited = {query["subject"]}
    while queue:
        node = queue.popleft()
        if node == query["object"]:
            return True
        for target in adjacency.get(node, []):
            if target not in visited:
                visited.add(target)
                queue.append(target)
    return False if len(selected) == len(facts) else None


def _generic_interpreter_reason(
    facts: list[dict[str, str]], query: dict[str, str], *, layout: str, read_budget: int,
) -> dict[str, Any]:
    """Run the equivalent graph task through the declarative memory interpreter."""
    reasoner = MemoryLayoutReasoner()
    indices = reasoner._layout_indices(facts, query, layout)
    space = MemoryComputeSpace(
        [MemoryRegionSpec("facts", "fact triples", max_cells=max(1, len(facts)),
                          allowed_kinds=frozenset({"value"}))],
        max_instructions=8, max_cells_total=max(1, len(facts)),
    )
    for index, fact in enumerate(facts):
        space.seed_cell(f"fact_{index}", "facts", (index, 0, 0),
                        json.dumps(fact, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    placements = [{"cell_id": f"fact_{fact_index}", "position": [slot, 0, 0]}
                  for slot, fact_index in enumerate(indices)]
    space.execute([{"op": "repack_region", "region": "facts", "placements": placements, "as": "layout"}])
    searched = space.execute([
        {"op": "path_search", "region": "facts", "read_limit": read_budget,
         "subject": query["subject"], "relation": query["via_relation"],
         "target": query["object"], "as": "candidate"},
        {"op": "emit", "register": "candidate"},
    ])
    candidate = searched["outputs"][0]
    verified = space.execute([
        {"op": "verify_path", "region": "facts", "path_ids": candidate["path_ids"],
         "subject": query["subject"], "relation": query["via_relation"],
         "target": query["object"], "as": "proof"},
        {"op": "emit", "register": "proof"},
    ])["outputs"][0]
    complete = candidate["scan_complete"]
    state = "supported" if candidate["found"] and verified["valid"] else (
        "not_proven" if complete else "unknown")
    return {"state": state, "supported": True if state == "supported" else (
        False if state == "not_proven" else None), "facts_scanned": candidate["facts_scanned"],
        "proof": candidate["path_ids"] if verified["valid"] else [],
        "instructions_executed": 5}


def _synthetic_cases(case_count: int, fact_count: int) -> list[dict[str, Any]]:
    """Create deterministic labeled graphs, bounded by reasoner's 64-fact contract."""
    if not 0 <= case_count <= 10000:
        raise ValueError("synthetic case count must be in 0..10000")
    if not 4 <= fact_count <= MemoryLayoutReasoner.MAX_FACTS:
        raise ValueError(f"synthetic fact count must be in 4..{MemoryLayoutReasoner.MAX_FACTS}")
    rows = []
    for case_index in range(case_count):
        prefix = f"s{case_index}"
        path = [{"subject": f"{prefix}_n{step}", "relation": "link",
                 "object": f"{prefix}_n{step + 1}"} for step in range(3)]
        facts = list(path)
        distractor_index = 0
        while len(facts) < fact_count:
            facts.append({"subject": f"{prefix}_x{distractor_index}", "relation": "link",
                          "object": f"{prefix}_y{distractor_index}"})
            distractor_index += 1
        # Rotate input order deterministically so the cases are not identical permutations.
        shift = case_index % len(facts)
        facts = facts[shift:] + facts[:shift]
        query = {"subject": f"{prefix}_n0", "via_relation": "link",
                 "relation": "reaches", "object": f"{prefix}_n3"}
        rows.append({"facts": facts, "query": query, "expected_supported": True})
    return rows


def run(*, repeats: int = 100, warmup: int = 10, read_budget: int = 3,
        synthetic_cases: int = 0, synthetic_fact_count: int = 64) -> dict[str, Any]:
    fixture = ROOT / "tests/fixtures/memory_layout_benchmark_cases.json"
    fixture_cases = json.loads(fixture.read_text(encoding="utf-8"))
    cases = fixture_cases + _synthetic_cases(synthetic_cases, synthetic_fact_count)
    reasoner = MemoryLayoutReasoner()
    layouts = sorted(reasoner.LAYOUTS)
    reports: dict[str, dict[str, Any]] = {}
    for layout in layouts:
        samples: list[float] = []
        generic_samples: list[float] = []
        generic_parity = 0
        correct = 0
        parity = 0
        scanned = 0
        path_hops = 0
        for case in cases:
            facts, query = case["facts"], case["query"]
            indices = reasoner._layout_indices(facts, query, layout)
            placed = [facts[index] for index in indices]
            expected = _reference_bfs(placed, query, read_budget)
            for _ in range(warmup):
                reasoner.reason(facts, query, layout=layout, read_budget=read_budget)
            actual_result = None
            for _ in range(repeats):
                started = time.perf_counter_ns()
                actual_result = reasoner.reason(facts, query, layout=layout, read_budget=read_budget)
                samples.append((time.perf_counter_ns() - started) / 1_000_000)
            predicted = actual_result["supported"]
            # None is an explicit unknown, not false. Compare three-valued result to oracle.
            parity += int(predicted is expected)
            correct += int(predicted is case["expected_supported"])
            for _ in range(warmup):
                _generic_interpreter_reason(facts, query, layout=layout, read_budget=read_budget)
            for _ in range(repeats):
                started = time.perf_counter_ns()
                generic_result = _generic_interpreter_reason(
                    facts, query, layout=layout, read_budget=read_budget,
                )
                generic_samples.append((time.perf_counter_ns() - started) / 1_000_000)
            generic_parity += int(generic_result["supported"] is expected)
            scanned += actual_result["facts_scanned"]
            path_hops += len(actual_result["proof"])
        total = len(cases) * repeats
        reports[layout] = {
            "timing": _summary(samples),
            "samples": total,
            "oracle_parity": parity / len(cases),
            "labeled_accuracy": correct / len(cases),
            "mean_facts_scanned": scanned / total,
            "mean_verified_path_hops": path_hops / total,
            "generic_interpreter": {
                "timing": _summary(generic_samples),
                "samples": len(generic_samples),
                "oracle_parity": generic_parity / len(cases),
                "latency_ratio_specialized_over_generic_median": (
                    _summary(samples)["median_ms"] / _summary(generic_samples)["median_ms"]
                    if _summary(generic_samples)["median_ms"] else None
                ),
            },
        }
    return {
        "schema_version": 1,
        "benchmark": "bounded_symbolic_memory_layout",
        "fixture_cases": len(fixture_cases),
        "synthetic_cases": synthetic_cases,
        "synthetic_fact_count": synthetic_fact_count if synthetic_cases else None,
        "total_cases": len(cases),
        "repeats_per_case": repeats,
        "warmup_per_case": warmup,
        "read_budget": read_budget,
        "layouts": reports,
        "limitations": [
            "Small labeled symbolic graph fixture only; no language-model generation.",
            "Reference BFS is independently implemented but uses the same declared layout order and read budget.",
            "The generic-interpreter path is the actual declarative MemoryComputeSpace path with JSON triple cells, repack_region, path_search, and verify_path; setup/search/verification are included in its timing.",
            "Synthetic graphs are deterministic and bounded to the reasoner's current 64-fact input contract.",
            "Latency includes Python call, placement, search, proof verification, and report construction.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--read-budget", type=int, default=3)
    parser.add_argument("--synthetic-cases", type=int, default=0)
    parser.add_argument("--synthetic-fact-count", type=int, default=64)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.read_budget < 1 or args.synthetic_cases < 0:
        parser.error("repeats/read-budget must be positive; warmup must be non-negative")
    print(json.dumps(run(repeats=args.repeats, warmup=args.warmup, read_budget=args.read_budget,
                         synthetic_cases=args.synthetic_cases,
                         synthetic_fact_count=args.synthetic_fact_count),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
