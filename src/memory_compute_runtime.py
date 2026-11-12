"""User-facing runner and benchmark for the spatial memory-compute prototype."""
from __future__ import annotations

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.memory_compute import MemoryComputeSpace, MemoryRegionSpec
from src.runtime_backends import ROOT

LOG_PATH = ROOT / "logs" / "runtime_events.jsonl"
REPORT_PATH = ROOT / "build" / "memory_compute_benchmark.json"


def append_diagnostic_log(path: Path, operation: str, payload: dict[str, Any]) -> None:
    """Append full diagnostic details away from the user-facing result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": datetime.now(UTC).isoformat(),
             "event": f"memory_compute.{operation}", "result": payload}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def format_user_result(operation: str, result: dict[str, Any]) -> str:
    """Render compact Japanese output; never expose traces or raw internal payloads."""
    if operation == "status":
        return "メモリ計算: 利用可能\n方式: 有型メモリグラフ + 宣言的命令実行\n安全制御: 許可リスト / 命令上限 / 領域権限 / 失敗時ロールバック\nランタイム接続: DC_MEMORYの文脈評価・入力合成・回答コミットに統合済み\nモデル生成の命令デコード: 未接続（現在は信頼済みRuntime Planner）\n物理CiM: 未実装"
    if operation == "run":
        if result.get("status") == "refused":
            return "実行を見送りました\n理由: " + str(result.get("reason", "対応範囲外")) + "\nメモリ変更: 破棄済み"
        values = result.get("outputs", [])
        shown = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
        return f"実行完了\n結果: {shown}\n命令数: {result.get('instructions_executed', 0)}\nメモリ変更: {'確定' if result.get('committed') else '未確定'}"
    if operation == "benchmark":
        modes = result.get("modes", {})
        lines = ["メモリ計算ベンチマーク完了", f"試行数: {result.get('total_samples', 0)}"]
        labels = {"native_reference": "通常のPython処理", "memory_compute": "メモリ計算層"}
        for key in ("native_reference", "memory_compute"):
            row = modes.get(key, {})
            if row:
                lines.append(f"{labels.get(key, key)}: 正確性 {row.get('exact_accuracy', 0) * 100:.1f}% / 中央値 {row.get('median_latency_ms', 0):.4f} ms")
        lines.append("注: 小規模な合成タスクのCPU上ソフトウェア比較。LLM推論速度や物理CiM性能ではありません。")
        lines.append(f"詳細ログ: {result.get('report_path', 'build/memory_compute_benchmark.json')}")
        return "\n".join(lines)
    return "処理が完了しました。詳細は診断ログを参照してください。"


def _space() -> MemoryComputeSpace:
    space = MemoryComputeSpace([
        MemoryRegionSpec("input", "読み取り専用入力", 16, frozenset({"value", "reference"}), False),
        MemoryRegionSpec("work", "作業領域", 32),
        MemoryRegionSpec("output", "結果領域", 16),
    ], max_instructions=64, max_cells_total=64)
    return space


def run_program(program: Any) -> dict[str, Any]:
    """Run one JSON-compatible memory program against a fresh sandbox."""
    space = _space()
    space.seed_cell("input_a", "input", (0, 0, 0), 73)
    space.seed_cell("input_b", "input", (1, 0, 0), 73)
    space.seed_cell("origin", "work", (0, 0, 0), "origin")
    space.seed_cell("adjacent", "work", (1, 0, 0), "adjacent")
    space.seed_cell("result", "output", (0, 0, 0), None)
    # A trusted example relation is part of this demo sandbox input.
    space.seed_link("input_a", "output", "result")
    result = space.execute(program)
    result["snapshot"] = space.snapshot()
    return result


def _native_case(case: str) -> tuple[Any, Any]:
    if case == "copy":
        cells = {"input_a": 73, "result": None}
        cells["result"] = cells["input_a"]
        return cells["result"], 73
    if case == "link":
        cells = {"input_a": 73, "result": None}
        links = {("input_a", "output"): "result"}
        return cells[links[("input_a", "output")]], None
    if case == "neighbor":
        cells = {(0, 0, 0): "origin", (1, 0, 0): "adjacent"}
        return cells[(1, 0, 0)], "adjacent"
    if case == "compare":
        left, right = 73, 73
        return left == right, True
    raise ValueError(case)


def _memory_case(case: str) -> tuple[Any, Any]:
    s = _space()
    s.seed_cell("input_a", "input", (0, 0, 0), 73)
    s.seed_cell("input_b", "input", (1, 0, 0), 73)
    s.seed_cell("origin", "work", (0, 0, 0), "origin")
    s.seed_cell("adjacent", "work", (1, 0, 0), "adjacent")
    s.seed_cell("result", "output", (0, 0, 0), None)
    if case == "copy":
        out = s.execute([{"op": "copy", "source": "input_a", "target": "result"},
                         {"op": "read", "cell_id": "result", "as": "v"}, {"op": "emit", "register": "v"}])["outputs"][0]
        expected = 73
    elif case == "link":
        out = s.execute([{"op": "link", "source": "input_a", "relation": "output", "target": "result"},
                         {"op": "follow", "cell_id": "input_a", "relation": "output", "as": "ref"},
                         {"op": "read_ref", "ref": "ref", "as": "v"}, {"op": "emit", "register": "v"}])["outputs"][0]
        expected = None
    elif case == "neighbor":
        out = s.execute([{"op": "neighbor", "cell_id": "origin", "offset": [1, 0, 0], "as": "ref"},
                         {"op": "read_ref", "ref": "ref", "as": "v"}, {"op": "emit", "register": "v"}])["outputs"][0]
        expected = "adjacent"
    elif case == "compare":
        out = s.execute([{"op": "read", "cell_id": "input_a", "as": "a"},
                         {"op": "read", "cell_id": "input_b", "as": "b"},
                         {"op": "compare", "left": "a", "right": "b", "as": "same"},
                         {"op": "emit", "register": "same"}])["outputs"][0]
        expected = True
    else:
        raise ValueError(case)
    return out, expected


def run_benchmark(repeats: int = 20, *, write_report: bool = True) -> dict[str, Any]:
    repeats = max(1, min(int(repeats), 1000))
    cases = ("copy", "link", "neighbor", "compare")
    modes: dict[str, dict[str, Any]] = {}
    details = []
    for mode, function in (("native_reference", _native_case), ("memory_compute", _memory_case)):
        timings, correct = [], 0
        for repeat in range(repeats):
            for case in cases:
                start = time.perf_counter_ns()
                actual, expected = function(case)
                elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
                ok = actual == expected
                correct += int(ok)
                timings.append(elapsed_ms)
                details.append({"mode": mode, "case": case, "repeat": repeat,
                                "latency_ms": round(elapsed_ms, 6), "exact_match": ok})
        modes[mode] = {
            "sample_count": len(timings), "exact_accuracy": correct / len(timings),
            "median_latency_ms": round(statistics.median(timings), 6),
            "mean_latency_ms": round(statistics.mean(timings), 6),
            "p95_latency_ms": round(sorted(timings)[min(len(timings)-1, int(len(timings)*0.95))], 6),
        }
    native_ms = modes["native_reference"]["median_latency_ms"]
    memory_ms = modes["memory_compute"]["median_latency_ms"]
    result = {
        "schema_version": 1, "benchmark": "DC-M01 spatial memory operation microbenchmark",
        "environment": "current Termux Python process; CPU software execution",
        "repeats_per_case": repeats, "cases": list(cases), "total_samples": len(details),
        "modes": modes,
        "relative_latency_memory_vs_native": round(memory_ms / native_ms, 3) if native_ms else None,
        "interpretation": {
            "scope": "Four deterministic synthetic operations: scalar copy, semantic-link traversal, orthogonal-neighbor lookup, and equality comparison.",
            "limitations": "This compares Python reference operations with sandbox construction plus declarative memory interpreter. It does not compare LLM reasoning quality, full token generation, GPU/NPU throughput, or physical Compute-in-Memory hardware. Tiny timings are sensitive to OS scheduling and interpreter overhead.",
            "accuracy": "Exact-match against expected synthetic outputs; not a language-model benchmark.",
        },
        "trials": details,
    }
    if write_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        result["report_path"] = str(REPORT_PATH.relative_to(ROOT))
        REPORT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        append_diagnostic_log(LOG_PATH, "benchmark", result)
    return result


def command(action: str, args: list[str]) -> None:
    if action == "status":
        result = {"status": "available", "model_connected": False, "physical_cim": False,
                  "allowed_operations": ["allocate", "write", "link", "read", "follow", "read_ref", "neighbor", "copy", "compare", "emit", "refuse"],
                  "region_policy": "trusted host-defined", "execution": "transactional",
                  "supported_task_families": ["copy", "follow", "neighbor", "compare"],
                  "unsupported_task_policy": "refuse_without_mutation"}
        append_diagnostic_log(LOG_PATH, "status", result)
        print(format_user_result("status", result))
        return
    if action == "run":
        if not args:
            raise SystemExit("usage: memory-compute run JSON_PROGRAM")
        try:
            program = json.loads(" ".join(args))
            result = run_program(program)
        except Exception as exc:
            error = {"status": "rejected", "error_type": type(exc).__name__, "error": str(exc)}
            append_diagnostic_log(LOG_PATH, "run_rejected", error)
            print("実行を拒否しました\n理由: 入力形式または許可された操作の条件を満たしていません\n詳細: logs/runtime_events.jsonl")
            raise SystemExit(2) from exc
        append_diagnostic_log(LOG_PATH, "run", result)
        print(format_user_result("run", result))
        return
    if action == "solve":
        if not args:
            raise SystemExit("usage: memory-compute solve JSON_TASK")
        from src.memory_compute_agent import execute_proposal
        result = execute_proposal(" ".join(args))
        append_diagnostic_log(LOG_PATH, "solve", result)
        print(format_user_result("run", result))
        return
    if action == "benchmark":
        repeats = 20
        if args:
            try: repeats = int(args[0])
            except ValueError as exc: raise SystemExit("試行回数は整数で指定してください") from exc
        result = run_benchmark(repeats=repeats)
        print(format_user_result("benchmark", result))
        return
    raise SystemExit("usage: memory-compute status | run JSON_PROGRAM | solve JSON_TASK | benchmark [REPEATS]")
