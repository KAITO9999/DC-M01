from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.foundations.compute.effective_neuron_benchmark import (
    benchmark_effective_neurons,
)
from src.foundations.compute.effective_neuron_runtime import EffectiveNeuronRuntime


def build_workload(
    neurons: int,
    fanout: int,
    seed: int,
    threshold: float,
    dense_cutover: float,
) -> EffectiveNeuronRuntime:
    if neurons < 2 or fanout < 1 or fanout >= neurons:
        raise ValueError("neurons must be >= 2 and fanout must be within [1, neurons)")
    rng = np.random.default_rng(seed)
    sources = np.repeat(np.arange(neurons, dtype=np.int32), fanout)
    targets = rng.integers(0, neurons, size=sources.size, dtype=np.int32)
    weights = rng.uniform(0.45, 0.8, size=sources.size).astype(np.float32)
    connections = [
        (int(source), int(target), float(weight))
        for source, target, weight in zip(sources, targets, weights, strict=True)
    ]
    runtime = EffectiveNeuronRuntime(
        neurons,
        connections,
        activation_threshold=threshold,
        dense_cutover=dense_cutover,
    )
    return runtime


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark DC-M Effective Neuron CPU schedulers")
    parser.add_argument("--neurons", type=int, default=4096)
    parser.add_argument("--fanout", type=int, default=3)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--densities", default="0.001,0.01,0.1,0.4")
    parser.add_argument("--dense-cutovers", default="0.05,0.1,0.25,0.5")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("reports/effective_neuron_cpu_baseline_20261113.json"))
    args = parser.parse_args()

    densities = [float(value) for value in args.densities.split(",") if value.strip()]
    cutovers = [float(value) for value in args.dense_cutovers.split(",") if value.strip()]
    if not densities or any(not 0.0 < value <= 1.0 for value in densities):
        parser.error("--densities must be comma-separated values within (0, 1]")
    if not cutovers or any(not 0.0 <= value <= 1.0 for value in cutovers):
        parser.error("--dense-cutovers must be comma-separated values within [0, 1]")
    results = []
    for cutover in cutovers:
        runtime = build_workload(args.neurons, args.fanout, args.seed, args.threshold, cutover)
        for density in densities:
            input_count = max(1, min(args.neurons, round(args.neurons * density)))
            rng = np.random.default_rng(args.seed + input_count)
            ids = rng.choice(args.neurons, size=input_count, replace=False)
            inputs = {int(index): 0.95 for index in ids}
            result = benchmark_effective_neurons(
                runtime,
                inputs,
                max_steps=args.max_steps,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            result["workload"] = {
                "seed": args.seed,
                "fanout": args.fanout,
                "threshold": args.threshold,
                "requested_input_density": density,
                "dense_cutover": cutover,
            }
            results.append(result)

    report = {
        "schema_version": 1,
        "model": "DC-M Effective Neuron reference runtime",
        "device_scope": "host-process CPU memory only",
        "accelerators_tested": False,
        "workload_shape": {"neurons": args.neurons, "edges": int(args.neurons * args.fanout)},
        "dense_cutovers": cutovers,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "workload_shape": report["workload_shape"],
        "results": [{
            "input_density": row["input_density"],
            "dense_cutover": row["workload"]["dense_cutover"],
            "parity": row["parity"],
            "event_ms": row["results"]["event"]["wall_latency"]["median_ms"],
            "dense_ms": row["results"]["dense"]["wall_latency"]["median_ms"],
            "auto_ms": row["results"]["auto"]["wall_latency"]["median_ms"],
            "event_process_cpu_ms": row["results"]["event"]["process_cpu_time"]["median_ms"],
            "dense_process_cpu_ms": row["results"]["dense"]["process_cpu_time"]["median_ms"],
        } for row in results],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
