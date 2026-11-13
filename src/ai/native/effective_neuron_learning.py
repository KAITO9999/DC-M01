"""Quality-gated threshold calibration and structured topology ablation helpers."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

VARIANTS = ("dense", "effective_neuron", "moe", "moe_effective_neuron")


def calibrate_channel_thresholds(rows: Sequence[Mapping[str, Any]], *,
                                 max_quality_drop: float = 0.01,
                                 minimum_samples: int = 100) -> dict[str, Any]:
    """Choose the sparsest observed threshold per channel within a quality guard."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("calibration rows must be a non-empty sequence")
    if isinstance(max_quality_drop, bool) or not isinstance(max_quality_drop, (int, float)) or not math.isfinite(float(max_quality_drop)) or not 0 <= max_quality_drop <= 1:
        raise ValueError("max_quality_drop must be within [0, 1]")
    if isinstance(minimum_samples, bool) or not isinstance(minimum_samples, int) or minimum_samples < 1:
        raise ValueError("minimum_samples must be an integer >= 1")
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for index, row in enumerate(rows):
        fields = {"channel", "threshold", "quality", "active_density", "latency_ms", "sample_count"}
        if not isinstance(row, Mapping) or set(row) != fields:
            raise ValueError(f"calibration row {index} fields are invalid")
        channel = row["channel"]
        if not isinstance(channel, str) or not channel.strip():
            raise ValueError(f"calibration row {index} channel is invalid")
        normalized: dict[str, float] = {}
        for key in ("threshold", "quality", "active_density", "latency_ms"):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"calibration row {index} {key} must be finite")
            normalized[key] = float(value)
        if normalized["threshold"] < 0:
            raise ValueError(f"calibration row {index} threshold must be non-negative")
        if not 0 <= normalized["quality"] <= 1 or not 0 <= normalized["active_density"] <= 1 or normalized["latency_ms"] < 0:
            raise ValueError(f"calibration row {index} metrics are out of range")
        count = row["sample_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < minimum_samples:
            raise ValueError(f"calibration row {index} has insufficient samples")
        grouped[channel.strip()].append(normalized)
    selections = {}
    for channel, candidates in sorted(grouped.items()):
        baseline = max(candidates, key=lambda row: (row["quality"], -row["threshold"]))["quality"]
        eligible = [row for row in candidates if row["quality"] >= baseline - max_quality_drop]
        selected = min(eligible, key=lambda row: (row["active_density"], row["latency_ms"], -row["threshold"]))
        selections[channel] = {**selected, "baseline_quality": baseline,
                               "quality_drop": baseline - selected["quality"],
                               "candidate_count": len(candidates)}
    return {"status": "calibrated", "method": "minimum_active_density_with_quality_guard",
            "max_quality_drop": float(max_quality_drop), "minimum_samples": minimum_samples,
            "channels": selections}


class StructuredTopologyLearner:
    """Deterministic per-source top-K rewiring using measured importance scores."""

    @staticmethod
    def rewire(connections: Sequence[Mapping[str, Any]], growth_candidates: Sequence[Mapping[str, Any]],
               *, max_out_degree: int) -> dict[str, Any]:
        if isinstance(max_out_degree, bool) or not isinstance(max_out_degree, int) or max_out_degree < 1:
            raise ValueError("max_out_degree must be an integer >= 1")
        candidates: dict[int, dict[int, tuple[float, float]]] = defaultdict(dict)
        for source_rows, kind in ((connections, "existing"), (growth_candidates, "growth")):
            if not isinstance(source_rows, Sequence) or isinstance(source_rows, (str, bytes)):
                raise TypeError(f"{kind} rows must be a sequence")
            for index, row in enumerate(source_rows):
                fields = {"source", "target", "weight", "importance"}
                if not isinstance(row, Mapping) or set(row) != fields:
                    raise ValueError(f"{kind} row {index} fields are invalid")
                source, target = row["source"], row["target"]
                if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (source, target)):
                    raise ValueError(f"{kind} row {index} endpoints must be non-negative integers")
                weight, importance = row["weight"], row["importance"]
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (weight, importance)):
                    raise ValueError(f"{kind} row {index} weights/scores must be finite")
                previous = candidates[source].get(target)
                candidate = (float(importance), float(weight))
                if previous is not None and previous != candidate:
                    raise ValueError("duplicate edge candidates disagree")
                candidates[source][target] = candidate
        result = []
        pruned = grown = 0
        for source in sorted(candidates):
            ranked = sorted(candidates[source].items(), key=lambda item: (-item[1][0], item[0]))
            kept = ranked[:max_out_degree]
            pruned += max(0, len(ranked) - len(kept))
            existing_targets = {row["target"] for row in connections if row["source"] == source}
            grown += sum(target not in existing_targets for target, _ in kept)
            result.extend({"source": source, "target": target, "weight": values[1],
                           "importance": values[0]} for target, values in kept)
        return {"connections": result, "max_out_degree": max_out_degree,
                "pruned_edges": pruned, "grown_edges": grown,
                "edge_count": len(result), "structured_sparsity": "per_source_top_k"}


def compare_architecture_ablations(reports: Mapping[str, Mapping[str, Any]], *,
                                   quality_tolerance: float = 0.005) -> dict[str, Any]:
    """Compare four architecture variants only under identical data/seed/update budgets."""
    if isinstance(quality_tolerance, bool) or not isinstance(quality_tolerance, (int, float)) or not math.isfinite(float(quality_tolerance)) or not 0 <= quality_tolerance <= 1:
        raise ValueError("quality_tolerance must be within [0, 1]")
    if not isinstance(reports, Mapping) or set(reports) != set(VARIANTS):
        raise ValueError(f"reports must contain exactly {list(VARIANTS)}")
    normalized = {}
    lineage = None
    metric_fields = ("quality", "active_density", "edge_visits", "latency_p50_ms",
                     "latency_p95_ms", "cpu_ms", "memory_bytes", "energy_mj", "thermal_c")
    for variant in VARIANTS:
        row = reports[variant]
        required = {"dataset_fingerprint", "seed", "update_budget", *metric_fields}
        if not isinstance(row, Mapping) or set(row) != required:
            raise ValueError(f"{variant} report fields are invalid")
        identity = (row["dataset_fingerprint"], row["seed"], row["update_budget"])
        if lineage is None:
            lineage = identity
        elif identity != lineage:
            raise ValueError("ablation variants must share dataset, seed and update budget")
        if not isinstance(identity[0], str) or not identity[0]:
            raise ValueError("dataset_fingerprint must be non-empty")
        if isinstance(identity[1], bool) or not isinstance(identity[1], int) or isinstance(identity[2], bool) or not isinstance(identity[2], int) or identity[2] < 1:
            raise ValueError("seed and update_budget must be integers")
        metrics = {}
        for field in metric_fields:
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{variant} {field} must be finite and non-negative")
            metrics[field] = float(value)
        if metrics["quality"] > 1 or metrics["active_density"] > 1:
            raise ValueError(f"{variant} quality and active_density must be within [0, 1]")
        normalized[variant] = metrics
    best_quality = max(row["quality"] for row in normalized.values())
    quality_leaders = sorted(name for name, row in normalized.items()
                             if row["quality"] >= best_quality - quality_tolerance)
    fastest = min(normalized, key=lambda name: normalized[name]["latency_p95_ms"])
    lowest_energy = min(normalized, key=lambda name: normalized[name]["energy_mj"])
    return {"status": "compared", "lineage": {"dataset_fingerprint": lineage[0],
            "seed": lineage[1], "update_budget": lineage[2]},
            "metrics": normalized, "best_quality": best_quality,
            "quality_leaders_within_tolerance": quality_leaders,
            "fastest_p95_variant": fastest, "lowest_energy_variant": lowest_energy,
            "winner_declared": False,
            "note": "Quality, latency, resource and thermal metrics remain separate; one run does not establish a universal winner."}


__all__ = ["VARIANTS", "StructuredTopologyLearner", "calibrate_channel_thresholds", "compare_architecture_ablations"]
