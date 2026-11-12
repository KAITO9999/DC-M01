"""Layout-sensitive symbolic inference over a bounded in-memory fact graph.

A specialized typed-memory runtime owns fact storage and ordered access. Layout
profiles change ordered visibility under a fixed read budget. The host still runs
Python control flow on the CPU; this is not physical PIM or a general LLM port.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class _FactCell:
    """Compact runtime cell: a fact is kept as a typed in-memory record."""

    cell_id: str
    position: tuple[int, int, int]
    value: dict[str, str]


class _FactMemory:
    """Specialized bounded fact memory for layout-sensitive proof search.

    It preserves the generic memory interpreter's observable contract for this
    task family while avoiding per-call JSON encode/decode, snapshots, and
    generic transactional deep copies. The cells remain authoritative; layout
    changes their ordered visibility under the fixed read budget.
    """

    def __init__(self, facts: list[dict[str, str]]) -> None:
        self.cells = {
            f"fact_{index}": _FactCell(f"fact_{index}", (index, 0, 0), dict(fact))
            for index, fact in enumerate(facts)
        }

    def repack(self, layout_indices: list[int]) -> tuple[int, dict[str, Any]]:
        old_positions = {cell_id: cell.position for cell_id, cell in self.cells.items()}
        for slot, fact_index in enumerate(layout_indices):
            self.cells[f"fact_{fact_index}"].position = (slot, 0, 0)
        moved = sum(old_positions[cell_id] != cell.position for cell_id, cell in self.cells.items())
        return moved, {
            "index": 0, "op": "repack_region", "status": "ok",
            "moved_count": moved, "cell_count": len(self.cells), "owner": "memory_runtime",
        }

    def search(
        self, query: dict[str, str], read_limit: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        ordered = sorted(self.cells.values(), key=lambda cell: (cell.position, cell.cell_id))
        selected = ordered[:read_limit]
        adjacency: dict[str, list[tuple[str, str]]] = {}
        for cell in selected:
            fact = cell.value
            if fact["relation"] == query["via_relation"]:
                adjacency.setdefault(fact["subject"], []).append((cell.cell_id, fact["object"]))

        queue = deque([(query["subject"], [])])
        visited = {query["subject"]}
        path_ids: list[str] = []
        found = query["subject"] == query["object"]
        if not found:
            while queue:
                node, path = queue.popleft()
                if node == query["object"] and path:
                    path_ids, found = path, True
                    break
                for cell_id, next_node in adjacency.get(node, []):
                    if next_node not in visited:
                        visited.add(next_node)
                        queue.append((next_node, path + [cell_id]))
        candidate = {
            "found": found, "path_ids": path_ids,
            "scanned_cell_ids": [cell.cell_id for cell in selected],
            "facts_scanned": len(selected), "scan_complete": len(selected) == len(ordered),
        }
        trace = {
            "index": 1, "op": "path_search", "status": "ok",
            "facts_scanned": len(selected), "path_hops": len(path_ids), "owner": "memory_runtime",
        }
        return candidate, [trace]

    def verify(self, path_ids: list[str], query: dict[str, str]) -> dict[str, Any]:
        cursor = query["subject"]
        valid = cursor == query["object"] and not path_ids
        if path_ids:
            valid = len(set(path_ids)) == len(path_ids)
            for cell_id in path_ids:
                cell = self.cells.get(cell_id)
                if cell is None:
                    valid = False
                    break
                fact = cell.value
                if fact["subject"] != cursor or fact["relation"] != query["via_relation"]:
                    valid = False
                    break
                cursor = fact["object"]
            valid = valid and cursor == query["object"]
        verified_ids = list(path_ids) if valid else []
        return {
            "valid": valid, "path_ids": verified_ids,
            "trace": {
                "index": 2, "op": "verify_path", "status": "ok",
                "valid": valid, "verified_hops": len(verified_ids), "owner": "memory_runtime",
            },
        }

    def read(self, cell_ids: list[str]) -> list[dict[str, str]]:
        return [dict(self.cells[cell_id].value) for cell_id in cell_ids]


class MemoryLayoutReasoner:
    LAYOUTS = frozenset({
        "input_order", "reverse_order", "source_chain", "target_chain",
        "relation_grouped", "high_degree_first", "rare_relation_first",
        "bidirectional_chain", "conflict_adjacent",
    })
    CORE_LAYOUTS = ("input_order", "source_chain", "target_chain")
    OPTIONAL_LAYOUTS = (
        "relation_grouped", "high_degree_first", "rare_relation_first",
        "bidirectional_chain", "conflict_adjacent",
    )
    MAX_FACTS = 64
    MAX_LABEL_LENGTH = 128

    @classmethod
    def _label(cls, value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > cls.MAX_LABEL_LENGTH:
            raise ValueError(f"{name} must be a non-empty string up to {cls.MAX_LABEL_LENGTH} characters")
        return value.strip()

    @classmethod
    def _validate_facts(cls, facts: Any) -> list[dict[str, str]]:
        if not isinstance(facts, list) or len(facts) > cls.MAX_FACTS:
            raise ValueError(f"facts must be a list of at most {cls.MAX_FACTS} triples")
        normalized = []
        for index, row in enumerate(facts):
            if not isinstance(row, dict) or set(row) != {"subject", "relation", "object"}:
                raise ValueError(f"fact {index} must contain subject, relation, and object")
            normalized.append({
                "subject": cls._label(row["subject"], f"fact {index} subject"),
                "relation": cls._label(row["relation"], f"fact {index} relation"),
                "object": cls._label(row["object"], f"fact {index} object"),
            })
        return normalized

    @classmethod
    def _validate_query(cls, query: Any) -> dict[str, str]:
        required = {"subject", "via_relation", "relation", "object"}
        if not isinstance(query, dict) or set(query) != required:
            raise ValueError("query must contain subject, via_relation, relation, and object")
        return {key: cls._label(query[key], f"query {key}") for key in required}

    @classmethod
    def recommend_layouts(cls, facts: Any, query: Any) -> dict[str, Any]:
        """Return a deterministic, feature-ranked pool of up to nine layouts.

        The three core strategies stay first. The optional strategies are
        ranked from the current fact graph so normal runs can use only a
        small prefix while failure analysis can inspect the full pool.
        """
        normalized_facts = cls._validate_facts(facts)
        normalized_query = cls._validate_query(query)
        relation_counts: dict[str, int] = {}
        degrees: dict[str, int] = {}
        outgoing: dict[str, list[str]] = {}
        incoming: dict[str, list[str]] = {}
        subject_relation_objects: dict[tuple[str, str], set[str]] = {}
        object_relation_subjects: dict[tuple[str, str], set[str]] = {}

        for fact in normalized_facts:
            relation = fact["relation"]
            relation_counts[relation] = relation_counts.get(relation, 0) + 1
            for node in (fact["subject"], fact["object"]):
                degrees[node] = degrees.get(node, 0) + 1
            outgoing.setdefault(fact["subject"], []).append(fact["object"])
            incoming.setdefault(fact["object"], []).append(fact["subject"])
            subject_relation_objects.setdefault((fact["subject"], relation), set()).add(fact["object"])
            object_relation_subjects.setdefault((fact["object"], relation), set()).add(fact["subject"])

        count = max(1, len(normalized_facts))
        query_relation_count = relation_counts.get(normalized_query["via_relation"], 0)
        degree_total = max(1, sum(degrees.values()))
        degree_concentration = max(degrees.values(), default=0) / degree_total
        conflict_groups = sum(
            len(values) > 1 for values in subject_relation_objects.values()
        ) + sum(len(values) > 1 for values in object_relation_subjects.values())
        source_reachable = bool(outgoing.get(normalized_query["subject"]))
        target_reachable = bool(incoming.get(normalized_query["object"]))
        features = {
            "fact_count": len(normalized_facts),
            "relation_type_count": len(relation_counts),
            "query_relation_ratio": query_relation_count / count,
            "degree_concentration": round(degree_concentration, 4),
            "source_has_outgoing_edge": source_reachable,
            "target_has_incoming_edge": target_reachable,
            "conflict_group_count": conflict_groups,
        }

        # The scores are deterministic prioritization signals, not learned
        # probabilities. A fixed tie-break keeps runs reproducible.
        scores = {
            "relation_grouped": min(1.0, max(0.0, 1.0 - query_relation_count / count)),
            "high_degree_first": degree_concentration,
            "rare_relation_first": len(relation_counts) / count,
            "bidirectional_chain": (float(source_reachable) + float(target_reachable)) / 2.0,
            "conflict_adjacent": min(1.0, conflict_groups / 3.0),
        }
        reasons = {
            "relation_grouped": "query relation is mixed with other relation types",
            "high_degree_first": "fact graph has concentrated high-degree nodes",
            "rare_relation_first": "fact graph contains multiple relation frequencies",
            "bidirectional_chain": "both query endpoints have adjacent facts",
            "conflict_adjacent": "competing subject/relation or object/relation groups exist",
        }
        ranked_optional = sorted(
            cls.OPTIONAL_LAYOUTS,
            key=lambda name: (-scores[name], cls.OPTIONAL_LAYOUTS.index(name)),
        )
        ranking = [
            {"layout": name, "score": round(scores[name], 4), "reason": reasons[name]}
            for name in ranked_optional
        ] + [
            {"layout": "reverse_order", "score": 0.0, "reason": "stable counter-order baseline"}
        ]
        layouts = list(cls.CORE_LAYOUTS) + [item["layout"] for item in ranking]
        return {"layouts": layouts, "features": features, "ranking": ranking}

    @staticmethod
    def _layout_indices(
        facts: list[dict[str, str]],
        query: dict[str, str],
        layout: str,
    ) -> list[int]:
        entries = list(enumerate(facts))
        if layout == "input_order":
            return [index for index, _ in entries]
        if layout == "reverse_order":
            return [index for index, _ in reversed(entries)]
        if layout == "source_chain":
            ordered: list[int] = []
            remaining = list(entries)
            frontier = query["subject"]
            visited = set()
            while frontier not in visited:
                visited.add(frontier)
                match = next(
                    ((index, fact) for index, fact in remaining
                     if fact["subject"] == frontier and fact["relation"] == query["via_relation"]),
                    None,
                )
                if match is None:
                    break
                index, fact = match
                ordered.append(index)
                remaining = [(i, row) for i, row in remaining if i != index]
                frontier = fact["object"]
                if frontier == query["object"]:
                    break
            return ordered + [index for index, _ in remaining]
        if layout == "target_chain":
            reversed_chain: list[int] = []
            remaining = list(entries)
            frontier = query["object"]
            visited = set()
            while frontier not in visited:
                visited.add(frontier)
                match = next(
                    ((index, fact) for index, fact in remaining
                     if fact["object"] == frontier and fact["relation"] == query["via_relation"]),
                    None,
                )
                if match is None:
                    break
                index, fact = match
                reversed_chain.append(index)
                remaining = [(i, row) for i, row in remaining if i != index]
                frontier = fact["subject"]
                if frontier == query["subject"]:
                    break
            return list(reversed(reversed_chain)) + [index for index, _ in remaining]
        if layout == "relation_grouped":
            return [
                index for index, _ in sorted(
                    entries,
                    key=lambda pair: (pair[1]["relation"] != query["via_relation"], pair[0]),
                )
            ]
        if layout == "high_degree_first":
            degrees: dict[str, int] = {}
            for fact in facts:
                degrees[fact["subject"]] = degrees.get(fact["subject"], 0) + 1
                degrees[fact["object"]] = degrees.get(fact["object"], 0) + 1
            return [
                index for index, _ in sorted(
                    entries,
                    key=lambda pair: (
                        -(degrees.get(pair[1]["subject"], 0) + degrees.get(pair[1]["object"], 0)),
                        pair[0],
                    ),
                )
            ]
        if layout == "rare_relation_first":
            relation_counts: dict[str, int] = {}
            for fact in facts:
                relation_counts[fact["relation"]] = relation_counts.get(fact["relation"], 0) + 1
            return [
                index for index, _ in sorted(
                    entries,
                    key=lambda pair: (relation_counts[pair[1]["relation"]], pair[0]),
                )
            ]
        if layout == "bidirectional_chain":
            remaining = dict(entries)
            ordered: list[int] = []
            source_frontier = query["subject"]
            target_frontier = query["object"]
            visited_source: set[str] = set()
            visited_target: set[str] = set()
            while source_frontier not in visited_source or target_frontier not in visited_target:
                progressed = False
                if source_frontier not in visited_source:
                    visited_source.add(source_frontier)
                    forward = next(
                        ((index, fact) for index, fact in remaining.items()
                         if fact["subject"] == source_frontier
                         and fact["relation"] == query["via_relation"]),
                        None,
                    )
                    if forward is not None:
                        index, fact = forward
                        ordered.append(index)
                        del remaining[index]
                        source_frontier = fact["object"]
                        progressed = True
                if target_frontier not in visited_target:
                    visited_target.add(target_frontier)
                    backward = next(
                        ((index, fact) for index, fact in remaining.items()
                         if fact["object"] == target_frontier
                         and fact["relation"] == query["via_relation"]),
                        None,
                    )
                    if backward is not None:
                        index, fact = backward
                        ordered.append(index)
                        del remaining[index]
                        target_frontier = fact["subject"]
                        progressed = True
                if not progressed:
                    break
                if source_frontier == target_frontier:
                    break
            return ordered + list(remaining)
        if layout == "conflict_adjacent":
            subject_groups: dict[tuple[str, str], set[str]] = {}
            object_groups: dict[tuple[str, str], set[str]] = {}
            for fact in facts:
                subject_groups.setdefault((fact["subject"], fact["relation"]), set()).add(fact["object"])
                object_groups.setdefault((fact["object"], fact["relation"]), set()).add(fact["subject"])
            subject_conflicts = {
                key for key, values in subject_groups.items() if len(values) > 1
            }
            object_conflicts = {
                key for key, values in object_groups.items() if len(values) > 1
            }
            return [
                index for index, _ in sorted(
                    entries,
                    key=lambda pair: (
                        0 if (pair[1]["subject"], pair[1]["relation"]) in subject_conflicts
                        or (pair[1]["object"], pair[1]["relation"]) in object_conflicts else 1,
                        pair[1]["subject"],
                        pair[1]["relation"],
                        pair[0],
                    ),
                )
            ]
        raise ValueError(f"unsupported layout: {layout}")

    @staticmethod
    def _scan(
        facts: list[dict[str, str]],
        layout_indices: list[int],
        query: dict[str, str],
        read_budget: int,
    ) -> tuple[_FactMemory, dict[str, Any], dict[str, Any]]:
        memory = _FactMemory(facts)
        moved_count, layout_trace = memory.repack(layout_indices)
        candidate, search_trace = memory.search(query, min(read_budget, len(facts)))
        selected_facts = memory.read(candidate["scanned_cell_ids"])
        return memory, candidate, {
            "selected_facts": selected_facts,
            "moved_count": moved_count,
            "memory_operations": 2,
            "interpreter_trace": [layout_trace, *search_trace],
        }

    def reason(
        self,
        facts: Any,
        query: Any,
        *,
        layout: str = "input_order",
        read_budget: int = 16,
    ) -> dict[str, Any]:
        if layout not in self.LAYOUTS:
            raise ValueError(f"layout must be one of {sorted(self.LAYOUTS)}")
        if isinstance(read_budget, bool) or not isinstance(read_budget, int) or not 1 <= read_budget <= self.MAX_FACTS:
            raise ValueError(f"read_budget must be an integer from 1 through {self.MAX_FACTS}")
        normalized_facts = self._validate_facts(facts)
        normalized_query = self._validate_query(query)
        started = time.perf_counter()

        trace = [{"phase": "ingest", "fact_count": len(normalized_facts), "owner": "memory_graph"}]
        layout_started = time.perf_counter()
        layout_indices = self._layout_indices(normalized_facts, normalized_query, layout)
        layout_elapsed_ms = (time.perf_counter() - layout_started) * 1000.0
        trace.append({
            "phase": "layout",
            "layout": layout,
            "slot_count": len(layout_indices),
            "changed_order": layout_indices != list(range(len(normalized_facts))),
            "owner": "memory_runtime",
        })

        memory_search_started = time.perf_counter()
        space, candidate, scan_info = self._scan(
            normalized_facts, layout_indices, normalized_query, read_budget
        )
        memory_search_elapsed_ms = (time.perf_counter() - memory_search_started) * 1000.0
        trace[1]["moved_cells"] = scan_info["moved_count"]
        scan_complete = bool(candidate["scan_complete"])
        trace.append({
            "phase": "scan",
            "facts_scanned": candidate["facts_scanned"],
            "read_budget": read_budget,
            "scan_complete": scan_complete,
            "owner": "memory_runtime",
        })
        trace.append({
            "phase": "associate",
            "candidate_found": bool(candidate["found"]),
            "candidate_path_length": len(candidate["path_ids"]),
            "owner": "memory_runtime",
        })

        verification_started = time.perf_counter()
        proof_report = space.verify(candidate["path_ids"], normalized_query)
        verification_elapsed_ms = (time.perf_counter() - verification_started) * 1000.0
        proof_valid = bool(proof_report["valid"])
        verified_ids = proof_report["path_ids"] if proof_valid else []
        verified_path = space.read(verified_ids)
        trace.append({
            "phase": "verify",
            "proof_valid": proof_valid,
            "verified_hops": len(verified_path),
            "owner": "memory_runtime",
        })

        if proof_valid:
            state: str = "supported"
            supported: bool | None = True
        elif scan_complete:
            state = "not_proven"
            supported = False
        else:
            state = "unknown"
            supported = None
        trace.append({
            "phase": "conclude",
            "state": state,
            "derived_relation": normalized_query["relation"],
            "owner": "stage_gate",
        })
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return {
            "state": state,
            "supported": supported,
            "query": normalized_query,
            "layout": layout,
            "read_budget": read_budget,
            "fact_count": len(normalized_facts),
            "facts_scanned": candidate["facts_scanned"],
            "scan_complete": scan_complete,
            "layout_moved_cells": scan_info["moved_count"],
            "selected_facts": scan_info["selected_facts"],
            "proof": [f"{row['subject']} → {row['object']}" for row in verified_path],
            "proof_facts": verified_path,
            "trace": trace,
            "interpreter_trace": scan_info["interpreter_trace"] + [proof_report["trace"]],
            "memory_operations": scan_info["memory_operations"] + 1,
            "latency_ms": round(elapsed_ms, 4),
            "phase_latency_ms": {
                "layout_selection": round(layout_elapsed_ms, 4),
                "memory_setup_and_bounded_search": round(memory_search_elapsed_ms, 4),
                "independent_proof_verification": round(verification_elapsed_ms, 4),
                "reported_total": round(elapsed_ms, 4),
            },
            "memory_backend": "specialized_logical_memory_runtime",
            "numeric_backend": None,
            "numeric_backend_calls": 0,
            "model_calls": 0,
            "accelerator_dispatched": False,
            "execution_boundary": (
                "Python host supplies a bounded placement plan; typed fact-memory cells are repositioned before "
                "bounded search and independently verified. This specialized CPU memory runtime avoids generic "
                "JSON/snapshot transaction overhead; no CPUExecutor numeric backend, LLM generation, GPU, or NPU dispatch is used."
            ),
        }


def compare_layouts(
    facts: Any,
    query: Any,
    *,
    read_budget: int = 16,
    expected_supported: bool | None = None,
    layouts: tuple[str, ...] = ("input_order", "source_chain", "target_chain", "reverse_order"),
) -> dict[str, Any]:
    started = time.perf_counter()
    if expected_supported is not None and not isinstance(expected_supported, bool):
        raise ValueError("expected_supported must be bool or None")
    if (
        not isinstance(layouts, tuple) or not 1 <= len(layouts) <= 9
        or any(not isinstance(layout, str) or layout not in MemoryLayoutReasoner.LAYOUTS for layout in layouts)
        or len(set(layouts)) != len(layouts)
    ):
        raise ValueError("layouts must contain one through nine unique supported layout names")
    reasoner = MemoryLayoutReasoner()
    results = []
    for layout in layouts:
        report = reasoner.reason(facts, query, layout=layout, read_budget=read_budget)
        correct = None if expected_supported is None else report["supported"] is expected_supported
        results.append({
            "layout": layout,
            "state": report["state"],
            "supported": report["supported"],
            "correct": correct,
            "facts_scanned": report["facts_scanned"],
            "layout_moved_cells": report["layout_moved_cells"],
            "proof_hops": len(report["proof"]),
            "latency_ms": report["latency_ms"],
            "memory_operations": report["memory_operations"],
        })
    baseline = next((row for row in results if row["layout"] == "input_order"), results[0])
    quality_delta = {
        row["layout"]: (
            None if expected_supported is None else float(bool(row["correct"])) - float(bool(baseline["correct"]))
        )
        for row in results
    }
    scored = [row for row in results if row["correct"] is not None]
    return {
        "baseline_layout": baseline["layout"],
        "expected_supported": expected_supported,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 4),
        "results": results,
        "quality_delta_vs_baseline": quality_delta,
        "correct_layouts": sum(bool(row["correct"]) for row in scored),
        "scored_layouts": len(scored),
        "model_calls": 0,
        "numeric_backend_calls": 0,
        "accelerator_dispatches": 0,
        "interpretation": (
            "Controlled symbolic task: identical facts/query/read budget; only slot ordering changes. "
            "The result measures this task family, not general natural-language reasoning."
        ),
    }


def benchmark_layouts(
    cases: Any,
    *,
    read_budget: int = 16,
    layouts: tuple[str, ...] = ("input_order", "source_chain", "target_chain", "reverse_order"),
) -> dict[str, Any]:
    """Compare layout effects over matched, explicitly labelled symbolic cases."""
    started = time.perf_counter()
    if not isinstance(cases, list) or not 1 <= len(cases) <= 64:
        raise ValueError("cases must be a list of 1 through 64 labelled examples")
    if (
        not isinstance(layouts, tuple) or not 1 <= len(layouts) <= 9
        or any(not isinstance(layout, str) or layout not in MemoryLayoutReasoner.LAYOUTS for layout in layouts)
        or len(set(layouts)) != len(layouts)
    ):
        raise ValueError("layouts must contain one through nine unique supported layout names")
    reasoner = MemoryLayoutReasoner()
    normalized_cases = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or set(case) != {"facts", "query", "expected_supported"}:
            raise ValueError(f"case {index} must contain facts, query, and expected_supported")
        if not isinstance(case["expected_supported"], bool):
            raise ValueError(f"case {index} expected_supported must be bool")  # noqa: TRY004 -- preserve public validation exception contract.
        normalized_cases.append(case)

    rows = []
    for layout in layouts:
        results = []
        correct = false_positive = false_negative = abstentions = scanned = moved = 0
        latencies = []
        for index, case in enumerate(normalized_cases):
            report = reasoner.reason(case["facts"], case["query"], layout=layout,
                                     read_budget=read_budget)
            expected = case["expected_supported"]
            predicted = report["supported"]
            is_correct = predicted is expected
            correct += int(is_correct)
            false_positive += int(predicted is True and expected is False)
            false_negative += int(predicted is False and expected is True)
            abstentions += int(predicted is None)
            scanned += report["facts_scanned"]
            moved += report["layout_moved_cells"]
            latencies.append(report["latency_ms"])
            results.append({
                "case_index": index,
                "expected_supported": expected,
                "predicted_supported": predicted,
                "state": report["state"],
                "correct": is_correct,
                "proof_hops": len(report["proof"]),
                "facts_scanned": report["facts_scanned"],
            })
        count = len(normalized_cases)
        rows.append({
            "layout": layout,
            "accuracy": correct / count,
            "correct": correct,
            "cases": count,
            "false_positives": false_positive,
            "false_negatives": false_negative,
            "abstentions": abstentions,
            "mean_facts_scanned": scanned / count,
            "mean_layout_moved_cells": moved / count,
            "mean_latency_ms": sum(latencies) / count,
            "case_results": results,
        })

    baseline = next((row for row in rows if row["layout"] == "input_order"), rows[0])
    for row in rows:
        row["accuracy_delta_vs_baseline"] = row["accuracy"] - baseline["accuracy"]
    return {
        "baseline_layout": baseline["layout"],
        "read_budget": read_budget,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 4),
        "case_count": len(normalized_cases),
        "results": rows,
        "model_calls": 0,
        "numeric_backend_calls": 0,
        "accelerator_dispatches": 0,
        "interpretation": (
            "Matched labelled symbolic cases; each layout sees the same facts and query with the same read budget. "
            "Unknown/abstained outcomes count as incorrect for accuracy but are reported separately. "
            "This does not measure general natural-language reasoning."
        ),
    }
