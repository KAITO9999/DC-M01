"""Bounded ReAct-style orchestration over adaptive memory-layout candidates.

The controller keeps the existing proof verifier authoritative. It starts with
a small candidate prefix, raises read capacity for incomplete scans, and only
widens the strategy set after evidence remains unresolved.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from src.memory_layout_reasoner import MemoryLayoutReasoner


class AdaptiveReasoningController:
    """Plan/execute/observe/evaluate loop with bounded layout escalation."""

    DEFAULT_LAYOUTS = (
        "input_order", "source_chain", "target_chain", "reverse_order",
        "relation_grouped", "high_degree_first", "rare_relation_first",
        "bidirectional_chain", "conflict_adjacent",
    )

    def __init__(
        self,
        reasoner: MemoryLayoutReasoner | None = None,
        trace_store: Any = None,
    ) -> None:
        self.reasoner = reasoner or MemoryLayoutReasoner()
        if trace_store is not None and not callable(getattr(trace_store, "append_event", None)):
            raise TypeError("trace_store must expose append_event()")
        self.trace_store = trace_store

    def _record_trace(
        self,
        trace: list[dict[str, Any]],
        event: dict[str, Any],
        *,
        run_id: str,
        sequence: int,
    ) -> int:
        trace.append(event)
        if self.trace_store is not None:
            self.trace_store.append_event(run_id=run_id, sequence=sequence, event=event)
        return sequence + 1

    @staticmethod
    def _best_evidence_rank(report: dict[str, Any]) -> tuple[int, int]:
        if report["supported"] is True:
            return (3, int(report["scan_complete"]))
        if report["supported"] is False and report["scan_complete"]:
            return (2, report["facts_scanned"])
        return (1, report["facts_scanned"])

    @staticmethod
    def _diagnose_failure(attempts: list[dict[str, Any]], best: dict[str, Any]) -> dict[str, Any]:
        """Summarize observed failure without overstating absent evidence."""
        state_counts = {
            state: sum(row["state"] == state for row in attempts)
            for state in ("supported", "not_proven", "unknown")
        }
        by_layout: dict[str, dict[str, Any]] = {}
        for row in attempts:
            current = by_layout.get(row["layout"])
            if current is None or row["read_budget"] >= current["read_budget"]:
                by_layout[row["layout"]] = {
                    "state": row["state"],
                    "read_budget": row["read_budget"],
                    "scan_complete": row["scan_complete"],
                    "facts_scanned": row["facts_scanned"],
                }

        if best["state"] == "unknown":
            category = "incomplete_scan_or_read_budget_exhausted"
            explanation = (
                "The available read budget did not expose enough evidence to prove or disprove the query. "
                "Unknown is retained; it is not converted into a negative answer."
            )
            review_actions = [
                "identify_unknowns",
                "request_missing_information",
                "design_discriminating_test",
            ]
        else:
            category = "no_verified_path_in_provided_facts"
            explanation = (
                "A complete scan found no path accepted by the independent verifier. "
                "This only describes the supplied fact set; it does not prove that the proposition is false in the world."
            )
            review_actions = [
                "inspect_failure",
                "seek_counterexample",
                "retrieve_related_memory",
                "design_discriminating_test",
            ]

        return {
            "category": category,
            "state": best["state"],
            "explanation": explanation,
            "state_counts": state_counts,
            "layouts_examined": by_layout,
            "recommended_review_actions": review_actions,
            "automatic_repair_performed": False,
            "evidence_source": "bounded_layout_attempts_and_memory_interpreter_verifier",
        }

    def run(
        self,
        facts: Any,
        query: Any,
        *,
        read_budget: int = 8,
        max_rounds: int = 32,
        max_read_budget: int = MemoryLayoutReasoner.MAX_FACTS,
        layouts: tuple[str, ...] | None = None,
        layout_budget: int = 4,
        max_layouts: int | None = None,
        failure_analysis: bool = False,
    ) -> dict[str, Any]:
        """Run a bounded adaptive search over three to nine layout candidates.

        Normal operation starts with layout_budget (default four) and can
        widen to at most five layouts. failure_analysis=True unlocks up to
        nine candidates. Incomplete scans increase the read budget first;
        complete but unsuccessful scans trigger layout expansion.
        """
        if isinstance(read_budget, bool) or not isinstance(read_budget, int) or not 1 <= read_budget <= MemoryLayoutReasoner.MAX_FACTS:
            raise ValueError("read_budget must be from 1 through MAX_FACTS")
        if isinstance(max_read_budget, bool) or not isinstance(max_read_budget, int) or not read_budget <= max_read_budget <= MemoryLayoutReasoner.MAX_FACTS:
            raise ValueError("max_read_budget must be between read_budget and MAX_FACTS")
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or not 1 <= max_rounds <= 64:
            raise ValueError("max_rounds must be from 1 through 64")
        if not isinstance(failure_analysis, bool):
            raise TypeError("failure_analysis must be bool")
        if isinstance(layout_budget, bool) or not isinstance(layout_budget, int) or not 3 <= layout_budget <= 9:
            raise ValueError("layout_budget must be from 3 through 9")
        if max_layouts is None:
            max_layouts = 9 if failure_analysis else 5
        if isinstance(max_layouts, bool) or not isinstance(max_layouts, int) or not 3 <= max_layouts <= 9:
            raise ValueError("max_layouts must be from 3 through 9")
        if not failure_analysis and (layout_budget > 5 or max_layouts > 5):
            raise ValueError("layout budgets above five require failure_analysis=True")
        if max_layouts < layout_budget:
            raise ValueError("max_layouts must be greater than or equal to layout_budget")

        recommendation = self.reasoner.recommend_layouts(facts, query)
        if layouts is None:
            candidate_pool = recommendation["layouts"]
            ranking = {row["layout"]: row for row in recommendation["ranking"]}
        else:
            if (
                not isinstance(layouts, tuple) or not 1 <= len(layouts) <= 9
                or any(not isinstance(layout, str) or layout not in self.reasoner.LAYOUTS for layout in layouts)
                or len(set(layouts)) != len(layouts)
            ):
                raise ValueError("layouts must be a tuple of one through nine unique supported layouts")
            candidate_pool = list(layouts)
            ranking = {}

        initial_count = min(layout_budget, len(candidate_pool))
        maximum_count = min(max_layouts, len(candidate_pool))
        if maximum_count < initial_count:
            raise ValueError("candidate pool is smaller than the requested layout budget")

        run_id = uuid.uuid4().hex
        run_started = time.perf_counter()
        trace_sequence = 0
        plan = {
            "steps": [
                {
                    "step": index + 1,
                    "action": "scan_layout",
                    "layout": layout,
                    "selection_reason": ranking.get(layout, {}).get("reason", "caller supplied" if layouts is not None else "core strategy"),
                    "score": ranking.get(layout, {}).get("score"),
                }
                for index, layout in enumerate(candidate_pool[:maximum_count])
            ],
            "initial_layout_count": initial_count,
            "maximum_layout_count": maximum_count,
            "failure_analysis": failure_analysis,
            "features": recommendation["features"],
        }
        trace: list[dict[str, Any]] = []
        trace_sequence = self._record_trace(
            trace,
            {
                "phase": "plan",
                "steps": plan["steps"][:initial_count],
                "candidate_pool_size": len(candidate_pool),
                "initial_layout_count": initial_count,
                "maximum_layout_count": maximum_count,
                "failure_analysis": failure_analysis,
                "features": recommendation["features"],
            },
            run_id=run_id,
            sequence=trace_sequence,
        )
        attempts: list[dict[str, Any]] = []
        budget = read_budget
        active_count = initial_count
        max_count_used = active_count
        round_no = 0
        best: dict[str, Any] | None = None
        evaluated: set[tuple[str, int]] = set()
        evaluated_layout_order: list[str] = []

        while round_no < max_rounds:
            pending = [
                (layout_index, layout)
                for layout_index, layout in enumerate(candidate_pool[:active_count])
                if (layout, budget) not in evaluated
            ]
            if not pending:
                break
            sweep_had_unknown = False
            for layout_index, layout in pending:
                if round_no >= max_rounds:
                    break
                round_no += 1
                evaluated.add((layout, budget))
                if layout not in evaluated_layout_order:
                    evaluated_layout_order.append(layout)
                attempt_started = time.perf_counter()
                report = self.reasoner.reason(facts, query, layout=layout, read_budget=budget)
                elapsed_ms = round((time.perf_counter() - attempt_started) * 1000.0, 3)
                if report["state"] == "unknown":
                    sweep_had_unknown = True
                attempt = {
                    "round": round_no,
                    "layout": layout,
                    "layout_index": layout_index,
                    "active_layout_count": active_count,
                    "read_budget": budget,
                    "state": report["state"],
                    "supported": report["supported"],
                    "facts_scanned": report["facts_scanned"],
                    "scan_complete": report["scan_complete"],
                    "selection_score": ranking.get(layout, {}).get("score"),
                    "elapsed_ms": elapsed_ms,
                }
                attempts.append(attempt)
                trace_sequence = self._record_trace(
                    trace, {"phase": "observe", **attempt},
                    run_id=run_id, sequence=trace_sequence,
                )

                if best is None or self._best_evidence_rank(report) > self._best_evidence_rank(best):
                    best = report
                if report["supported"] is True:
                    trace_sequence = self._record_trace(
                        trace,
                        {
                            "phase": "evaluate",
                            "decision": "verified_success",
                            "round": round_no,
                            "layout": layout,
                        },
                        run_id=run_id,
                        sequence=trace_sequence,
                    )
                    trace_sequence = self._record_trace(
                        trace,
                        {
                            "phase": "complete",
                            "state": report["state"],
                            "supported": True,
                            "termination": "verified_success",
                            "rounds": round_no,
                            "elapsed_ms": round((time.perf_counter() - run_started) * 1000.0, 3),
                        },
                        run_id=run_id,
                        sequence=trace_sequence,
                    )
                    return {
                        "run_id": run_id,
                        "state": report["state"],
                        "supported": report["supported"],
                        "result": report,
                        "attempts": attempts,
                        "plan": plan,
                        "trace": trace,
                        "rounds": round_no,
                        "final_read_budget": budget,
                        "termination": "verified_success",
                        "initial_layout_count": initial_count,
                        "max_layout_count_used": len(evaluated_layout_order),
                        "candidate_pool_size": len(candidate_pool),
                        "selected_layouts": list(evaluated_layout_order),
                        "failure_analysis": failure_analysis,
                        "failure_diagnosis": None,
                    }
                trace_sequence = self._record_trace(
                    trace,
                    {
                        "phase": "evaluate",
                        "decision": "continue_search",
                        "reason": report["state"],
                        "round": round_no,
                    },
                    run_id=run_id,
                    sequence=trace_sequence,
                )

            if round_no >= max_rounds:
                break

            if sweep_had_unknown and budget < max_read_budget:
                next_budget = min(max_read_budget, max(budget + 1, budget * 2))
                trace_sequence = self._record_trace(
                    trace,
                    {
                        "phase": "escalation",
                        "from_budget": budget,
                        "to_budget": next_budget,
                        "mechanism": "bounded_read_budget_growth",
                    },
                    run_id=run_id,
                    sequence=trace_sequence,
                )
                budget = next_budget
                continue

            if active_count < maximum_count:
                previous_count = active_count
                active_count += 1
                max_count_used = max(max_count_used, active_count)
                phase = "failure_analysis" if failure_analysis and active_count >= 7 else "layout_escalation"
                trace_sequence = self._record_trace(
                    trace,
                    {
                        "phase": phase,
                        "from_layout_count": previous_count,
                        "to_layout_count": active_count,
                        "added_layout": candidate_pool[active_count - 1],
                        "reason": "current candidates did not produce a verified proof",
                        "selection_reason": ranking.get(candidate_pool[active_count - 1], {}).get("reason", "caller supplied"),
                    },
                    run_id=run_id,
                    sequence=trace_sequence,
                )
                continue
            break

        assert best is not None
        failure_diagnosis = self._diagnose_failure(attempts, best)
        trace_sequence = self._record_trace(
            trace,
            {
                "phase": "complete",
                "state": best["state"],
                "supported": best["supported"],
                "termination": "budget_or_round_limit",
                "rounds": round_no,
                "elapsed_ms": round((time.perf_counter() - run_started) * 1000.0, 3),
                "failure_category": failure_diagnosis["category"],
            },
            run_id=run_id,
            sequence=trace_sequence,
        )
        return {
            "run_id": run_id,
            "state": best["state"],
            "supported": best["supported"],
            "result": best,
            "attempts": attempts,
            "plan": plan,
            "trace": trace,
            "rounds": round_no,
            "final_read_budget": budget,
            "termination": "budget_or_round_limit",
            "initial_layout_count": initial_count,
            "max_layout_count_used": len(evaluated_layout_order),
            "candidate_pool_size": len(candidate_pool),
            "selected_layouts": list(evaluated_layout_order),
            "failure_analysis": failure_analysis,
            "failure_diagnosis": failure_diagnosis,
        }

