import unittest

from src.adaptive_reasoning_controller import AdaptiveReasoningController

FACTS = [
    {"subject": "X", "relation": "parent_of", "object": "Y"},
    {"subject": "Y", "relation": "parent_of", "object": "Z"},
    {"subject": "A", "relation": "parent_of", "object": "B"},
    {"subject": "B", "relation": "parent_of", "object": "C"},
    {"subject": "C", "relation": "parent_of", "object": "D"},
]
QUERY = {"subject": "A", "via_relation": "parent_of", "relation": "ancestor_of", "object": "D"}


class AdaptiveReasoningControllerTests(unittest.TestCase):
    def test_reasoning_trace_is_persisted_incrementally_and_bound_to_run(self):
        import tempfile
        from pathlib import Path

        from src.foundations.execution.reasoning_trace_store import ReasoningTraceStore

        with tempfile.TemporaryDirectory() as tmp:
            store = ReasoningTraceStore(Path(tmp) / "reasoning.jsonl")
            report = AdaptiveReasoningController(trace_store=store).run(
                FACTS, QUERY, read_budget=2, max_rounds=8
            )
            rows = list(store.iter_events(run_id=report["run_id"]))

        self.assertEqual([row["sequence"] for row in rows], list(range(len(rows))))
        phases = [row["event"]["phase"] for row in rows]
        self.assertEqual(phases[0], "plan")
        self.assertIn("observe", phases)
        self.assertIn("evaluate", phases)
        self.assertEqual(phases[-1], "complete")
        self.assertTrue(all("elapsed_ms" in row["event"] for row in rows if row["event"]["phase"] == "observe"))
        self.assertNotIn("parent_of", str(rows))

    def test_plan_execute_react_stops_on_verified_success(self):
        report = AdaptiveReasoningController().run(FACTS, QUERY, read_budget=2, max_rounds=8)
        self.assertTrue(report["supported"])
        self.assertEqual(report["termination"], "verified_success")
        self.assertEqual(report["result"]["state"], "supported")
        self.assertEqual(report["trace"][0]["phase"], "plan")
        self.assertTrue(any(row["phase"] == "observe" for row in report["trace"]))
        self.assertEqual(report["result"]["proof"], ["A → B", "B → C", "C → D"])

    def test_failure_escalation_grows_budget_without_claiming_false_early(self):
        no_path = FACTS[:2]
        report = AdaptiveReasoningController().run(
            no_path, QUERY, read_budget=1, max_read_budget=2, max_rounds=8,
            layouts=("input_order",),
        )
        self.assertFalse(report["supported"])
        self.assertEqual(report["state"], "not_proven")
        self.assertIn("unknown", [attempt["state"] for attempt in report["attempts"]])
        self.assertTrue(any(row["phase"] == "escalation" for row in report["trace"]))

    def test_budget_and_round_limits_are_validated(self):
        with self.assertRaises(ValueError):
            AdaptiveReasoningController().run(FACTS, QUERY, read_budget=0)
        with self.assertRaises(ValueError):
            AdaptiveReasoningController().run(FACTS, QUERY, max_rounds=0)

    def test_normal_reasoning_uses_three_to_five_candidates(self):
        report = AdaptiveReasoningController().run(
            FACTS, QUERY, read_budget=2, layout_budget=3, max_layouts=5,
            max_read_budget=5, max_rounds=16,
        )
        self.assertTrue(report["supported"])
        self.assertEqual(report["initial_layout_count"], 3)
        self.assertLessEqual(report["max_layout_count_used"], 5)
        self.assertLessEqual(report["candidate_pool_size"], 9)

    def test_extreme_layouts_are_reached_only_in_failure_analysis(self):
        impossible = [{"subject": "X", "relation": "parent_of", "object": "Y"}]
        normal = AdaptiveReasoningController().run(
            impossible, QUERY, read_budget=1, max_read_budget=1,
            layout_budget=4, max_layouts=5, max_rounds=16,
        )
        diagnostic = AdaptiveReasoningController().run(
            impossible, QUERY, read_budget=1, max_read_budget=1,
            layout_budget=4, failure_analysis=True, max_rounds=16,
        )
        self.assertEqual(normal["max_layout_count_used"], 5)
        self.assertEqual(diagnostic["max_layout_count_used"], 9)
        self.assertTrue(any(row["phase"] == "failure_analysis" for row in diagnostic["trace"]))

    def test_verified_success_reports_only_layouts_actually_evaluated(self):
        report = AdaptiveReasoningController().run(
            FACTS, QUERY, read_budget=2, layout_budget=4, max_read_budget=5,
        )
        evaluated = list(dict.fromkeys(row["layout"] for row in report["attempts"]))
        self.assertEqual(report["max_layout_count_used"], len(evaluated))
        self.assertEqual(report["selected_layouts"], evaluated)
        self.assertLessEqual(report["max_layout_count_used"], report["initial_layout_count"])

    def test_complete_negative_scan_returns_reflection_diagnosis(self):
        impossible = FACTS[:2]
        report = AdaptiveReasoningController().run(
            impossible, QUERY, read_budget=2, max_read_budget=2,
            layout_budget=3, max_layouts=5, max_rounds=16,
        )
        diagnosis = report["failure_diagnosis"]
        self.assertEqual(diagnosis["category"], "no_verified_path_in_provided_facts")
        self.assertEqual(diagnosis["state"], "not_proven")
        self.assertIn("inspect_failure", diagnosis["recommended_review_actions"])
        self.assertIn("seek_counterexample", diagnosis["recommended_review_actions"])

    def test_incomplete_scan_returns_uncertainty_diagnosis(self):
        report = AdaptiveReasoningController().run(
            FACTS, QUERY, read_budget=1, max_read_budget=1,
            layout_budget=3, max_layouts=5, max_rounds=16,
        )
        diagnosis = report["failure_diagnosis"]
        self.assertEqual(diagnosis["category"], "incomplete_scan_or_read_budget_exhausted")
        self.assertEqual(diagnosis["state"], "unknown")
        self.assertIn("identify_unknowns", diagnosis["recommended_review_actions"])

    def test_explicit_three_layout_budget_is_respected(self):
        report = AdaptiveReasoningController().run(
            FACTS, QUERY, read_budget=3, layout_budget=3, max_layouts=3,
        )
        self.assertTrue(report["supported"])
        self.assertEqual(report["initial_layout_count"], 3)
        self.assertLessEqual(report["max_layout_count_used"], 3)
        self.assertEqual(report["max_layout_count_used"], len(report["selected_layouts"]))

    def test_extreme_layout_budget_requires_failure_analysis(self):
        with self.assertRaisesRegex(ValueError, "failure_analysis"):
            AdaptiveReasoningController().run(FACTS, QUERY, layout_budget=7)


if __name__ == "__main__":
    unittest.main()
