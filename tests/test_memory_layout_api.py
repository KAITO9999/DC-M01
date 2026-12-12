import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmark_dashboard import control


class MemoryLayoutDashboardTests(unittest.TestCase):
    def test_layout_comparison_is_exposed_without_model_inference(self):
        facts = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
        ]
        query = {
            "subject": "A", "via_relation": "parent_of",
            "relation": "ancestor_of", "object": "C",
        }
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            with patch("src.benchmark_dashboard.MODEL_EVENTS", events):
                report = control("memory_layout_compare", {
                    "facts": facts, "query": query, "read_budget": 2,
                    "expected_supported": True,
                })
            self.assertEqual(report["model_calls"], 0)
            self.assertEqual(report["numeric_backend_calls"], 0)
            self.assertEqual(len(report["results"]), 4)
            event = json.loads(events.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(event["event"], "memory_layout_reasoning")
            self.assertEqual(event["mode"], "memory_layout_compare")

    def test_layout_benchmark_action_reports_accuracy_and_resource_boundaries(self):
        facts = [
            {"subject": "X", "relation": "parent_of", "object": "Y"},
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
        ]
        query = {
            "subject": "A", "via_relation": "parent_of",
            "relation": "ancestor_of", "object": "C",
        }
        cases = [
            {"facts": facts, "query": query, "expected_supported": True},
            {"facts": list(reversed(facts)), "query": query, "expected_supported": True},
        ]
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            with patch("src.benchmark_dashboard.MODEL_EVENTS", events):
                report = control("memory_layout_benchmark", {
                    "cases": cases, "read_budget": 2,
                })
        self.assertEqual(report["case_count"], 2)
        self.assertEqual(report["model_calls"], 0)
        self.assertEqual(report["numeric_backend_calls"], 0)
        self.assertEqual(len(report["results"]), 4)
        self.assertIn("latency_ms", report)

    def test_adaptive_reasoning_api_defaults_to_normal_five_layout_ceiling(self):
        facts = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
        ]
        query = {
            "subject": "X", "via_relation": "parent_of",
            "relation": "ancestor_of", "object": "Y",
        }
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            with patch("src.benchmark_dashboard.MODEL_EVENTS", events):
                report = control("memory_layout_adaptive", {
                    "facts": facts, "query": query, "read_budget": 1,
                    "max_read_budget": 1, "layout_budget": 4, "max_layouts": 5,
                })
            event = json.loads(events.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(report["initial_layout_count"], 4)
        self.assertEqual(report["max_layout_count_used"], 5)
        self.assertFalse(report["failure_analysis"])
        self.assertEqual(report["failure_diagnosis"]["category"], "no_verified_path_in_provided_facts")
        self.assertEqual(event["mode"], "memory_layout_adaptive")

    def test_adaptive_reasoning_api_persists_redacted_react_trace(self):
        from src.foundations.execution.reasoning_trace_store import ReasoningTraceStore

        facts = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
        ]
        query = {
            "subject": "A", "via_relation": "parent_of",
            "relation": "ancestor_of", "object": "C",
        }
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "reasoning.jsonl"
            with patch("src.benchmark_dashboard.MEMORY_LAYOUT_TRACE", trace_path):
                report = control("memory_layout_adaptive", {
                    "facts": facts, "query": query, "read_budget": 2,
                    "max_read_budget": 4, "layout_budget": 3, "max_layouts": 5,
                })
            rows = list(ReasoningTraceStore(trace_path).iter_events(run_id=report["run_id"]))

        self.assertEqual(rows[0]["event"]["phase"], "plan")
        self.assertEqual(rows[-1]["event"]["phase"], "complete")
        self.assertTrue(any(row["event"]["phase"] == "observe" for row in rows))
        self.assertNotIn("parent_of", str(rows))

    def test_adaptive_reasoning_api_unlocks_nine_only_for_failure_analysis(self):
        facts = [{"subject": "A", "relation": "parent_of", "object": "B"}]
        query = {
            "subject": "X", "via_relation": "parent_of",
            "relation": "ancestor_of", "object": "Y",
        }
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.benchmark_dashboard.MODEL_EVENTS", Path(directory) / "events.jsonl"
        ):
            report = control("memory_layout_adaptive", {
                "facts": facts, "query": query, "read_budget": 1,
                "max_read_budget": 1, "layout_budget": 4, "max_layouts": 9,
                "failure_analysis": True,
            })
        self.assertEqual(report["max_layout_count_used"], 9)
        self.assertTrue(report["failure_analysis"])

    def test_adaptive_reasoning_api_rejects_extreme_budget_without_diagnostic_mode(self):
        with self.assertRaisesRegex(ValueError, "failure_analysis"):
            control("memory_layout_adaptive", {
                "facts": [], "query": {
                    "subject": "A", "via_relation": "parent_of",
                    "relation": "ancestor_of", "object": "B",
                },
                "layout_budget": 7, "max_layouts": 9,
            })

    def test_layout_comparison_api_accepts_all_nine_strategies(self):
        facts = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
        ]
        query = {
            "subject": "A", "via_relation": "parent_of",
            "relation": "ancestor_of", "object": "C",
        }
        layouts = [
            "input_order", "source_chain", "target_chain", "bidirectional_chain",
            "high_degree_first", "rare_relation_first", "relation_grouped",
            "conflict_adjacent", "reverse_order",
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.benchmark_dashboard.MODEL_EVENTS", Path(directory) / "events.jsonl"
        ):
            report = control("memory_layout_compare", {
                "facts": facts, "query": query, "read_budget": 2,
                "expected_supported": True, "layouts": layouts,
            })
        self.assertEqual([row["layout"] for row in report["results"]], layouts)
        self.assertEqual(len(report["results"]), 9)
        self.assertEqual(report["model_calls"], 0)

    def test_layout_reasoning_rejects_invalid_budget(self):
        with self.assertRaisesRegex(ValueError, "read_budget"):
            control("memory_layout_reason", {
                "facts": [], "query": {}, "layout": "input_order", "read_budget": 0,
            })


if __name__ == "__main__":
    unittest.main()
