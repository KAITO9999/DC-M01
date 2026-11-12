import unittest
from unittest.mock import patch

from src.memory_layout_reasoner import (
    MemoryLayoutReasoner,
    benchmark_layouts,
    compare_layouts,
)

FACTS = [
    {"subject": "X", "relation": "parent_of", "object": "Y"},
    {"subject": "Y", "relation": "parent_of", "object": "Z"},
    {"subject": "U", "relation": "parent_of", "object": "V"},
    {"subject": "A", "relation": "parent_of", "object": "B"},
    {"subject": "B", "relation": "parent_of", "object": "C"},
    {"subject": "C", "relation": "parent_of", "object": "D"},
]
QUERY = {
    "subject": "A",
    "via_relation": "parent_of",
    "relation": "ancestor_of",
    "object": "D",
}


class MemoryLayoutReasonerTests(unittest.TestCase):
    def test_layout_changes_which_facts_fit_the_same_read_budget(self):
        sequential = MemoryLayoutReasoner().reason(FACTS, QUERY, layout="input_order", read_budget=3)
        chain = MemoryLayoutReasoner().reason(FACTS, QUERY, layout="source_chain", read_budget=3)

        self.assertEqual(sequential["state"], "unknown")
        self.assertEqual(chain["state"], "supported")
        self.assertEqual(chain["proof"], ["A → B", "B → C", "C → D"])
        self.assertEqual(sequential["facts_scanned"], chain["facts_scanned"])
        self.assertEqual(chain["memory_backend"], "specialized_logical_memory_runtime")
        self.assertFalse(chain["accelerator_dispatched"])
        self.assertEqual([row["phase"] for row in chain["trace"]],
                         ["ingest", "layout", "scan", "associate", "verify", "conclude"])
        self.assertGreater(chain["layout_moved_cells"], 0)
        self.assertEqual(sequential["layout_moved_cells"], 0)
        self.assertEqual(chain["trace"][3]["owner"], "memory_runtime")
        self.assertEqual(chain["trace"][4]["owner"], "memory_runtime")
        self.assertEqual(
            set(chain["phase_latency_ms"]),
            {"layout_selection", "memory_setup_and_bounded_search", "independent_proof_verification", "reported_total"},
        )
        self.assertTrue(all(value >= 0 for value in chain["phase_latency_ms"].values()))
        self.assertEqual(chain["phase_latency_ms"]["reported_total"], chain["latency_ms"])
        self.assertEqual(
            {row["owner"] for row in chain["interpreter_trace"] if row.get("owner")},
            {"memory_runtime"},
        )

    def test_route_does_not_construct_numeric_cpu_executor(self):
        with patch("src.compute_executor.CPUExecutor", side_effect=AssertionError("unexpected numeric backend")):
            result = MemoryLayoutReasoner().reason(FACTS, QUERY, layout="source_chain", read_budget=3)
        self.assertEqual(result["state"], "supported")

    def test_unscanned_facts_produce_unknown_not_false(self):
        result = MemoryLayoutReasoner().reason(FACTS, QUERY, layout="input_order", read_budget=2)
        self.assertEqual(result["state"], "unknown")
        self.assertIsNone(result["supported"])

    def test_complete_scan_without_path_is_not_proven(self):
        result = MemoryLayoutReasoner().reason(FACTS[:3], QUERY, layout="input_order", read_budget=3)
        self.assertEqual(result["state"], "not_proven")
        self.assertFalse(result["supported"])
        self.assertTrue(result["scan_complete"])

    def test_layout_comparison_reports_quality_and_tradeoffs(self):
        result = compare_layouts(FACTS, QUERY, read_budget=3, expected_supported=True)
        rows = {row["layout"]: row for row in result["results"]}
        self.assertEqual(result["baseline_layout"], "input_order")
        self.assertFalse(rows["input_order"]["correct"])
        self.assertTrue(rows["source_chain"]["correct"])
        self.assertGreater(result["quality_delta_vs_baseline"]["source_chain"], 0)
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(result["numeric_backend_calls"], 0)

    def test_invalid_layout_and_malformed_fact_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            MemoryLayoutReasoner().reason(FACTS, QUERY, layout="invented", read_budget=3)
        malformed = [{"subject": "A", "relation": "parent_of"}]
        with self.assertRaisesRegex(ValueError, "object"):
            MemoryLayoutReasoner().reason(malformed, QUERY, layout="input_order", read_budget=1)

    def test_path_verification_refuses_disconnected_or_inconsistent_proofs(self):
        facts = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "C", "relation": "parent_of", "object": "D"},
        ]
        result = MemoryLayoutReasoner().reason(
            facts, QUERY, layout="input_order", read_budget=2
        )
        self.assertEqual(result["state"], "not_proven")
        self.assertEqual(result["proof"], [])


if __name__ == "__main__":
    unittest.main()

class MemoryLayoutBenchmarkTests(unittest.TestCase):
    def test_benchmark_reports_improvement_regression_false_answers_and_abstentions(self):
        path = [
            {"subject": "A", "relation": "parent_of", "object": "B"},
            {"subject": "B", "relation": "parent_of", "object": "C"},
            {"subject": "C", "relation": "parent_of", "object": "D"},
        ]
        noise = [
            {"subject": "X", "relation": "parent_of", "object": "Y"},
            {"subject": "Y", "relation": "parent_of", "object": "Z"},
        ]
        cases = [
            {"facts": noise + path, "query": QUERY, "expected_supported": True},
            {"facts": path + noise, "query": QUERY, "expected_supported": True},
            {"facts": noise, "query": QUERY, "expected_supported": False},
        ]
        result = benchmark_layouts(cases, read_budget=3)
        rows = {row["layout"]: row for row in result["results"]}
        self.assertGreater(rows["source_chain"]["accuracy_delta_vs_baseline"], 0)
        self.assertEqual(rows["reverse_order"]["accuracy_delta_vs_baseline"], 0)
        self.assertEqual(rows["input_order"]["abstentions"], 1)
        self.assertEqual(rows["reverse_order"]["abstentions"], 1)
        self.assertTrue(rows["reverse_order"]["case_results"][0]["correct"])
        self.assertFalse(rows["reverse_order"]["case_results"][1]["correct"])
        self.assertEqual(result["model_calls"], 0)
    def test_benchmark_rejects_unlabelled_cases(self):
        with self.assertRaisesRegex(ValueError, "expected_supported"):
            benchmark_layouts([{"facts": [], "query": QUERY}], read_budget=1)

class ExpandedMemoryLayoutTests(unittest.TestCase):
    def test_reasoner_exposes_nine_valid_layouts(self):
        self.assertEqual(len(MemoryLayoutReasoner.LAYOUTS), 9)
        reasoner = MemoryLayoutReasoner()
        for layout in sorted(reasoner.LAYOUTS):
            indices = reasoner._layout_indices(FACTS, QUERY, layout)
            self.assertEqual(sorted(indices), list(range(len(FACTS))))
            self.assertEqual(len(set(indices)), len(FACTS))
            report = reasoner.reason(FACTS, QUERY, layout=layout, read_budget=3)
            self.assertEqual(report["layout"], layout)
            self.assertEqual(len(report["selected_facts"]), 3)

    def test_candidate_recommendation_keeps_three_core_and_ranks_optional(self):
        result = MemoryLayoutReasoner().recommend_layouts(FACTS, QUERY)
        self.assertEqual(result["layouts"][:3], ["input_order", "source_chain", "target_chain"])
        self.assertIn(result["layouts"][3], MemoryLayoutReasoner.OPTIONAL_LAYOUTS)
        self.assertNotEqual(result["layouts"][3], "reverse_order")
        self.assertEqual(len(result["layouts"]), 9)
        self.assertEqual(len(set(result["layouts"])), 9)
        self.assertTrue(result["features"])
        self.assertEqual(len(result["ranking"]), 6)

    def test_compare_and_benchmark_accept_up_to_nine_layouts(self):
        layouts = tuple(sorted(MemoryLayoutReasoner.LAYOUTS))
        comparison = compare_layouts(FACTS, QUERY, read_budget=3, layouts=layouts)
        self.assertEqual(len(comparison["results"]), 9)
        cases = [{"facts": FACTS, "query": QUERY, "expected_supported": True}]
        benchmark = benchmark_layouts(cases, read_budget=3, layouts=layouts)
        self.assertEqual(len(benchmark["results"]), 9)

    def test_duplicate_layout_candidates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            compare_layouts(FACTS, QUERY, layouts=("input_order", "input_order"))
