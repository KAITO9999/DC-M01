import unittest

from src.memory_layout_reasoner import MemoryLayoutReasoner
from tools.bench_memory_layout_runtime import (
    _generic_interpreter_reason,
    _synthetic_cases,
    run,
)


class MemoryLayoutBenchmarkToolTests(unittest.TestCase):
    def test_synthetic_cases_are_deterministic_and_bounded(self):
        first = _synthetic_cases(5, 64)
        second = _synthetic_cases(5, 64)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertTrue(all(len(row["facts"]) == 64 for row in first))
        self.assertTrue(all(row["expected_supported"] is True for row in first))

    def test_report_contains_paired_generic_interpreter_metrics(self):
        report = run(repeats=1, warmup=0, synthetic_cases=1, synthetic_fact_count=8)
        self.assertEqual(report["total_cases"], report["fixture_cases"] + 1)
        for row in report["layouts"].values():
            self.assertEqual(row["generic_interpreter"]["oracle_parity"], 1.0)
            self.assertEqual(row["generic_interpreter"]["samples"], report["total_cases"])

    def test_synthetic_fact_count_outside_reasoner_contract_is_rejected(self):
        with self.assertRaises(ValueError):
            _synthetic_cases(1, MemoryLayoutReasoner.MAX_FACTS + 1)

    def test_generic_interpreter_matches_bounded_oracle_for_all_core_layouts(self):
        case = _synthetic_cases(1, 16)[0]
        reasoner = MemoryLayoutReasoner()
        for layout in reasoner.CORE_LAYOUTS:
            indices = reasoner._layout_indices(case["facts"], case["query"], layout)
            from collections import deque
            selected = [case["facts"][index] for index in indices[:3]]
            adjacency = {}
            for fact in selected:
                if fact["relation"] == case["query"]["via_relation"]:
                    adjacency.setdefault(fact["subject"], []).append(fact["object"])
            queue = deque([case["query"]["subject"]])
            visited = {case["query"]["subject"]}
            found = False
            while queue:
                node = queue.popleft()
                if node == case["query"]["object"]:
                    found = True
                    break
                for target in adjacency.get(node, []):
                    if target not in visited:
                        visited.add(target)
                        queue.append(target)
            expected = True if found else (False if len(selected) == len(case["facts"]) else None)
            actual = _generic_interpreter_reason(case["facts"], case["query"], layout=layout, read_budget=3)
            self.assertIs(actual["supported"], expected)


if __name__ == "__main__":
    unittest.main()
