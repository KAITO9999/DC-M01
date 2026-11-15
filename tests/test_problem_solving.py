import tempfile
import unittest
from pathlib import Path

from src.problem_solving import (
    CalculatorCharacterReader,
    CharacterInputExperienceStore,
    SpecialistMemoryStore,
    VirtualMoERouter,
    assess_problem,
    random_arithmetic_cases,
)


class ProblemAssessmentTests(unittest.TestCase):
    def test_problem_weight_separates_importance_from_effort(self):
        low_effort_high_impact = assess_problem(
            "停止中のバックアップが消えた", consequence=1.0,
            model_uncertainty=0.1, prior_similarity=0.9,
        )
        high_effort_low_impact = assess_problem(
            "未知の複合条件を分解して検証する " * 8,
            consequence=0.1, model_uncertainty=0.9, prior_similarity=0.0,
        )
        self.assertGreater(low_effort_high_impact["priority_score"],
                           high_effort_low_impact["priority_score"])
        self.assertGreater(high_effort_low_impact["effort_score"],
                           low_effort_high_impact["effort_score"])
        self.assertIn("verification_level", low_effort_high_impact)

    def test_unknown_problem_gets_extra_effort_and_parallel_budget(self):
        result = assess_problem(
            "未経験の複合問題: 条件Aと条件Bを分解して比較せよ",
            consequence=0.6, model_uncertainty=0.95, prior_similarity=0.0,
        )
        self.assertTrue(result["unknown_problem"])
        self.assertGreaterEqual(result["parallel_slots"], 2)
        self.assertGreaterEqual(result["verification_passes"], 2)

    def test_problem_assessment_rejects_invalid_signals(self):
        for kwargs in (
            {"consequence": -0.1},
            {"model_uncertainty": float("nan")},
            {"prior_similarity": 2.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                assess_problem("test", **kwargs)


class SpecialistMemoryTests(unittest.TestCase):
    def test_specialist_memory_recalls_similar_problems_and_preserves_text(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "specialists.jsonl")
            original = "12 + 7 を計算し、結果を検証する"
            item = store.add(
                original, task_family="arithmetic", specialists=["calculation", "verification"],
                importance=0.9, priority=0.8, verified=True, codec="tq4_proxy",
            )
            results = store.retrieve(
                "12 + 7 を計算して検証する", specialists=["calculation"], top_k=3
            )
            self.assertEqual(results[0]["id"], item["id"])
            self.assertEqual(results[0]["text"], original)
            self.assertIn("similarity", results[0])
            self.assertTrue(results[0]["raw_text_exact"])

    def test_retrieval_ranks_verified_success_and_importance_after_relevance(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "memory.jsonl")
            query = "database recovery procedure"
            weak = store.add(
                query, task_family="coding", specialists=["logic"],
                importance=0.2, priority=0.2, verified=False,
                outcome_score=-1.0, timestamp=1000, codec="fp32",
            )
            strong = store.add(
                query, task_family="coding", specialists=["logic"],
                importance=0.95, priority=0.9, verified=True,
                outcome_score=1.0, timestamp=1001, codec="fp32",
            )
            rows = store.retrieve(query, task_family="coding", now=1002, top_k=2)
            self.assertEqual(rows[0]["id"], strong["id"])
            self.assertEqual(rows[1]["id"], weak["id"])
            self.assertGreater(rows[0]["retrieval_score"], rows[1]["retrieval_score"])
            self.assertGreater(rows[0]["outcome_utility"], rows[1]["outcome_utility"])

    def test_specialist_retrieval_score_is_independent_of_timestamp_age(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "memory.jsonl")
            query = "database recovery procedure"
            old = store.add(
                query, task_family="coding", specialists=["logic"],
                importance=0.7, priority=0.6, verified=True,
                outcome_score=0.5, timestamp=1, codec="fp32",
            )
            new = store.add(
                query, task_family="coding", specialists=["logic"],
                importance=0.7, priority=0.6, verified=True,
                outcome_score=0.5, timestamp=1_000_000_000, codec="fp32",
            )
            rows = store.retrieve(query, task_family="coding", now=10**12, top_k=2)
            by_id = {row["id"]: row for row in rows}
            self.assertEqual(by_id[old["id"]]["retrieval_score"], by_id[new["id"]]["retrieval_score"])
            self.assertIsNone(by_id[old["id"]]["recency_score"])
            self.assertEqual(by_id[old["id"]]["recency_weight"], 0.0)

    def test_auto_codec_keeps_verified_and_important_records_lossless(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "memory.jsonl")
            routine = store.add(
                "未知条件AとBを比較して問題を解く", task_family="arithmetic",
                specialists=["calculation"], importance=0.3, priority=0.3,
                codec="auto",
            )
            important = store.add(
                "important verification record", task_family="logic",
                specialists=["verification"], importance=0.95, priority=0.9,
                codec="auto",
            )
            verified = store.add(
                "externally checked case", task_family="logic",
                specialists=["verification"], verified=True, codec="auto",
            )
            self.assertEqual(routine["codec"], "iq4_nl_inspired")
            self.assertGreaterEqual(routine["codec_quality"]["cosine_similarity"], 0.97)
            self.assertLessEqual(routine["codec_quality"]["relative_l2_error"], 0.18)
            self.assertEqual(important["codec"], "fp32")
            self.assertEqual(verified["codec"], "fp32")

    def test_resolution_is_saved_exactly_and_used_in_retrieval_sketch(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "memory.jsonl")
            problem = "未知条件AとBを比較して問題を解く"
            resolution = "条件Aを先に整理し、Bとの整合と反例を確認した"
            saved = store.add(
                problem, resolution=resolution, verification_method="manual-review",
                task_family="logic", specialists=["logic", "verification"],
                codec="fp32",
            )
            result = store.retrieve(problem, specialists=["logic"], top_k=1)[0]
            self.assertEqual(result["id"], saved["id"])
            self.assertEqual(result["resolution"], resolution)
            self.assertEqual(result["verification_method"], "manual-review")
            self.assertEqual(result["similarity"], 1.0)

    def test_virtual_moe_routes_to_multiple_specialists_and_parallel_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "specialists.jsonl")
            store.add("計算式 14 * 3", task_family="arithmetic",
                      specialists=["calculation"], importance=0.7, verified=True)
            store.add("条件Aなら条件B、反例も確認", task_family="logic",
                      specialists=["logic", "verification"], importance=0.8, verified=True)
            router = VirtualMoERouter()
            assessment = assess_problem(
                "未知の条件を分解し、計算 14 * 3 と論理条件Aを検証する",
                consequence=0.8, model_uncertainty=0.8, prior_similarity=0.2,
                recent_failures=1,
            )
            result = router.prepare_parallel(
                "未知の条件を分解し、計算 14 * 3 と論理条件Aを検証する",
                assessment, store, max_workers=3,
            )
            self.assertGreaterEqual(len(result["selected_experts"]), 2)
            self.assertLessEqual(result["max_workers"], 3)
            self.assertEqual(
                [x["expert"] for x in result["retrievals"]],
                result["selected_experts"],
            )
            self.assertTrue(all("memories" in x for x in result["retrievals"]))
            self.assertTrue(all("analysis" in x for x in result["retrievals"]))
            calculation = next(x for x in result["retrievals"] if x["expert"] == "calculation")
            self.assertEqual(calculation["analysis"]["result"], "42")
            decomposition = next(x for x in result["retrievals"] if x["expert"] == "decomposition")
            self.assertGreaterEqual(decomposition["analysis"]["subproblem_count"], 1)
            self.assertFalse(result["model_inference_parallelized"])

    def test_recompress_changes_sketch_codec_without_changing_problem_or_solution(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SpecialistMemoryStore(Path(directory) / "memory.jsonl")
            problem = "未知条件AとBを比較して問題を解く"
            resolution = "条件AとBを分け、反例を確認して統合した"
            saved = store.add(
                problem, resolution=resolution, task_family="logic",
                specialists=["logic", "verification"], importance=0.3,
                priority=0.3, codec="fp32",
            )
            result = store.recompress(saved["id"], codec="auto")
            self.assertTrue(result["updated"])
            self.assertIn(result["codec"], {"tq4_proxy", "iq4_nl_inspired"})
            self.assertTrue(result["raw_text_sha256_unchanged"])
            recalled = store.retrieve(problem, specialists=["logic"], top_k=1)[0]
            self.assertEqual(recalled["text"], problem)
            self.assertEqual(recalled["resolution"], resolution)
            self.assertGreaterEqual(recalled["similarity"], 0.97)
            listed = store.list_records(limit=5)
            self.assertEqual(listed[0]["id"], saved["id"])
            self.assertEqual(listed[0]["codec"], result["codec"])

    def test_router_only_learns_from_verified_outcomes(self):
        router = VirtualMoERouter()
        before = router.score("calculation", "arithmetic")
        router.observe("calculation", reward=1.0, context="arithmetic", verified=False)
        self.assertEqual(router.score("calculation", "arithmetic"), before)
        router.observe("calculation", reward=1.0, context="arithmetic", verified=True)
        self.assertGreater(router.score("calculation", "arithmetic"), before)


class CalculatorCharacterReaderTests(unittest.TestCase):
    def test_visible_characters_are_read_and_composed_before_calculation(self):
        result = CalculatorCharacterReader().execute("計算問題: 12 + 7 = ?")
        self.assertEqual(result["expression"], "12 + 7")
        self.assertEqual(result["result"], "19")
        self.assertEqual(result["trace"][-1]["sequence"], len(result["trace"]))
        self.assertEqual("".join(item["character"] for item in result["trace"]),
                         result["calculator_input"])
        self.assertTrue(result["calculator_input"])
        self.assertTrue(result["safe_calculator"])

    def test_reader_accepts_parenthesized_random_expression_from_visible_text(self):
        result = CalculatorCharacterReader().execute("計算問題: (19 * 10) / 10 = ?")
        self.assertEqual(result["calculator_input"], "(19 * 10) / 10")
        self.assertEqual(result["result"], "19")
        self.assertEqual("".join(row["character"] for row in result["trace"]), "(19 * 10) / 10")

    def test_reader_rejects_ambiguous_multiple_expressions(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            CalculatorCharacterReader().execute("12 + 7 と 8 * 3 の両方")

    def test_reader_rejects_non_arithmetic_and_dangerous_input(self):
        for text in ("hello world", "__import__('os').system('id')", ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                CalculatorCharacterReader().execute(text)


class CharacterInputExperienceTests(unittest.TestCase):
    def test_record_builds_character_action_sequence_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            reader = CalculatorCharacterReader()
            result = reader.execute("計算問題: 12 + 7 = ?")
            store = CharacterInputExperienceStore(Path(directory) / "char_actions.jsonl")
            saved = store.record(result)
            self.assertEqual(saved["calculator_input"], "12 + 7")
            self.assertEqual(saved["observed_result"], "19")
            self.assertTrue(saved["tool_result_verified"])
            self.assertEqual(
                "".join(item["character"] for item in saved["source_trace"]),
                "12 + 7",
            )
            actions = saved["target_actions"]
            self.assertEqual(
                "".join(item["character"] for item in actions if item["action"] == "TYPE_CHARACTER"),
                "12 + 7",
            )
            self.assertEqual(actions[-2]["action"], "PRESS_ENTER")
            self.assertEqual(actions[-1]["action"], "READ_CALCULATOR_RESULT")
            self.assertEqual(saved["training_status"], "pending_action_tokenizer")
            self.assertFalse(saved["checkpoint_updated"])

    def test_invalid_character_trace_is_not_accepted_as_training_data(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CharacterInputExperienceStore(Path(directory) / "char_actions.jsonl")
            result = CalculatorCharacterReader().execute("計算問題: 12 + 7 = ?")
            result["calculator_input"] = "12 + 8"
            with self.assertRaisesRegex(ValueError, "trace"):
                store.record(result)
            self.assertEqual(store.list_experiences(), [])

    def test_experience_store_lists_latest_records(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CharacterInputExperienceStore(Path(directory) / "char_actions.jsonl")
            for expression in ("2 + 3", "8 * 4"):
                store.record(CalculatorCharacterReader().execute(f"計算問題: {expression}"))
            rows = store.list_experiences(limit=1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["calculator_input"], "8 * 4")


class RandomArithmeticTests(unittest.TestCase):
    def test_random_cases_are_reproducible_and_valid(self):
        first = random_arithmetic_cases(seed=41, count=40)
        second = random_arithmetic_cases(seed=41, count=40)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 40)
        self.assertEqual(len({row["expression"] for row in first}), 40)
        self.assertTrue(all(isinstance(row["expected"], str) for row in first))

    def test_random_case_generator_rejects_unbounded_counts(self):
        for count in (0, -1, 1001):
            with self.subTest(count=count), self.assertRaises(ValueError):
                random_arithmetic_cases(seed=1, count=count)


if __name__ == "__main__":
    unittest.main()
