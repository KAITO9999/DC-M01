import tempfile
import unittest
from pathlib import Path

from src.curiosity import (
    CuriosityController,
    CuriosityMemoryStore,
    execute_local_action,
)


class CuriosityPlanningTests(unittest.TestCase):
    def test_unknown_problem_gets_information_seeking_actions(self):
        controller = CuriosityController()
        plan = controller.plan(
            "未知の条件AとBが結果にどう影響するか分からない。仮説を比較したい",
            uncertainty=0.9,
            novelty=0.9,
            budget=5,
        )
        actions = {item["action"] for item in plan["selected_actions"]}
        self.assertIn("retrieve_related_memory", actions)
        self.assertIn("decompose_problem", actions)
        self.assertIn("seek_counterexample", actions)
        self.assertIn("design_discriminating_test", actions)
        self.assertEqual(plan["budget"], 5)

    def test_curiosity_is_relevance_weighted_not_just_novelty(self):
        controller = CuriosityController()
        relevant = controller.plan(
            "未知の計算方式を調べて、この問題の誤差原因を特定する",
            uncertainty=0.8,
            novelty=0.9,
            budget=5,
        )
        irrelevant = controller.plan(
            "無関係な珍しい話題を探索する",
            uncertainty=0.9,
            novelty=1.0,
            relevance=0.05,
            budget=5,
        )
        self.assertGreater(
            relevant["selected_actions"][0]["score"],
            irrelevant["selected_actions"][0]["score"],
        )
        self.assertFalse(irrelevant["selected_actions"][0]["score"] > 0.5)

    def test_repeated_unproductive_actions_are_suppressed(self):
        controller = CuriosityController()
        problem = "未知の条件を理解し、仮説を検証する"
        first = controller.plan(problem, uncertainty=0.9, novelty=0.9, budget=5)
        repeated = controller.plan(problem, uncertainty=0.9, novelty=0.9, budget=5)
        self.assertEqual(first["selected_actions"][0]["action"], repeated["selected_actions"][0]["action"])
        controller.observe(
            first["selected_actions"][0]["id"],
            outcome="同じ検索を繰り返したが新情報なし",
            validated=True,
            information_gain=0.0,
            capability_gain=0.0,
        )
        after = controller.plan(problem, uncertainty=0.9, novelty=0.9, budget=5)
        self.assertNotEqual(
            first["selected_actions"][0]["action"],
            after["selected_actions"][0]["action"],
        )

    def test_plan_rejects_invalid_budget_and_signals(self):
        controller = CuriosityController()
        with self.assertRaises(ValueError):
            controller.plan("test", budget=0)
        with self.assertRaises(ValueError):
            controller.plan("test", uncertainty=1.2)

    def test_action_observation_requires_validation_before_learning(self):
        controller = CuriosityController()
        action = controller.plan("未知の問題を調べる", budget=1)["selected_actions"][0]
        before = controller.action_value(action["action"])
        result = controller.observe(
            action["id"], outcome="未検証の推測", validated=False,
            information_gain=1.0, capability_gain=1.0,
        )
        self.assertFalse(result["learned"])
        self.assertEqual(controller.action_value(action["action"]), before)

    def test_verified_learning_progress_updates_action_value(self):
        controller = CuriosityController()
        action = controller.plan("未知の問題を調べる", budget=1)["selected_actions"][0]
        result = controller.observe(
            action["id"], outcome="独立した確認で新しい制約を発見",
            validated=True, information_gain=0.8, capability_gain=0.6,
        )
        self.assertTrue(result["learned"])
        self.assertGreater(controller.action_value(action["action"]), 0.0)


    def test_local_exploration_executes_memory_and_decomposition_without_external_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            from src.problem_solving import SpecialistMemoryStore
            store = SpecialistMemoryStore(Path(directory) / "specialists.jsonl")
            store.add(
                "未知の条件AとBを分解する",
                resolution="AとBを分けて確認した",
                specialists=["decomposition"],
                verified=True,
            )
            memory = execute_local_action(
                "retrieve_related_memory", "未知の条件AとBを分解する",
                specialist_store=store,
            )
            decomposition = execute_local_action(
                "decompose_problem", "条件Aを確認する。次に条件Bを比較する",
                specialist_store=store,
            )
            self.assertTrue(memory["validated_operation"])
            self.assertEqual(memory["match_count"], 1)
            self.assertEqual(decomposition["status"], "completed")
            self.assertFalse(decomposition["validated_operation"])

    def test_local_calculator_is_the_only_proposal_action_marked_validated(self):
        result = execute_local_action("run_safe_calculator", "計算問題: 12 + 7 = ?")
        self.assertEqual(result["result"], "19")
        self.assertTrue(result["validated_operation"])
        proposal = execute_local_action("seek_counterexample", "仮説Aは常に成立する")
        self.assertFalse(proposal["validated_operation"])
        self.assertIn("候補", proposal["note"])

    def test_self_quiz_and_transfer_exercise_support_learning_inducement(self):
        quiz = execute_local_action("self_quiz", "この概念を学習して理解を確認する")
        exercise = execute_local_action("generate_transfer_exercise", "条件Aを別条件へ応用する")
        self.assertEqual(quiz["status"], "learning_probe")
        self.assertTrue(quiz["questions"])
        self.assertEqual(exercise["status"], "learning_exercise")
        self.assertTrue(exercise["exercise"]["answer_key_required"])
        self.assertFalse(quiz["validated_operation"])
        self.assertFalse(exercise["validated_operation"])

    def test_state_is_shared_safely_between_controller_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state.json"
            first = CuriosityController(state_path=state)
            action = first.plan("未知の問題を調べる", budget=1)["selected_actions"][0]
            second = CuriosityController(state_path=state)
            result = second.observe(
                action["id"], outcome="独立した確認で新情報を得た",
                validated=True, information_gain=0.9, capability_gain=0.8,
            )
            third = CuriosityController(state_path=state)
            self.assertTrue(result["learned"])
            self.assertGreater(third.action_value(action["action"]), 0.0)

    def test_local_calculator_refuses_ambiguous_expression(self):
        result = execute_local_action("run_safe_calculator", "12 + 7 と 8 * 3")
        self.assertEqual(result["status"], "skipped")
        self.assertFalse(result["validated_operation"])
    def test_curiosity_history_persists_and_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            store = CuriosityMemoryStore(Path(directory) / "curiosity.jsonl")
            for index in range(3):
                store.append({"id": str(index), "event": "plan"})
            self.assertEqual([x["id"] for x in store.list_recent(limit=2)], ["2", "1"])


if __name__ == "__main__":
    unittest.main()
