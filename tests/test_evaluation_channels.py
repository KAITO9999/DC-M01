import unittest

from src.foundations.evaluation.model_evaluator import (
    evaluate_model_candidate,
    evaluate_model_outcome,
)
from src.foundations.evaluation.tool_evaluator import verify_tool_result
from src.self_reflection import SelfReflectionController


class EvaluationChannelTests(unittest.TestCase):
    def test_model_and_tool_results_have_distinct_authority_and_channels(self):
        model = evaluate_model_candidate("5", "4", repeated_wrong_count=2)
        tool = verify_tool_result("4", "4")
        self.assertEqual(model["evaluation_channel"], "model_candidate")
        self.assertEqual(model["authority"], "model_action_only")
        self.assertFalse(model["exact_match"])
        self.assertEqual(tool["evaluation_channel"], "tool_result_verification")
        self.assertEqual(tool["authority"], "tool_result_only")
        self.assertFalse(tool["model_reward_authoritative"])
        self.assertTrue(tool["exact_match"])
        self.assertNotEqual(model["evaluation_channel"], tool["evaluation_channel"])

    def test_worker_outcome_uses_model_channel_not_external_tool_authority(self):
        result = evaluate_model_outcome("wrong", "right", repeated_wrong_count=1)
        self.assertEqual(result["evaluation_channel"], "model_candidate")
        self.assertEqual(result["authority"], "model_action_only")
        self.assertEqual(result["reward_level"], -1.0)

    def test_directly_correct_model_answer_is_not_mislabeled_as_tool_verification(self):
        result = SelfReflectionController().solve_numeric("2 + 2", model_answer="4")
        self.assertEqual(result["status"], "direct_verified")
        self.assertFalse(result["tool_used"])
        self.assertEqual(result["verified_evaluation_channel"], "model_candidate")
        self.assertEqual(len(result["attempts"]), 1)

    def test_tool_recovery_does_not_replace_model_candidate_reward(self):
        controller = SelfReflectionController()
        result = controller.solve_numeric("2 + 2", model_answer="5", allow_tools=True)
        attempts = result["attempts"]
        self.assertEqual(attempts[0]["score"]["evaluation_channel"], "model_candidate")
        self.assertEqual(attempts[1]["score"]["evaluation_channel"], "tool_result_verification")
        self.assertEqual(result["answer"], "4")
        self.assertLess(result["agent_action_reward"], 0.0)
        self.assertEqual(result["verified_evaluation_channel"], "tool_result_verification")


if __name__ == "__main__":
    unittest.main()
