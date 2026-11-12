import unittest

from src.reward import reward_level_for_outcome, score_answer


class RewardTests(unittest.TestCase):
    def test_exact_answer_dominates_partial_similarity(self):
        exact = score_answer("42", "42")
        partial = score_answer("41", "42")
        self.assertTrue(exact["exact_match"])
        self.assertEqual(exact["correct_reward"], 1.0)
        self.assertGreater(exact["total_reward"], partial["total_reward"])
        self.assertLessEqual(partial["total_reward"], 0.1)

    def test_whitespace_is_normalized(self):
        self.assertTrue(score_answer(" 42 ", "42")["exact_match"])

    def test_non_exact_answers_never_receive_positive_reward(self):
        for prediction, target in (("41", "42"), ("7.0", "7"), ("007", "7"), ("42x", "42")):
            with self.subTest(prediction=prediction):
                self.assertLessEqual(score_answer(prediction, target)["total_reward"], 0.0)

    def test_decimal_numeric_distance_preserves_large_integer_differences(self):
        result = score_answer("9007199254740993", "9007199254740992")
        self.assertGreater(result["distance"], 0.0)
        self.assertLessEqual(result["total_reward"], 0.0)

    def test_numeric_equivalent_but_different_format_is_not_exact(self):
        result = score_answer("7.0", "7")
        self.assertFalse(result["exact_match"])
        self.assertTrue(result["numeric_equivalent_non_exact"])
        self.assertLessEqual(result["total_reward"], 0.0)

    def test_answer_length_and_repeat_count_are_validated(self):
        with self.assertRaises(ValueError):
            score_answer("x" * 2049, "x")
        with self.assertRaises(ValueError):
            score_answer("1", "1", repeated_wrong_count=True)

    def test_agent_reward_levels_require_verification_for_positive_partial_credit(self):
        self.assertEqual(reward_level_for_outcome("42", "42"), 1.0)
        self.assertEqual(reward_level_for_outcome("41", "42", verified_partial=True), 0.5)
        self.assertLessEqual(reward_level_for_outcome("41", "42"), 0.0)
        self.assertEqual(reward_level_for_outcome("", "42", execution_ok=False), -1.0)

    def test_micro_reward_is_bounded(self):
        score = score_answer("55", "100")
        self.assertGreaterEqual(score["micro_reward"], 0.0)
        self.assertLessEqual(score["micro_reward"], 1.0)
        self.assertEqual(score["correct_reward"], 0.0)
    def test_negative_repeated_wrong_count_is_rejected(self):
        with self.assertRaises(ValueError):
            score_answer("wrong", "right", repeated_wrong_count=-1)


if __name__ == "__main__":
    unittest.main()
