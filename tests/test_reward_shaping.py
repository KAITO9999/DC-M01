import unittest

from src.reward import score_answer


class RewardShapingTests(unittest.TestCase):
    def test_exact_answer_is_best(self):
        self.assertGreater(score_answer('42','42')['total_reward'], score_answer('41','42')['total_reward'])

    def test_far_numeric_answer_gets_strong_distance_penalty(self):
        far = score_answer('75', '7')
        near = score_answer('8', '7')
        self.assertGreater(far['far_error_penalty'], near['far_error_penalty'])
        self.assertGreaterEqual(far['far_error_penalty'], 0.7)

    def test_numeric_distance_overrides_deceptive_character_similarity(self):
        misleading = score_answer('75', '7')
        near = score_answer('8', '7')
        self.assertGreater(misleading['character_similarity'], near['character_similarity'])
        self.assertLess(misleading['total_reward'], near['total_reward'])

    def test_repetition_penalty_is_capped(self):
        self.assertEqual(score_answer('55','100', repeated_wrong_count=100)['repeat_penalty'], 0.2)

    def test_correct_answer_never_gets_error_penalty(self):
        result = score_answer('100','100', repeated_wrong_count=20)
        self.assertEqual(result['repeat_penalty'], 0.0)
        self.assertEqual(result['far_error_penalty'], 0.0)

    def test_non_numeric_strings_use_normalized_edit_distance(self):
        near = score_answer('cat', 'car')
        far = score_answer('xyzxyz', 'cat')
        self.assertGreater(far['far_error_penalty'], near['far_error_penalty'])

if __name__ == '__main__':
    unittest.main()
