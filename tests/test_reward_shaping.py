import unittest

from src.reward import apply_success_latency_decay, score_answer


class RewardShapingTests(unittest.TestCase):
    def test_success_reward_uses_the_requested_piecewise_linear_schedule(self):
        anchors = [
            (0, 1.0), (10_000, 1.0), (30_000, 0.8), (60_000, 0.6),
            (600_000, 0.5), (1_200_000, 0.4), (2_400_000, 0.3), (3_600_000, 0.2),
        ]
        for elapsed_ms, expected in anchors:
            with self.subTest(elapsed_ms=elapsed_ms):
                self.assertAlmostEqual(
                    apply_success_latency_decay(1.0, elapsed_ms=elapsed_ms)['latency_multiplier'],
                    expected, places=6,
                )
        self.assertAlmostEqual(apply_success_latency_decay(1.0, elapsed_ms=20_000)['latency_multiplier'], 0.9)
        self.assertAlmostEqual(apply_success_latency_decay(1.0, elapsed_ms=45_000)['latency_multiplier'], 0.7)
        self.assertAlmostEqual(apply_success_latency_decay(1.0, elapsed_ms=330_000)['latency_multiplier'], 0.55)
        self.assertAlmostEqual(apply_success_latency_decay(1.0, elapsed_ms=3_600_000)['adjusted_reward'], 0.2)
        self.assertAlmostEqual(apply_success_latency_decay(1.0, elapsed_ms=7_200_000)['adjusted_reward'], 0.2)

    def test_latency_decay_does_not_change_failure_or_zero_reward(self):
        self.assertEqual(apply_success_latency_decay(-0.5, elapsed_ms=600_000)['adjusted_reward'], -0.5)
        self.assertEqual(apply_success_latency_decay(0.0, elapsed_ms=600_000)['adjusted_reward'], 0.0)

    def test_latency_decay_rejects_invalid_measurements(self):
        for elapsed in (-1, float('nan'), float('inf'), True):
            with self.subTest(elapsed=elapsed), self.assertRaises(ValueError):
                apply_success_latency_decay(1.0, elapsed_ms=elapsed)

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
