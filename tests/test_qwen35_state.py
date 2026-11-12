import unittest

import numpy as np

from src.qwen35_state import (
    append_attention_kv_state,
    causal_conv1d_step,
    gated_delta_step,
    zero_recurrent_state,
)


class Qwen35GatedDeltaStateTests(unittest.TestCase):
    def test_zero_state_step_matches_delta_rule_reference(self):
        q = np.array([1.0, 0.0], dtype=np.float32)
        k = np.array([0.0, 1.0], dtype=np.float32)
        v = np.array([2.0, -1.0], dtype=np.float32)
        state = zero_recurrent_state(1, 2, 2)

        output, updated = gated_delta_step(q, k, v, log_decay=0.0, beta=0.5, state=state)

        expected_state = np.outer(k, v * 0.5)
        expected_output = expected_state.T @ (q / np.sqrt(2.0))
        np.testing.assert_allclose(updated[0], expected_state, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(output, expected_output, rtol=1e-6, atol=1e-6)
        self.assertEqual(updated.dtype, np.float32)

    def test_decay_and_prediction_error_are_applied_before_state_update(self):
        q = np.array([0.0, 1.0], dtype=np.float32)
        k = np.array([1.0, 0.0], dtype=np.float32)
        v = np.array([3.0, 2.0], dtype=np.float32)
        state = np.array([[[2.0, 1.0], [0.5, -1.0]]], dtype=np.float32)
        log_decay = np.log(0.5)
        beta = 0.25

        output, updated = gated_delta_step(q, k, v, log_decay, beta, state)

        decayed = state[0] * 0.5
        prediction = decayed.T @ k
        delta = beta * (v - prediction)
        expected_state = decayed + np.outer(k, delta)
        expected_output = expected_state.T @ (q / np.sqrt(2.0))
        np.testing.assert_allclose(updated[0], expected_state, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(output, expected_output, rtol=1e-6, atol=1e-6)

    def test_multiple_heads_keep_independent_recurrent_states(self):
        q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        k = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        v = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        state = zero_recurrent_state(2, 2, 2)

        output, updated = gated_delta_step(q, k, v, [0.0, 0.0], [1.0, 1.0], state)

        np.testing.assert_allclose(updated[0], np.outer(k[0], v[0]), atol=1e-6)
        np.testing.assert_allclose(updated[1], np.outer(k[1], v[1]), atol=1e-6)
        self.assertEqual(output.shape, (2, 2))

    def test_rejects_invalid_shapes_and_non_finite_controls(self):
        state = zero_recurrent_state(1, 2, 2)
        with self.assertRaises(ValueError):
            gated_delta_step([1.0], [1.0, 0.0], [1.0, 2.0], 0.0, 0.5, state)
        with self.assertRaises(ValueError):
            gated_delta_step([1.0, 0.0], [1.0, 0.0], [1.0, 2.0], float("nan"), 0.5, state)
        with self.assertRaises(ValueError):
            gated_delta_step([1.0, 0.0], [1.0, 0.0], [1.0, 2.0], 0.0, 1.1, state)
        with self.assertRaises(ValueError):
            gated_delta_step([1.0, 0.0], [1.0, 0.0], [1.0, 2.0], 0.0, 0.5, np.zeros((2, 2)))

    def test_does_not_mutate_input_state(self):
        state = np.ones((1, 2, 2), dtype=np.float32)
        before = state.copy()
        gated_delta_step([1.0, 0.0], [0.0, 1.0], [2.0, 3.0], 0.0, 0.5, state)
        np.testing.assert_array_equal(state, before)


class Qwen35AuxiliaryStateTests(unittest.TestCase):
    def test_causal_conv_step_updates_history_and_matches_direct_window(self):
        current = np.array([2.0, -1.0], dtype=np.float32)
        history = np.array([[1.0, 0.0], [3.0, 2.0]], dtype=np.float32)
        weights = np.array([[0.5, 1.0, -0.5], [1.0, -1.0, 0.25]], dtype=np.float32)
        bias = np.array([0.1, -0.2], dtype=np.float32)

        output, next_history = causal_conv1d_step(current, weights, history, bias)

        window = np.concatenate((history, current[:, None]), axis=1)
        preactivation = np.sum(window * weights, axis=1) + bias
        expected = preactivation / (1.0 + np.exp(-preactivation))
        np.testing.assert_allclose(output, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(next_history, np.array([[0.0, 2.0], [2.0, -1.0]], dtype=np.float32))
        np.testing.assert_array_equal(history, np.array([[1.0, 0.0], [3.0, 2.0]], dtype=np.float32))

    def test_causal_conv_supports_kernel_width_one(self):
        output, history = causal_conv1d_step([2.0], [[3.0]], np.zeros((1, 0), dtype=np.float32), activation="linear")
        np.testing.assert_allclose(output, [6.0])
        self.assertEqual(history.shape, (1, 0))

    def test_kv_cache_append_and_window_limit(self):
        old_key = np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3)
        old_value = np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2)
        new_key = np.full((1, 1, 2, 3), 20.0, dtype=np.float32)
        new_value = np.full((1, 1, 2, 2), 30.0, dtype=np.float32)

        keys, values = append_attention_kv_state(old_key, old_value, new_key, new_value, max_seq_len=2)

        self.assertEqual(keys.shape, (1, 2, 2, 3))
        self.assertEqual(values.shape, (1, 2, 2, 2))
        np.testing.assert_array_equal(keys[:, -1], new_key[:, 0])
        np.testing.assert_array_equal(values[:, -1], new_value[:, 0])
        np.testing.assert_array_equal(old_key, np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3))

    def test_kv_cache_rejects_incompatible_layout(self):
        with self.assertRaises(ValueError):
            append_attention_kv_state(
                np.zeros((1, 2, 3, 4)), np.zeros((1, 2, 2, 4)),
                np.zeros((1, 1, 3, 4)), np.zeros((1, 1, 2, 4)),
            )


if __name__ == "__main__":
    unittest.main()
