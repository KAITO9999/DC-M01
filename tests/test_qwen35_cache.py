import unittest
from unittest.mock import patch

import numpy as np

from src.qwen35_cache import Qwen35LayerState, Qwen35StateCache


def _text_config():
    return {
        "hidden_size": 1024, "num_hidden_layers": 2,
        "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 256, "linear_num_key_heads": 16,
        "linear_num_value_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "attn_output_gate": True,
        "layer_types": ["linear_attention", "full_attention"],
    }


def _manifest():
    return {
        "schema_version": 1, "source_sha256": "a" * 64,
        "layer_count": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "layers": [
            {"layer": 0, "linear_attention": 4, "full_attention": 0},
            {"layer": 1, "linear_attention": 0, "full_attention": 4},
        ],
        "tensor_shapes": {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": [6144, 1024],
            "model.language_model.layers.0.linear_attn.conv1d.weight": [6144, 1, 4],
            "model.language_model.layers.0.linear_attn.in_proj_z.weight": [2048, 1024],
            "model.language_model.layers.0.linear_attn.A_log": [16],
            "model.language_model.layers.0.linear_attn.out_proj.weight": [1024, 2048],
            "model.language_model.layers.1.self_attn.q_proj.weight": [4096, 1024],
            "model.language_model.layers.1.self_attn.k_proj.weight": [512, 1024],
            "model.language_model.layers.1.self_attn.v_proj.weight": [512, 1024],
            "model.language_model.layers.1.self_attn.o_proj.weight": [1024, 2048],
        },
    }


class Qwen35StateCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = Qwen35StateCache(
            ["linear_attention", "full_attention"], 1, 2, 3, 4, 10, 3, 2, 3, 4
        )

    def test_initializes_only_state_for_each_layer_kind(self):
        linear = self.cache.layer_state(0)
        full = self.cache.layer_state(1)
        self.assertEqual(linear.recurrent.shape, (1, 2, 3, 4))
        self.assertEqual(linear.conv_history.shape, (1, 10, 2))
        self.assertIsNone(linear.key_cache)
        self.assertIsNone(full.recurrent)
        self.assertIsNone(full.conv_history)
        self.assertEqual(full.key_cache.shape, (1, 0, 2, 3))
        self.assertEqual(full.value_cache.shape, (1, 0, 2, 4))

    def test_linear_layer_exposes_direct_recurrent_step(self):
        output = self.cache.apply_linear_attention_step(
            0,
            query=np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32),
            key=np.array([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float32),
            value=np.array([[[2.0, -1.0, 3.0, 4.0], [1.0, 2.0, -3.0, 0.5]]], dtype=np.float32),
            log_decay=0.0,
            beta=0.5,
        )
        self.assertEqual(output.shape, (1, 2, 4))
        state = self.cache.layer_state(0).recurrent
        self.assertGreater(float(np.abs(state).sum()), 0.0)
        self.assertEqual(self.cache.inspect_layer_state(0)["owner"], "dcm_qwen35_state_cache")

    def test_linear_layer_updates_convolution_history_and_delta_state_atomically(self):
        output, conv_output = self.cache.apply_linear_attention_block_step(
            0,
            current=np.arange(10, dtype=np.float32).reshape(1, 10) / 10.0,
            kernel_weights=np.ones((10, 3), dtype=np.float32),
            project_qkv=lambda _conv: (
                np.ones((1, 2, 3), dtype=np.float32),
                np.ones((1, 2, 3), dtype=np.float32),
                np.ones((1, 2, 4), dtype=np.float32),
            ),
            log_decay=0.0,
            beta=0.5,
        )
        self.assertEqual(output.shape, (1, 2, 4))
        self.assertEqual(conv_output.shape, (1, 10))
        self.assertGreater(float(np.abs(self.cache.layer_state(0).conv_history).sum()), 0.0)

    def test_linear_block_repeats_query_and_key_heads_to_value_head_count(self):
        cache = Qwen35StateCache(
            ["linear_attention"], 1, 2, 3, 4, 14, 3, 2, 3, 4,
            num_key_heads=1,
        )
        output, _ = cache.apply_linear_attention_block_step(
            0, current=np.ones((1, 14), dtype=np.float32),
            kernel_weights=np.ones((14, 3), dtype=np.float32),
            project_qkv=lambda _conv: (
                np.ones((1, 1, 3), dtype=np.float32),
                np.ones((1, 1, 3), dtype=np.float32),
                np.ones((1, 2, 4), dtype=np.float32),
            ),
            log_decay=0.0, beta=0.5,
        )
        self.assertEqual(output.shape, (1, 2, 4))

    def test_single_layer_update_clones_only_the_target_layer_state(self):
        cache = Qwen35StateCache(
            ["linear_attention"] * 20, 1, 2, 3, 4, 10, 3, 2, 3, 4,
        )
        clone_calls = []
        original_clone = Qwen35LayerState.clone

        def counted_clone(state):
            clone_calls.append(state.kind)
            return original_clone(state)

        with patch.object(Qwen35LayerState, "clone", counted_clone):
            cache.apply_linear_attention_block_step(
                7, current=np.ones((1, 10), dtype=np.float32),
                kernel_weights=np.ones((10, 3), dtype=np.float32),
                project_qkv=lambda _conv: (
                    np.ones((1, 2, 3), dtype=np.float32),
                    np.ones((1, 2, 3), dtype=np.float32),
                    np.ones((1, 2, 4), dtype=np.float32),
                ),
                log_decay=0.0, beta=0.5,
            )
        self.assertEqual(len(clone_calls), 1)

    def test_linear_block_step_rolls_back_both_states_when_delta_update_fails(self):
        before = self.cache.fingerprint()
        with self.assertRaises(ValueError):
            self.cache.apply_linear_attention_block_step(
                0,
                current=np.ones((1, 10), dtype=np.float32),
                kernel_weights=np.ones((10, 3), dtype=np.float32),
                project_qkv=lambda _conv: (
                    np.ones((1, 3, 3), dtype=np.float32),
                    np.ones((1, 3, 3), dtype=np.float32),
                    np.ones((1, 3, 4), dtype=np.float32),
                ),
                log_decay=0.0,
                beta=0.5,
            )
        self.assertEqual(self.cache.fingerprint(), before)

    def test_full_attention_layer_appends_kv_through_cache_api(self):
        keys, values = self.cache.append_full_attention_kv(
            1,
            np.ones((1, 2, 2, 3), dtype=np.float32),
            np.full((1, 2, 2, 4), 2.0, dtype=np.float32),
            max_seq_len=1,
        )
        self.assertEqual(keys.shape, (1, 1, 2, 3))
        self.assertEqual(values.shape, (1, 1, 2, 4))
        with self.assertRaises(ValueError):
            self.cache.append_full_attention_kv(0, keys, values)

    def test_snapshot_restore_is_deep(self):
        self.cache.layer_state(0).recurrent.fill(2.0)
        snapshot = self.cache.snapshot()
        self.cache.layer_state(0).recurrent.fill(9.0)
        self.cache.restore(snapshot)
        np.testing.assert_array_equal(self.cache.layer_state(0).recurrent, 2.0)

    def test_fingerprint_tracks_state_and_restore(self):
        initial = self.cache.fingerprint()
        snapshot = self.cache.snapshot()
        self.cache.layer_state(0).recurrent[0, 0, 0, 0] = 0.25
        self.assertNotEqual(initial, self.cache.fingerprint())
        self.cache.restore(snapshot)
        self.assertEqual(initial, self.cache.fingerprint())

    def test_cache_can_be_constructed_from_validated_conversion_manifest(self):
        manifest = _manifest()
        cache = Qwen35StateCache.from_conversion_manifest(
            manifest, text_config=_text_config(), batch_size=1,
        )
        self.assertEqual(cache.layer_types, tuple(manifest["layer_types"]))
        self.assertEqual(cache.model_fingerprint, manifest["source_sha256"])
        self.assertEqual(cache.config["dimensions"]["kv_heads"], 2)
        self.assertEqual(cache.config["dimensions"]["kv_key_dim"], 256)

    def test_cache_rejects_manifest_layer_family_disagreement(self):
        manifest = _manifest()
        manifest["layers"][0]["linear_attention"] = 0
        manifest["layers"][0]["full_attention"] = 4
        with self.assertRaisesRegex(ValueError, "family mismatch"):
            Qwen35StateCache.from_conversion_manifest(manifest, text_config=_text_config())

    def test_snapshot_is_bound_to_model_fingerprint(self):
        fingerprint_a = "a" * 64
        fingerprint_b = "b" * 64
        source = Qwen35StateCache(
            ["linear_attention"], 1, 2, 3, 4, 10, 3, 2, 3, 4,
            model_fingerprint=fingerprint_a,
        )
        snapshot = source.snapshot()
        target = Qwen35StateCache(
            ["linear_attention"], 1, 2, 3, 4, 10, 3, 2, 3, 4,
            model_fingerprint=fingerprint_b,
        )
        with self.assertRaisesRegex(ValueError, "configuration does not match"):
            target.restore(snapshot)
        self.assertEqual(source.inspect_layer_state(0)["model_fingerprint"], fingerprint_a)

    def test_restore_rejects_wrong_kv_rank_with_value_error(self):
        cache = Qwen35StateCache(
            ["full_attention"], 1, 2, 3, 4, 10, 3, 2, 3, 4,
        )
        snapshot = cache.snapshot()
        snapshot["layers"][0].key_cache = np.zeros((1, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "key cache rank"):
            cache.restore(snapshot)

    def test_model_fingerprint_must_be_sha256(self):
        with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
            Qwen35StateCache(
                ["linear_attention"], 1, 2, 3, 4, 10, 3, 2, 3, 4,
                model_fingerprint="invalid",
            )

    def test_kind_and_snapshot_validation(self):
        with self.assertRaises(ValueError):
            self.cache.layer_state(1, expected_kind="linear_attention")
        with self.assertRaises(ValueError):
            self.cache.restore({"layer_types": ["full_attention"]})

    def test_transaction_rolls_back_on_error_and_commits_on_success(self):
        before = self.cache.fingerprint()
        with self.assertRaisesRegex(RuntimeError, "abort"), self.cache.transaction():
            self.cache.layer_state(0).recurrent.fill(5.0)
            raise RuntimeError("abort")
        self.assertEqual(before, self.cache.fingerprint())
        with self.cache.transaction():
            self.cache.layer_state(0).recurrent.fill(5.0)
        self.assertNotEqual(before, self.cache.fingerprint())

    def test_invalid_type_or_dimensions(self):
        with self.assertRaises(ValueError):
            Qwen35StateCache(["unknown"], 1, 2, 3, 4, 10, 3, 2, 3, 4)
        with self.assertRaises(ValueError):
            Qwen35StateCache(["linear_attention"], 0, 2, 3, 4, 10, 3, 2, 3, 4)


if __name__ == "__main__":
    unittest.main()
