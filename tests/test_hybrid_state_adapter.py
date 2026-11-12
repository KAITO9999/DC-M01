from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.ai.native.hybrid_state_adapter import HybridStateError, Qwen35HybridStateAdapter


MODEL_FINGERPRINT = hashlib.sha256(b"custom qwen35 teacher").hexdigest()


def make_cache():
    linear = SimpleNamespace(
        conv_states={0: np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float16)},
        recurrent_states={0: np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)},
    )
    full = SimpleNamespace(
        keys=np.arange(12, dtype=np.float16).reshape(1, 3, 2, 2),
        values=np.arange(18, dtype=np.float32).reshape(1, 3, 2, 3),
    )
    cache = SimpleNamespace(layers=[linear, full])
    return cache


class Qwen35HybridStateAdapterTests(unittest.TestCase):
    def adapter(self, root, fingerprint=MODEL_FINGERPRINT):
        return Qwen35HybridStateAdapter(
            root,
            layer_types=("linear_attention", "full_attention"),
            model_fingerprint=fingerprint,
        )

    def test_capture_restore_roundtrip_preserves_every_tensor_bit_and_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "states"
            adapter = self.adapter(root)
            cache = make_cache()
            before = [
                cache.layers[0].conv_states[0].copy(),
                cache.layers[0].recurrent_states[0].copy(),
                cache.layers[1].keys.copy(),
                cache.layers[1].values.copy(),
            ]

            captured = adapter.capture(cache, state_id="turn_001")
            self.assertEqual(captured["segments"], 4)
            self.assertEqual(captured["placement_count"], 4)
            self.assertEqual(captured["precision_policy"], "exact_source_dtype_no_quantization")
            self.assertEqual(
                {row["address"]["desk"] for row in adapter.workbench.list_placements()},
                {"DYNAMIC"},
            )

            cache.layers[0].conv_states[0].fill(0)
            cache.layers[0].recurrent_states[0].fill(-99)
            cache.layers[1].keys.fill(77)
            cache.layers[1].values.fill(-33)

            restored = self.adapter(root)
            result = restored.restore(cache, state_id="turn_001")
            self.assertEqual(result["restored_segments"], 4)
            self.assertEqual(len(restored.workbench.list_placements(desk="DYNAMIC")), 4)
            for actual, expected in zip(
                [
                    cache.layers[0].conv_states[0],
                    cache.layers[0].recurrent_states[0],
                    cache.layers[1].keys,
                    cache.layers[1].values,
                ],
                before,
            ):
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual.dtype, expected.dtype)

    def test_integrity_failure_does_not_partially_mutate_live_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "states"
            cache = make_cache()
            self.adapter(root).capture(cache, state_id="integrity")
            manifest_path = root / "integrity" / "manifest.json"
            import json
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            state_file = root / "integrity" / manifest["state_segments"][0]["file"]
            state_file.write_bytes(b"tampered")
            cache = make_cache()
            cache.layers[0].conv_states[0].fill(42)
            before = cache.layers[0].conv_states[0].copy()

            with self.assertRaises(HybridStateError):
                self.adapter(root).restore(cache, state_id="integrity")
            np.testing.assert_array_equal(cache.layers[0].conv_states[0], before)

    def test_model_fingerprint_mismatch_refuses_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "states"
            self.adapter(root).capture(make_cache(), state_id="model_bound")
            with self.assertRaisesRegex(HybridStateError, "fingerprint mismatch"):
                self.adapter(root, hashlib.sha256(b"other model").hexdigest()).restore(
                    make_cache(), state_id="model_bound"
                )

    def test_capture_rejects_path_traversal_and_duplicate_snapshot_id(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = self.adapter(Path(directory) / "states")
            with self.assertRaises(ValueError):
                adapter.capture(make_cache(), state_id="../escape")
            adapter.capture(make_cache(), state_id="same")
            with self.assertRaises(FileExistsError):
                adapter.capture(make_cache(), state_id="same")

    def test_cache_layout_mismatch_is_rejected_before_state_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = self.adapter(Path(directory) / "states")
            bad_cache = SimpleNamespace(layers=[SimpleNamespace()])
            with self.assertRaisesRegex(HybridStateError, "layer count"):
                adapter.capture(bad_cache, state_id="bad")


if __name__ == "__main__":
    unittest.main()
