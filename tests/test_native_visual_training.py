from __future__ import annotations

import unittest

import numpy as np
import torch

from src.ai.native.model import ByteTokenizer, TinyCharGRU
from src.ai.native.visual_training import (
    build_visual_batch,
    encode_visual_target,
    rasterize_synthetic_scene,
    train_visual_batch,
)
from src.foundations.graphics.synthetic_dataset import iter_synthetic_scenes


class NativeVisualTrainingTests(unittest.TestCase):
    def test_synthetic_scene_rasterizes_to_deterministic_rgb_tensor(self):
        sample = next(iter_synthetic_scenes(count=1, seed=51))
        first = rasterize_synthetic_scene(sample, output_size=64)
        second = rasterize_synthetic_scene(sample, output_size=64)
        self.assertEqual(first.shape, (3, 64, 64))
        self.assertEqual(first.dtype, np.uint8)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(np.unique(first.reshape(3, -1), axis=1).shape[1], 2)

    def test_visual_target_is_compact_and_contains_region_structure(self):
        sample = next(iter_synthetic_scenes(count=1, seed=52))
        target = encode_visual_target(sample)
        self.assertIn("B", target)
        self.assertIn("L", target)
        self.assertIn("R", target)
        self.assertLess(len(ByteTokenizer().encode(target)), 256)

    def test_visual_batch_runs_through_shared_gru_and_updates_shared_output(self):
        torch.manual_seed(9)
        samples = list(iter_synthetic_scenes(count=2, seed=53))
        tokenizer = ByteTokenizer()
        images, targets = build_visual_batch(samples, tokenizer, patch_size=8)
        self.assertEqual(tuple(images.shape), (2, 3, 128, 128))
        self.assertEqual(tuple(targets.shape), (2, 256))
        model = TinyCharGRU(
            tokenizer.vocab_size, embedding_dim=8, hidden_dim=12,
            multimodal_enabled=True, visual_patch_size=8,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        before_gru = model.gru.weight_ih_l0.detach().clone()
        before_output = model.output.weight.detach().clone()
        metrics = train_visual_batch(model, images, targets, optimizer)
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertGreater(metrics["target_tokens"], 0)
        self.assertFalse(torch.equal(before_gru, model.gru.weight_ih_l0))
        self.assertFalse(torch.equal(before_output, model.output.weight))

    def test_visual_batch_rejects_targets_that_exceed_patch_sequence(self):
        sample = next(iter_synthetic_scenes(count=1, seed=54))
        sample["labels"]["regions"] = sample["labels"]["regions"] * 100
        with self.assertRaisesRegex(ValueError, "patch sequence"):
            build_visual_batch([sample], ByteTokenizer(), patch_size=32)


if __name__ == "__main__":
    unittest.main()
