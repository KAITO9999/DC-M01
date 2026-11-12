from __future__ import annotations

import unittest

import numpy as np
import torch

from src.ai.native.model import ByteTokenizer, TinyCharGRU
from src.ai.native.visual_training import (
    build_visual_batch,
    encode_visual_target,
    evaluate_visual_batch,
    rasterize_synthetic_scene,
    train_visual_batch,
)
from src.foundations.graphics.synthetic_dataset import iter_synthetic_scenes


class ControlledVisualModel(torch.nn.Module):
    multimodal_enabled = True

    def __init__(self, logits):
        super().__init__()
        self.logits = logits
        self.called_in_training = []

    def forward_image_tokens(self, images):
        self.called_in_training.append(self.training)
        return self.logits.to(images.device)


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

    def test_evaluation_masks_padding_and_restores_training_state(self):
        targets = torch.tensor([[1, 2, 0], [2, 1, 0]], dtype=torch.long)
        logits = torch.zeros((2, 3, 4))
        logits[0, 0, 1] = 5
        logits[0, 1, 2] = 5
        logits[0, 2, 3] = 5  # masked padding is deliberately predicted incorrectly
        logits[1, 0, 2] = 5
        logits[1, 1, 3] = 5  # one supervised error
        logits[1, 2, 3] = 5
        model = ControlledVisualModel(logits)
        model.train()
        metrics = evaluate_visual_batch(model, torch.zeros((2, 3, 8, 8)), targets)
        self.assertEqual(metrics["token_count"], 4)
        self.assertEqual(metrics["token_correct"], 3)
        self.assertEqual(metrics["token_accuracy"], 0.75)
        self.assertEqual(metrics["exact_sequence_correct"], 1)
        self.assertEqual(metrics["exact_sequence_accuracy"], 0.5)
        self.assertFalse(model.called_in_training[-1])
        self.assertTrue(model.training)
        self.assertFalse(metrics["optimizer_step"])

    def test_evaluation_restores_eval_state_when_started_in_eval(self):
        targets = torch.tensor([[1, 0]], dtype=torch.long)
        logits = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])
        model = ControlledVisualModel(logits)
        model.eval()
        evaluate_visual_batch(model, torch.zeros((1, 3, 8, 8)), targets)
        self.assertFalse(model.training)

    def test_evaluation_rejects_empty_supervision(self):
        model = ControlledVisualModel(torch.zeros((1, 2, 4)))
        with self.assertRaisesRegex(ValueError, "supervised token"):
            evaluate_visual_batch(model, torch.zeros((1, 3, 8, 8)), torch.zeros((1, 2), dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
