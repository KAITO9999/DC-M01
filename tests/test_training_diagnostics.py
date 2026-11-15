import unittest

import torch

from src.ai.native.train_sft import clip_gradients_safely, summarize_epoch_losses


class TrainingDiagnosticsTests(unittest.TestCase):
    def test_epoch_summary_separates_language_model_and_auxiliary_losses(self):
        result = summarize_epoch_losses(
            completion_loss_sum=12.0,
            total_loss_sum=14.0,
            auxiliary_loss_sum=2.0,
            token_count=4,
        )
        self.assertEqual(result["train_loss"], 3.0)
        self.assertEqual(result["train_completion_loss"], 3.0)
        self.assertEqual(result["train_total_loss"], 3.5)
        self.assertEqual(result["train_auxiliary_loss"], 0.5)

    def test_epoch_summary_handles_zero_tokens_without_nan(self):
        result = summarize_epoch_losses(
            completion_loss_sum=0.0,
            total_loss_sum=0.0,
            auxiliary_loss_sum=0.0,
            token_count=0,
        )
        self.assertEqual(result["train_loss"], 0.0)
        self.assertEqual(result["train_total_loss"], 0.0)

    def test_gradient_guard_returns_finite_preclip_norm(self):
        parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        parameter.grad = torch.tensor([3.0, 4.0])
        norm = clip_gradients_safely([parameter], max_norm=1.0)
        self.assertAlmostEqual(norm, 5.0, places=5)
        self.assertLessEqual(float(parameter.grad.norm()), 1.00001)

    def test_gradient_guard_rejects_nonfinite_gradients(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        parameter.grad = torch.tensor([float("inf")])
        with self.assertRaises(RuntimeError):
            clip_gradients_safely([parameter], max_norm=1.0)


if __name__ == "__main__":
    unittest.main()
