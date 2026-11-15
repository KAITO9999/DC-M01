from __future__ import annotations

import unittest

import torch

from src.ai.native.model import TinyCharGRU
from src.foundations.compute.adaptive_width import (
    benchmark_gru_width_candidates,
    estimate_gru_training_memory_bytes,
    select_width_candidate,
)


class AdaptiveWidthTests(unittest.TestCase):
    def test_memory_estimate_increases_with_hidden_width(self):
        small = estimate_gru_training_memory_bytes(
            vocab_size=260, embedding_dim=64, hidden_dim=64,
            batch_size=2, sequence_length=32,
        )
        large = estimate_gru_training_memory_bytes(
            vocab_size=260, embedding_dim=64, hidden_dim=128,
            batch_size=2, sequence_length=32,
        )
        self.assertGreater(large, small)

    def test_selects_widest_measured_candidate_within_both_budgets(self):
        result = select_width_candidate(
            [
                {"hidden_dim": 64, "latency_ms": 8.0, "peak_memory_bytes": 1000},
                {"hidden_dim": 128, "latency_ms": 14.0, "peak_memory_bytes": 2000},
                {"hidden_dim": 192, "latency_ms": 24.0, "peak_memory_bytes": 3000},
            ],
            max_latency_ms=20.0,
            max_memory_bytes=2500,
        )
        self.assertEqual(result["selected_hidden_dim"], 128)
        self.assertEqual(result["rejected_candidates"], [192])
        self.assertEqual(result["selection_basis"], "largest_measured_width_within_hard_budget")

    def test_refuses_to_extrapolate_when_no_candidate_fits(self):
        with self.assertRaisesRegex(ValueError, "no measured width candidate"):
            select_width_candidate(
                [{"hidden_dim": 64, "latency_ms": 21.0, "peak_memory_bytes": 1000}],
                max_latency_ms=20.0,
                max_memory_bytes=2000,
            )

    def test_benchmark_measures_real_forward_backward_candidates(self):
        inputs = torch.tensor([[4, 5, 6]], dtype=torch.long)
        targets = torch.tensor([[5, 6, 7]], dtype=torch.long)
        mask = torch.ones_like(targets, dtype=torch.bool)
        result = benchmark_gru_width_candidates(
            model_factory=lambda width: TinyCharGRU(12, embedding_dim=4, hidden_dim=width),
            widths=[4, 8], inputs=inputs, targets=targets, mask=mask,
            vocab_size=12, embedding_dim=4, batch_size=1,
            max_latency_ms=100000.0, max_memory_bytes=1_000_000_000,
            repeats=1, warmup_steps=0,
        )
        self.assertIn(result["selected_hidden_dim"], {4, 8})
        self.assertEqual(len(result["measured_candidates"]), 2)
        self.assertEqual(result["latency_source"], "on_device_train_step_p50")

    def test_invalid_or_duplicate_candidates_are_rejected(self):
        with self.assertRaises(ValueError):
            select_width_candidate(
                [{"hidden_dim": 64, "latency_ms": 1.0, "peak_memory_bytes": 1},
                 {"hidden_dim": 64, "latency_ms": 1.0, "peak_memory_bytes": 1}],
                max_latency_ms=2.0,
                max_memory_bytes=2,
            )


if __name__ == "__main__":
    unittest.main()
