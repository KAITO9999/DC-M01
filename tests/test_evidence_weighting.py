import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from src.foundations.learning.evidence_weighting import (
    BayesianEvidenceAccumulator,
    SourceReliabilityLedger,
    estimate_fast_evidence_weights,
    estimate_meta_sample_weights,
)


class EvidenceProbabilityTests(unittest.TestCase):
    def test_source_reliability_updates_only_with_verified_unique_observations(self):
        ledger = SourceReliabilityLedger()
        first = ledger.observe(
            "teacher-a", "task-1", correct=True, verifier_id="deterministic-evaluator"
        )
        repeated = ledger.observe(
            "teacher-a", "task-1", correct=True, verifier_id="deterministic-evaluator"
        )
        self.assertEqual(first, repeated)
        self.assertEqual(first["observations"], 1)
        self.assertAlmostEqual(first["probability_correct"], 2.0 / 3.0)

        updated = ledger.observe(
            "teacher-a", "task-2", correct=False, verifier_id="deterministic-evaluator"
        )
        self.assertAlmostEqual(updated["probability_correct"], 0.5)
        self.assertEqual(updated["observations"], 2)

    def test_source_reliability_rejects_unverified_feedback_and_conflicting_duplicate(self):
        ledger = SourceReliabilityLedger()
        with self.assertRaisesRegex(ValueError, "verifier_id"):
            ledger.observe("model-a", "task-1", correct=True, verifier_id="")
        ledger.observe("model-a", "task-1", correct=True, verifier_id="reviewer")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            ledger.observe("model-a", "task-1", correct=False, verifier_id="reviewer")

    def test_source_reliability_persists_prior_and_restores(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sources.json"
            ledger = SourceReliabilityLedger(path, prior_alpha=2.0, prior_beta=3.0)
            ledger.observe("teacher-a", "task-1", correct=True, verifier_id="eval")
            restored = SourceReliabilityLedger(path)
            self.assertEqual(restored.snapshot("teacher-a"), ledger.snapshot("teacher-a"))
            self.assertEqual(restored.snapshot("teacher-b")["alpha"], 2.0)
            self.assertEqual(restored.snapshot("teacher-b")["beta"], 3.0)

    def test_correlated_repetitions_do_not_multiply_probability(self):
        belief = BayesianEvidenceAccumulator(prior_probability=0.5)
        one = belief.add(
            evidence_id="a-1", correlation_group="model-family-a",
            support=1, source_reliability=0.9,
        )
        repeated = belief.add(
            evidence_id="a-2", correlation_group="model-family-a",
            support=1, source_reliability=0.9,
        )
        self.assertAlmostEqual(one["posterior_probability"], 0.9, places=6)
        self.assertAlmostEqual(repeated["posterior_probability"], 0.9, places=6)

        independent = belief.add(
            evidence_id="b-1", correlation_group="independent-tool",
            support=1, source_reliability=0.9,
        )
        self.assertGreater(independent["posterior_probability"], 0.98)

    def test_duplicate_evidence_id_is_idempotent_but_conflict_is_rejected(self):
        belief = BayesianEvidenceAccumulator(prior_probability=0.5)
        first = belief.add(
            evidence_id="same", correlation_group="source-a",
            support=1, source_reliability=0.8,
        )
        repeated = belief.add(
            evidence_id="same", correlation_group="source-a",
            support=1, source_reliability=0.8,
        )
        self.assertEqual(first, repeated)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            belief.add(
                evidence_id="same", correlation_group="source-a",
                support=-1, source_reliability=0.8,
            )

    def test_neutral_or_conflicting_independent_evidence_does_not_fake_support(self):
        belief = BayesianEvidenceAccumulator(prior_probability=0.5)
        neutral = belief.add(
            evidence_id="neutral", correlation_group="source-a",
            support=1, source_reliability=0.5,
        )
        self.assertAlmostEqual(neutral["posterior_probability"], 0.5)
        contradiction = belief.add(
            evidence_id="against", correlation_group="source-b",
            support=-1, source_reliability=0.9,
        )
        self.assertAlmostEqual(contradiction["posterior_probability"], 0.1, places=6)


    def test_fast_weights_use_source_history_and_correlation_aware_posterior(self):
        ledger = SourceReliabilityLedger()
        for index in range(8):
            ledger.observe(
                "reliable-teacher", f"good-{index}", correct=True, verifier_id="eval"
            )
        for index in range(8):
            ledger.observe(
                "unreliable-teacher", f"bad-{index}", correct=False, verifier_id="eval"
            )
        samples = [
            {"evidence": [{
                "evidence_id": "reliable-answer",
                "source_id": "reliable-teacher",
                "correlation_group": "teacher-family-a",
                "support": 1,
            }]},
            {"evidence": [{
                "evidence_id": "unreliable-answer",
                "source_id": "unreliable-teacher",
                "correlation_group": "teacher-family-b",
                "support": 1,
            }]},
        ]
        result = estimate_fast_evidence_weights(samples, ledger)
        self.assertGreater(result["probabilities"][0], 0.8)
        self.assertLess(result["probabilities"][1], 0.2)
        self.assertGreater(result["weights"][0], result["weights"][1])
        self.assertAlmostEqual(sum(result["weights"]) / 2, 1.0, places=6)
        self.assertEqual(result["missing_source_history"], 0)

    def test_fast_weights_default_to_neutral_when_source_history_is_missing(self):
        result = estimate_fast_evidence_weights(
            [{"evidence": [{
                "evidence_id": "new-source",
                "source_id": "new-teacher",
                "correlation_group": "new-family",
                "support": 1,
            }]}],
            SourceReliabilityLedger(),
        )
        self.assertEqual(result["probabilities"], [0.5])
        self.assertEqual(result["weights"], [1.0])
        self.assertEqual(result["missing_source_history"], 1)

class MetaSampleWeightingTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.model.weight.zero_()

    def test_meta_update_downweights_a_sample_that_harms_clean_proxy_loss(self):
        # x=+1 -> class 0 is deliberately corrupted; x=-1 -> class 0 is clean.
        train_inputs = torch.tensor([[[1.0]], [[-1.0]]])
        train_targets = torch.tensor([[0], [0]])
        train_mask = torch.ones_like(train_targets, dtype=torch.bool)
        proxy_inputs = torch.tensor([[[-1.0]], [[1.0]]])
        proxy_targets = torch.tensor([[0], [1]])
        proxy_mask = torch.ones_like(proxy_targets, dtype=torch.bool)
        before = {name: value.detach().clone() for name, value in self.model.state_dict().items()}

        result = estimate_meta_sample_weights(
            self.model,
            train_inputs, train_targets, train_mask,
            proxy_inputs, proxy_targets, proxy_mask,
            inner_learning_rate=0.1,
            meta_learning_rate=50.0,
        )

        self.assertTrue(result["used"])
        self.assertLess(result["weights"][0], result["weights"][1])
        self.assertAlmostEqual(sum(result["weights"]) / len(result["weights"]), 1.0, places=5)
        self.assertGreaterEqual(result["meta_improvement"], 0.0)
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))

    def test_missing_proxy_keeps_uniform_weights(self):
        inputs = torch.tensor([[[1.0]], [[-1.0]]])
        targets = torch.tensor([[0], [0]])
        mask = torch.ones_like(targets, dtype=torch.bool)
        result = estimate_meta_sample_weights(
            self.model, inputs, targets, mask,
            None, None, None,
        )
        self.assertFalse(result["used"])
        self.assertEqual(result["weights"], [1.0, 1.0])
        self.assertEqual(result["reason"], "verified_proxy_unavailable")

    def test_invalid_shapes_and_learning_rates_are_rejected(self):
        inputs = torch.tensor([[[1.0]], [[-1.0]]])
        targets = torch.tensor([[0], [0]])
        mask = torch.ones_like(targets, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "learning rate"):
            estimate_meta_sample_weights(
                self.model, inputs, targets, mask, inputs, targets, mask,
                inner_learning_rate=-1.0,
            )
        with self.assertRaises(ValueError):
            estimate_meta_sample_weights(
                self.model, inputs, targets[:1], mask, inputs, targets, mask,
            )


if __name__ == "__main__":
    unittest.main()

