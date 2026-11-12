import unittest

import torch
import torch.nn.functional as F

from src.ai.native.train_sft import (
    build_batch_evidence_weights,
    build_context_phase_weights,
    combine_priority_sources,
    weighted_completion_loss,
)
from src.foundations.learning.evidence_weighting import SourceReliabilityLedger


class EvidenceWeightedSftTests(unittest.TestCase):
    def test_no_provenance_keeps_legacy_batch_path(self):
        ledger = SourceReliabilityLedger()
        rows = [
            {"prompt": "p1", "completion": "a"},
            {"prompt": "p2", "completion": "b"},
        ]
        self.assertIsNone(build_batch_evidence_weights(rows, [0, 1], ledger))

    def test_verified_source_history_assigns_mean_one_sample_weights(self):
        ledger = SourceReliabilityLedger()
        for index in range(8):
            ledger.observe("teacher-a::v1", f"a-{index}", correct=True, verifier_id="eval")
            ledger.observe("teacher-b::v1", f"b-{index}", correct=False, verifier_id="eval")
        rows = [
            {
                "prompt": "good", "completion": "a",
                "teacher_artifact_id": "artifact-a",
                "teacher_provenance": {"teacher_id": "teacher-a", "model_version": "v1"},
                "validation": {"status": "passed", "validator": "external-eval"},
            },
            {
                "prompt": "bad", "completion": "b",
                "teacher_artifact_id": "artifact-b",
                "teacher_provenance": {"teacher_id": "teacher-b", "model_version": "v1"},
                "validation": {"status": "passed", "validator": "external-eval"},
            },
        ]
        result = build_batch_evidence_weights(rows, [0, 1], ledger)
        self.assertIsNotNone(result)
        self.assertGreater(result["weights"][0], result["weights"][1])
        self.assertAlmostEqual(sum(result["dataset_weights"]) / 2.0, 1.0, places=6)
        self.assertEqual(result["weights"], result["dataset_weights"])

    def test_single_source_batch_keeps_its_corpus_level_weight(self):
        ledger = SourceReliabilityLedger()
        for index in range(8):
            ledger.observe("teacher-a::v1", f"a-{index}", correct=True, verifier_id="eval")
            ledger.observe("teacher-b::v1", f"b-{index}", correct=False, verifier_id="eval")
        rows = [
            {
                "prompt": "good", "completion": "a",
                "teacher_artifact_id": "artifact-a",
                "teacher_provenance": {"teacher_id": "teacher-a", "model_version": "v1"},
                "validation": {"status": "passed", "validator": "external-eval"},
            },
            {
                "prompt": "bad", "completion": "b",
                "teacher_artifact_id": "artifact-b",
                "teacher_provenance": {"teacher_id": "teacher-b", "model_version": "v1"},
                "validation": {"status": "passed", "validator": "external-eval"},
            },
        ]
        first_only = build_batch_evidence_weights(rows, [0], ledger)
        second_only = build_batch_evidence_weights(rows, [1], ledger)
        self.assertGreater(first_only["weights"][0], 1.0)
        self.assertLess(second_only["weights"][0], 1.0)

    def test_context_phase_prior_applies_to_gru_batch_positions(self):
        inputs = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
        weights, summary = build_context_phase_weights(
            inputs, enabled=True, smoothing_fraction=0.0
        )
        self.assertTrue(summary["enabled"])
        self.assertEqual(summary["phases"], 5)
        self.assertEqual(summary["priorities"], [1, 1, 1, 3, 2])
        self.assertGreater(weights[0, 0], weights[0, 7])
        self.assertGreater(weights[0, 9], weights[0, 7])
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)

    def test_priority_sources_multiply_and_renormalize_separately_from_rewards(self):
        combined = combine_priority_sources([1.5, 0.75], [0.5, 1.5])
        self.assertEqual(len(combined), 2)
        self.assertAlmostEqual(sum(combined) / 2, 1.0, places=5)
        self.assertGreater(combined[1], combined[0])

    def test_token_phase_weights_affect_loss_but_not_token_count_denominator(self):
        logits = torch.zeros((1, 2, 2), requires_grad=True)
        targets = torch.tensor([[0, 1]])
        mask = torch.tensor([[True, True]])
        baseline = weighted_completion_loss(logits, targets, mask, [1.0])
        biased = weighted_completion_loss(
            logits, targets, mask, [1.0],
            token_weights=torch.tensor([[1.5, 0.5]]),
        )
        self.assertLess(float(biased.detach()), float(baseline.detach()) + 1e-6)
        self.assertGreater(float(biased.detach()), float(baseline.detach()) - 1e-6)

    def test_equal_weights_match_existing_global_token_mean(self):
        torch.manual_seed(7)
        logits = torch.randn(2, 3, 5, requires_grad=True)
        targets = torch.tensor([[1, 2, 0], [2, 0, 0]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        expected = F.cross_entropy(logits[mask], targets[mask])
        actual = weighted_completion_loss(logits, targets, mask, [1.0, 1.0])
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=1e-6))

    def test_weighted_loss_changes_gradient_without_mutating_inputs(self):
        torch.manual_seed(11)
        logits = torch.randn(2, 2, 3, requires_grad=True)
        targets = torch.tensor([[0, 0], [2, 2]])
        mask = torch.ones((2, 2), dtype=torch.bool)
        before = logits.detach().clone()
        weighted = weighted_completion_loss(logits, targets, mask, [1.5, 0.5])
        unweighted = weighted_completion_loss(logits, targets, mask, [1.0, 1.0])
        self.assertFalse(torch.allclose(weighted, unweighted))
        weighted.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.equal(before, logits.detach()))

    def test_invalid_weights_are_rejected(self):
        logits = torch.randn(2, 2, 3)
        targets = torch.tensor([[0, 0], [2, 2]])
        mask = torch.ones((2, 2), dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "one value per"):
            weighted_completion_loss(logits, targets, mask, [1.0])
        with self.assertRaisesRegex(ValueError, "finite values"):
            weighted_completion_loss(logits, targets, mask, [2.5, 0.0])


if __name__ == "__main__":
    unittest.main()
