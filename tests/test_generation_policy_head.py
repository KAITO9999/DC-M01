import unittest

import torch
from torch.nn.utils.rnn import pad_sequence

from src.ai.native.generation_policy_head import (
    FALLBACK_POLICY,
    POLICY_LABELS,
    GenerationPolicyHead,
    decode_policy_logits,
    encode_policy_label,
)
from src.ai.native.model import PAD_ID, SEP_ID, CharTokenizer, TinyCharGRU


class GenerationPolicyHeadTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer.from_texts([
            "repeat identical output", "make distinct progress", "prompt"
        ])
        self.model = TinyCharGRU(
            self.tokenizer.vocab_size,
            embedding_dim=4,
            hidden_dim=6,
            attention_io_mode=True,
        )
        self.head = GenerationPolicyHead(hidden_dim=6)

    def test_encodes_policy_as_a_typed_class_not_generated_text(self):
        self.assertEqual(POLICY_LABELS, ("allow_repetition", "prefer_progress"))
        self.assertEqual(encode_policy_label("allow_repetition"), 0)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            encode_policy_label("balanced")

    def test_forward_returns_two_logits_from_shared_gru_state(self):
        rows = [
            torch.tensor(self.tokenizer.encode("repeat identical output") + [SEP_ID]),
            torch.tensor(self.tokenizer.encode("make distinct progress") + [SEP_ID]),
        ]
        inputs = pad_sequence(rows, batch_first=True, padding_value=PAD_ID)
        before = {key: value.detach().clone() for key, value in self.model.state_dict().items()}

        logits = self.head(self.model, inputs)

        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_prediction_returns_bounded_confidence_and_policy_name(self):
        prompt = torch.tensor([self.tokenizer.encode("repeat identical output") + [SEP_ID]])
        result = self.head.predict(self.model, prompt)
        self.assertIn(result["raw_mode"], POLICY_LABELS)
        self.assertIn(result["mode"], (*POLICY_LABELS, FALLBACK_POLICY))
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(set(result["probabilities"]), set(POLICY_LABELS))
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)

    def test_uncertain_decision_falls_back_to_balanced(self):
        result = decode_policy_logits(torch.tensor([0.0, 0.0]))
        self.assertEqual(result["mode"], "balanced")
        self.assertTrue(result["fallback_used"])

    def test_medium_confidence_falls_back_to_neutral_policy(self):
        result = decode_policy_logits(torch.tensor([2.0, 0.0]))
        self.assertGreater(result["confidence"], 0.8)
        self.assertLess(result["confidence"], 0.95)
        self.assertEqual(result["mode"], "balanced")
        self.assertTrue(result["fallback_used"])

    def test_confident_decision_uses_only_a_typed_policy_id(self):
        result = decode_policy_logits(torch.tensor([4.0, -4.0]))
        self.assertEqual(result["mode"], "allow_repetition")
        self.assertFalse(result["fallback_used"])

    def test_last_non_padding_state_makes_batch_padding_invariant(self):
        short = torch.tensor(self.tokenizer.encode("repeat identical output") + [SEP_ID])
        long = torch.tensor(self.tokenizer.encode("make distinct progress") + [SEP_ID])
        alone = short.unsqueeze(0)
        together = pad_sequence([short, long], batch_first=True, padding_value=PAD_ID)

        alone_logits = self.head(self.model, alone)[0]
        together_logits = self.head(self.model, together)[0]

        self.assertTrue(torch.allclose(alone_logits, together_logits, atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
