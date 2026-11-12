import unittest

import torch

from src.model import EOS_ID, SEP_ID, CharTokenizer, TinyCharGRU
from src.foundations.learning.evidence_weighting import estimate_meta_sample_weights


class MetaWeightingGruCompatibilityTests(unittest.TestCase):
    def test_meta_update_runs_on_the_active_tiny_char_gru(self):
        rows = [("Q: 1", "2"), ("Q: 2", "3"), ("Q: 3", "4"), ("Q: 4", "5")]
        tokenizer = CharTokenizer.from_texts([prompt + answer for prompt, answer in rows])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=8, hidden_dim=12)

        def encode(selected):
            encoded = []
            for prompt, answer in selected:
                prefix = tokenizer.encode(prompt) + [SEP_ID]
                completion = tokenizer.encode(answer) + [EOS_ID]
                sequence = prefix + completion
                encoded.append((sequence[:-1], sequence[1:], len(prefix) - 1))
            width = max(len(inputs) for inputs, _, _ in encoded)
            inputs = torch.zeros((len(encoded), width), dtype=torch.long)
            targets = torch.zeros((len(encoded), width), dtype=torch.long)
            mask = torch.zeros((len(encoded), width), dtype=torch.bool)
            for index, (input_ids, target_ids, first_target) in enumerate(encoded):
                inputs[index, :len(input_ids)] = torch.tensor(input_ids)
                targets[index, :len(target_ids)] = torch.tensor(target_ids)
                mask[index, first_target:len(input_ids)] = True
            return inputs, targets, mask

        train = encode(rows[:2])
        proxy = encode(rows[2:])
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        result = estimate_meta_sample_weights(
            model, *train, *proxy, inner_learning_rate=1e-4, meta_learning_rate=10000.0
        )
        self.assertEqual(len(result["weights"]), 2)
        self.assertIn(result["reason"], ("meta_objective_improved", "no_meta_improvement"))
        self.assertTrue(all(torch.isfinite(torch.tensor(result["weights"]))))
        if result["used"]:
            self.assertGreater(result["meta_improvement"], 0.0)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))


if __name__ == "__main__":
    unittest.main()
