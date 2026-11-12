import unittest

import torch

from src.model import TinyCharGRU


class AttentionIOTests(unittest.TestCase):
    def test_attention_path_preserves_checkpoint_parameter_shapes(self):
        baseline = TinyCharGRU(12, 8, 16)
        attended = TinyCharGRU(12, 8, 16, attention_io_mode=True)
        self.assertEqual(set(baseline.state_dict()), set(attended.state_dict()))
        for key in baseline.state_dict():
            self.assertEqual(baseline.state_dict()[key].shape, attended.state_dict()[key].shape)

    def test_input_encoder_and_output_decoder_are_separate(self):
        model = TinyCharGRU(12, 8, 16, attention_io_mode=True)
        states = model.encode_inputs(torch.tensor([[1, 2, 3, 4]]))
        self.assertEqual(tuple(states.shape), (1, 4, 16))
        self.assertEqual(tuple(model.decode_outputs(states).shape), (1, 4, 12))

    def test_attention_is_causal(self):
        torch.manual_seed(4)
        model = TinyCharGRU(12, 8, 16, attention_io_mode=True).eval()
        states = torch.randn(1, 4, 16)
        changed = states.clone(); changed[:, 3, :] += 100
        self.assertTrue(torch.allclose(model.decode_outputs(states)[:, :3],
                                       model.decode_outputs(changed)[:, :3], atol=1e-6))

    def test_cached_generation_uses_attention_correctness_path(self):
        model = TinyCharGRU(12, 8, 16, attention_io_mode=True)
        from src.model import CharTokenizer
        tokenizer = CharTokenizer.from_vocab(["<pad>", "<eos>", "<sep>", "<unk>"] + list("01234567"))
        self.assertEqual(model.generate_cached("12", tokenizer, 4), model.generate("12", tokenizer, 4))

    def test_attention_changes_sequence_mixing_without_changing_parameter_schema(self):
        torch.manual_seed(22)
        baseline = TinyCharGRU(12, 8, 16)
        attended = TinyCharGRU(12, 8, 16, attention_io_mode=True)
        attended.load_state_dict(baseline.state_dict())
        tokens = torch.tensor([[4, 5, 6, 7]])
        plain = baseline(tokens)
        mixed = attended(tokens)
        self.assertEqual(tuple(plain.shape), tuple(mixed.shape))
        self.assertFalse(torch.allclose(plain, mixed))

    def test_legacy_default_path_remains_unchanged(self):
        torch.manual_seed(9)
        model = TinyCharGRU(12, 8, 16)
        tokens = torch.tensor([[1, 2, 3]])
        expected = model.output(model.gru(model.embedding(tokens))[0])
        self.assertTrue(torch.equal(model(tokens), expected))

if __name__ == '__main__':
    unittest.main()
