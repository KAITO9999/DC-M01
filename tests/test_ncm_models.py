import unittest

import torch

from src.ai.native.ncm_models import (
    MultiscaleResidualVQCodec,
    SharedGRUHierarchicalGenerator,
    corrupt_discrete_codes,
    hierarchical_code_loss,
)


class NCMCodecTests(unittest.TestCase):
    def build_codec(self, *, nested_dropout=False):
        torch.manual_seed(13)
        return MultiscaleResidualVQCodec(
            vocab_size=260, latent_dim=16, codebook_sizes=(32, 32, 32, 32),
            level_fractions=(0.125, 0.25, 0.5, 1.0),
            compression_factor=4, nested_dropout=nested_dropout,
            max_sequence_length=128,
        )

    def test_full_encode_decode_preserves_multiscale_code_contract(self):
        codec = self.build_codec()
        tokens = torch.randint(4, 260, (2, 64), dtype=torch.long)
        codes = codec.encode_codes(tokens)
        self.assertEqual([tuple(item.shape) for item in codes], [(2, 2), (2, 4), (2, 8), (2, 16)])
        logits = codec.decode_codes(codes, sequence_length=64)
        self.assertEqual(tuple(logits.shape), (2, 64, 260))

    def test_nested_dropout_trains_prefix_levels_and_backpropagates(self):
        codec = self.build_codec(nested_dropout=True)
        tokens = torch.randint(4, 260, (2, 64), dtype=torch.long)
        output = codec(tokens, level_cutoff=2)
        self.assertEqual(output["levels_used"], 2)
        self.assertEqual(len(output["codes"]), 2)
        self.assertEqual(tuple(output["logits"].shape), (2, 64, 260))
        output["loss"].backward()
        self.assertIsNotNone(codec.token_embedding.weight.grad)
        self.assertGreater(float(codec.token_embedding.weight.grad.abs().sum()), 0.0)

    def test_explicit_cutoff_is_validated(self):
        codec = self.build_codec()
        tokens = torch.randint(4, 260, (1, 64), dtype=torch.long)
        with self.assertRaises(ValueError):
            codec(tokens, level_cutoff=0)
        with self.assertRaises(ValueError):
            codec.code_lengths(8)

    def test_generator_requires_frozen_codec_and_has_one_recurrent_core(self):
        codec = self.build_codec()
        generator = SharedGRUHierarchicalGenerator(
            latent_dim=16, hidden_dim=24, codebook_sizes=(32, 32, 32, 32), max_positions=32
        )
        tokens = torch.randint(4, 260, (2, 64), dtype=torch.long)
        clean = codec.encode_codes(tokens)
        with self.assertRaises(ValueError):
            generator(clean, codec=codec, sequence_length=64)
        codec.freeze()
        noisy, trace = corrupt_discrete_codes(
            clean, codebook_sizes=codec.codebook_sizes,
            corruption_rates=(0.1, 0.2, 0.25, 0.3), seed=123, mode="replace",
        )
        logits = generator(noisy, codec=codec, sequence_length=64)
        self.assertEqual(len(logits), 4)
        self.assertEqual([tuple(item.shape) for item in logits],
                         [(2, 2, 32), (2, 4, 32), (2, 8, 32), (2, 16, 32)])
        loss, detail = hierarchical_code_loss(logits, clean, alpha=1.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(sum(detail["level_weights"][i] * detail["code_lengths"][i]
                                   for i in range(4)), 1.0)
        self.assertEqual(generator.architecture_config()["recurrent_core_count"], 1)
        self.assertEqual(trace["seed"], 123)

    def test_shared_gru_sequential_position_mode_runs_without_adding_a_core(self):
        codec = self.build_codec()
        codec.freeze()
        generator = SharedGRUHierarchicalGenerator(
            latent_dim=16, hidden_dim=24, codebook_sizes=(32, 32, 32, 32),
            max_positions=32, position_mode="sequential",
        )
        tokens = torch.randint(4, 260, (2, 64), dtype=torch.long)
        codes = codec.encode_codes(tokens)
        logits = generator(codes, codec=codec, sequence_length=64)
        self.assertEqual(len(logits), 4)
        self.assertEqual(generator.architecture_config()["recurrent_core_count"], 1)
        self.assertEqual(generator.architecture_config()["within_level_parallel_positions"], False)
        generated = generator.generate(codec=codec, sequence_length=64, batch_size=2)
        self.assertEqual(tuple(generated["token_ids"].shape), (2, 64))

    def test_generator_prediction_changes_when_same_level_condition_codes_change(self):
        codec = self.build_codec()
        generator = SharedGRUHierarchicalGenerator(
            latent_dim=16, hidden_dim=24, codebook_sizes=(32, 32, 32, 32), max_positions=32
        )
        codec.freeze()
        generator.eval()
        tokens = torch.randint(4, 260, (1, 64), dtype=torch.long)
        clean = codec.encode_codes(tokens)
        altered = [item.clone() for item in clean]
        altered[1][0, 0] = (altered[1][0, 0] + 1) % 32
        clean_logits = generator(clean, codec=codec, sequence_length=64)
        altered_logits = generator(altered, codec=codec, sequence_length=64)
        self.assertFalse(torch.equal(clean_logits[1], altered_logits[1]))

    def test_discrete_corruption_is_replayable_and_keeps_targets_external(self):
        clean = [
            torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
            torch.tensor([[4, 5, 6, 7]], dtype=torch.long),
        ]
        kwargs = {
            "codebook_sizes": (8, 8), "corruption_rates": (1.0, 0.5),
            "seed": 99, "mode": "replace",
        }
        first, trace1 = corrupt_discrete_codes(clean, **kwargs)
        second, trace2 = corrupt_discrete_codes(clean, **kwargs)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))
        self.assertEqual(trace1, trace2)
        self.assertTrue(torch.all(first[0] != clean[0]))

    def test_mask_corruption_uses_level_specific_discrete_sentinel(self):
        clean = [torch.tensor([[1, 2]], dtype=torch.long), torch.tensor([[3, 4]], dtype=torch.long)]
        noisy, trace = corrupt_discrete_codes(
            clean, codebook_sizes=(5, 7), corruption_rates=(1.0, 1.0),
            seed=5, mode="mask",
        )
        self.assertTrue(torch.equal(noisy[0], torch.full_like(clean[0], 5)))
        self.assertTrue(torch.equal(noisy[1], torch.full_like(clean[1], 7)))
        self.assertEqual(trace["levels"][0]["mask_token_id"], 5)
        self.assertEqual(trace["levels"][1]["mask_token_id"], 7)


if __name__ == "__main__":
    unittest.main()
