import unittest

import torch

from src.ai.native.hnet_lite import (
    HNetLite,
    HNetLiteState,
    build_training_example,
    collate_examples,
)
from src.ai.native.model import EOS_ID, ByteTokenizer


class HNetLiteTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.tokenizer = ByteTokenizer()
        self.model = HNetLite(
            vocab_size=self.tokenizer.vocab_size,
            embedding_dim=16,
            hidden_dim=24,
            boundary_threshold=0.27,
            boundary_target_density=0.18,
        )
        self.model.eval()

    def test_forward_returns_byte_logits_and_hierarchical_boundary_report(self):
        rows = [build_training_example(
            {"prompt": "def add(a, b):", "completion": "    return a + b"},
            self.tokenizer,
        )]
        inputs, _targets, _loss_mask, _lengths = collate_examples(rows)
        output = self.model(inputs, attention_mask=inputs.ne(0))
        self.assertEqual(tuple(output.logits.shape), (1, inputs.shape[1], self.tokenizer.vocab_size))
        self.assertTrue(bool(output.boundary_mask[0, 0]))
        self.assertEqual(output.boundary_mask.shape, inputs.shape)
        self.assertEqual(output.chunk_lengths.tolist(), [int(output.boundary_mask[0].sum())])
        self.assertTrue(torch.isfinite(output.auxiliary_loss))
        self.assertLess(output.compression_ratio, 20.0)
        self.assertGreater(float(output.boundary_mask.float().mean()), 0.02)
        self.assertTrue(bool(torch.all(output.boundary_mask <= inputs.ne(0))))

    def test_auxiliary_loss_matches_hnet_downsampling_ratio_objective(self):
        ids = torch.tensor([self.tokenizer.encode("router ratio objective")], dtype=torch.long)
        output = self.model(ids)
        valid = ids.ne(0).to(output.boundary_probabilities.dtype)
        count = valid.sum().clamp_min(1.0)
        selected_fraction = (output.boundary_mask.to(valid.dtype) * valid).sum() / count
        mean_probability = (output.boundary_probabilities * valid).sum() / count
        target_n = 1.0 / self.model.boundary_target_density
        expected = target_n / (target_n - 1.0) * (
            (target_n - 1.0) * selected_fraction * mean_probability
            + (1.0 - selected_fraction) * (1.0 - mean_probability)
        ) * self.model.boundary_aux_coefficient
        torch.testing.assert_close(output.auxiliary_loss, expected)

    def test_future_tokens_do_not_change_earlier_logits(self):
        first = self.tokenizer.encode("def f(x): return x + 1")
        second = list(first)
        second[-4:] = self.tokenizer.encode("9999")[:4]
        ids_a = torch.tensor([first], dtype=torch.long)
        ids_b = torch.tensor([second], dtype=torch.long)
        with torch.no_grad():
            logits_a = self.model(ids_a).logits
            logits_b = self.model(ids_b).logits
        prefix = len(first) - 4
        torch.testing.assert_close(logits_a[:, :prefix], logits_b[:, :prefix], rtol=1e-5, atol=1e-6)

    def test_streaming_step_matches_full_sequence_forward(self):
        ids = torch.tensor(
            [self.tokenizer.encode("x = 1\nprint(x + 2)")],
            dtype=torch.long,
        )
        with torch.no_grad():
            full = self.model(ids).logits
            state = None
            stepped = []
            for index in range(ids.shape[1]):
                logits, state = self.model.step(ids[:, index:index + 1], state)
                stepped.append(logits)
            streamed = torch.stack(stepped, dim=1)
        torch.testing.assert_close(full, streamed, rtol=1e-5, atol=1e-6)
        self.assertIsInstance(state, HNetLiteState)

    def test_hnet_uses_one_shared_gru_for_encoder_main_and_decoder(self):
        gru_modules = [module for module in self.model.modules() if isinstance(module, torch.nn.GRU)]
        self.assertEqual(len(gru_modules), 1)
        self.assertIs(gru_modules[0], self.model.gru)
        self.assertFalse(hasattr(self.model, "encoder_gru"))
        self.assertFalse(hasattr(self.model, "upper_gru"))
        self.assertFalse(hasattr(self.model, "dechunk_gru"))
        self.assertFalse(hasattr(self.model, "decoder_gru"))

    def test_router_and_shared_hierarchy_receive_gradients(self):
        ids = torch.tensor([self.tokenizer.encode("fn add(a, b) { a + b }")], dtype=torch.long)
        output = self.model(ids)
        loss = torch.nn.functional.cross_entropy(
            output.logits.reshape(-1, self.tokenizer.vocab_size),
            ids.reshape(-1),
        ) + output.auxiliary_loss
        loss.backward()
        self.assertIsNotNone(self.model.router.q_proj.weight.grad)
        self.assertIsNotNone(self.model.router.k_proj.weight.grad)
        self.assertIsNotNone(self.model.gru.weight_ih_l0.grad)
        self.assertIsNotNone(self.model.residual_proj.weight.grad)

    def test_training_example_masks_prompt_and_trains_completion_eos(self):
        row = build_training_example(
            {"prompt": "calculate 1+1", "completion": "2"},
            self.tokenizer,
        )
        self.assertEqual(row["input_ids"][-1], self.tokenizer.encode("2")[0])
        self.assertEqual(row["targets"][-1], EOS_ID)
        prompt_bytes = len(self.tokenizer.encode("calculate 1+1")) + 1
        self.assertFalse(any(row["loss_mask"][:prompt_bytes - 1]))
        self.assertTrue(any(row["loss_mask"][prompt_bytes - 1:]))

    def test_collate_preserves_lengths_and_padding_mask(self):
        rows = [
            build_training_example({"prompt": "a", "completion": "1"}, self.tokenizer),
            build_training_example({"prompt": "longer prompt", "completion": "2"}, self.tokenizer),
        ]
        inputs, targets, loss_mask, lengths = collate_examples(rows)
        self.assertEqual(lengths.tolist(), [len(rows[0]["input_ids"]), len(rows[1]["input_ids"])])
        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(loss_mask.shape, targets.shape)
        self.assertEqual(int(inputs[0, -1]), 0)
        self.assertFalse(bool(loss_mask[0, -1]))


if __name__ == "__main__":
    unittest.main()
