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

    def test_last_query_attention_matches_full_causal_decoder(self):
        torch.manual_seed(713)
        model = TinyCharGRU(31, 12, 24, attention_io_mode=True).eval()
        states = torch.randn(3, 19, 24)
        full_last = model.decode_outputs(states)[:, -1, :]
        incremental_last = model._decode_last_attention_logits(states)
        self.assertTrue(torch.allclose(
            incremental_last, full_last, atol=1e-6, rtol=1e-5
        ))

    def test_cached_attention_generation_matches_full_recompute(self):
        from src.model import CharTokenizer

        tokenizer = CharTokenizer.from_vocab(
            ["<pad>", "<eos>", "<sep>", "<unk>"] + list("0123456789abcdef")
        )
        for seed in range(5):
            torch.manual_seed(seed + 100)
            model = TinyCharGRU(20, 16, 32, attention_io_mode=True).eval()
            for prompt in ("ab12", "f00dbeef", "1234567890"):
                expected = model.generate(prompt, tokenizer, max_new_tokens=12)
                actual = model.generate_cached(prompt, tokenizer, max_new_tokens=12)
                self.assertEqual(actual, expected)

    def test_attention_moe_cached_generation_matches_full_generation(self):
        from src.ai.native.model import CharTokenizer

        torch.manual_seed(319)
        tokenizer = CharTokenizer.from_texts(["prompt context", "conditioning facts", "0123456789"])
        model = TinyCharGRU(
            tokenizer.vocab_size, 8, 16, attention_io_mode=True,
            latent_moe_enabled=True, expert_count=3, expert_top_k=2,
        ).eval()
        kwargs = {"max_new_tokens": 5, "routing_context": "routing facts",
                  "conditioning_context": "conditioning facts"}
        expected = model.generate("prompt", tokenizer, **kwargs)
        sequence_lengths = []
        handle = model.gru.register_forward_hook(
            lambda _module, inputs, _output: sequence_lengths.append(int(inputs[0].shape[1]))
        )
        try:
            actual = model.generate_cached("prompt", tokenizer, **kwargs)
        finally:
            handle.remove()
        self.assertEqual(actual, expected)
        routing_length = len(tokenizer.encode("routing facts"))
        conditioned_prefix_length = (
            len(tokenizer.encode("conditioning facts")) + 1
            + len(tokenizer.encode("prompt")) + 1
        )
        self.assertGreaterEqual(len(sequence_lengths), 3)
        self.assertEqual(sequence_lengths[:2], [routing_length, conditioned_prefix_length])
        self.assertEqual(sequence_lengths[2:], [1] * (len(sequence_lengths) - 2))

    def test_refinement_conditioning_is_in_the_actual_gru_prefix(self):
        from src.ai.duplex_inference import IterativeRefinementPlanner
        from src.ai.native.model import CharTokenizer

        prompt = "Compare options and verify"
        structural = ["constraints and dependencies"]
        details = ["evidence and examples"]
        planner = IterativeRefinementPlanner()
        plan = planner.plan(prompt, context_count=len(structural), background_count=len(details))
        conditioning = planner.build_routing_context(
            prompt, structural_inputs=structural, detail_inputs=details, plan=plan,
        )
        tokenizer = CharTokenizer.from_texts([prompt, conditioning])
        model = TinyCharGRU(tokenizer.vocab_size, 8, 16).eval()
        observed = []
        handle = model.gru.register_forward_hook(
            lambda _module, inputs, _output: observed.append(int(inputs[0].shape[1]))
        )
        try:
            model.generate_refined(
                prompt, tokenizer, structural_inputs=structural,
                detail_inputs=details, max_new_tokens=2,
            )
        finally:
            handle.remove()
        first_stage_context = planner.stage_instruction("coarse") + "\n\n" + conditioning
        expected_prefix = (
            len(tokenizer.encode(first_stage_context)) + 1
            + len(tokenizer.encode(prompt)) + 1
        )
        self.assertGreaterEqual(len(observed), 3)
        self.assertEqual(observed[0], expected_prefix)

    def test_refinement_conditioning_reaches_non_moe_generation(self):
        from unittest.mock import patch

        from src.ai.native.model import CharTokenizer

        tokenizer = CharTokenizer.from_texts(["Compare options and verify", "constraints", "evidence"])
        model = TinyCharGRU(tokenizer.vocab_size, 8, 16)
        captured = []
        drafts = ["coarse answer", "structured answer", "final answer"]

        def fake_generate(prompt, tokenizer, **kwargs):
            captured.append(kwargs)
            return drafts[len(captured) - 1]

        with patch.object(model, "generate_cached", side_effect=fake_generate):
            result = model.generate_refined(
                "Compare options and verify", tokenizer,
                structural_inputs=["constraints"], detail_inputs=["evidence"],
            )
        self.assertEqual(result["text"], "final answer")
        self.assertEqual(len(captured), 3)
        self.assertIn("constraints", captured[0]["conditioning_context"])
        self.assertIn("evidence", captured[0]["conditioning_context"])
        self.assertIn("coarse answer", captured[1]["conditioning_context"])
        self.assertIn("structured answer", captured[2]["conditioning_context"])
        self.assertEqual(result["inference_path"]["generation_passes"], 3)
        self.assertEqual(result["inference_path"]["executed_stages"], ["coarse", "structure", "detail"])
        self.assertEqual(result["inference_path"]["planned_stages"], result["inference_path"]["stages"])

    def test_legacy_default_path_remains_unchanged(self):
        torch.manual_seed(9)
        model = TinyCharGRU(12, 8, 16)
        tokens = torch.tensor([[1, 2, 3]])
        expected = model.output(model.gru(model.embedding(tokens))[0])
        self.assertTrue(torch.equal(model(tokens), expected))

    def test_large_attention_uses_blockwise_path_and_matches_dense_reference(self):
        from unittest.mock import patch

        torch.manual_seed(27)
        model = TinyCharGRU(12, 8, 16, attention_io_mode=True).eval()
        states = torch.randn(1, 260, 16)
        with torch.no_grad():
            dense = model._attention_mix(states, states, causal=True)
        with patch("src.ai.native.model._ATTENTION_SCORE_ELEMENT_LIMIT", 0), torch.no_grad():
            tiled = model._attention_mix(states, states, causal=True)
        self.assertTrue(torch.allclose(tiled, dense, atol=1e-5, rtol=1e-5))

    def test_blockwise_attention_training_path_backpropagates_into_gru(self):
        from unittest.mock import patch

        model = TinyCharGRU(16, 8, 16, attention_io_mode=True)
        tokens = torch.randint(0, 16, (2, 40))
        with patch("src.ai.native.model._ATTENTION_SCORE_ELEMENT_LIMIT", 0):
            loss = model(tokens).float().square().mean()
            loss.backward()
        self.assertIsNotNone(model.embedding.weight.grad)
        self.assertIsNotNone(model.gru.weight_ih_l0.grad)
        self.assertTrue(torch.isfinite(model.gru.weight_ih_l0.grad).all())

    def test_attention_cached_generation_avoids_reprocessing_prefix(self):
        from src.model import CharTokenizer

        model = TinyCharGRU(12, 8, 16, attention_io_mode=True).eval()
        tokenizer = CharTokenizer.from_vocab(
            ["<pad>", "<eos>", "<sep>", "<unk>"] + list("01234567")
        )
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.fill_(-1.0)
            model.output.bias[4] = 1.0

        sequence_lengths = []
        handle = model.gru.register_forward_hook(
            lambda _module, inputs, _output: sequence_lengths.append(
                int(inputs[0].shape[1])
            )
        )
        try:
            expected = model.generate("12", tokenizer, max_new_tokens=4)
            sequence_lengths.clear()
            actual = model.generate_cached("12", tokenizer, max_new_tokens=4)
        finally:
            handle.remove()

        self.assertEqual(actual, expected)
        self.assertEqual(actual, "0000")
        self.assertEqual(sequence_lengths, [len(tokenizer.encode("12")) + 1, 1, 1, 1])


if __name__ == '__main__':
    unittest.main()
