import unittest

import torch

from src.ai.native.latent_experts import LatentExpertPool, aggregate_expert_stats
from src.ai.native.model import TinyCharGRU


class LatentExpertTests(unittest.TestCase):
    def test_expert_pool_routes_tokens_to_anonymous_experts_and_returns_auxiliary_loss(self):
        torch.manual_seed(7)
        pool = LatentExpertPool(hidden_dim=8, num_experts=4, top_k=2)
        states = torch.randn(2, 5, 8, requires_grad=True)
        output, auxiliary_loss, stats = pool(states)
        self.assertEqual(tuple(output.shape), (2, 5, 8))
        self.assertTrue(torch.isfinite(auxiliary_loss))
        self.assertEqual(stats["expert_count"], 4)
        self.assertEqual(stats["top_k"], 2)
        self.assertEqual(len(stats["load"]), 4)
        (output.square().mean() + 0.1 * auxiliary_loss).backward()
        self.assertIsNotNone(states.grad)
        self.assertTrue(any(parameter.grad is not None for parameter in pool.parameters()))

    def test_expert_slots_have_no_fixed_semantic_categories(self):
        pool = LatentExpertPool(hidden_dim=8, num_experts=3, top_k=1)
        self.assertEqual(pool.expert_labels, (0, 1, 2))
        self.assertFalse(hasattr(pool, "expert_names"))

    def test_invalid_top_k_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "top_k"):
            LatentExpertPool(hidden_dim=8, num_experts=2, top_k=3)

    def test_tiny_char_gru_keeps_legacy_checkpoint_shape_when_moe_disabled(self):
        legacy = TinyCharGRU(vocab_size=12, embedding_dim=8, hidden_dim=16)
        current = TinyCharGRU(
            vocab_size=12, embedding_dim=8, hidden_dim=16,
            latent_moe_enabled=False,
        )
        self.assertEqual(set(legacy.state_dict()), set(current.state_dict()))

    def test_tiny_char_gru_passes_padding_mask_to_latent_experts(self):
        model = TinyCharGRU(
            vocab_size=12, embedding_dim=8, hidden_dim=16,
            latent_moe_enabled=True, expert_count=3, expert_top_k=2,
        )
        input_ids = torch.tensor([[4, 5, 0], [6, 0, 0]], dtype=torch.long)
        logits = model(input_ids)
        self.assertEqual(tuple(logits.shape), (2, 3, 12))
        self.assertEqual(model.last_expert_stats["valid_token_count"], 3)
        self.assertEqual(
            sum(model.last_expert_stats["load"]),
            3 * model.expert_pool.top_k,
        )

    def test_tiny_char_gru_moe_is_opt_in_and_returns_auxiliary_loss(self):
        model = TinyCharGRU(
            vocab_size=12, embedding_dim=8, hidden_dim=16,
            latent_moe_enabled=True, expert_count=3, expert_top_k=2,
        )
        inputs = torch.randint(0, 12, (2, 7))
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 7, 12))
        self.assertIsNotNone(model.last_auxiliary_loss)
        self.assertGreaterEqual(model.last_auxiliary_loss.item(), 0.0)
        (logits.square().mean() + model.last_auxiliary_loss).backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.expert_pool.parameters()))


    def test_padding_tokens_are_excluded_from_routing_and_return_zero_output(self):
        torch.manual_seed(11)
        pool = LatentExpertPool(hidden_dim=8, num_experts=3, top_k=2)
        states = torch.randn(2, 3, 8, requires_grad=True)
        valid_mask = torch.tensor([[True, True, False], [True, False, False]])

        output, auxiliary_loss, stats = pool(states, valid_mask=valid_mask)

        self.assertEqual(stats["valid_token_count"], 3)
        self.assertEqual(sum(stats["load"]), 3 * pool.top_k)
        self.assertTrue(torch.equal(output[~valid_mask], torch.zeros_like(output[~valid_mask])))
        self.assertTrue(torch.isfinite(auxiliary_loss))
        (output.square().mean() + auxiliary_loss).backward()
        self.assertIsNotNone(states.grad)

    def test_all_padding_batch_does_not_route_or_create_auxiliary_loss(self):
        pool = LatentExpertPool(hidden_dim=8, num_experts=3, top_k=2)
        states = torch.randn(1, 2, 8)
        output, auxiliary_loss, stats = pool(
            states, valid_mask=torch.zeros((1, 2), dtype=torch.bool)
        )
        self.assertEqual(stats["valid_token_count"], 0)
        self.assertEqual(stats["load"], [0, 0, 0])
        self.assertEqual(auxiliary_loss.item(), 0.0)
        self.assertEqual(output.abs().sum().item(), 0.0)

    def test_expert_statistics_aggregate_across_batches_by_valid_token_count(self):
        result = aggregate_expert_stats([
            {
                "expert_count": 2, "top_k": 1, "valid_token_count": 2,
                "load": [2, 0], "importance": [0.2, 0.8],
                "routing_entropy": 0.5,
            },
            {
                "expert_count": 2, "top_k": 1, "valid_token_count": 3,
                "load": [2, 1], "importance": [0.6, 0.4],
                "routing_entropy": 1.0,
            },
        ])
        self.assertEqual(result["batch_count"], 2)
        self.assertEqual(result["valid_token_count"], 5)
        self.assertEqual(result["load"], [4, 1])
        self.assertAlmostEqual(result["importance"][0], 0.44)
        self.assertAlmostEqual(result["importance"][1], 0.56)
        self.assertAlmostEqual(result["routing_entropy"], 0.8)
        self.assertEqual(result["active_expert_count"], 2)



if __name__ == "__main__":
    unittest.main()
