import unittest

import torch

from src.ai.native.attention import (
    blockwise_scaled_dot_product_attention,
    dense_scaled_dot_product_attention,
)


class BlockwiseAttentionTests(unittest.TestCase):
    def test_matches_dense_causal_attention_with_context_prior(self):
        torch.manual_seed(18)
        query = torch.randn(2, 4, 37, 8, dtype=torch.float64)
        key = torch.randn(2, 4, 37, 8, dtype=torch.float64)
        value = torch.randn(2, 4, 37, 8, dtype=torch.float64)
        prior = torch.rand(2, 37, dtype=torch.float64) + 0.05
        actual = blockwise_scaled_dot_product_attention(
            query, key, value, key_log_weights=prior.log(), causal=True,
            query_block_size=7, key_block_size=9,
        )
        scores = query @ key.transpose(-1, -2) / (query.shape[-1] ** 0.5)
        scores = scores + prior.log()[:, None, None, :]
        mask = torch.triu(torch.ones(37, 37, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float('-inf'))
        expected = torch.softmax(scores, dim=-1) @ value
        self.assertTrue(torch.allclose(actual, expected, atol=1e-10, rtol=1e-9))

    def test_matches_dense_noncausal_attention_for_uneven_blocks(self):
        torch.manual_seed(19)
        query = torch.randn(1, 3, 23, 5)
        key = torch.randn(1, 3, 41, 5)
        value = torch.randn(1, 3, 41, 7)
        actual = blockwise_scaled_dot_product_attention(
            query, key, value, query_block_size=6, key_block_size=8,
        )
        expected = torch.softmax(query @ key.transpose(-1, -2) / (5 ** 0.5), dim=-1) @ value
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_preserves_autograd_for_query_key_and_value(self):
        torch.manual_seed(20)
        query = torch.randn(1, 2, 13, 4, requires_grad=True)
        key = torch.randn(1, 2, 13, 4, requires_grad=True)
        value = torch.randn(1, 2, 13, 4, requires_grad=True)
        output = blockwise_scaled_dot_product_attention(
            query, key, value, causal=True, query_block_size=5, key_block_size=4,
        )
        output.square().mean().backward()
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(key.grad)
        self.assertIsNotNone(value.grad)
        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertTrue(torch.isfinite(key.grad).all())
        self.assertTrue(torch.isfinite(value.grad).all())

    def test_blockwise_low_precision_matches_float32_dense_reference(self):
        torch.manual_seed(21)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                query = torch.randn(1, 2, 19, 8).to(dtype=dtype)
                key = torch.randn(1, 2, 19, 8).to(dtype=dtype)
                value = torch.randn(1, 2, 19, 8).to(dtype=dtype)
                prior = (torch.rand(1, 19) + 0.1).log()
                actual = blockwise_scaled_dot_product_attention(
                    query, key, value, key_log_weights=prior, causal=True,
                    query_block_size=5, key_block_size=6,
                ).float()
                q, k, v = query.float(), key.float(), value.float()
                scores = q @ k.transpose(-1, -2) / (8 ** 0.5)
                scores = scores + prior[:, None, None, :]
                causal_mask = torch.triu(torch.ones(19, 19, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_mask, float("-inf"))
                expected = torch.softmax(scores, dim=-1) @ v
                self.assertTrue(torch.allclose(actual, expected, atol=2e-2, rtol=2e-2))

    def test_dense_sdpa_matches_reference_with_causal_context_prior(self):
        torch.manual_seed(22)
        query = torch.randn(2, 3, 17, 8)
        key = torch.randn(2, 3, 17, 8)
        value = torch.randn(2, 3, 17, 8)
        prior = torch.rand(2, 17) + 0.05
        actual = dense_scaled_dot_product_attention(
            query, key, value, key_log_weights=prior.log(), causal=True,
        )
        scores = query @ key.transpose(-1, -2) / (8 ** 0.5)
        scores = scores + prior.log()[:, None, None, :]
        mask = torch.triu(torch.ones(17, 17, dtype=torch.bool), diagonal=1)
        expected = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1) @ value
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_dense_sdpa_uses_torch_fused_api_when_available(self):
        from unittest.mock import patch

        query = torch.randn(1, 2, 8, 4)
        with patch(
            "src.ai.native.attention.torch.nn.functional.scaled_dot_product_attention",
            wraps=torch.nn.functional.scaled_dot_product_attention,
        ) as fused:
            dense_scaled_dot_product_attention(query, query, query, causal=True)
        fused.assert_called_once()

    def test_rejects_incompatible_shapes_and_invalid_block_sizes(self):
        query = torch.randn(1, 2, 4, 8)
        key = torch.randn(1, 2, 5, 8)
        value = torch.randn(1, 2, 5, 8)
        with self.assertRaises(ValueError):
            blockwise_scaled_dot_product_attention(query, key, value, causal=True)
        with self.assertRaises(ValueError):
            blockwise_scaled_dot_product_attention(query, key, value, query_block_size=0)


if __name__ == '__main__':
    unittest.main()
