import tempfile
import unittest

import torch

from src.adaptive_core import KVStateCache
from src.memory_store import MemoryStore
from src.model import CharTokenizer, TinyCharGRU


class ModelTests(unittest.TestCase):
    def test_model_returns_logits_for_each_input_position(self):
        tokenizer = CharTokenizer.from_texts(["hello", "world"])
        model = TinyCharGRU(vocab_size=tokenizer.vocab_size, embedding_dim=8, hidden_dim=16)
        ids = torch.tensor([tokenizer.encode("hello")])
        logits = model(ids)
        self.assertEqual(tuple(logits.shape), (1, 5, tokenizer.vocab_size))

    def test_explicit_state_step_matches_full_sequence_logits_and_does_not_mutate_state(self):
        tokenizer = CharTokenizer.from_texts(["stateful GRU test"])
        model = TinyCharGRU(vocab_size=tokenizer.vocab_size, embedding_dim=8, hidden_dim=16)
        ids = torch.tensor([tokenizer.encode("stateful")], dtype=torch.long)
        with torch.inference_mode():
            expected = model(ids)
            state = torch.zeros(1, 1, 16)
            actual_rows = []
            for token in ids[0]:
                previous = state.clone()
                logits, next_state = model.forward_step(token.reshape(1), state)
                actual_rows.append(logits)
                self.assertTrue(torch.equal(state, previous))
                self.assertFalse(torch.equal(state, next_state))
                state = next_state
        actual = torch.stack(actual_rows, dim=1)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))

    def test_explicit_state_step_validates_state_and_rejects_attention_mode(self):
        model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)
        token = torch.tensor([1], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "hidden_state"):
            model.forward_step(token, torch.zeros(1, 1, 5))
        with self.assertRaisesRegex(ValueError, "dtype"):
            model.forward_step(token, torch.zeros(1, 1, 6, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            model.forward_step(torch.tensor([8], dtype=torch.long))
        attention_model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=8,
                                      attention_io_mode=True)
        with self.assertRaisesRegex(ValueError, "attention_io_mode"):
            attention_model.forward_step(token)

    def test_tokenizer_round_trip(self):
        tokenizer = CharTokenizer.from_texts(["abc日本語"])
        self.assertEqual(tokenizer.decode(tokenizer.encode("abc日本語")), "abc日本語")

    def test_cached_generation_matches_full_prefix_generation(self):
        tokenizer = CharTokenizer.from_texts(["こんにちは。", "日本語で答えてください。", "はい、日本語で回答します。"])
        model = TinyCharGRU(vocab_size=tokenizer.vocab_size, embedding_dim=8, hidden_dim=16)
        with torch.inference_mode():
            expected = model.generate("こんにちは。", tokenizer, max_new_tokens=8)
            actual = model.generate_cached("こんにちは。", tokenizer, max_new_tokens=8)
        self.assertEqual(actual, expected)

    def test_cached_prefix_state_matches_uncached_and_survives_repeat(self):
        tokenizer = CharTokenizer.from_texts(["prompt", "answer"])
        model = TinyCharGRU(vocab_size=tokenizer.vocab_size, embedding_dim=8, hidden_dim=16)
        cache = KVStateCache(capacity=2)
        with torch.inference_mode():
            expected = model.generate_cached("prompt", tokenizer, max_new_tokens=8)
            first = model.generate_cached("prompt", tokenizer, max_new_tokens=8, state_cache=cache)
            second = model.generate_cached("prompt", tokenizer, max_new_tokens=8, state_cache=cache)
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertEqual(cache.size, 1)
        with torch.no_grad():
            next(model.parameters()).add_(0.001)
        with torch.inference_mode():
            model.generate_cached("prompt", tokenizer, max_new_tokens=8, state_cache=cache)
        self.assertEqual(cache.size, 2)

    def test_snapshot_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp)
            store.save_snapshot("state", {"step": 3, "values": [1, 2, 3]})
            self.assertEqual(store.load_snapshot("state"), {"step": 3, "values": [1, 2, 3]})

    def test_snapshot_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp)
            with self.assertRaises(ValueError):
                store.save_snapshot("../escape", {"x": 1})


if __name__ == "__main__":
    unittest.main()
