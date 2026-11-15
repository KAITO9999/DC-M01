import unittest

from src.ai.native.model import ByteTokenizer, TinyCharGRU
from src.ai.native.train_sft import estimate_training_context_memory


class TrainingMemoryEstimateTests(unittest.TestCase):
    def test_training_estimate_uses_real_encoded_sequence_not_global_capacity(self):
        tokenizer = ByteTokenizer()
        rows = [
            {"prompt": "def add(a, b):", "completion": "return a + b"},
            {"prompt": "class Counter:", "completion": "pass"},
        ]
        model = TinyCharGRU(
            tokenizer.vocab_size,
            embedding_dim=8,
            hidden_dim=16,
            attention_io_mode=True,
        )
        report, lengths = estimate_training_context_memory(
            model,
            rows,
            tokenizer,
            batch_size=2,
            configured_context_capacity=4096,
            total_memory_bytes=12 * 1024**3,
        )
        self.assertEqual(report["max_training_sequence_tokens"], max(lengths))
        self.assertEqual(report["configured_context_capacity_tokens"], 4096)
        self.assertEqual(report["sequence_length_basis"], "max_encoded_training_example")
        self.assertEqual(report["estimation_scope"], "forward_structure_only")
        self.assertGreater(report["tokenization_cache_bytes"], 0)
        self.assertLess(report["details"]["attention_matrix_bytes"], 2 * 4 * 4096 * 4096 * 4 / 10)


if __name__ == "__main__":
    unittest.main()
