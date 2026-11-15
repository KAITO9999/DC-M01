import random
import unittest
from unittest.mock import patch

from src.ai.native import train_sft
from src.ai.native.model import ByteTokenizer


class TokenizationCacheTests(unittest.TestCase):
    def test_build_example_reuses_immutable_encoded_tensors_for_same_row(self):
        tokenizer = ByteTokenizer()
        row = {"prompt": "def add(a, b):", "completion": "    return a + b"}
        train_sft.clear_tokenization_cache(tokenizer)
        first = train_sft.build_example(row, tokenizer)
        second = train_sft.build_example(row, tokenizer)
        for first_tensor, second_tensor in zip(first, second):
            self.assertIs(first_tensor, second_tensor)
        stats = train_sft.tokenization_cache_stats(tokenizer)
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["cached_examples"], 1)

    def test_cache_isolated_by_row_identity_and_tokenizer(self):
        tokenizer_a = ByteTokenizer()
        tokenizer_b = ByteTokenizer()
        row_a = {"prompt": "x", "completion": "y"}
        row_b = {"prompt": "x", "completion": "y"}
        train_sft.clear_tokenization_cache(tokenizer_a)
        train_sft.clear_tokenization_cache(tokenizer_b)
        first = train_sft.build_example(row_a, tokenizer_a)
        second = train_sft.build_example(row_b, tokenizer_a)
        third = train_sft.build_example(row_a, tokenizer_b)
        self.assertIsNot(first[0], second[0])
        self.assertIsNot(first[0], third[0])
        self.assertEqual(train_sft.tokenization_cache_stats(tokenizer_a)["cached_examples"], 2)
        self.assertEqual(train_sft.tokenization_cache_stats(tokenizer_b)["cached_examples"], 1)

    def test_mutating_a_row_invalidates_its_cached_example(self):
        tokenizer = ByteTokenizer()
        row = {"prompt": "def f():", "completion": "return 1"}
        train_sft.clear_tokenization_cache(tokenizer)
        first = train_sft.build_example(row, tokenizer)
        row["completion"] = "return 2"
        second = train_sft.build_example(row, tokenizer)
        self.assertIsNot(first[1], second[1])
        self.assertEqual(train_sft.tokenization_cache_stats(tokenizer)["misses"], 2)
        self.assertEqual(train_sft.tokenization_cache_stats(tokenizer)["cached_examples"], 1)

    def test_cache_is_bounded_and_evicts_oldest_examples(self):
        tokenizer = ByteTokenizer()
        train_sft.clear_tokenization_cache(tokenizer)
        rows = [
            {"prompt": f"prompt-{index}-" + "x" * 200, "completion": "return"}
            for index in range(8)
        ]
        with patch.object(train_sft, "_TOKENIZATION_CACHE_MAX_BYTES", 8000):
            for row in rows:
                train_sft.build_example(row, tokenizer)
            stats = train_sft.tokenization_cache_stats(tokenizer)
        self.assertLessEqual(stats["bytes"], 8000)
        self.assertGreater(stats["evictions"], 0)

    def test_length_bucketing_reduces_padding_without_dropping_or_duplicating_rows(self):
        lengths = [2, 80, 3, 75, 4, 70, 5, 65, 6, 60, 7, 55, 8, 50, 9, 45]
        order = list(range(len(lengths)))
        random.seed(17)
        random.shuffle(order)
        random.seed(17)
        random_batches = [order[index:index + 4] for index in range(0, len(order), 4)]
        random_padding = sum(
            max(lengths[index] for index in batch) * len(batch) - sum(lengths[index] for index in batch)
            for batch in random_batches
        )
        random.seed(17)
        buckets = train_sft.build_length_bucket_batches(
            order, lengths, batch_size=4, bucket_multiplier=4
        )
        bucket_padding = sum(
            max(lengths[index] for index in batch) * len(batch) - sum(lengths[index] for index in batch)
            for batch in buckets
        )
        flattened = [index for batch in buckets for index in batch]
        self.assertEqual(sorted(flattened), list(range(len(lengths))))
        self.assertLess(bucket_padding, random_padding)

    def test_batch_examples_remains_numerically_identical_with_cached_examples(self):
        tokenizer = ByteTokenizer()
        rows = [
            {"prompt": "def add(a, b):", "completion": "return a + b"},
            {"prompt": "def sub(a, b):", "completion": "return a - b"},
        ]
        train_sft.clear_tokenization_cache(tokenizer)
        first = train_sft.batch_examples(rows, tokenizer, [0, 1])
        second = train_sft.batch_examples(rows, tokenizer, [0, 1])
        for first_tensor, second_tensor in zip(first, second):
            self.assertTrue((first_tensor == second_tensor).all())


if __name__ == "__main__":
    unittest.main()
