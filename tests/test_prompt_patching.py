import unittest

from src.ai.native.model import ByteTokenizer
from src.foundations.execution.prompt_patching import (
    encode_text_batch_with_shared_prefix,
    patch_token_sequences,
    restore_token_sequences,
)


class PromptPatchingTests(unittest.TestCase):
    def test_token_patch_round_trips_and_reports_shared_prefix_savings(self):
        rows = [[1, 2, 3, 8], [1, 2, 3, 9], [1, 2, 3, 10]]
        patch = patch_token_sequences(rows)
        self.assertEqual(patch["prefix"], [1, 2, 3])
        self.assertEqual(restore_token_sequences(patch), rows)
        self.assertEqual(patch["shared_tokens_saved"], 6)

    def test_text_batch_encodes_shared_prefix_once_without_changing_tokens(self):
        tokenizer = ByteTokenizer()
        prompts = ["shared context: alpha", "shared context: beta"]
        encoded, stats = encode_text_batch_with_shared_prefix(prompts, tokenizer)
        expected = [tokenizer.encode(text) + [2] for text in prompts]
        self.assertEqual(encoded, expected)
        self.assertGreater(stats["shared_prefix_tokens"], 0)
        self.assertEqual(stats["expanded_token_count"], sum(map(len, expected)))


if __name__ == "__main__":
    unittest.main()
