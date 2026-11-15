import struct
import unittest

from src.ai.native.model import SEP_ID, ByteTokenizer
from src.vulkan_gru_batch_backend import BATCH_MAGIC, BATCH_MAGIC_PATCHED, _encode_batch


class VulkanBatchEncodingTests(unittest.TestCase):
    def test_shared_prefix_patch_encodes_prefix_once_and_round_trips_all_rows(self):
        tokenizer = ByteTokenizer()
        prompts = ['same system prompt: one', 'same system prompt: two']
        payload, stats = _encode_batch(prompts, tokenizer, return_stats=True)
        magic, count, prefix_width = struct.unpack_from('<3I', payload, 0)
        self.assertEqual((magic, count), (BATCH_MAGIC_PATCHED, 2))
        suffix_width = struct.unpack_from('<I', payload, 12)[0]
        lengths = list(struct.unpack_from('<2I', payload, 16))
        prefix = list(struct.unpack_from(f'<{prefix_width}I', payload, 24))
        suffix_offset = 24 + prefix_width * 4
        flat = list(struct.unpack_from(f'<{count * suffix_width}I', payload, suffix_offset))
        suffixes = [flat[index * suffix_width:index * suffix_width + lengths[index]] for index in range(count)]
        expanded = [prefix + suffix for suffix in suffixes]
        self.assertEqual(expanded, [tokenizer.encode(prompt) + [SEP_ID] for prompt in prompts])
        self.assertGreater(stats['tokenization_tokens_avoided'], 0)
        self.assertGreater(stats['gpu_recurrent_steps_saved'], 0)
        self.assertTrue(stats['gpu_prefix_reuse'])

    def test_forced_legacy_wire_format_is_available_for_ab_benchmark(self):
        tokenizer = ByteTokenizer()
        prompts = ['same long system prefix: alpha', 'same long system prefix: beta']
        payload, stats = _encode_batch(
            prompts, tokenizer, return_stats=True, use_prefix_patch=False,
        )
        magic, count, width = struct.unpack_from('<3I', payload, 0)
        self.assertEqual((magic, count), (BATCH_MAGIC, 2))
        lengths = list(struct.unpack_from('<2I', payload, 12))
        tokens = list(struct.unpack_from(f'<{count * width}I', payload, 20))
        rows = [tokens[index * width:index * width + lengths[index]] for index in range(count)]
        self.assertEqual(rows, [tokenizer.encode(prompt) + [SEP_ID] for prompt in prompts])
        self.assertEqual(stats['shared_prefix_tokens'], 0)

    def test_no_useful_common_prefix_keeps_legacy_wire_format(self):
        tokenizer = ByteTokenizer()
        prompts = ['alpha one', 'beta two']
        payload, stats = _encode_batch(prompts, tokenizer, return_stats=True)
        magic, count, width = struct.unpack_from('<3I', payload, 0)
        self.assertEqual((magic, count), (BATCH_MAGIC, 2))
        lengths = list(struct.unpack_from('<2I', payload, 12))
        tokens = list(struct.unpack_from(f'<{count * width}I', payload, 20))
        rows = [tokens[index * width:index * width + lengths[index]] for index in range(count)]
        self.assertEqual(rows, [tokenizer.encode(prompt) + [SEP_ID] for prompt in prompts])
        self.assertEqual(stats['shared_prefix_tokens'], 0)
        self.assertFalse(stats['gpu_prefix_reuse'])


if __name__ == '__main__':
    unittest.main()
