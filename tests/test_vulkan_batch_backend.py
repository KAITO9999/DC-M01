import struct
import unittest

from src.model import CharTokenizer
from src.vulkan_gru_batch_backend import MAX_BATCH_SIZE, _encode_batch


class VulkanBatchContractTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharTokenizer.from_texts(["alpha", "beta", "gamma"])

    def test_batch_encoder_writes_versioned_header_lengths_and_padding(self):
        payload = _encode_batch(["alpha", "beta"], self.tokenizer)
        magic, batch_size, width = struct.unpack_from("<3I", payload)
        self.assertEqual(magic, 0x44434231)
        self.assertEqual(batch_size, 2)
        lengths = struct.unpack_from("<2I", payload, 12)
        self.assertEqual(lengths[0], len(self.tokenizer.encode("alpha")) + 1)
        self.assertEqual(lengths[1], len(self.tokenizer.encode("beta")) + 1)
        self.assertGreaterEqual(width, max(lengths))

    def test_batch_encoder_rejects_empty_and_oversized_batches(self):
        with self.assertRaises(ValueError):
            _encode_batch([], self.tokenizer)
        with self.assertRaises(ValueError):
            _encode_batch(["alpha"] * (MAX_BATCH_SIZE + 1), self.tokenizer)

    def test_batch_encoder_rejects_empty_prompt(self):
        with self.assertRaises(ValueError):
            _encode_batch(["alpha", " "], self.tokenizer)


if __name__ == "__main__":
    unittest.main()
