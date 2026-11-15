import unittest

from src.ai.native.model import ByteTokenizer
from src.ai.native.subword_tokenizer import ByteBPETokenizer, ByteUnigramTokenizer


class ByteSubwordTokenizerTests(unittest.TestCase):
    def test_bpe_preserves_byte_ids_and_round_trips_unicode(self):
        texts = ["あいうえお" * 8, "import numpy as np\n" * 8]
        tokenizer = ByteBPETokenizer.train(texts, vocab_size=300, min_frequency=2)
        self.assertEqual(tokenizer.id_to_char[:260], ByteTokenizer().id_to_char)
        sample = "日本語と Python: λ = 42"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)
        repeated = "あいうえお" * 8
        self.assertLess(len(tokenizer.encode(repeated)), len(repeated.encode("utf-8")))

    def test_bpe_vocab_round_trip_preserves_merge_order(self):
        tokenizer = ByteBPETokenizer.train(["abcabcabc", "abcabc"], vocab_size=270, min_frequency=2)
        restored = ByteBPETokenizer.from_vocab(tokenizer.id_to_char)
        self.assertEqual(restored.encode("abcabc"), tokenizer.encode("abcabc"))
        self.assertEqual(restored.decode(restored.encode("abcabc")), "abcabc")

    def test_unigram_uses_probability_segmentation_and_round_trips(self):
        tokenizer = ByteUnigramTokenizer.train(
            ["hello world " * 12, "hello there " * 8], vocab_size=300, min_frequency=2
        )
        sample = "hello world — こんにちは"
        encoded = tokenizer.encode(sample)
        self.assertEqual(tokenizer.decode(encoded), sample)
        restored = ByteUnigramTokenizer.from_vocab(tokenizer.id_to_char)
        self.assertEqual(restored.encode(sample), encoded)

    def test_manual_only_bpe_vocab_restores_and_keeps_manual_token_id(self):
        from src.ai.native.model import CharTokenizer

        tokenizer = ByteBPETokenizer.train(
            ["rare_piece"], vocab_size=270, min_frequency=2, manual_tokens=["rare_piece"]
        )
        self.assertEqual(tokenizer.manual_tokens_used, ["rare_piece"])
        restored = CharTokenizer.from_vocab(tokenizer.id_to_char)
        self.assertEqual(restored.encode("rare_piece"), tokenizer.encode("rare_piece"))
        self.assertEqual(restored.decode(restored.encode("rare_piece")), "rare_piece")

    def test_bpe_manual_token_ids_follow_vocab_order_but_match_longest_piece(self):
        tokenizer = ByteBPETokenizer.train(
            ["numpy.array"], vocab_size=270, min_frequency=2,
            manual_tokens=["numpy", "numpy.array"],
        )
        encoded = tokenizer.encode("numpy.array")
        self.assertEqual(len(encoded), 1)
        self.assertEqual(tokenizer.id_to_char[encoded[0]], f"<bpe-manual:{b'numpy.array'.hex()}>" )
        restored = ByteBPETokenizer.from_vocab(tokenizer.id_to_char)
        self.assertEqual(restored.decode(restored.encode("numpy.array")), "numpy.array")

    def test_unigram_byte_fallback_handles_unseen_text(self):
        tokenizer = ByteUnigramTokenizer.train(["alpha beta " * 5], vocab_size=280, min_frequency=2)
        sample = "未知の文字列🙂"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_training_factory_supports_bpe_and_unigram_and_restores_by_vocab(self):
        from src.ai.native.model import CharTokenizer
        from src.ai.native.train_sft import build_tokenizer

        rows = [
            {"prompt": "import numpy as np", "completion": "numpy.array([1, 2])"},
            {"prompt": "import numpy", "completion": "numpy.zeros((2, 2))"},
        ]
        for kind in ("bpe", "unigram"):
            with self.subTest(kind=kind):
                tokenizer = build_tokenizer(rows, tokenizer_kind=kind, tokenizer_vocab_size=280)
                self.assertEqual(tokenizer.decode(tokenizer.encode("numpy λ 日本語")), "numpy λ 日本語")
                restored = CharTokenizer.from_vocab(tokenizer.id_to_char)
                self.assertEqual(restored.encode("numpy λ 日本語"), tokenizer.encode("numpy λ 日本語"))

    def test_approved_manual_tokens_are_used_by_bpe_and_unigram_only_when_present(self):
        from src.ai.native.train_sft import build_tokenizer

        rows = [
            {"prompt": "import numpy", "completion": "numpy"},
            {"prompt": "use numpy", "completion": "numpy"},
        ]
        for kind in ("bpe", "unigram"):
            with self.subTest(kind=kind):
                tokenizer = build_tokenizer(
                    rows, tokenizer_kind=kind, tokenizer_vocab_size=280,
                    manual_tokens=["numpy", "not_present"],
                )
                self.assertEqual(tokenizer.manual_tokens_used, ["numpy"])
                self.assertEqual(len(tokenizer.encode("numpy")), 1)
                self.assertEqual(tokenizer.decode(tokenizer.encode("numpy")), "numpy")
                restored = build_tokenizer(
                    rows, tokenizer.id_to_char, tokenizer_kind=kind,
                    manual_tokens=["numpy", "not_present"],
                )
                self.assertEqual(restored.manual_tokens_used, ["numpy"])
                self.assertEqual(restored.encode("numpy"), tokenizer.encode("numpy"))

    def test_factory_rejects_unsafe_migration_from_character_vocab(self):
        from src.ai.native.model import CharTokenizer
        from src.ai.native.train_sft import build_tokenizer

        old = CharTokenizer.from_texts(["legacy checkpoint"])
        with self.assertRaisesRegex(ValueError, "fresh byte-subword checkpoint"):
            build_tokenizer([{"prompt": "a", "completion": "b"}], old.id_to_char, tokenizer_kind="bpe")

    def test_rejects_invalid_vocab_kind_and_limits(self):
        with self.assertRaises(ValueError):
            ByteBPETokenizer.train(["abc"], vocab_size=259)
        with self.assertRaises(ValueError):
            ByteUnigramTokenizer.train(["abc"], vocab_size=260, min_frequency=0)


if __name__ == "__main__":
    unittest.main()
