import unittest

from src.ai.native.model import ByteTokenizer
from src.foundations.memory.context_selection import (
    recomp_extractive_compress,
    sentence_budget_trim,
)


class SentenceContextSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_selects_relevant_sentences_and_keeps_source_order(self):
        source = (
            "The weather is sunny today. "
            "Database retries use bounded exponential backoff. "
            "The database connection is verified after retry."
        )
        report = sentence_budget_trim(
            source, "database retry", tokenizer=self.tokenizer, max_tokens=100,
            mmr_lambda=0.9,
        )
        self.assertIn("Database retries", report["text"])
        self.assertIn("database connection", report["text"])
        self.assertNotIn("weather", report["text"])
        self.assertTrue(report["trimmed"])

    def test_protects_code_constraints_numbers_and_negation(self):
        source = (
            "The user interface uses a blue theme. "
            "Never execute arbitrary code. "
            "Timeout must remain 30 seconds. "
            "```python\nassert retry_count <= 3\n```"
        )
        report = sentence_budget_trim(
            source, "blue theme", tokenizer=self.tokenizer, max_tokens=20,
        )
        self.assertIn("Never execute arbitrary code", report["text"])
        self.assertIn("30 seconds", report["text"])
        self.assertIn("assert retry_count <= 3", report["text"])
        self.assertTrue(report["protected_content_exceeds_budget"])

    def test_recomp_style_extractive_returns_empty_when_no_support_exists(self):
        report = recomp_extractive_compress(
            "A compact database retry guide.",
            "visual scene segmentation",
            tokenizer=self.tokenizer,
            max_tokens=100,
        )
        self.assertFalse(report["should_augment"])
        self.assertEqual(report["text"], "")
        self.assertEqual(report["selective_empty_reason"], "no_query_support")

    def test_recomp_style_extractive_uses_source_sentences(self):
        report = recomp_extractive_compress(
            "Database retries need bounded backoff. "
            "Rain is expected in the evening.",
            "database retries",
            tokenizer=self.tokenizer,
            max_tokens=100,
        )
        self.assertTrue(report["should_augment"])
        self.assertIn("Database retries", report["text"])
        self.assertNotIn("Rain", report["text"])
        self.assertEqual(report["method"], "recomp_style_extractive_selective")

    def test_rejects_missing_tokenizer_and_invalid_budget(self):
        with self.assertRaises(ValueError):
            sentence_budget_trim("source", "query", tokenizer=None, max_tokens=10)
        with self.assertRaises(ValueError):
            sentence_budget_trim("source", "query", tokenizer=self.tokenizer, max_tokens=0)


if __name__ == "__main__":
    unittest.main()
