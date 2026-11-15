import unittest

from src.ai.native.model import CharTokenizer
from src.context_compression import (
    lexical_terms,
    prepare_intake_context,
    token_budget_trim,
    workbench_compress_output,
)
from src.foundations.runtime.context_budget import ContextBudgetSettings


class TokenBudgetCompressionTests(unittest.TestCase):
    def test_mixed_cjk_identifier_tokens_are_split_for_memory_retrieval(self):
        remembered = "このテストの記憶値は ALPHA-731 です。後で聞くので保持してください。"
        query = "以前に保持したテストの記憶値を確認してください。ALPHA-731に関する記録を検索してください。"
        remembered_terms = lexical_terms(remembered)
        query_terms = lexical_terms(query)
        self.assertIn("731", remembered_terms)
        self.assertIn("731", query_terms)
        self.assertIn("関す", query_terms)
        self.assertGreaterEqual(len(remembered_terms & query_terms) / len(query_terms), 0.30)

    def test_token_budget_uses_actual_tokenizer_and_preserves_code_fence(self):
        tokenizer = CharTokenizer.from_texts(["database retry policy code"])
        source = (
            "# Summary\n\n"
            "Unrelated weather context.\n\n"
            "Database retry policy should preserve three attempts.\n\n"
            "```python\n"
            "def retry():\n    return 3\n"
            "```\n"
        )
        result = token_budget_trim(
            source, "database retry", tokenizer=tokenizer, max_tokens=100
        )
        self.assertTrue(result["token_count"]["exact"])
        self.assertIn("```python", result["text"])
        self.assertIn("Database retry", result["text"])

    def test_intake_reads_larger_window_then_hands_off_compacted_budget(self):
        tokenizer = CharTokenizer.from_texts(["database retry policy code unrelated context"])
        settings = ContextBudgetSettings()
        source = (
            "Database retry policy should use three attempts.\n\n"
            "Unrelated details about weather and other topics.\n\n"
            "FENCE_OPENpython\n"
            "def retry():\n    return 3\n"
            "FENCE_CLOSE"
        ).replace("FENCE_OPEN", chr(96) * 3).replace("FENCE_CLOSE", chr(96) * 3)
        result = prepare_intake_context(source, "database retry", tokenizer=tokenizer, budget_settings=settings)
        self.assertEqual(result["raw_intake_budget"], 3072)
        self.assertEqual(result["model_input_budget"], 1536)
        self.assertLessEqual(result["handoff_tokens"]["token_count"], 1536)
        self.assertFalse(result["semantic_blur_applied"])
        self.assertIn("Database retry", result["handoff_text"])

    def test_sentence_selection_is_opt_in_and_preserves_default_paragraph_path(self):
        tokenizer = CharTokenizer.from_texts([
            "Database retry policy should use three attempts.",
            "Unrelated weather details.",
            "Never retry a payment after a confirmed charge.",
            "def retry(): return 3",
        ])
        settings = ContextBudgetSettings()
        fence = chr(96) * 3
        source = (
            "Database retry policy should use three attempts. "
            "The retry window is 30 seconds. "
            "Unrelated weather details. "
            "Never retry a payment after a confirmed charge. "
            + fence + "python" + chr(10)
            + "def retry():" + chr(10) + "    return 3" + chr(10)
            + fence
        )
        default = prepare_intake_context(
            source, "database retry", tokenizer=tokenizer, budget_settings=settings,
        )
        sentence = prepare_intake_context(
            source, "database retry", tokenizer=tokenizer,
            budget_settings=settings, selection_strategy="sentence",
        )
        self.assertEqual(default["selection_strategy"], "paragraph")
        self.assertEqual(sentence["selection_strategy"], "sentence")
        self.assertIn("Never retry a payment", sentence["handoff_text"])
        self.assertIn(fence + "python", sentence["handoff_text"])
        self.assertTrue(sentence["handoff_selection_diagnostics"])
        with self.assertRaises(ValueError):
            prepare_intake_context(
                source, "database retry", tokenizer=tokenizer,
                budget_settings=settings, selection_strategy="unknown",
            )

    def test_output_workbench_reports_only_diagnostic_integrity(self):
        tokenizer = CharTokenizer.from_texts(["database retry preserve attempts 3"])
        draft = (
            "Database retry should preserve three attempts.\n\n"
            "Secondary detail about irrelevant weather.\n\n"
            "FENCE_OPENpython\n"
            "def retry():\n    return 3\n"
            "FENCE_CLOSE"
        ).replace("FENCE_OPEN", chr(96) * 3).replace("FENCE_CLOSE", chr(96) * 3)
        result = workbench_compress_output(draft, "database retry", tokenizer=tokenizer, output_tokens=512, draft_leverage=2.0)
        self.assertIn("Database retry", result["text"])
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["semantic_equivalence_verified"])
        self.assertGreaterEqual(result["diagnostic_reward"], 0.0)
        self.assertLessEqual(result["diagnostic_reward"], 0.05)

    def test_code_fence_budget_uses_expanded_block_tokens_not_internal_marker(self):
        class MarkerTokenizer:
            def encode(self, text):
                if "TOKEN_FENCE_0" in text:
                    return [1]
                return list(text)

        source = "```python\n" + ("x = 1\n" * 24) + "```\n\nA short non-code paragraph."
        result = token_budget_trim(source, "unrelated", tokenizer=MarkerTokenizer(), max_tokens=12)
        self.assertTrue(result["budget_exceeded_by_protected"])
        self.assertGreater(result["protected_token_count"], 12)
        self.assertGreater(result["actual_token_count"], 12)
        self.assertIn("x = 1", result["text"])
        self.assertNotIn("A short non-code paragraph", result["text"])

    def test_protected_content_can_report_budget_overflow_instead_of_silent_loss(self):
        tokenizer = CharTokenizer.from_texts(["必須のコード"])
        source = "```python\n" + ("x = 1\n" * 30) + "```"
        result = token_budget_trim(source, "unrelated", tokenizer=tokenizer, max_tokens=5)
        self.assertTrue(result["budget_exceeded_by_protected"])
        self.assertIn("x = 1", result["text"])


if __name__ == "__main__":
    unittest.main()
