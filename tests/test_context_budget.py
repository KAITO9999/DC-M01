import unittest

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.foundations.runtime.context_budget import (
    ContextBudgetSettings,
    build_context_phase_plan,
    count_tokens,
    estimate_memory_usage,
    validate_prompt_completion_budgets,
)


class ContextBudgetTests(unittest.TestCase):
    def test_defaults_match_requested_ranges_and_display_context_as_k(self):
        settings = ContextBudgetSettings()
        self.assertEqual(settings.input_tokens, 1536)
        self.assertEqual(settings.output_tokens, 512)
        self.assertEqual(settings.context_tokens, 4096)
        self.assertEqual(settings.context_display, "4K")
        self.assertEqual(settings.context_tokens // (settings.input_tokens + settings.output_tokens), 2)

    def test_budget_auto_adjusts_to_context_to_token_ratio(self):
        settings = ContextBudgetSettings.from_mapping({
            "input_tokens": 2048, "output_tokens": 2048, "context_tokens": 4096,
        })
        ratio = settings.context_tokens / (settings.input_tokens + settings.output_tokens)
        self.assertGreaterEqual(ratio, 2.0)
        self.assertLessEqual(ratio, 4.0)
        self.assertEqual(settings.input_tokens, 1536)
        self.assertEqual(settings.output_tokens, 512)

    def test_limits_reject_out_of_range_values(self):
        with self.assertRaisesRegex(ValueError, "context_tokens"):
            ContextBudgetSettings.from_mapping({"context_tokens": 2048})
        with self.assertRaisesRegex(ValueError, "input_tokens"):
            ContextBudgetSettings.from_mapping({"input_tokens": 256})

    def test_token_count_uses_actual_character_tokenizer_for_both_languages(self):
        tokenizer = CharTokenizer.from_texts(["hello", "こんにちは"])
        english = count_tokens("hello", tokenizer)
        japanese = count_tokens("こんにちは", tokenizer)
        self.assertEqual(english["token_count"], 5)
        self.assertEqual(japanese["token_count"], 5)
        self.assertTrue(english["exact"])
        self.assertTrue(japanese["exact"])
        self.assertEqual(english["tokenizer"], "CharTokenizer")

    def test_prompt_and_completion_budgets_are_validated_separately(self):
        tokenizer = CharTokenizer.from_texts(["prompt", "answer"])
        settings = ContextBudgetSettings(input_tokens=512, output_tokens=512, context_tokens=4096)
        result = validate_prompt_completion_budgets([{"prompt": "prompt", "completion": "answer"}], tokenizer, settings)
        self.assertTrue(result["valid"])
        self.assertTrue(result["exact"])
        self.assertEqual(result["maximum_input_tokens"], 7)
        self.assertEqual(result["maximum_output_tokens"], 7)

    def test_prompt_limit_violation_is_reported_without_truncating_source(self):
        tokenizer = CharTokenizer.from_texts(["x" * 600])
        settings = ContextBudgetSettings(input_tokens=512, output_tokens=512, context_tokens=4096)
        result = validate_prompt_completion_budgets([{"prompt": "x" * 600, "completion": "a"}], tokenizer, settings)
        self.assertFalse(result["valid"])
        self.assertEqual(result["violations"][0]["limit"], "input_tokens")

    def test_completion_limit_violation_is_reported(self):
        tokenizer = CharTokenizer.from_texts(["x" * 600])
        settings = ContextBudgetSettings(input_tokens=512, output_tokens=512, context_tokens=4096)
        result = validate_prompt_completion_budgets([{"prompt": "p", "completion": "x" * 600}], tokenizer, settings)
        self.assertFalse(result["valid"])
        self.assertIn("output_tokens", [row["limit"] for row in result["violations"]])

    def test_unknown_tokenizer_is_not_silently_estimated(self):
        result = count_tokens("hello 日本語", None)
        self.assertIsNone(result["token_count"])
        self.assertFalse(result["exact"])

    def test_five_phase_curve_uses_requested_priority_order_and_smooth_boundaries(self):
        plan = build_context_phase_plan(100)
        self.assertEqual(len(plan["spans"]), 5)
        self.assertEqual([item["phase"] for item in plan["spans"]], [1, 2, 3, 4, 5])
        self.assertEqual([item["priority"] for item in plan["spans"]], [1, 1, 1, 3, 2])
        self.assertGreater(plan["weights"][10], plan["weights"][85])
        self.assertGreater(plan["weights"][90], plan["weights"][70])
        self.assertLessEqual(max(plan["weights"]), 1.5)
        self.assertGreaterEqual(min(plan["weights"]), 0.5)

    def test_phase_plan_can_use_explicit_phase_lengths(self):
        plan = build_context_phase_plan(12, phase_lengths=[2, 3, 1, 4, 2])
        self.assertEqual(
            [(item["start"], item["end"]) for item in plan["spans"]],
            [(0, 2), (2, 5), (5, 6), (6, 10), (10, 12)],
        )
        self.assertEqual(len(plan["weights"]), 12)

    def test_invalid_phase_plan_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "five"):
            build_context_phase_plan(10, phase_lengths=[2, 2, 2, 2])
        with self.assertRaisesRegex(ValueError, "sum"):
            build_context_phase_plan(10, phase_lengths=[2, 2, 2, 2, 1])

    def test_attention_memory_estimate_uses_dense_workspace_below_dispatch_limit(self):
        model = TinyCharGRU(20, embedding_dim=8, hidden_dim=16, attention_io_mode=True)
        estimate = estimate_memory_usage(model, context_tokens=128)
        details = estimate["details"]
        self.assertFalse(details["attention_blockwise"])
        self.assertEqual(details["attention_dense_score_bytes_theoretical"], 4 * 128 * 128 * 4)
        self.assertEqual(
            details["attention_score_workspace_bytes"],
            2 * (4 * 128 * 128 * 4) + 128 * 128,
        )

    def test_attention_memory_estimate_accounts_for_blockwise_score_tiles(self):
        model = TinyCharGRU(20, embedding_dim=8, hidden_dim=32, attention_io_mode=True)
        estimate = estimate_memory_usage(model, context_tokens=768)
        details = estimate["details"]
        self.assertTrue(details["attention_blockwise"])
        self.assertEqual(details["attention_score_tile_bytes"], 4 * 128 * 512 * 4)
        self.assertEqual(
            details["attention_score_workspace_bytes"],
            2 * (4 * 128 * 512 * 4) + 128 * 512,
        )
        dense_workspace = (
            2 * details["attention_dense_score_bytes_theoretical"] + 768 * 768
        )
        self.assertLess(details["attention_score_workspace_bytes"], dense_workspace)

    def test_tiny_gru_memory_estimate_reports_attention_growth_and_available_memory_share(self):
        model = TinyCharGRU(20, embedding_dim=8, hidden_dim=16, attention_io_mode=True)
        estimate = estimate_memory_usage(model, context_tokens=128, total_memory_bytes=1024**3)
        self.assertEqual(estimate["model_family"], "TinyCharGRU")
        self.assertGreater(estimate["estimated_working_set_bytes"], 0)
        self.assertGreater(estimate["estimated_memory_percent"], 0.0)
        self.assertEqual(estimate["basis"], "model_structure_estimate")


if __name__ == "__main__":
    unittest.main()
