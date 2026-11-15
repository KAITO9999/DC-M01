import unittest

from src.ai.native.train_sft import score_validation
from src.model import CharTokenizer


class ValidationGenerationTests(unittest.TestCase):
    def test_validation_prefers_cached_generation_when_available(self):
        class CachedOnlyModel:
            def generate_cached(self, prompt, tokenizer, max_new_tokens=32):
                return "ok"

            def generate(self, prompt, tokenizer, max_new_tokens=32):
                raise AssertionError("uncached generation should not be selected")

        tokenizer = CharTokenizer.from_texts(["prompt", "ok"])
        rows = [{"prompt": "prompt", "completion": "ok"}]

        scores = score_validation(CachedOnlyModel(), rows, tokenizer)

        self.assertEqual(scores["exact"], 1)
        self.assertEqual(scores["count"], 1)


    def test_byte_tokenizer_generation_budget_counts_utf8_tokens(self):
        from src.ai.native.model import ByteTokenizer

        class CapturingModel:
            def __init__(self):
                self.max_new_tokens = None

            def generate_cached(self, prompt, tokenizer, max_new_tokens=32):
                self.max_new_tokens = max_new_tokens
                return "猫猫猫"

        tokenizer = ByteTokenizer()
        model = CapturingModel()
        scores = score_validation(
            model,
            [{"prompt": "code", "completion": "猫猫猫"}],
            tokenizer,
        )

        self.assertEqual(scores["exact"], 1)
        self.assertEqual(model.max_new_tokens, len(tokenizer.encode("猫猫猫")) + 2)

    def test_validation_generation_can_use_a_stratified_sample(self):
        class CapturingModel:
            def __init__(self):
                self.prompts = []

            def generate_cached(self, prompt, tokenizer, max_new_tokens=32):
                self.prompts.append(prompt)
                return "ok"

        rows = [
            {"prompt": f"py-{i}", "completion": "ok", "language_labels": ["Python"]}
            for i in range(6)
        ] + [
            {"prompt": f"java-{i}", "completion": "ok", "language_labels": ["Java"]}
            for i in range(6)
        ] + [
            {"prompt": f"rust-{i}", "completion": "ok", "language_labels": ["Rust"]}
            for i in range(6)
        ]
        model = CapturingModel()
        scores = score_validation(
            model,
            rows,
            CharTokenizer.from_texts(["ok", *[r["prompt"] for r in rows]]),
            max_examples=6,
        )

        self.assertEqual(scores["count"], 6)
        self.assertEqual(len(model.prompts), 6)
        self.assertEqual({prompt.split("-")[0] for prompt in model.prompts}, {"py", "java", "rust"})
        self.assertFalse(scores["full_evaluation"])



class GenerationDiagnosticsTests(unittest.TestCase):
    def test_score_validation_persists_actual_and_expected_outputs(self):
        import json
        import tempfile
        from pathlib import Path

        class WrongModel:
            def generate_cached(self, prompt, tokenizer, max_new_tokens=32):
                return "print(1)"

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "generation.jsonl"
            rows = [{"prompt": "print(", "completion": "print(2)"}]
            score_validation(
                WrongModel(), rows, CharTokenizer.from_texts(["print(1)print(2)"]),
                diagnostics_path=target,
                diagnostic_metadata={"epoch": 7, "phase": "sampled"},
            )
            records = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["expected"], "print(2)")
        self.assertEqual(records[0]["actual"], "print(1)")
        self.assertFalse(records[0]["exact_match"])
        self.assertEqual(records[0]["metadata"]["epoch"], 7)
        self.assertIn("first_mismatch", records[0])


class IntraOutputRepetitionTests(unittest.TestCase):
    def test_repeated_character_ngrams_are_detected_independently_of_cross_sample_penalty(self):
        from src.ai.native.train_sft import _intra_output_repetition

        result = _intra_output_repetition("te te te te te")
        self.assertGreater(result["max_repeated_ngram_count"], 1)
        self.assertGreater(result["repeated_ngram_fraction"], 0.5)
        self.assertTrue(result["top_repeated_ngrams"])

if __name__ == "__main__":
    unittest.main()
