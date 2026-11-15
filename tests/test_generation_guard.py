import unittest

from src.ai.native.generation_guard import detect_pathological_cycle


class GenerationEmergencyGuardTests(unittest.TestCase):
    def test_detects_only_long_exact_short_cycle_without_line_breaks(self):
        cycle = [11, 12, 13, 14, 15, 16]
        result = detect_pathological_cycle(cycle * 48)
        self.assertIsNotNone(result)
        self.assertEqual(result["period_tokens"], len(cycle))
        self.assertGreaterEqual(result["cycles"], 24)

    def test_does_not_flag_short_or_ordinary_repetition(self):
        self.assertIsNone(detect_pathological_cycle([7] * 40))
        self.assertIsNone(detect_pathological_cycle([7, 8] * 80))

    def test_does_not_flag_repeated_multiline_code_blocks(self):
        line_break = 999
        result = detect_pathological_cycle(
            ([1, 2, line_break, 3, 4, line_break] * 64),
            line_break_token_ids={line_break},
        )
        self.assertIsNone(result)

    def test_tiny_gru_stops_only_after_emergency_cycle_threshold(self):
        import torch

        from src.ai.native.model import CharTokenizer, TinyCharGRU

        tokenizer = CharTokenizer.from_texts(["prompt", "a", "\n"])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=4, hidden_dim=6)
        repeated_id = tokenizer.char_to_id["a"]
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.output.bias.fill_(-1.0)
            model.output.bias[repeated_id] = 1.0

        short = model.generate_cached("prompt", tokenizer, max_new_tokens=80)
        self.assertEqual(short, "a" * 80)
        self.assertIsNone(model.last_generation_stop_reason)

        long = model.generate_cached("prompt", tokenizer, max_new_tokens=300)
        self.assertEqual(len(long), 256)
        self.assertEqual(model.last_generation_stop_reason["reason"], "pathological_exact_token_cycle")
        self.assertFalse(model.last_generation_stop_reason["logit_penalty_applied"])

    def test_tiny_gru_does_not_stop_repeated_multiline_code(self):
        import torch

        from src.ai.native.model import CharTokenizer, TinyCharGRU

        tokenizer = CharTokenizer.from_texts(["prompt", "\n"])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=4, hidden_dim=6)
        newline_id = tokenizer.char_to_id["\n"]
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.output.bias.fill_(-1.0)
            model.output.bias[newline_id] = 1.0

        output = model.generate_cached("prompt", tokenizer, max_new_tokens=300)
        self.assertEqual(output, "\n" * 300)
        self.assertIsNone(model.last_generation_stop_reason)

    def test_streaming_detector_does_not_request_unbounded_length_hint(self):
        class NoLengthHintIterator:
            def __init__(self, values):
                self._values = iter(values)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._values)

            def __length_hint__(self):
                raise AssertionError("cycle guard must not request an unbounded length hint")

        result = detect_pathological_cycle(NoLengthHintIterator([31, 32, 33] * 100))
        self.assertIsNotNone(result)
        self.assertEqual(result["period_tokens"], 3)

    def test_caps_emergency_guard_retained_memory_window(self):
        with self.assertRaisesRegex(ValueError, "cannot exceed 65536"):
            detect_pathological_cycle([1, 2], min_cycles=10000, max_period_tokens=256)
        from src.ai.native.generation_guard import GenerationCycleGuard
        with self.assertRaisesRegex(ValueError, "min_generated_tokens"):
            GenerationCycleGuard(min_generated_tokens=100000)

    def test_rejects_invalid_token_sequences(self):
        with self.assertRaises(TypeError):
            detect_pathological_cycle("abab")
        with self.assertRaises(ValueError):
            detect_pathological_cycle([1, True, 2])


if __name__ == "__main__":
    unittest.main()
