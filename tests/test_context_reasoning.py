import tempfile
import unittest
from pathlib import Path

from src.context_compression import lossless_cleanup, query_aware_trim, token_coverage
from src.memory_reallocation import MemoryReallocationController
from src.model import CharTokenizer
from src.pattern_reasoning import MemoryRegionReasoner
from src.self_memory import MemoryWorkspace


class StubTokenizer:
    unk_id = 3

    def encode(self, text):
        return [4, 3, 5, 3]


class ContextCompressionTests(unittest.TestCase):
    def test_lossless_cleanup_preserves_fenced_code_and_reports_byte_savings(self):
        source = "Line   \n\n\n~~~py\n  x = 1   \n\n~~~\n\n"
        cleaned, report = lossless_cleanup(source)
        self.assertIn("Line\n\n~~~py\n  x = 1   \n\n~~~", cleaned)
        self.assertFalse(report["lossy"])
        self.assertEqual(report["original_bytes"], len(source.encode("utf-8")))
        self.assertGreaterEqual(report["bytes_saved"], 0)

    def test_query_trim_keeps_relevant_and_protected_paragraphs(self):
        source = (
            "Unrelated weather paragraph with no relation to this task.\n\n"
            "Database retry policy: preserve the retry count and stop after three attempts.\n\n"
            "必須: Never alter schema migration order. Error code 0xDEAD must be preserved."
        )
        trimmed, report = query_aware_trim(source, "database retry", keep_ratio=0.25)
        self.assertIn("Database retry policy", trimmed)
        self.assertIn("必須:", trimmed)
        self.assertNotIn("Unrelated weather", trimmed)
        self.assertTrue(report["lossy"])
        self.assertLess(report["compression_ratio"], 1.0)

    def test_token_coverage_reports_unknown_characters_without_rewriting_source(self):
        source = "原文 remains untouched"
        report = token_coverage(source, StubTokenizer())
        self.assertEqual(report["known_ratio"], 0.5)
        self.assertEqual(report["unknown_count"], 2)
        self.assertEqual(report["token_count"], 4)
        self.assertEqual(source, "原文 remains untouched")


class MemoryRegionReasonerTests(unittest.TestCase):
    def test_reasoner_filters_oov_history_and_preserves_the_training_alphabet(self):
        tokenizer = CharTokenizer.from_texts(["数値 1 に対して応答せよ。", "数値 2 に対して応答せよ。", "1", "2"])
        with tempfile.TemporaryDirectory() as directory:
            workspace = MemoryWorkspace()
            controller = MemoryReallocationController(workspace, Path(directory) / "audit.jsonl")
            reasoner = MemoryRegionReasoner(workspace, controller, tokenizer=tokenizer)
            prepared = reasoner.prepare(
                "数値 2 に対して応答せよ。",
                [
                    ("数値 1 に対して応答せよ。", "1", 0.9),
                    ("ユーザー: 1", "1", 1.0),
                ],
            )
            self.assertTrue(prepared["supported"])
            self.assertEqual(prepared["token_coverage"]["unknown_count"], 0)
            self.assertEqual(prepared["plan"]["history_rejected_oov"], 1)
            self.assertNotIn("ユーザー", prepared["prompt"])
            self.assertTrue(all(char in tokenizer.char_to_id for char in prepared["prompt"]))

    def test_reasoning_uses_separate_ingest_attend_assemble_and_verify_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = MemoryWorkspace()
            controller = MemoryReallocationController(workspace, Path(directory) / "audit.jsonl")
            reasoner = MemoryRegionReasoner(workspace, controller)
            prepared = reasoner.prepare(
                "database retry behavior",
                [
                    ("database retry policy", "Use bounded retries after database errors."),
                    ("weather", "It may rain tomorrow."),
                ],
            )
            self.assertEqual(prepared["plan"]["routing"], "dynamic_content_gate_no_fixed_experts")
            self.assertEqual(prepared["plan"]["input_channel"], "prompt+selected_context")
            self.assertEqual(prepared["plan"]["output_channel"], "answer_slot")
            self.assertEqual(
                [row["phase"] for row in prepared["trace"]],
                ["ingest", "attend", "assemble"],
            )
            self.assertIn("database retry policy", prepared["prompt"])
            self.assertEqual(workspace.layout_name, "default")
            verification = reasoner.complete("verified output")
            self.assertTrue(verification["answer_slot_roundtrip"])
            self.assertEqual(workspace.layout_name, "answer_first")
            self.assertEqual(workspace.read("answer"), "verified output")
            self.assertEqual(len((Path(directory) / "audit.jsonl").read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()
