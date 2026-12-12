import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.action_decoder import PROTOCOL_SAMPLE, NativeActionDecoder
from src.ai.native.model import ByteTokenizer, CharTokenizer, HybridByteTokenizer, SPECIAL_COUNT
from src.foundations.execution.trace_store import VerifiedToolTraceStore


class FakeModel:
    def __init__(self, output):
        self.output = output
        self.calls = 0

    def generate(self, prompt, tokenizer, max_new_tokens=32):
        self.calls += 1
        self.prompt = prompt
        return self.output


class NativeActionDecoderTests(unittest.TestCase):
    def _proposal(self):
        return {
            "schema_version": 1,
            "proposal_id": "demo-1",
            "action": "state.inspect",
            "arguments": {},
            "justification": "Inspect available runtime state",
            "evidence": ["user_request"],
        }

    def test_diagnose_reports_missing_protocol_without_generation_or_trace(self):
        with tempfile.TemporaryDirectory() as temp:
            model = FakeModel(json.dumps(self._proposal()))
            trace_path = Path(temp) / "traces.jsonl"
            decoder = NativeActionDecoder(
                model, CharTokenizer.from_texts(["only letters"]),
                VerifiedToolTraceStore(trace_path),
            )
            result = decoder.diagnose()
            self.assertEqual(result["status"], "decoder_unavailable")
            self.assertEqual(result["reason_code"], "TOKENIZER_PROTOCOL_UNSUPPORTED")
            self.assertTrue(result["missing_protocol_characters"])
            self.assertFalse(result["execution_performed"])
            self.assertEqual(model.calls, 0)
            self.assertFalse(trace_path.exists())

    def test_diagnose_checks_full_prompt_and_does_not_generate(self):
        with tempfile.TemporaryDirectory() as temp:
            model = FakeModel(json.dumps(self._proposal()))
            trace_path = Path(temp) / "traces.jsonl"
            decoder = NativeActionDecoder(
                model, ByteTokenizer(), VerifiedToolTraceStore(trace_path)
            )
            result = decoder.diagnose()
            self.assertEqual(result["status"], "ready")
            self.assertTrue(result["protocol_supported"])
            self.assertTrue(result["prompt_supported"])
            self.assertFalse(result["execution_performed"])
            self.assertEqual(model.calls, 0)
            self.assertFalse(trace_path.exists())

    def test_hybrid_byte_tokenizer_preserves_source_tokens_and_covers_japanese_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            source = CharTokenizer.from_texts([PROTOCOL_SAMPLE + "日本語の状態確認"])
            tokenizer = HybridByteTokenizer(
                retained_tokens=source.id_to_char[SPECIAL_COUNT:]
            )
            for token in source.id_to_char[:SPECIAL_COUNT]:
                self.assertIn(token, tokenizer.char_to_id)
            for token in source.id_to_char[SPECIAL_COUNT:]:
                self.assertEqual(tokenizer.decode(tokenizer.encode(token)), token)
            model = FakeModel(json.dumps(self._proposal()))
            trace_path = Path(temp) / "traces.jsonl"
            decoder = NativeActionDecoder(
                model, tokenizer, VerifiedToolTraceStore(trace_path)
            )
            result = decoder.diagnose("日本語の依頼を確認してください")
            self.assertEqual(result["status"], "ready")
            self.assertTrue(result["protocol_supported"])
            self.assertTrue(result["prompt_supported"])
            self.assertEqual(model.calls, 0)
            self.assertFalse(trace_path.exists())

    def test_unsupported_tokenizer_fails_closed_without_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            model = FakeModel(json.dumps(self._proposal()))
            tokenizer = CharTokenizer.from_texts(["only letters"])
            decoder = NativeActionDecoder(
                model, tokenizer, VerifiedToolTraceStore(Path(temp) / "traces.jsonl")
            )
            result = decoder.propose("inspect state")
            self.assertEqual(result["status"], "decoder_unavailable")
            self.assertEqual(model.calls, 0)
            self.assertFalse((Path(temp) / "traces.jsonl").exists())

    def test_protocol_characters_are_not_enough_when_prompt_words_are_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            tokenizer = CharTokenizer.from_texts([PROTOCOL_SAMPLE])
            model = FakeModel(json.dumps(self._proposal()))
            decoder = NativeActionDecoder(
                model, tokenizer, VerifiedToolTraceStore(Path(temp) / "traces.jsonl")
            )
            result = decoder.propose("inspect state")
            self.assertEqual(result["status"], "decoder_unavailable")
            self.assertEqual(result["reason_code"], "TOKENIZER_PROMPT_UNSUPPORTED")
            self.assertEqual(model.calls, 0)

    def test_valid_proposal_is_recorded_as_pending_but_never_executed(self):
        with tempfile.TemporaryDirectory() as temp:
            output = json.dumps(self._proposal(), separators=(",", ":"))
            tokenizer = ByteTokenizer()
            model = FakeModel(output)
            trace = VerifiedToolTraceStore(Path(temp) / "traces.jsonl")
            decoder = NativeActionDecoder(model, tokenizer, trace)
            result = decoder.propose("inspect state")
            self.assertEqual(result["status"], "pending_approval")
            row = next(iter(trace.iter_records()))
            self.assertEqual(row["host_decision"]["status"], "pending")
            self.assertFalse(row["host_decision"]["executed"])
            self.assertEqual(row["verification"]["status"], "UNVERIFIED")
            self.assertEqual(list(trace.iter_training_samples()), [])

    def test_malformed_or_non_allowlisted_output_is_rejected_without_trace(self):
        with tempfile.TemporaryDirectory() as temp:
            output = '{"action":"shell.execute"}'
            tokenizer = ByteTokenizer()
            model = FakeModel(output)
            trace_path = Path(temp) / "traces.jsonl"
            decoder = NativeActionDecoder(
                model, tokenizer, VerifiedToolTraceStore(trace_path)
            )
            result = decoder.propose("run shell")
            self.assertEqual(result["status"], "rejected")
            self.assertFalse(trace_path.exists())


if __name__ == "__main__":
    unittest.main()
