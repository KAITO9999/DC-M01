import base64
import json
import random
import string
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from src.adaptive_core import AdaptiveMemory
from src.foundations.learning.economy import LearningRewardLedger
from src.foundations.learning.memory import FeedbackHistoryStore
from src.learning_runtime import sanitize_legacy_result_memory


class QATRecordIntegrityTests(unittest.TestCase):
    def test_feedback_qat_level_never_replaces_private_continuous_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "private_learning"
            store = FeedbackHistoryStore(root)
            recorded = store.record("answer_check", 0.237, details={"answer": "verbatim"})
            raw_path = root / "raw_feedback.jsonl"
            raw_row = json.loads(raw_path.read_text(encoding="utf-8").splitlines()[0])
            reopened = FeedbackHistoryStore(root)
            self.assertEqual(raw_row["raw_score"], 0.237)
            self.assertEqual(raw_row["details"]["answer"], "verbatim")
            self.assertEqual(reopened._read_private_rows()[0]["raw_score"], 0.237)
            public = reopened.public_history()[0]
            self.assertNotIn("raw_score", public)
            self.assertNotIn("details", public)
            self.assertEqual(public["sequence_id"], recorded["sequence_id"])

    def test_memory_archive_compression_round_trips_original_float_and_payload(self):
        memory = AdaptiveMemory(capacity=4)
        payload = {"exact_value": 0.237, "text": "原文保持", "counts": [1, 2, 3]}
        memory.write("record", payload, importance=0.75, reward=0.237, timestamp=12.5)
        self.assertTrue(memory.compress("record"))
        self.assertTrue(memory.restore("record", timestamp=13.0))
        restored = memory.inspect("record")
        self.assertEqual(restored["value"], payload)
        self.assertEqual(restored["reward"], 0.237)
        self.assertEqual(restored["importance"], 0.75)

    def test_learning_economy_keeps_raw_reward_next_to_auxiliary_qat_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "economy.json"
            economy = LearningRewardLedger(path)
            economy.record_task("verified", 0.237, cost=0.1, correct=True)
            state = json.loads(path.read_text(encoding="utf-8"))
            event = state["task_last_event"]
            self.assertEqual(event["reward_amount"], 0.237)
            self.assertIn(event["qat_reward_code"], (0, 1, 2, 3))
            self.assertIn("motivation_reward", event)

    def test_large_legacy_qat_record_is_migrated_losslessly_with_resumable_chunks(self):
        rng = random.Random(71)
        large_answer = "".join(rng.choices(string.ascii_letters + string.digits, k=40_000))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            memory_path = root / "memory.json"
            private_root = root / "private"
            memory = AdaptiveMemory(capacity=4)
            memory.write(
                "result:large",
                {"prompt": "retain", "expected": "yes", "answer": large_answer,
                 "reward_raw": 0.237, "exact_match": False},
                reward=0.237,
                timestamp=42.0,
            )
            memory.save(memory_path)

            original_record = FeedbackHistoryStore.record
            writes = 0

            def interrupt_after_first_chunk(store, *args, **kwargs):
                nonlocal writes
                writes += 1
                if writes == 2:
                    raise OSError("simulated interruption between chunks")
                return original_record(store, *args, **kwargs)

            with patch.object(FeedbackHistoryStore, "record", new=interrupt_after_first_chunk):
                with self.assertRaisesRegex(OSError, "simulated interruption"):
                    sanitize_legacy_result_memory(memory, memory_path, private_root)
            self.assertIn("answer", memory._records["result:large"].value)

            migrated = sanitize_legacy_result_memory(memory, memory_path, private_root)
            self.assertEqual(migrated, 1)
            private_rows = FeedbackHistoryStore(private_root)._read_private_rows()
            chunks = [
                row["details"] for row in private_rows
                if row.get("details", {}).get("legacy_memory_key") == "result:large"
                and row["details"].get("legacy_record_payload_encoding") == "zlib+base64"
            ]
            self.assertGreater(len(chunks), 1)
            expected_count = chunks[0]["legacy_record_payload_chunk_count"]
            self.assertEqual(len(chunks), expected_count)
            self.assertEqual({item["legacy_record_payload_chunk_index"] for item in chunks}, set(range(expected_count)))
            encoded = "".join(item["legacy_record_payload_chunk"] for item in sorted(
                chunks, key=lambda row: row["legacy_record_payload_chunk_index"]
            ))
            original = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
            self.assertEqual(original["record"]["value"]["answer"], large_answer)
            self.assertNotIn("answer", memory._records["result:large"].value)
            self.assertEqual(
                sanitize_legacy_result_memory(memory, memory_path, private_root), 0
            )


if __name__ == "__main__":
    unittest.main()
