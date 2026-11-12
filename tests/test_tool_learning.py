import tempfile
import unittest
from pathlib import Path

from src.markdown_history_cache import MarkdownHistoryCache
from src.tool_learning import (
    MemoryAccessController,
    ToolExperienceStore,
    force_calculator,
)


class ToolLearningTests(unittest.TestCase):
    def test_forced_calculator_runs_even_when_candidate_is_correct_and_records_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ToolExperienceStore(Path(directory) / "tool_experiences.jsonl")
            result = force_calculator("12 + 7", model_candidate="19", store=store)
            self.assertEqual(result["tool_result"], "19")
            self.assertTrue(result["forced"])
            self.assertTrue(result["candidate_was_correct"])
            rows = store.list_experiences()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["tool"], "calculator")
            self.assertEqual(rows[0]["mode"], "forced")
            self.assertEqual(rows[0]["training_status"], "pending")
            self.assertEqual(rows[0]["tool_result"], "19")

    def test_forced_tool_can_record_a_post_tool_model_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ToolExperienceStore(Path(directory) / "tool_experiences.jsonl")
            result = force_calculator("8 + 6", model_candidate="8", store=store,
                                      model_observation={"prompt": "数値 14 に対して応答せよ。",
                                                         "response": "14", "unknown_count": 0})
            self.assertEqual(result["model_observation"]["response"], "14")
            self.assertEqual(store.list_experiences()[0]["model_observation"]["unknown_count"], 0)

    def test_tool_experience_rejects_unknown_tool_and_oversized_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ToolExperienceStore(Path(directory) / "tool_experiences.jsonl")
            with self.assertRaises(ValueError):
                store.record("shell", "prompt", {}, "result", forced=True)
            with self.assertRaises(ValueError):
                store.record("calculator", "p" * 10000, {}, "r", forced=True)

    def test_recent_memory_is_free_but_archived_memory_costs_more(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            recent = cache.append_session("recent", "free", timestamp=1000, importance=0.9)
            old = cache.append_session("old", "archived content " * 200, timestamp=100, importance=0.1)
            old_id = old["id"]
            cache.consolidate("middle", now=1001)
            access = MemoryAccessController(cache, Path(directory) / "ledger.json", initial_balance=10,
                                            free_recent_count=1, old_cost=1, archived_cost=3)
            free = access.read(recent["id"], now=1002)
            self.assertEqual(free["cost"], 0)
            paid = access.read(old_id, now=1002)
            self.assertEqual(paid["cost"], 3)
            self.assertEqual(access.status()["balance"], 7)
            self.assertIn("archived content", paid["content"])

    def test_memory_access_refuses_when_virtual_balance_is_insufficient(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            row = cache.append_session("old", "historical", timestamp=100)
            access = MemoryAccessController(cache, Path(directory) / "ledger.json", initial_balance=0,
                                            free_recent_count=0, old_cost=2)
            with self.assertRaisesRegex(ValueError, "insufficient"):
                access.read(row["id"], now=1000)
            self.assertEqual(access.status()["balance"], 0)

    def test_recent_memory_read_is_persisted_as_free_and_history_integrity_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            row = cache.append_session("recent", "verified answer", timestamp=1000)
            access = MemoryAccessController(cache, Path(directory) / "ledger.json")
            result = access.read(row["id"], now=1001)
            self.assertEqual(result["content"], "verified answer")
            reopened = MemoryAccessController(cache, Path(directory) / "ledger.json")
            self.assertEqual(reopened.status()["balance"], 100)
            self.assertEqual(len(reopened.status()["transactions"]), 1)

    def test_concurrent_paid_memory_reads_cannot_overdraw_or_lose_debits(self):
        import concurrent.futures
        import threading

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            rows = [cache.append_session(f"old-{i}", f"historical {i}", timestamp=i)
                    for i in range(12)]
            ledger_path = Path(directory) / "ledger.json"
            controllers = [MemoryAccessController(cache, ledger_path, initial_balance=5,
                            free_recent_count=0, old_cost=1) for _ in range(12)]
            barrier = threading.Barrier(len(rows))

            def read_one(index):
                barrier.wait()
                try:
                    controllers[index].read(rows[index]["id"], now=1000 + index)
                    return "charged"
                except ValueError as exc:
                    if "insufficient" in str(exc):
                        return "insufficient"
                    raise

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(rows)) as pool:
                outcomes = list(pool.map(read_one, range(len(rows))))

            self.assertEqual(outcomes.count("charged"), 5)
            self.assertEqual(outcomes.count("insufficient"), 7)
            final = MemoryAccessController(cache, ledger_path, initial_balance=0).status()
            self.assertEqual(final["balance"], 0)
            self.assertEqual(len(final["transactions"]), 5)


if __name__ == "__main__":
    unittest.main()
