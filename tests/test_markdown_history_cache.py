import tempfile
import unittest
from pathlib import Path

from src.markdown_history_cache import MarkdownHistoryCache


class MarkdownHistoryCacheTests(unittest.TestCase):
    def test_default_retention_is_30_days_and_unlimited_is_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            self.assertEqual(cache.retention_days, 30)
            cache.configure_retention(None)
            reopened = MarkdownHistoryCache(Path(directory) / "md")
            self.assertIsNone(reopened.retention_days)

    def test_recent_history_restores_across_runtime_restart_and_respects_importance_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            cache.append_session("casual", "small answer", timestamp=1000, importance=0.01)
            cache.append_session("project implementation", "verified code", timestamp=1001, importance=0.95)
            self.assertEqual(cache.recent_sessions(now=1002), [
                ("casual", "small answer"), ("project implementation", "verified code")
            ])
            result = cache.consolidate("initial", now=1002)
            self.assertIn(result["actions"][0]["action"], {"deactivate_from_context", "gzip_archive"})
            self.assertEqual(cache.recent_sessions(now=1002), [
                ("project implementation", "verified code")
            ])

    def test_middle_stage_gzip_archive_is_lossless_and_late_stage_removes_from_active_context(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            text = "Repeated context " * 200
            cache.append_session("low-value", text, timestamp=1000, importance=0.1)
            result = cache.consolidate("middle", now=1001)
            self.assertEqual(result["archived_sessions"], 1)
            self.assertEqual(cache.recent_sessions(now=1001), [("low-value", text)])
            late = cache.consolidate("late", now=1002)
            self.assertEqual(late["active_sessions"], 0)
            self.assertEqual(cache.recent_sessions(now=1002), [])
            self.assertEqual(cache.list_entries()[0]["path"], "archive/00000000001000000000.md.gz")
            self.assertTrue((Path(directory) / "md" / "archive" / "00000000001000000000.md.gz").is_file())

    def test_early_stage_compresses_low_importance_history_without_context_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            cache.append_session("throwaway", "repeat " * 300, timestamp=1000, importance=0.01)
            result = cache.consolidate("initial", now=1001)
            self.assertEqual(result["archived_sessions"], 1)
            self.assertEqual(cache.recent_sessions(now=1001), [])
            row = cache.list_entries()[0]
            self.assertTrue(row["archived"])
            self.assertTrue((Path(directory) / "md" / row["path"]).is_file())

    def test_automatic_consolidation_moves_from_initial_to_middle_to_late_by_cache_pressure(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("initial low value", "small", timestamp=1000, importance=0.01)
            initial = cache.auto_consolidate(middle_threshold_bytes=1000, late_threshold_bytes=5000)
            self.assertEqual(initial["stage"], "initial")
            cache.append_session("middle low value", "middle " * 300, timestamp=1001, importance=0.2)
            middle = cache.auto_consolidate(middle_threshold_bytes=1000, late_threshold_bytes=5000)
            self.assertEqual(middle["stage"], "middle")
            self.assertGreaterEqual(middle["archived_sessions"], 1)
            cache.append_session("late low value", "late " * 2000, timestamp=1002, importance=0.5)
            late = cache.auto_consolidate(middle_threshold_bytes=1000, late_threshold_bytes=5000)
            self.assertEqual(late["stage"], "late")
            self.assertFalse(any(row[0] == "late low value" for row in cache.recent_sessions()))

    def test_retrieval_uses_importance_and_query_match_instead_of_newest_first(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            cache.append_session("old database recovery", "Use bounded retry", timestamp=1000, importance=0.95)
            cache.append_session("recent weather", "Sunny", timestamp=1001, importance=0.2)
            found = cache.retrieve_sessions("database recovery", limit=1, now=1002)
            self.assertEqual(found[0][:2], ("old database recovery", "Use bounded retry"))
            self.assertEqual(found[0][2], 0.95)

    def test_japanese_query_retrieval_uses_partial_character_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            cache.append_session(
                "チャンク処理の遅延読み込みで初期スパイクを抑える",
                "プリロードを利用する",
                timestamp=1000, importance=0.25,
            )
            cache.append_session(
                "今日の天気予報と気温",
                "晴れのち曇り",
                timestamp=1001, importance=1.0,
            )
            found = cache.retrieve_sessions("チャンク処理 遅延読み込み", limit=1, now=1002)
            self.assertEqual(found[0][:2], (
                "チャンク処理の遅延読み込みで初期スパイクを抑える",
                "プリロードを利用する",
            ))

    def test_indexed_retrieval_reads_only_top_ranked_canonical_sessions(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            for index in range(40):
                cache.append_session(
                    f"database migration record {index}",
                    f"preserve exact migration order {index}",
                    timestamp=1000 + index,
                    importance=0.5,
                )
            with patch.object(cache, "_read_session_content", wraps=cache._read_session_content) as read:
                found = cache.retrieve_sessions("database migration", limit=2, now=1100)
            self.assertEqual(len(found), 2)
            self.assertEqual(read.call_count, 2)
            self.assertTrue(cache.search_index_path.is_file())
            self.assertEqual(cache.search_index_path.stat().st_mode & 0o777, 0o600)

    def test_search_index_is_rebuildable_from_canonical_manifest_and_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "md"
            cache = MarkdownHistoryCache(root)
            text = "database recovery " * 120
            cache.append_session("database recovery source", text, timestamp=1000, importance=0.2)
            cache.consolidate("middle", now=1001)
            cache.search_index_path.unlink()
            rebuilt = MarkdownHistoryCache(root)
            found = rebuilt.retrieve_sessions("database recovery", limit=1, now=1002)
            self.assertEqual(found[0][1], text)
            self.assertTrue(rebuilt.search_index_path.is_file())

    def test_session_reads_reject_tampered_content(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            row = cache.append_session("database recovery", "use bounded retry", timestamp=1000)
            path = cache.root / row["path"]
            path.write_text("tampered session", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                cache.retrieve_sessions("database", now=1001)
            with self.assertRaisesRegex(ValueError, "integrity check failed"):
                cache.recent_sessions(now=1001)

    def test_archived_session_retrieval_verifies_and_reads_original_content(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            text = "database recovery " * 200
            cache.append_session("database recovery method", text, timestamp=1000, importance=0.1)
            cache.consolidate("middle", now=1001)
            found = cache.retrieve_sessions("database recovery", limit=1, now=1002)
            self.assertEqual(found[0][1], text)

    def test_versioned_artifacts_are_immutable_and_never_removed_by_consolidation(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md")
            first = cache.store_artifact("runtime-code", "v1", "# complete\n\nprint('one')",
                                         complete=True, timestamp=1000)
            second = cache.store_artifact("runtime-code", "v2", "# complete\n\nprint('two')",
                                          complete=True, timestamp=1001)
            self.assertTrue(first["complete"])
            self.assertTrue(second["complete"])
            restored = cache.read_artifact("runtime-code", "v1")
            self.assertIn("print('one')", restored["markdown"])
            self.assertEqual(restored["metadata"]["sha256"], first["sha256"])
            with self.assertRaises(FileExistsError):
                cache.store_artifact("runtime-code", "v1", "overwrite", complete=True)
            for stage in ("initial", "middle", "late"):
                cache.consolidate(stage, now=100000000)
            artifacts = [row for row in cache.list_entries() if row["kind"] == "artifact"]
            self.assertEqual({row["version"] for row in artifacts}, {"v1", "v2"})
            for row in artifacts:
                self.assertTrue((Path(directory) / "md" / row["path"]).is_file())


if __name__ == "__main__":
    unittest.main()
