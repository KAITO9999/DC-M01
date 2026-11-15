import tempfile
import unittest
from pathlib import Path

from src.markdown_history_cache import MarkdownHistoryCache


class MarkdownHistoryCacheTests(unittest.TestCase):
    def test_default_retention_is_unlimited_and_explicit_ttl_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "md"
            cache = MarkdownHistoryCache(root)
            self.assertIsNone(cache.retention_days)
            cache.append_session("old but relevant", "keep this", timestamp=1000, importance=0.9)
            self.assertEqual(cache.recent_sessions(now=10**9), [("old but relevant", "keep this")])
            cache.configure_retention(30)
            reopened = MarkdownHistoryCache(root)
            self.assertEqual(reopened.retention_days, 30)

    def test_legacy_implicit_30_day_default_migrates_to_unlimited(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "md"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({"schema_version": 1, "retention_days": 30}))
            cache = MarkdownHistoryCache(root)
            self.assertIsNone(cache.retention_days)
            config = json.loads((root / "config.json").read_text())
            self.assertIsNone(config["retention_days"])
            self.assertFalse(config["retention_explicit"])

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
            normal = {"pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False}
            initial = cache.auto_consolidate(middle_threshold_bytes=1000, late_threshold_bytes=5000, resource_snapshot=normal)
            self.assertEqual(initial["stage"], "initial")
            cache.append_session("middle low value", "middle " * 300, timestamp=1001, importance=0.2)
            middle = cache.auto_consolidate(middle_threshold_bytes=1000, late_threshold_bytes=5000, resource_snapshot=normal)
            self.assertEqual(middle["stage"], "middle")
            self.assertGreaterEqual(middle["archived_sessions"], 1)
            cache.append_session("late low value", "late " * 2000, timestamp=1002, importance=0.5)
            late = cache.auto_consolidate(middle_threshold_bytes=1000, late_threshold_bytes=5000, resource_snapshot=normal)
            self.assertEqual(late["stage"], "late")
            self.assertFalse(any(row[0] == "late low value" for row in cache.recent_sessions()))

    def test_retrieval_does_not_change_when_now_advances_without_explicit_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("database retry", "Use bounded retry and verify state", timestamp=1000, importance=0.8)
            cache.append_session("database retry", "Use bounded retry and verify state", timestamp=1_000_000_000, importance=0.8)
            early = cache.retrieve_sessions("database retry", limit=2, now=1001)
            much_later = cache.retrieve_sessions("database retry", limit=2, now=10**12)
            self.assertEqual(early, much_later)
            self.assertEqual(len(much_later), 2)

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


class MarkdownHistoryScalingTests(unittest.TestCase):
    def test_indexed_retrieval_avoids_manifest_rescan_when_unchanged(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / 'md')
            cache.append_session('database index', 'stable lookup', timestamp=1000, importance=0.8)
            with patch.object(cache, '_manifest', wraps=cache._manifest) as manifest:
                first = cache.retrieve_sessions('database', limit=1, now=1001)
                second = cache.retrieve_sessions('database', limit=1, now=1002)
            self.assertEqual(first, second)
            self.assertEqual(manifest.call_count, 0)

    def test_auto_consolidation_is_throttled_until_pressure_or_backlog_changes(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / 'md', retention_days=None)
            cache.append_session('project note', 'stable', timestamp=1000, importance=0.9)
            with patch.object(cache, 'consolidate', wraps=cache.consolidate) as consolidate:
                normal = {"pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False}
                first = cache.auto_consolidate(resource_snapshot=normal)
                second = cache.auto_consolidate(resource_snapshot=normal)
            self.assertFalse(first.get('skipped', False))
            self.assertTrue(second['skipped'])
            self.assertEqual(consolidate.call_count, 1)

    def test_auto_consolidation_ignores_elapsed_time_without_volume_or_pressure_change(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("stable note", "same data", timestamp=1000, importance=0.9)
            normal = {"pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False}
            cache.auto_consolidate(resource_snapshot=normal)
            with patch("src.markdown_history_cache.time.time", return_value=10**12):
                second = cache.auto_consolidate(resource_snapshot=normal)
            self.assertTrue(second["skipped"])
            self.assertEqual(second["skip_reason"], "no_material_volume_or_pressure_change")
            self.assertFalse(second["stage_policy"]["elapsed_time_trigger"])

    def test_auto_consolidation_runs_after_new_session_byte_threshold(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("stable note", "same data", timestamp=1000, importance=0.9)
            normal = {"pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False}
            cache.auto_consolidate(resource_snapshot=normal)
            cache.append_session("large new note", "x" * 70_000, timestamp=1001, importance=0.9)
            with patch.object(cache, "consolidate", wraps=cache.consolidate) as consolidate:
                result = cache.auto_consolidate(resource_snapshot=normal)
            self.assertFalse(result["skipped"])
            self.assertEqual(consolidate.call_count, 1)
            self.assertEqual(result["new_session_bytes_pending"], 0)

    def test_auto_consolidation_carries_cpu_counter_baseline_between_calls(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("stable note", "small", timestamp=1000, importance=0.9)
            snapshots = [
                {"pressure_level": "normal", "cpu_busy": None, "cpu_counters": {"total": 100, "idle": 80}},
                {"pressure_level": "normal", "cpu_busy": False, "cpu_utilization_pct": 10.0, "cpu_counters": {"total": 200, "idle": 170}},
            ]
            with patch("src.markdown_history_cache.read_resource_pressure", side_effect=snapshots) as reader:
                deferred = cache.auto_consolidate()
                self.assertTrue(deferred["skipped"])
                completed = cache.auto_consolidate()
            self.assertFalse(completed["skipped"])
            self.assertEqual(reader.call_args_list[1].kwargs["previous_cpu_counters"], {"total": 100, "idle": 80})

    def test_unknown_cpu_pressure_defers_noncritical_maintenance_until_measured(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("stable note", "small", timestamp=1000, importance=0.9)
            unknown = cache.auto_consolidate(resource_snapshot={
                "pressure_level": "normal", "cpu_pressure_pct": None,
                "cpu_load_per_core_1m": None, "cpu_utilization_pct": None,
                "cpu_busy": None,
            })
            self.assertTrue(unknown["skipped"])
            self.assertEqual(unknown["skip_reason"], "cpu_pressure_unknown_defer")
            measured = cache.auto_consolidate(resource_snapshot={
                "pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False,
            })
            self.assertFalse(measured["skipped"])

    def test_resource_pressure_escalates_cleanup_but_bounds_work(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("low value", "repeat " * 500, timestamp=1000, importance=0.1)
            cache.auto_consolidate(resource_snapshot={"pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False})
            cache.append_session("important note", "keep", timestamp=1001, importance=0.9)
            result = cache.auto_consolidate(resource_snapshot={
                "pressure_level": "elevated", "cpu_pressure_pct": 1.0, "cpu_busy": False,
                "ram_available_percent": 12.0,
            })
            self.assertFalse(result["skipped"])
            self.assertEqual(result["stage_policy"]["effective_stage"], "middle")
            self.assertEqual(result["stage_policy"]["action_budget"], 32)

    def test_cpu_pressure_defers_noncritical_maintenance_without_losing_pending_volume(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("stable note", "small", timestamp=1000, importance=0.9)
            cache.auto_consolidate(resource_snapshot={"pressure_level": "normal", "cpu_pressure_pct": 0.0, "cpu_busy": False})
            cache.append_session("large new note", "x" * 70_000, timestamp=1001, importance=0.9)
            deferred = cache.auto_consolidate(resource_snapshot={
                "pressure_level": "elevated", "cpu_pressure_pct": 45.0, "cpu_busy": True,
            })
            self.assertTrue(deferred["skipped"])
            self.assertEqual(deferred["skip_reason"], "cpu_pressure_defer")
            self.assertGreater(deferred["new_session_bytes_pending"], 65_536)
            resumed = cache.auto_consolidate(resource_snapshot={
                "pressure_level": "normal", "cpu_pressure_pct": 2.0, "cpu_busy": False,
            })
            self.assertFalse(resumed["skipped"])

    def test_critical_memory_pressure_can_run_small_bounded_batch_even_if_cpu_busy(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / "md", retention_days=None)
            cache.append_session("low value", "repeat " * 300, timestamp=1000, importance=0.1)
            result = cache.auto_consolidate(max_actions=100, resource_snapshot={
                "pressure_level": "critical", "cpu_pressure_pct": 55.0, "cpu_busy": True,
            })
            self.assertFalse(result["skipped"])
            self.assertEqual(result["stage_policy"]["effective_stage"], "late")
            self.assertEqual(result["stage_policy"]["action_budget"], 8)
            second = cache.auto_consolidate(max_actions=100, resource_snapshot={
                "pressure_level": "critical", "cpu_pressure_pct": 55.0, "cpu_busy": True,
            })
            self.assertTrue(second["skipped"])

    def test_append_after_missing_metadata_index_backfills_prior_sessions(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as directory:
            cache = MarkdownHistoryCache(Path(directory) / 'md')
            cache.append_session('database first', 'first answer', timestamp=1000, importance=0.8)
            connection = sqlite3.connect(cache.search_index_path)
            connection.execute('DROP TABLE session_metadata')
            connection.execute('DROP TABLE index_state')
            connection.commit()
            connection.close()
            cache.append_session('database second', 'second answer', timestamp=1001, importance=0.8)
            found = cache.retrieve_sessions('database', limit=2, now=1002)
            self.assertEqual({row[0] for row in found}, {'database first', 'database second'})

if __name__ == "__main__":
    unittest.main()
