import tempfile
import unittest
from pathlib import Path

from src.context_compression import lexical_term_stream, lexical_terms
from src.foundations.memory.context_retrieval import (
    FTS5SessionIndex,
    fts_match_expression,
    maximal_marginal_relevance,
)


class ContextRetrievalTests(unittest.TestCase):
    def test_lexical_stream_preserves_frequency_while_set_api_is_stable(self):
        stream = lexical_term_stream("retry retry database database")
        self.assertEqual(stream.count("retry"), 2)
        self.assertEqual(stream.count("database"), 2)
        self.assertEqual(lexical_terms("retry retry database database"), {"retry", "database"})

    def test_japanese_bigrams_are_space_searchable_in_fts5(self):
        with tempfile.TemporaryDirectory() as directory:
            index = FTS5SessionIndex(Path(directory) / "fts.sqlite3")
            row = {
                "id": "ja-1", "sha256": "abc", "path": "sessions/1.md",
                "importance": 0.5, "timestamp": 1.0, "archived": False, "active": True,
            }
            terms = lexical_term_stream("チャンク処理 遅延読み込み")
            index.upsert_document(row, terms)
            found = index.search(lexical_terms("チャンク処理"), limit=4)
            self.assertEqual([item["id"] for item in found], ["ja-1"])

    def test_fts_index_returns_only_matching_active_records_and_honors_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            index = FTS5SessionIndex(Path(directory) / "fts.sqlite3")
            base = {
                "sha256": "hash", "path": "sessions/a.md", "importance": 0.5,
                "archived": False, "active": True,
            }
            index.upsert_document({"id": "old", "timestamp": 1.0, **base}, ["database", "retry"])
            index.upsert_document({"id": "new", "timestamp": 10.0, **base}, ["database", "retry", "database"])
            index.upsert_document(
                {"id": "inactive", "timestamp": 11.0, **base, "active": False},
                ["database", "retry"],
            )
            found = index.search({"database"}, limit=10, cutoff_timestamp=5.0)
            self.assertEqual({item["id"] for item in found}, {"new"})

    def test_update_metadata_detects_missing_fts_document(self):
        with tempfile.TemporaryDirectory() as directory:
            index = FTS5SessionIndex(Path(directory) / "fts.sqlite3")
            row = {
                "id": "record", "sha256": "hash", "path": "sessions/a.md",
                "importance": 0.5, "timestamp": 1.0, "archived": False, "active": True,
            }
            self.assertTrue(index.update_metadata(row))
            index.upsert_document(row, ["database"])
            self.assertFalse(index.update_metadata(row))

    def test_mmr_keeps_relevant_results_but_reduces_duplicate_content(self):
        candidates = [
            {"id": "a", "terms": {"database", "retry", "timeout"}},
            {"id": "duplicate", "terms": {"database", "retry", "timeout", "bounded"}},
            {"id": "b", "terms": {"database", "retry", "recovery", "checkpoint"}},
        ]
        ranked = maximal_marginal_relevance(
            {"database", "retry"}, candidates, limit=2, lambda_mult=0.25,
        )
        self.assertEqual(ranked[0]["id"], "a")
        self.assertEqual(ranked[1]["id"], "b")

    def test_mmr_validation(self):
        with self.assertRaises(ValueError):
            maximal_marginal_relevance({"a"}, [], limit=-1)
        with self.assertRaises(ValueError):
            maximal_marginal_relevance({"a"}, [], limit=1, lambda_mult=1.5)
        self.assertIn('"a"', fts_match_expression(['a', 'a']))
        self.assertIn('""', fts_match_expression(['"']))


if __name__ == "__main__":
    unittest.main()
