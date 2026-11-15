"""Local context retrieval helpers: frequency-preserving FTS5/BM25 and MMR."""
from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _quote_fts_term(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def fts_match_expression(terms: Iterable[str]) -> str:
    normalized = sorted({term for term in terms if isinstance(term, str) and term})
    return " OR ".join(_quote_fts_term(term) for term in normalized)


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def maximal_marginal_relevance(
    query_terms: set[str],
    candidates: list[dict[str, Any]],
    *,
    limit: int,
    lambda_mult: float = 0.75,
) -> list[dict[str, Any]]:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    if isinstance(lambda_mult, bool) or not isinstance(lambda_mult, (int, float)):
        raise TypeError("lambda_mult must be numeric")
    value = float(lambda_mult)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("lambda_mult must be within [0, 1]")
    if limit == 0 or not candidates:
        return []
    pool = []
    total = max(1, len(candidates) - 1)
    for index, row in enumerate(candidates):
        terms = set(row.get("terms", ()))
        overlap = len(query_terms & terms) / max(1, len(query_terms))
        rank_score = 1.0 - (index / total)
        relevance = 0.75 * overlap + 0.25 * rank_score
        pool.append((dict(row), terms, relevance, index))
    selected: list[dict[str, Any]] = []
    selected_terms: list[set[str]] = []
    while pool and len(selected) < limit:
        best_position = 0
        best_score = float("-inf")
        for position, (row, terms, relevance, original_index) in enumerate(pool):
            redundancy = max(
                (jaccard_similarity(terms, previous) for previous in selected_terms),
                default=0.0,
            )
            score = value * relevance - (1.0 - value) * redundancy
            if score > best_score or (
                score == best_score and original_index < pool[best_position][3]
            ):
                best_position, best_score = position, score
        row, terms, _, _ = pool.pop(best_position)
        row["mmr_score"] = best_score
        selected.append(row)
        selected_terms.append(terms)
    return selected


class FTS5SessionIndex:
    """Rebuildable SQLite FTS5 index for canonical Markdown history records."""

    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        connection.execute("PRAGMA busy_timeout=10000")
        connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS session_fts USING fts5("
            "record_id UNINDEXED, terms, tokenize='unicode61 remove_diacritics 2')"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS session_meta ("
            "record_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL, "
            "path TEXT NOT NULL, importance REAL NOT NULL, timestamp REAL NOT NULL, "
            "archived INTEGER NOT NULL, active INTEGER NOT NULL) WITHOUT ROWID"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS index_info ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID"
        )
        connection.execute(
            "INSERT INTO index_info(key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(self.SCHEMA_VERSION),),
        )
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _meta_values(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            row["id"], str(row["sha256"]), str(row["path"]),
            float(row["importance"]), float(row["timestamp"]),
            int(bool(row.get("archived"))), int(bool(row.get("active", True))),
        )

    def manifest_is_current(self, stamp: tuple[int, int]) -> bool:
        value = f"{int(stamp[0])}:{int(stamp[1])}"
        with self._connection() as connection:
            row = connection.execute(
                "SELECT value FROM index_info WHERE key='manifest_stamp'"
            ).fetchone()
        return row is not None and row[0] == value

    def set_manifest_stamp(self, stamp: tuple[int, int]) -> None:
        value = f"{int(stamp[0])}:{int(stamp[1])}"
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO index_info(key,value) VALUES ('manifest_stamp',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (value,),
            )

    def update_metadata(self, row: dict[str, Any]) -> bool:
        """Update metadata and report when the indexed document needs rebuilding."""
        with self._connection() as connection:
            current = connection.execute(
                "SELECT source_sha256 FROM session_meta WHERE record_id=?",
                (row["id"],),
            ).fetchone()
            document_exists = connection.execute(
                "SELECT 1 FROM session_fts WHERE record_id=? LIMIT 1",
                (row["id"],),
            ).fetchone() is not None
            stale = (
                current is None
                or current[0] != str(row["sha256"])
                or not document_exists
            )
            connection.execute(
                "INSERT INTO session_meta(record_id,source_sha256,path,importance,timestamp,archived,active) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(record_id) DO UPDATE SET "
                "source_sha256=excluded.source_sha256,path=excluded.path,"
                "importance=excluded.importance,timestamp=excluded.timestamp,"
                "archived=excluded.archived,active=excluded.active",
                self._meta_values(row),
            )
            return stale

    def upsert_document(self, row: dict[str, Any], terms: Iterable[str]) -> None:
        document = " ".join(term for term in terms if isinstance(term, str) and term)
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM session_fts WHERE record_id=?",
                (row["id"],),
            )
            connection.execute(
                "INSERT INTO session_fts(record_id,terms) VALUES (?,?)",
                (row["id"], document),
            )
            connection.execute(
                "INSERT INTO session_meta(record_id,source_sha256,path,importance,timestamp,archived,active) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(record_id) DO UPDATE SET "
                "source_sha256=excluded.source_sha256,path=excluded.path,"
                "importance=excluded.importance,timestamp=excluded.timestamp,"
                "archived=excluded.archived,active=excluded.active",
                self._meta_values(row),
            )

    def search(
        self,
        terms: Iterable[str],
        *,
        limit: int,
        cutoff_timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        expression = fts_match_expression(terms)
        if not expression or limit == 0:
            return []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT f.record_id, bm25(session_fts) AS bm25_score, "
                "m.path,m.importance,m.timestamp,m.archived,m.source_sha256,f.terms "
                "FROM session_fts f JOIN session_meta m ON m.record_id=f.record_id "
                "WHERE session_fts MATCH ? AND m.active=1 "
                "AND (? IS NULL OR m.timestamp>=?) "
                "ORDER BY bm25_score ASC,m.importance DESC,m.record_id ASC LIMIT ?",
                (expression, cutoff_timestamp, cutoff_timestamp, limit),
            ).fetchall()
        return [
            {
                "id": row[0],
                "bm25_score": float(row[1]),
                "path": row[2],
                "importance": float(row[3]),
                "timestamp": float(row[4]),
                "archived": bool(row[5]),
                "sha256": row[6],
                "terms": set(row[7].split()) if row[7] else set(),
                "active": True,
            }
            for row in rows
        ]


__all__ = [
    "FTS5SessionIndex",
    "fts_match_expression",
    "jaccard_similarity",
    "maximal_marginal_relevance",
]
