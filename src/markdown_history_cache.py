"""Markdown history cache, independent from model-state KV cache."""
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path

from src.context_compression import lexical_term_stream, lexical_terms
from src.foundations.execution.resource_pressure import read_resource_pressure
from src.foundations.memory.context_retrieval import (
    FTS5SessionIndex,
    maximal_marginal_relevance,
)

KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


class MarkdownHistoryCache:
    VERSION = 1
    DEFAULT_RETENTION_DAYS = None

    def __init__(self, root, retention_days=None):
        if retention_days is not None and (isinstance(retention_days, bool) or not isinstance(retention_days, int) or retention_days < 1):
            raise ValueError("retention_days must be a positive integer or None")
        self.root = Path(root)
        self.sessions = self.root / "sessions"
        self.artifacts = self.root / "artifacts"
        self.archive = self.root / "archive"
        self.manifest_path = self.root / "manifest.jsonl"
        self.config_path = self.root / "config.json"
        self.search_index_path = self.root / "search-index.sqlite3"
        self.fts_search_index_path = self.root / "search-index-fts5.sqlite3"
        self.retention_days = retention_days
        self._retention_explicit = retention_days is not None
        self._manifest_cache = None
        self._manifest_cache_stamp = None
        self._last_auto_consolidate_stage = None
        self._last_auto_pressure_level = None
        self._last_cpu_counters = None
        self._new_session_bytes_since_auto = 0
        for directory in (self.sessions, self.artifacts, self.archive):
            directory.mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            current = json.loads(self.config_path.read_text(encoding="utf-8"))
            if current.get("schema_version") != self.VERSION:
                raise ValueError("unsupported Markdown cache config version")
            configured = current.get("retention_days")
            if configured is not None and (isinstance(configured, bool) or not isinstance(configured, int) or configured < 1):
                raise ValueError("invalid retention_days")
            # Version-1 caches wrote 30 days as the implicit default. It was not
            # an explicit user policy, so migrate that legacy default to unlimited.
            explicit = current.get("retention_explicit", False)
            if not isinstance(explicit, bool):
                raise ValueError("invalid retention_explicit")
            self.retention_days = configured if explicit else (None if configured in {None, 30} else configured)
            self._retention_explicit = explicit or configured not in {None, 30}
        self._save_config()

    def _save_config(self):
        path = self.config_path.with_suffix(".json.tmp")
        path.write_text(json.dumps({
            "schema_version": self.VERSION,
            "retention_days": self.retention_days,
            "retention_explicit": self._retention_explicit,
        }, indent=2) + "\n", encoding="utf-8")
        os.replace(path, self.config_path)

    @staticmethod
    def _key(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("key must be non-empty")
        result = KEY_RE.sub("-", value.strip()).strip(".-_")[:100]
        if not result:
            raise ValueError("key contains no usable characters")
        return result

    @staticmethod
    def _importance(value):
        score = float(value)
        if not 0.0 <= score <= 1.0:
            raise ValueError("importance must be within [0, 1]")
        return score

    def configure_retention(self, retention_days):
        if retention_days is not None and (isinstance(retention_days, bool) or not isinstance(retention_days, int) or retention_days < 1):
            raise ValueError("retention_days must be a positive integer or None")
        self.retention_days = retention_days
        self._retention_explicit = True
        self._save_config()
        return {"retention_days": self.retention_days, "unlimited": self.retention_days is None}

    def _manifest_stamp(self):
        try:
            stat = self.manifest_path.stat()
        except FileNotFoundError:
            return (0, 0)
        return (int(stat.st_size), int(stat.st_mtime_ns))

    def _manifest(self):
        stamp = self._manifest_stamp()
        if self._manifest_cache is not None and stamp == self._manifest_cache_stamp:
            return [dict(row) for row in self._manifest_cache]
        if not self.manifest_path.exists():
            rows = []
        else:
            rows = []
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict) or row.get("schema_version") != self.VERSION:
                        raise ValueError("invalid Markdown cache manifest")
                    rows.append(row)
        self._manifest_cache = [dict(row) for row in rows]
        self._manifest_cache_stamp = stamp
        return [dict(row) for row in rows]

    def _open_search_index(self):
        connection = sqlite3.connect(self.search_index_path, timeout=10.0)
        # The index contains lexical derivatives of private prompts and answers.
        # Keep it at the same restrictive mode as the canonical Markdown records.
        os.chmod(self.search_index_path, 0o600)
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS indexed_records ("
            "record_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL) WITHOUT ROWID"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS indexed_terms ("
            "record_id TEXT NOT NULL, term TEXT NOT NULL, "
            "PRIMARY KEY(record_id, term)) WITHOUT ROWID"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS indexed_terms_by_term "
            "ON indexed_terms(term, record_id)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS session_metadata ("
            "manifest_order INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT NOT NULL UNIQUE, "
            "path TEXT NOT NULL, timestamp REAL NOT NULL, importance REAL NOT NULL, "
            "sha256 TEXT NOT NULL, archived INTEGER NOT NULL, active INTEGER NOT NULL, "
            "size_bytes INTEGER NOT NULL)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS session_metadata_active_time "
            "ON session_metadata(active, timestamp DESC)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS index_state (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID"
        )
        return connection

    def _set_index_state(self, connection):
        value = json.dumps(self._manifest_stamp(), separators=(",", ":"))
        connection.execute(
            "INSERT INTO index_state(key, value) VALUES ('manifest', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (value,),
        )

    def _index_state_is_current(self, connection):
        row = connection.execute(
            "SELECT value FROM index_state WHERE key='manifest'"
        ).fetchone()
        return row is not None and row[0] == json.dumps(self._manifest_stamp(), separators=(",", ":"))

    @staticmethod
    def _index_metadata_complete(connection):
        indexed_count = connection.execute("SELECT COUNT(*) FROM indexed_records").fetchone()[0]
        metadata_count = connection.execute("SELECT COUNT(*) FROM session_metadata").fetchone()[0]
        return indexed_count == metadata_count

    def _upsert_session_metadata(self, connection, row):
        path = self.root / row["path"]
        try:
            size_bytes = path.stat().st_size
        except OSError:
            size_bytes = 0
        connection.execute(
            "INSERT INTO session_metadata(record_id, path, timestamp, importance, sha256, archived, active, size_bytes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(record_id) DO UPDATE SET path=excluded.path, timestamp=excluded.timestamp, "
            "importance=excluded.importance, sha256=excluded.sha256, archived=excluded.archived, "
            "active=excluded.active, size_bytes=excluded.size_bytes",
            (row["id"], row["path"], float(row["timestamp"]), float(row["importance"]),
             row["sha256"], int(bool(row.get("archived"))), int(bool(row.get("active", True))),
             int(size_bytes)),
        )

    @staticmethod
    def _session_parts(content):
        user = re.search(r"## User\n\n(.*?)\n\n## Assistant\n\n", content, re.DOTALL)
        assistant = re.search(r"## Assistant\n\n(.*)\Z", content, re.DOTALL)
        if not user or not assistant:
            return None
        return user.group(1).strip(), assistant.group(1).removesuffix("\n")

    def _index_session(self, row, content):
        parts = self._session_parts(content)
        if parts is None:
            return
        terms = lexical_terms(parts[0] + "\n" + parts[1])
        connection = self._open_search_index()
        try:
            state = connection.execute(
                "SELECT value FROM index_state WHERE key='manifest'"
            ).fetchone()
            if state is None or not self._index_metadata_complete(connection):
                connection.execute("DELETE FROM session_metadata")
                self._ensure_search_index(connection, self._manifest())
            else:
                connection.execute("DELETE FROM indexed_terms WHERE record_id = ?", (row["id"],))
                connection.executemany(
                    "INSERT INTO indexed_terms(record_id, term) VALUES (?, ?)",
                    ((row["id"], term) for term in sorted(terms)),
                )
                connection.execute(
                    "INSERT INTO indexed_records(record_id, source_sha256) VALUES (?, ?) "
                    "ON CONFLICT(record_id) DO UPDATE SET source_sha256=excluded.source_sha256",
                    (row["id"], row["sha256"]),
                )
                self._upsert_session_metadata(connection, row)
            self._set_index_state(connection)
            connection.commit()
        finally:
            connection.close()
        try:
            self._sync_fts_record(row, content)
        except sqlite3.Error:
            # FTS5 is a rebuildable optional ranking index; the legacy index
            # remains available as a compatibility fallback.
            pass

    def _sync_fts_record(self, row, content):
        parts = self._session_parts(content)
        if parts is None:
            return
        index = FTS5SessionIndex(self.fts_search_index_path)
        index.upsert_document(
            row,
            lexical_term_stream(parts[0] + "\n" + parts[1]),
        )
        index.set_manifest_stamp(self._manifest_stamp())

    def _sync_fts_index(self, rows):
        index = FTS5SessionIndex(self.fts_search_index_path)
        for row in rows:
            if row.get("kind") != "session":
                continue
            stale = index.update_metadata(row)
            if not stale:
                continue
            try:
                content = self._read_session_content(row)
            except (OSError, EOFError, UnicodeDecodeError, ValueError):
                continue
            parts = self._session_parts(content)
            if parts is None:
                continue
            index.upsert_document(
                row,
                lexical_term_stream(parts[0] + "\n" + parts[1]),
            )
        index.set_manifest_stamp(self._manifest_stamp())
        return index

    def _sync_search_indexes(self):
        """Keep legacy compatibility index and FTS5 derivative in sync."""
        manifest_rows = None
        connection = self._open_search_index()
        try:
            if not self._index_state_is_current(connection) or not self._index_metadata_complete(connection):
                manifest_rows = self._manifest()
                if not self._index_metadata_complete(connection):
                    connection.execute("DELETE FROM session_metadata")
                self._ensure_search_index(connection, manifest_rows)
                self._set_index_state(connection)
                connection.commit()
        finally:
            connection.close()

        index = FTS5SessionIndex(self.fts_search_index_path)
        stamp = self._manifest_stamp()
        if not index.manifest_is_current(stamp):
            if manifest_rows is None:
                manifest_rows = self._manifest()
            index = self._sync_fts_index(manifest_rows)
        return index

    def _ensure_search_index(self, connection, rows):
        indexed = dict(connection.execute(
            "SELECT record_id, source_sha256 FROM indexed_records"
        ).fetchall())
        for row in rows:
            if row.get("kind") != "session":
                continue
            record_id = row["id"]
            if indexed.get(record_id) != row.get("sha256"):
                try:
                    content = self._read_session_content(row)
                except (OSError, EOFError, UnicodeDecodeError):
                    continue
                parts = self._session_parts(content)
                if parts is None:
                    continue
                terms = lexical_terms(parts[0] + "\n" + parts[1])
                connection.execute("DELETE FROM indexed_terms WHERE record_id = ?", (record_id,))
                connection.executemany(
                    "INSERT INTO indexed_terms(record_id, term) VALUES (?, ?)",
                    ((record_id, term) for term in sorted(terms)),
                )
                connection.execute(
                    "INSERT INTO indexed_records(record_id, source_sha256) VALUES (?, ?) "
                    "ON CONFLICT(record_id) DO UPDATE SET source_sha256=excluded.source_sha256",
                    (record_id, row["sha256"]),
                )
            self._upsert_session_metadata(connection, row)

    @staticmethod
    def _indexed_overlap(connection, query_terms):
        if not query_terms:
            return {}
        connection.execute(
            "CREATE TEMP TABLE IF NOT EXISTS query_terms "
            "(term TEXT PRIMARY KEY) WITHOUT ROWID"
        )
        connection.execute("DELETE FROM query_terms")
        connection.executemany(
            "INSERT INTO query_terms(term) VALUES (?)",
            ((term,) for term in sorted(query_terms)),
        )
        return dict(connection.execute(
            "SELECT indexed_terms.record_id, COUNT(*) "
            "FROM indexed_terms JOIN query_terms USING(term) "
            "GROUP BY indexed_terms.record_id"
        ).fetchall())

    def _invalidate_index_state(self):
        if not self.search_index_path.exists():
            return
        connection = None
        try:
            connection = sqlite3.connect(self.search_index_path, timeout=10.0)
            connection.execute("DELETE FROM index_state WHERE key='manifest'")
            connection.commit()
        except sqlite3.Error:
            pass
        finally:
            if connection is not None:
                connection.close()

    def _append(self, row, *, session_index_update=False):
        with self.manifest_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._manifest_cache = None
        self._manifest_cache_stamp = None
        if not session_index_update:
            self._invalidate_index_state()

    def append_session(self, prompt, answer, timestamp=None, importance=None, tags=None):
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str):
            raise ValueError("prompt and answer must be strings; prompt cannot be empty")
        when = float(time.time() if timestamp is None else timestamp)
        if when < 0:
            raise ValueError("timestamp must be non-negative")
        if importance is None:
            code_marker = chr(96) * 3
            important_signal = bool(re.search(re.escape(code_marker) + r"|def |class |import |仕様|設計|実装|検証|エラー|コード|研究", prompt + "\n" + answer))
            importance = 0.75 if important_signal else 0.35
        score = self._importance(importance)
        identifier = f"{int(when * 1000000):020d}"
        path = self.sessions / f"{identifier}.md"
        if path.exists():
            raise FileExistsError(identifier)
        body = (
            f"---\nschema_version: 1\nkind: session\nid: {identifier}\ntimestamp: {when:.6f}\n"
            f"importance: {score:.3f}\ntags: {json.dumps(tags or [], ensure_ascii=False)}\n---\n\n"
            f"## User\n\n{prompt.strip()}\n\n## Assistant\n\n{answer}\n"
        )
        path.write_text(body, encoding="utf-8")
        row = {
            "schema_version": 1, "id": identifier, "kind": "session",
            "path": str(path.relative_to(self.root)), "timestamp": when,
            "importance": score, "complete": True,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "archived": False, "active": True,
        }
        self._append(row, session_index_update=True)
        try:
            self._index_session(row, body)
        except sqlite3.Error:
            pass
        self._new_session_bytes_since_auto += len(body.encode("utf-8"))
        return row

    def store_artifact(self, key, version, markdown, *, complete, importance=1.0, timestamp=None, tags=None):
        safe_key, safe_version = self._key(key), self._key(version)
        if not isinstance(complete, bool) or not isinstance(markdown, str) or not markdown.strip():
            raise ValueError("complete must be boolean and Markdown must be non-empty")
        score = self._importance(importance)
        when = float(time.time() if timestamp is None else timestamp)
        directory = self.artifacts / safe_key
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{safe_version}.md"
        artifact_id = f"{safe_key}@{safe_version}"
        if path.exists() or any(row.get("id") == artifact_id for row in self._manifest()):
            raise FileExistsError(f"immutable artifact version exists: {artifact_id}")
        body = (
            f"---\nschema_version: 1\nkind: artifact\nkey: {safe_key}\nversion: {safe_version}\n"
            f"complete: {str(complete).lower()}\nimportance: {score:.3f}\ntimestamp: {when:.6f}\n"
            f"tags: {json.dumps(tags or [], ensure_ascii=False)}\n---\n\n" + markdown + ("" if markdown.endswith("\n") else "\n")
        )
        path.write_text(body, encoding="utf-8")
        row = {
            "schema_version": 1, "id": f"{safe_key}@{safe_version}", "kind": "artifact",
            "key": safe_key, "version": safe_version, "path": str(path.relative_to(self.root)),
            "timestamp": when, "importance": score, "complete": complete,
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "archived": False, "active": True,
        }
        self._append(row)
        return row

    def _read_session_content(self, row):
        root = self.root.resolve()
        path = (root / row["path"]).resolve()
        if root not in path.parents:
            raise ValueError("session path escapes Markdown cache root")
        raw = path.read_bytes()
        if row.get("archived"):
            raw = gzip.decompress(raw)
        content = raw.decode("utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if digest != row.get("sha256"):
            raise ValueError(f"session content integrity check failed: {row.get('id')}")
        return content

    def read_artifact(self, key, version):
        artifact_id = f"{self._key(key)}@{self._key(version)}"
        row = next((item for item in self._manifest() if item.get("id") == artifact_id
                    and item.get("kind") == "artifact"), None)
        if row is None:
            return None
        root = self.root.resolve()
        path = (root / row["path"]).resolve()
        if root not in path.parents:
            raise ValueError("artifact path escapes Markdown cache root")
        content = path.read_text(encoding="utf-8")
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != row["sha256"]:
            raise ValueError("artifact hash verification failed")
        return {"metadata": row, "markdown": content}

    def list_entries(self, include_archived=True):
        rows = self._manifest()
        if not include_archived:
            rows = [row for row in rows if row.get("active", True)]
        return sorted(rows, key=lambda row: (row["timestamp"], row["importance"]), reverse=True)

    def recent_sessions(self, limit=8, now=None):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be non-negative")
        current = (
            float(time.time() if now is None else now)
            if self.retention_days is not None else None
        )
        cutoff = None if current is None else current - self.retention_days * 86400
        rows = [row for row in self._manifest()
                if row["kind"] == "session" and row.get("active", True)
                and (cutoff is None or row["timestamp"] >= cutoff)]
        rows.sort(key=lambda row: row["timestamp"], reverse=True)
        result = []
        for row in rows[:limit]:
            try:
                content = self._read_session_content(row)
            except (OSError, EOFError, UnicodeDecodeError):
                continue
            user = re.search(r"## User\n\n(.*?)\n\n## Assistant\n\n", content, re.DOTALL)
            assistant = re.search(r"## Assistant\n\n(.*)\Z", content, re.DOTALL)
            if user and assistant:
                result.append((user.group(1).strip(), assistant.group(1).removesuffix("\n")))
        return list(reversed(result))

    def retrieve_sessions(
        self, query, limit=8, now=None, include_importance=True, *,
        mmr_lambda=0.9, candidate_multiplier=4,
    ):
        # Rank with FTS5/BM25 when available; retain the legacy fallback.
        if not isinstance(query, str) or isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("query must be a string and limit must be non-negative")
        if isinstance(mmr_lambda, bool) or not isinstance(mmr_lambda, (int, float)) or not math.isfinite(float(mmr_lambda)) or not 0.0 <= float(mmr_lambda) <= 1.0:
            raise ValueError("mmr_lambda must be within [0, 1]")
        if isinstance(candidate_multiplier, bool) or not isinstance(candidate_multiplier, int) or not 1 <= candidate_multiplier <= 16:
            raise ValueError("candidate_multiplier must be within [1, 16]")
        if limit == 0:
            return []
        current = (
            float(time.time() if now is None else now)
            if self.retention_days is not None else None
        )
        cutoff = None if current is None else current - self.retention_days * 86400
        query_terms = lexical_terms(query)
        selected_rows = None

        # First-stage candidate retrieval: FTS5/BM25 with frequency-preserving
        # Japanese bigrams. The legacy index remains an automatic fallback.
        if query_terms:
            try:
                fts_index = self._sync_search_indexes()
                candidate_limit = (
                    min(4096, max(limit, limit * candidate_multiplier))
                    if float(mmr_lambda) < 1.0 else limit
                )
                fts_rows = fts_index.search(
                    query_terms, limit=candidate_limit, cutoff_timestamp=cutoff,
                )
                if fts_rows:
                    if float(mmr_lambda) < 1.0:
                        fts_rows = maximal_marginal_relevance(
                            query_terms, fts_rows, limit=limit,
                            lambda_mult=float(mmr_lambda),
                        )
                    else:
                        fts_rows = fts_rows[:limit]
                    selected_rows = [
                        {
                            "schema_version": self.VERSION, "id": row["id"],
                            "kind": "session", "path": row["path"],
                            "timestamp": row["timestamp"], "importance": row["importance"],
                            "sha256": row["sha256"], "archived": row["archived"],
                            "active": True,
                        }
                        for row in fts_rows
                    ]
            except (sqlite3.Error, RuntimeError, OSError):
                selected_rows = None

        # Compatibility fallback: preserve the former indexed-overlap score,
        # including importance-only results when no query terms are matched.
        if selected_rows is None:
            connection = None
            ranked_rows = None
            try:
                connection = self._open_search_index()
                if not self._index_state_is_current(connection) or not self._index_metadata_complete(connection):
                    if not self._index_metadata_complete(connection):
                        connection.execute("DELETE FROM session_metadata")
                    self._ensure_search_index(connection, self._manifest())
                    self._set_index_state(connection)
                    connection.commit()
                connection.execute(
                    "CREATE TEMP TABLE IF NOT EXISTS query_terms (term TEXT PRIMARY KEY) WITHOUT ROWID"
                )
                connection.execute("DELETE FROM query_terms")
                connection.executemany(
                    "INSERT INTO query_terms(term) VALUES (?)",
                    ((term,) for term in sorted(query_terms)),
                )
                denominator = max(1, len(query_terms))
                ranked_rows = connection.execute(
                    "SELECT m.record_id, m.path, m.timestamp, m.importance, m.sha256, m.archived, "
                    "COUNT(q.term) AS matched, "
                    "0.70 * (CAST(COUNT(q.term) AS REAL) / ?) + 0.30 * m.importance AS score "
                    "FROM session_metadata m "
                    "LEFT JOIN indexed_terms t ON t.record_id=m.record_id "
                    "LEFT JOIN query_terms q ON q.term=t.term "
                    "WHERE m.active=1 AND (? IS NULL OR m.timestamp >= ?) "
                    "GROUP BY m.record_id "
                    "ORDER BY score DESC, m.importance DESC, m.record_id ASC LIMIT ?",
                    (denominator, cutoff, cutoff, limit),
                ).fetchall()
                connection.commit()
            except sqlite3.Error:
                ranked_rows = None
            finally:
                if connection is not None:
                    connection.close()

            if ranked_rows is None:
                rows = self._manifest()
                fallback_connection = None
                try:
                    fallback_connection = self._open_search_index()
                    self._ensure_search_index(fallback_connection, rows)
                    overlaps = self._indexed_overlap(fallback_connection, query_terms)
                except sqlite3.Error:
                    overlaps = None
                finally:
                    if fallback_connection is not None:
                        fallback_connection.close()
                candidates = []
                for order, row in enumerate(rows):
                    if row["kind"] != "session" or not row.get("active", True):
                        continue
                    timestamp = float(row["timestamp"])
                    if cutoff is not None and timestamp < cutoff:
                        continue
                    importance = float(row["importance"])
                    if overlaps is None:
                        try:
                            content = self._read_session_content(row)
                        except (OSError, EOFError, UnicodeDecodeError):
                            continue
                        parts = self._session_parts(content)
                        if parts is None:
                            continue
                        matched = len(query_terms & lexical_terms(parts[0] + "\n" + parts[1]))
                    else:
                        matched = int(overlaps.get(row["id"], 0))
                    overlap = matched / max(1, len(query_terms)) if query_terms else 0.0
                    score = 0.70 * overlap + 0.30 * importance
                    candidates.append((score, importance, order, row))
                candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
                selected_rows = [item[3] for item in candidates[:limit]]
            else:
                selected_rows = [
                    {
                        "schema_version": self.VERSION, "id": row[0], "kind": "session",
                        "path": row[1], "timestamp": row[2], "importance": row[3],
                        "sha256": row[4], "archived": bool(row[5]), "active": True,
                    }
                    for row in ranked_rows
                ]

        results = []
        for row in selected_rows:
            try:
                content = self._read_session_content(row)
            except (OSError, EOFError, UnicodeDecodeError):
                continue
            parts = self._session_parts(content)
            if parts is None:
                continue
            item = (parts[0], parts[1], float(row["importance"])) if include_importance else parts
            results.append(item)
        return results

    def active_session_bytes(self):
        connection = None
        try:
            connection = self._open_search_index()
            if not self._index_state_is_current(connection) or not self._index_metadata_complete(connection):
                if not self._index_metadata_complete(connection):
                    connection.execute("DELETE FROM session_metadata")
                self._ensure_search_index(connection, self._manifest())
                self._set_index_state(connection)
                connection.commit()
            total = connection.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM session_metadata WHERE active=1"
            ).fetchone()[0]
            return int(total or 0)
        except sqlite3.Error:
            total = 0
            for row in self._manifest():
                if row["kind"] == "session" and row.get("active", True):
                    path = self.root / row["path"]
                    if path.is_file():
                        total += path.stat().st_size
            return total
        finally:
            if connection is not None:
                connection.close()

    def auto_consolidate(
        self,
        *,
        middle_threshold_bytes=131072,
        late_threshold_bytes=524288,
        max_actions=256,
        min_new_bytes=65536,
        resource_snapshot=None,
    ):
        if not 0 < middle_threshold_bytes < late_threshold_bytes:
            raise ValueError("consolidation thresholds must be positive and increasing")
        if isinstance(min_new_bytes, bool) or not isinstance(min_new_bytes, int) or min_new_bytes < 1:
            raise ValueError("min_new_bytes must be a positive integer")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        active_bytes = self.active_session_bytes()
        stage = "initial" if active_bytes < middle_threshold_bytes else (
            "middle" if active_bytes < late_threshold_bytes else "late"
        )
        base_stage = stage
        if resource_snapshot is not None and not isinstance(resource_snapshot, Mapping):
            raise TypeError("resource_snapshot must be a mapping")
        if resource_snapshot is not None:
            resources = dict(resource_snapshot)
        else:
            resources = read_resource_pressure(
                self.root, previous_cpu_counters=self._last_cpu_counters
            )
            self._last_cpu_counters = resources.pop("cpu_counters", None) or self._last_cpu_counters
        pressure_level = resources.get("pressure_level", "unknown")
        if pressure_level not in {"normal", "elevated", "critical", "unknown"}:
            raise ValueError("resource_snapshot.pressure_level is invalid")
        cpu_pressure = resources.get("cpu_pressure_pct")
        if cpu_pressure is not None and (
            isinstance(cpu_pressure, bool) or not isinstance(cpu_pressure, (int, float))
            or not math.isfinite(float(cpu_pressure)) or not 0 <= cpu_pressure <= 100
        ):
            raise ValueError("resource_snapshot.cpu_pressure_pct must be within [0, 100] or None")
        cpu_load = resources.get("cpu_load_per_core_1m")
        if cpu_load is not None and (
            isinstance(cpu_load, bool) or not isinstance(cpu_load, (int, float))
            or not math.isfinite(float(cpu_load)) or cpu_load < 0
        ):
            raise ValueError("resource_snapshot.cpu_load_per_core_1m must be finite and non-negative or None")
        cpu_utilization = resources.get("cpu_utilization_pct")
        if cpu_utilization is not None and (
            isinstance(cpu_utilization, bool) or not isinstance(cpu_utilization, (int, float))
            or not math.isfinite(float(cpu_utilization)) or not 0 <= cpu_utilization <= 100
        ):
            raise ValueError("resource_snapshot.cpu_utilization_pct must be within [0, 100] or None")
        cpu_busy = resources.get("cpu_busy")
        if cpu_busy is None:
            if cpu_pressure is not None:
                cpu_busy = cpu_pressure >= 25.0
            elif cpu_load is not None:
                cpu_busy = float(cpu_load) >= 0.85
            elif resources.get("cpu_utilization_pct") is not None:
                cpu_busy = float(resources["cpu_utilization_pct"]) >= 85.0
        if cpu_busy is not None and not isinstance(cpu_busy, bool):
            raise TypeError("resource_snapshot.cpu_busy must be boolean or None")
        critical = pressure_level == "critical"
        cleanup_pressure = pressure_level in {"elevated", "critical"}
        pressure_escalated = (
            self._last_auto_pressure_level not in {"elevated", "critical"}
            and cleanup_pressure
        ) or (critical and self._last_auto_pressure_level != "critical")
        volume_triggered = self._new_session_bytes_since_auto >= min_new_bytes
        stage_changed = stage != self._last_auto_consolidate_stage
        first_run = self._last_auto_consolidate_stage is None
        due = first_run or stage_changed or volume_triggered or pressure_escalated

        policy = {
            "trigger_basis": ["active_cache_bytes", "new_session_bytes", "device_resource_pressure"],
            "initial_below_bytes": middle_threshold_bytes,
            "middle_below_bytes": late_threshold_bytes,
            "late_at_or_above_bytes": late_threshold_bytes,
            "min_new_session_bytes": min_new_bytes,
            "new_session_bytes_pending": self._new_session_bytes_since_auto,
            "pressure_level": pressure_level,
            "cpu_pressure_pct": cpu_pressure,
            "cpu_load_per_core_1m": resources.get("cpu_load_per_core_1m"),
            "cpu_utilization_pct": cpu_utilization,
            "cpu_busy_source": resources.get("cpu_busy_source"),
            "cpu_busy": cpu_busy,
            "elapsed_time_trigger": False,
        }
        if cpu_busy is not False and not critical:
            return {
                "stage": stage, "actions": [], "skipped": True,
                "skip_reason": "cpu_pressure_defer" if cpu_busy else "cpu_pressure_unknown_defer",
                "active_bytes_before": active_bytes,
                "new_session_bytes_pending": self._new_session_bytes_since_auto,
                "resource_pressure": resources,
                "stage_policy": policy,
            }
        if not due:
            connection = self._open_search_index()
            try:
                counts = connection.execute(
                    "SELECT COALESCE(SUM(active), 0), COALESCE(SUM(archived), 0) FROM session_metadata"
                ).fetchone()
            finally:
                connection.close()
            self._last_auto_pressure_level = pressure_level
            return {
                "stage": stage, "actions": [], "skipped": True,
                "skip_reason": "no_material_volume_or_pressure_change",
                "active_bytes_before": active_bytes,
                "active_sessions": int(counts[0] or 0),
                "archived_sessions": int(counts[1] or 0),
                "new_session_bytes_pending": self._new_session_bytes_since_auto,
                "resource_pressure": resources,
                "stage_policy": policy,
            }

        if cleanup_pressure:
            stage = "late" if critical else ("middle" if stage == "initial" else stage)
        action_budget = min(max_actions, 8 if critical else 32 if cleanup_pressure else max_actions)
        result = self.consolidate(stage, max_actions=action_budget)
        self._last_auto_consolidate_stage = base_stage
        self._last_auto_pressure_level = pressure_level
        self._new_session_bytes_since_auto = 0
        result["active_bytes_before"] = active_bytes
        result["new_session_bytes_pending"] = 0
        result["resource_pressure"] = resources
        result["stage_policy"] = policy
        result["stage_policy"]["effective_stage"] = stage
        result["stage_policy"]["action_budget"] = action_budget
        result["skipped"] = False
        return result

    def consolidate(self, stage, now=None, max_actions=256):
        if stage not in {"initial", "middle", "late"}:
            raise ValueError("stage must be initial, middle, or late")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
            raise ValueError("max_actions must be positive")
        current = (
            float(time.time() if now is None else now)
            if self.retention_days is not None else None
        )
        cutoff = {"initial": 0.05, "middle": 0.30, "late": 0.55}[stage]
        rows, actions = self._manifest(), []
        for row in rows:
            if len(actions) >= max_actions or row["kind"] == "artifact" or not row.get("active", True):
                continue
            if current is not None and current - float(row["timestamp"]) > self.retention_days * 86400:
                row["active"] = False
                row["retention_reason"] = "retention_expired"
                actions.append({"id": row["id"], "action": "expire_from_context"})
                continue
            if float(row["importance"]) > cutoff:
                continue
            if row.get("archived"):
                if stage == "late":
                    row["active"] = False
                    row["retention_reason"] = "importance_late"
                    actions.append({"id": row["id"], "action": "deactivate_archived_context"})
                continue
            source = self.root / row["path"]
            if not source.is_file():
                row["active"] = False
                row["retention_reason"] = "source_missing"
                actions.append({"id": row["id"], "action": "deactivate_missing"})
                continue
            raw = source.read_bytes()
            packed = gzip.compress(raw, compresslevel=6, mtime=0)
            if len(packed) >= len(raw) or gzip.decompress(packed) != raw:
                if stage == "initial":
                    row["active"] = False
                    row["retention_reason"] = "low_importance_initial"
                    actions.append({"id": row["id"], "action": "deactivate_from_context"})
                continue
            destination = self.archive / f"{row['id']}.md.gz"
            destination.write_bytes(packed)
            source.unlink()
            row["path"] = str(destination.relative_to(self.root))
            row["archived"] = True
            row["active"] = stage == "middle"
            row["retention_reason"] = f"importance_{stage}"
            actions.append({"id": row["id"], "action": "gzip_archive",
                            "bytes_saved": len(raw) - len(packed), "active": row["active"]})
        if actions:
            temporary = self.manifest_path.with_suffix(".jsonl.tmp")
            temporary.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
            os.replace(temporary, self.manifest_path)
            self._manifest_cache = None
            self._manifest_cache_stamp = None
            self._invalidate_index_state()
        return {
            "stage": stage, "actions": actions,
            "active_sessions": sum(row["kind"] == "session" and row.get("active", True) for row in rows),
            "archived_sessions": sum(row["kind"] == "session" and row.get("archived", False) for row in rows),
            "artifact_versions_preserved": sum(row["kind"] == "artifact" for row in rows),
        }
