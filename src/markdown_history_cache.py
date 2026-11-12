"""Markdown history cache, independent from model-state KV cache."""
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

from src.context_compression import lexical_terms

KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


class MarkdownHistoryCache:
    VERSION = 1
    DEFAULT_RETENTION_DAYS = 30

    def __init__(self, root, retention_days=30):
        if retention_days is not None and (isinstance(retention_days, bool) or not isinstance(retention_days, int) or retention_days < 1):
            raise ValueError("retention_days must be a positive integer or None")
        self.root = Path(root)
        self.sessions = self.root / "sessions"
        self.artifacts = self.root / "artifacts"
        self.archive = self.root / "archive"
        self.manifest_path = self.root / "manifest.jsonl"
        self.config_path = self.root / "config.json"
        self.search_index_path = self.root / "search-index.sqlite3"
        self.retention_days = retention_days
        for directory in (self.sessions, self.artifacts, self.archive):
            directory.mkdir(parents=True, exist_ok=True)
        if self.config_path.exists():
            current = json.loads(self.config_path.read_text(encoding="utf-8"))
            if current.get("schema_version") != self.VERSION:
                raise ValueError("unsupported Markdown cache config version")
            configured = current.get("retention_days", 30)
            if configured is not None and (isinstance(configured, bool) or not isinstance(configured, int) or configured < 1):
                raise ValueError("invalid retention_days")
            if retention_days == 30 and configured != 30:
                self.retention_days = configured
        self._save_config()

    def _save_config(self):
        path = self.config_path.with_suffix(".json.tmp")
        path.write_text(json.dumps({"schema_version": self.VERSION, "retention_days": self.retention_days}, indent=2) + "\n", encoding="utf-8")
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
        self._save_config()
        return {"retention_days": self.retention_days, "unlimited": self.retention_days is None}

    def _manifest(self):
        if not self.manifest_path.exists():
            return []
        rows = []
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("schema_version") != self.VERSION:
                    raise ValueError("invalid Markdown cache manifest")
                rows.append(row)
        return rows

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
        return connection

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
            connection.commit()
        finally:
            connection.close()

    def _ensure_search_index(self, connection, rows):
        indexed = dict(connection.execute(
            "SELECT record_id, source_sha256 FROM indexed_records"
        ).fetchall())
        for row in rows:
            if row.get("kind") != "session":
                continue
            record_id = row["id"]
            if indexed.get(record_id) == row.get("sha256"):
                continue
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

    def _append(self, row):
        with self.manifest_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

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
        self._append(row)
        try:
            self._index_session(row, body)
        except sqlite3.Error:
            pass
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
        current = float(time.time() if now is None else now)
        cutoff = None if self.retention_days is None else current - self.retention_days * 86400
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

    def retrieve_sessions(self, query, limit=8, now=None, include_importance=True):
        """Rank from a rebuildable term index; hydrate only the winning raw records.

        The Markdown files and manifest remain canonical. SQLite contains only
        deduplicated lexical terms and source hashes, so deleting the index is safe.
        """
        if not isinstance(query, str) or isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("query must be a string and limit must be non-negative")
        if limit == 0:
            return []
        current = float(time.time() if now is None else now)
        cutoff = None if self.retention_days is None else current - self.retention_days * 86400
        query_terms = lexical_terms(query)
        rows = self._manifest()
        connection = None
        try:
            connection = self._open_search_index()
            self._ensure_search_index(connection, rows)
            overlaps = self._indexed_overlap(connection, query_terms)
            connection.commit()
        except sqlite3.Error:
            if connection is not None:
                connection.close()
                connection = None
            overlaps = None
        finally:
            if connection is not None:
                connection.close()

        candidates = []
        for order, row in enumerate(rows):
            if row["kind"] != "session" or not row.get("active", True):
                continue
            timestamp = float(row["timestamp"])
            if cutoff is not None and timestamp < cutoff:
                continue
            importance = float(row["importance"])
            age = max(0.0, current - timestamp)
            recency = math.exp(-math.log(2.0) * age / (30.0 * 86400.0))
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
            score = 0.65 * overlap + 0.25 * importance + 0.10 * recency
            candidates.append((score, importance, order, row))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        results = []
        for _, importance, _, row in candidates[:limit]:
            try:
                content = self._read_session_content(row)
            except (OSError, EOFError, UnicodeDecodeError):
                continue
            parts = self._session_parts(content)
            if parts is None:
                continue
            item = (parts[0], parts[1], importance) if include_importance else parts
            results.append(item)
        return results

    def active_session_bytes(self):
        total = 0
        for row in self._manifest():
            if row["kind"] == "session" and row.get("active", True):
                path = self.root / row["path"]
                if path.is_file():
                    total += path.stat().st_size
        return total

    def auto_consolidate(self, *, middle_threshold_bytes=131072,
                         late_threshold_bytes=524288, max_actions=256):
        if not 0 < middle_threshold_bytes < late_threshold_bytes:
            raise ValueError("consolidation thresholds must be positive and increasing")
        active_bytes = self.active_session_bytes()
        stage = "initial" if active_bytes < middle_threshold_bytes else (
            "middle" if active_bytes < late_threshold_bytes else "late"
        )
        result = self.consolidate(stage, max_actions=max_actions)
        result["active_bytes_before"] = active_bytes
        result["stage_policy"] = {
            "initial_below_bytes": middle_threshold_bytes,
            "middle_below_bytes": late_threshold_bytes,
            "late_at_or_above_bytes": late_threshold_bytes,
        }
        return result

    def consolidate(self, stage, now=None, max_actions=256):
        if stage not in {"initial", "middle", "late"}:
            raise ValueError("stage must be initial, middle, or late")
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
            raise ValueError("max_actions must be positive")
        current = float(time.time() if now is None else now)
        cutoff = {"initial": 0.05, "middle": 0.30, "late": 0.55}[stage]
        rows, actions = self._manifest(), []
        for row in rows:
            if len(actions) >= max_actions or row["kind"] == "artifact" or not row.get("active", True):
                continue
            age = max(0.0, current - float(row["timestamp"]))
            if self.retention_days is not None and age > self.retention_days * 86400:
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
        return {
            "stage": stage, "actions": actions,
            "active_sessions": sum(row["kind"] == "session" and row.get("active", True) for row in rows),
            "archived_sessions": sum(row["kind"] == "session" and row.get("archived", False) for row in rows),
            "artifact_versions_preserved": sum(row["kind"] == "artifact" for row in rows),
        }
