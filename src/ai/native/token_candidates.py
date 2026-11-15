"""Append-safe manual subword token candidates with explicit approval gates."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
import uuid
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class TokenCandidateStore:
    SCHEMA_VERSION = 1
    MAX_TOKEN_BYTES = 256
    MAX_TOKEN_CHARS = 64
    MAX_CANDIDATES = 4096
    RESERVED = frozenset({"<pad>", "<eos>", "<sep>", "<unk>"})

    def __init__(self, path: str | os.PathLike[str]) -> None:
        candidate_path = Path(path).expanduser()
        if candidate_path.exists() and candidate_path.is_symlink():
            raise PermissionError("token candidate store cannot be a symbolic link")
        self.path = candidate_path.absolute()

    @classmethod
    def _validate_token(cls, token: Any) -> str:
        if not isinstance(token, str):
            raise TypeError("each token candidate must be a string")
        if len(token) < 2 or token != token.strip():
            raise ValueError("token candidate must contain at least two characters and have no outer whitespace")
        if token in cls.RESERVED:
            raise ValueError("reserved tokenizer control tokens cannot be added")
        if len(token) > cls.MAX_TOKEN_CHARS or len(token.encode("utf-8")) > cls.MAX_TOKEN_BYTES:
            raise ValueError("token candidate exceeds the configured size limit")
        if any(ord(char) < 32 or ord(char) == 127 for char in token):
            raise ValueError("token candidate cannot contain control characters")
        return token

    @contextmanager
    def _exclusive_lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        if self.path.is_symlink() or not self.path.is_file():
            raise PermissionError("token candidate store must be a regular file")
        rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid token candidate JSONL at line {line_number}") from exc
            if (not isinstance(row, dict)
                    or isinstance(row.get("schema_version"), bool)
                    or row.get("schema_version") != self.SCHEMA_VERSION
                    or set(row) != {"schema_version", "id", "token", "token_sha256", "source", "status", "reason"}):
                raise ValueError(f"invalid token candidate record at line {line_number}")
            token = self._validate_token(row["token"])
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            if row["token_sha256"] != digest:
                raise ValueError(f"token candidate hash mismatch at line {line_number}")
            if (not isinstance(row["id"], str) or not row["id"]
                    or row["source"] != "manual"
                    or not isinstance(row["status"], str)
                    or row["status"] not in {"candidate", "approved", "rejected"}
                    or (row["reason"] is not None and not isinstance(row["reason"], str))):
                raise ValueError(f"invalid token candidate fields at line {line_number}")
            rows.append(row)
        if len(rows) > self.MAX_CANDIDATES:
            raise ValueError("token candidate store exceeds the configured capacity")
        tokens = [row["token"] for row in rows]
        ids = [row["id"] for row in rows]
        if len(set(tokens)) != len(tokens) or len(set(ids)) != len(ids):
            raise ValueError("token candidate store contains duplicate identity")
        return rows

    def _write_unlocked(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            for row in rows
        )
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def list(self, *, status: str | None = None) -> list[dict[str, Any]]:
        if status is not None and (
            not isinstance(status, str) or status not in {"candidate", "approved", "rejected"}
        ):
            raise ValueError("status must be candidate, approved, rejected, or None")
        with self._exclusive_lock():
            rows = self._read_unlocked()
        return [dict(row) for row in rows if status is None or row["status"] == status]

    def add(self, tokens: Iterable[str]) -> dict[str, Any]:
        if isinstance(tokens, (str, bytes)):
            raise TypeError("tokens must be a sequence of token strings")
        validated = [self._validate_token(token) for token in tokens]
        if not validated:
            raise ValueError("at least one token candidate is required")
        if len(validated) > 256:
            raise ValueError("at most 256 token candidates may be added per request")
        with self._exclusive_lock():
            rows = self._read_unlocked()
            known = {row["token"] for row in rows}
            added: list[dict[str, Any]] = []
            duplicates: list[str] = []
            for token in validated:
                if token in known:
                    duplicates.append(token)
                    continue
                if len(rows) >= self.MAX_CANDIDATES:
                    raise ValueError("token candidate capacity reached")
                row = {
                    "schema_version": self.SCHEMA_VERSION,
                    "id": uuid.uuid4().hex,
                    "token": token,
                    "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                    "source": "manual",
                    "status": "candidate",
                    "reason": None,
                }
                rows.append(row)
                added.append(row)
                known.add(token)
            if added:
                self._write_unlocked(rows)
        return {"added": added, "duplicates": duplicates, "pending_count": len(self.list(status="candidate"))}

    def _transition(self, candidate_id: str, *, target: str, reason: str | None = None) -> dict[str, Any]:
        if not isinstance(candidate_id, str) or not candidate_id or len(candidate_id) > 64:
            raise ValueError("candidate ID is invalid")
        if target == "rejected":
            if not isinstance(reason, str) or not reason.strip() or len(reason.encode("utf-8")) > 1024:
                raise ValueError("rejection reason must be non-empty and at most 1024 bytes")
            reason = reason.strip()
        with self._exclusive_lock():
            rows = self._read_unlocked()
            for row in rows:
                if row["id"] != candidate_id:
                    continue
                if row["status"] != "candidate":
                    raise ValueError("only pending token candidates can be approved or rejected")
                row["status"] = target
                row["reason"] = reason
                self._write_unlocked(rows)
                return dict(row)
        raise KeyError(candidate_id)

    def approve(self, candidate_id: str) -> dict[str, Any]:
        return self._transition(candidate_id, target="approved")

    def reject(self, candidate_id: str, *, reason: str) -> dict[str, Any]:
        return self._transition(candidate_id, target="rejected", reason=reason)

    def approved_tokens(self) -> list[str]:
        return [row["token"] for row in self.list(status="approved")]


__all__ = ["TokenCandidateStore"]
