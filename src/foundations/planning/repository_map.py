"""Incremental AST repository map for selective planning context.

This module reads source text as data and never imports or executes indexed code.
It caches per-file signatures/imports and returns a relevance-ranked, byte-bounded
map instead of placing the whole source tree into model context.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from src.foundations.memory.store import MemoryStore

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{1,}|[0-9]{2,}|[\u3040-\u30ff\u3400-\u9fff]{2,}")
_IGNORE_DIRS = frozenset({
    "__pycache__", ".git", ".venv", "venv", "node_modules",
    ".pytest_cache", ".ruff_cache", "site-packages",
})


def _tokens(value: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_RE.findall(value)}


def _module_name(relative_path: str) -> str:
    path = Path(relative_path).with_suffix("")
    parts = list(path.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args)
        returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    except (AttributeError, RecursionError, TypeError, ValueError):
        args, returns = "...", ""
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return f"{prefix}{node.name}({args}){returns}"


class RepositoryMap:
    """Index Python symbols and internal imports with incremental invalidation."""

    SNAPSHOT_NAME = "repository_map_v1"
    SCHEMA_VERSION = 1
    MAX_FILES = 4096
    MAX_SYMBOLS_PER_FILE = 256
    MAX_IMPORTS_PER_FILE = 256

    def __init__(self, root: str | Path, *, store: MemoryStore | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.source_root = self.root / "src"
        self.store = store
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._module_to_path: dict[str, str] = {}
        self._fan_in: dict[str, int] = {}
        self._revision = 0
        if store is not None:
            try:
                snapshot = store.load_snapshot(self.SNAPSHOT_NAME)
            except FileNotFoundError:
                snapshot = None
            if snapshot is not None:
                self._restore(snapshot)

    def _restore(self, snapshot: Any) -> None:
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("repository map snapshot schema is invalid")
        records = snapshot.get("records")
        revision = snapshot.get("revision")
        if not isinstance(records, dict) or len(records) > self.MAX_FILES:
            raise ValueError("repository map records are invalid")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise ValueError("repository map revision is invalid")
        for path, row in records.items():
            if not isinstance(path, str) or not isinstance(row, dict):
                raise TypeError("repository map file record is invalid")
            if row.get("path") != path or not isinstance(row.get("symbols"), list) or not isinstance(row.get("imports"), list):
                raise ValueError(f"repository map record fields are invalid: {path}")
        self._records = copy.deepcopy(records)
        self._revision = revision
        self._rebuild_dependency_index()

    def _parse_file(self, path: Path, relative: str, stat: Any) -> dict[str, Any]:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", errors="replace")
        module = _module_name(relative)
        try:
            tree = ast.parse(text, filename=relative)
            parse_error = None
        except SyntaxError as exc:
            tree = None
            parse_error = f"{exc.__class__.__name__}: {exc.msg} at line {exc.lineno}"

        symbols: list[dict[str, str]] = []
        imports: set[str] = set()
        docstring = ast.get_docstring(tree) if tree is not None else None

        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append({
                        "name": node.name, "kind": "function",
                        "signature": _signature(node),
                        "doc": (ast.get_docstring(node) or "")[:240],
                    })
                elif isinstance(node, ast.ClassDef):
                    symbols.append({
                        "name": node.name, "kind": "class",
                        "signature": node.name,
                        "doc": (ast.get_docstring(node) or "")[:240],
                    })
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "src" or alias.name.startswith("src."):
                            imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    imported = node.module or ""
                    if node.level:
                        parts = module.split(".")
                        base_parts = parts if relative.endswith("__init__.py") else parts[:-1]
                        remove = node.level - 1
                        if remove:
                            base_parts = base_parts[:max(0, len(base_parts) - remove)]
                        imported = ".".join(base_parts + ([imported] if imported else []))
                    if imported == "src" or imported.startswith("src."):
                        imports.add(imported)
            symbols = symbols[:self.MAX_SYMBOLS_PER_FILE]

        return {
            "path": relative,
            "module": module,
            "mtime_ns": stat.st_mtime_ns,
            "size_bytes": stat.st_size,
            "sha256": digest,
            "doc": (docstring or "")[:500],
            "symbols": symbols,
            "imports": sorted(imports)[:self.MAX_IMPORTS_PER_FILE],
            "parse_error": parse_error,
        }

    def rebuild(self, *, force: bool = False) -> dict[str, Any]:
        if not isinstance(force, bool):
            raise TypeError("force must be boolean")
        with self._lock:
            if not self.source_root.is_dir():
                raise FileNotFoundError(self.source_root)
            files = sorted(
                path for path in self.source_root.rglob("*.py")
                if not any(part in _IGNORE_DIRS for part in path.relative_to(self.root).parts)
            )
            if len(files) > self.MAX_FILES:
                raise MemoryError(f"repository map file limit exceeded: {len(files)}")
            present: set[str] = set()
            parsed = reused = 0
            next_records: dict[str, dict[str, Any]] = {}
            for path in files:
                relative = path.relative_to(self.root).as_posix()
                present.add(relative)
                stat = path.stat()
                old = self._records.get(relative)
                if (
                    not force and old is not None
                    and old.get("mtime_ns") == stat.st_mtime_ns
                    and old.get("size_bytes") == stat.st_size
                ):
                    next_records[relative] = old
                    reused += 1
                else:
                    next_records[relative] = self._parse_file(path, relative, stat)
                    parsed += 1
            removed = len(set(self._records) - present)
            changed = parsed > 0 or removed > 0 or len(next_records) != len(self._records)
            if changed:
                self._records = next_records
                self._revision += 1
                self._rebuild_dependency_index()
                self._save()
            return {
                "indexed_files": len(self._records),
                "parsed_files": parsed,
                "reused_files": reused,
                "removed_files": removed,
                "revision": self._revision,
            }

    def _rebuild_dependency_index(self) -> None:
        module_to_path = {row["module"]: path for path, row in self._records.items()}
        fan_in = {path: 0 for path in self._records}
        for row in self._records.values():
            for imported in row["imports"]:
                target = module_to_path.get(imported)
                if target is None:
                    target = module_to_path.get(imported.rsplit(".", 1)[0])
                if target is not None:
                    fan_in[target] += 1
        self._module_to_path = module_to_path
        self._fan_in = fan_in

    def _save(self) -> None:
        if self.store is not None:
            self.store.save_snapshot(self.SNAPSHOT_NAME, {
                "schema_version": self.SCHEMA_VERSION,
                "revision": self._revision,
                "updated_at": time.time(),
                "records": self._records,
            })

    def file_record(self, relative_path: str) -> dict[str, Any]:
        with self._lock:
            if relative_path not in self._records:
                raise KeyError(f"file is not indexed: {relative_path}")
            return copy.deepcopy(self._records[relative_path])

    def query(self, query: str, *, limit: int = 16, max_bytes: int = 8192) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty text")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 128:
            raise ValueError("limit must be in [1, 128]")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 128 <= max_bytes <= 65536:
            raise ValueError("max_bytes must be in [128, 65536]")
        query_tokens = _tokens(query)
        if not query_tokens:
            raise ValueError("query has no searchable terms")

        with self._lock:
            fan_in = self._fan_in
            ranked: list[tuple[float, dict[str, Any]]] = []
            for path, row in self._records.items():
                surface = " ".join([
                    path, row["module"], row.get("doc", ""),
                    " ".join(item["name"] + " " + item["signature"] + " " + item["doc"]
                             for item in row["symbols"]),
                ])
                terms = _tokens(surface)
                overlap = len(query_tokens & terms)
                if not overlap:
                    continue
                score = overlap / max(1, len(query_tokens))
                if any(token in path.casefold() or token in row["module"].casefold() for token in query_tokens):
                    score += 0.25
                score += min(0.15, fan_in[path] * 0.01)
                entry = {
                    "path": path,
                    "module": row["module"],
                    "score": round(score, 6),
                    "fan_in": fan_in[path],
                    "doc": row.get("doc", ""),
                    "symbols": row["symbols"],
                    "imports": row["imports"],
                    "sha256": row["sha256"],
                }
                ranked.append((score, entry))
            ranked.sort(key=lambda item: (-item[0], item[1]["path"]))
            selected: list[dict[str, Any]] = []
            candidate_count = len(ranked)
            def response(entries: list[dict[str, Any]]) -> dict[str, Any]:
                return {
                    "revision": self._revision,
                    "query": query,
                    "entries": entries,
                    "candidate_count": candidate_count,
                    "serialized_bytes": 0,
                    "max_bytes": max_bytes,
                    "truncated": len(entries) < min(limit, candidate_count),
                    "execution_authorized": False,
                }
            base = response([])
            base_size = len(json.dumps(base, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            if base_size > max_bytes:
                raise ValueError("query metadata exceeds max_bytes budget")
            for _, entry in ranked:
                if len(selected) >= limit:
                    break
                candidate = selected + [entry]
                envelope = response(candidate)
                size = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                if size <= max_bytes:
                    selected.append(entry)
            result = response(selected)
            while True:
                size = 0
                for _ in range(4):
                    result["serialized_bytes"] = size
                    measured = len(json.dumps(
                        result, ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8"))
                    if measured == size:
                        break
                    size = measured
                result["serialized_bytes"] = size
                if size <= max_bytes:
                    return result
                if not selected:
                    raise ValueError("repository map result metadata exceeds max_bytes budget")
                selected.pop()
                result = response(selected)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            imports = sum(len(row["imports"]) for row in self._records.values())
            symbols = sum(len(row["symbols"]) for row in self._records.values())
            return {
                "indexed_files": len(self._records),
                "symbols": symbols,
                "import_references": imports,
                "revision": self._revision,
            }
