"""Persistent toggleable notes; OFF excludes context without deleting or completing."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _json_copy(value: Any, name: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite JSON-compatible data") from exc


class ToggleNotebook:
    """An independently toggleable note collection, not a task lifecycle store."""

    VERSION = 1
    MAX_ITEMS = 4096

    def __init__(self, path: str | Path, *, max_items: int = 1024) -> None:
        if isinstance(max_items, bool) or not isinstance(max_items, int) or not 1 <= max_items <= self.MAX_ITEMS:
            raise ValueError("max_items must be in [1, 4096]")
        self.path = Path(path)
        self.max_items = max_items
        self._lock = threading.RLock()
        self._state = self._empty()
        if self.path.is_file():
            self._state = self._load()
        else:
            self._save()

    def _empty(self) -> dict[str, Any]:
        return {"version": self.VERSION, "revision": 0, "items": {}}

    def _load(self) -> dict[str, Any]:
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"toggle notebook is unreadable; preserved at {self.path}: {exc}") from exc
        if not isinstance(state, dict) or state.get("version") != self.VERSION:
            raise ValueError("unsupported toggle notebook schema")
        items = state.get("items")
        revision = state.get("revision")
        if (not isinstance(items, dict) or len(items) > self.max_items
                or isinstance(revision, bool) or not isinstance(revision, int) or revision < 0):
            raise ValueError("toggle notebook state has invalid items or revision")
        for item_id, item in items.items():
            if not isinstance(item_id, str) or not isinstance(item, dict) or item.get("item_id") != item_id:
                raise ValueError("toggle notebook item identity is invalid")
            if not isinstance(item.get("content"), str) or not item["content"]:
                raise ValueError("toggle notebook item content is invalid")
            if not isinstance(item.get("enabled"), bool):
                raise ValueError("toggle notebook enabled flag must be boolean")
            if not isinstance(item.get("provenance"), dict) or not isinstance(item.get("tags"), list):
                raise ValueError("toggle notebook provenance or tags are invalid")
        return state

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".toggle-notebook-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self._state, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def create(
        self,
        content: str,
        *,
        title: str = "",
        tags: Sequence[str] = (),
        source: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        task_ref: str | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(content, str) or not content.strip() or len(content.encode("utf-8")) > 32768:
            raise ValueError("content must be non-empty and at most 32 KiB")
        if not isinstance(title, str) or len(title) > 256:
            raise ValueError("title must be a string of at most 256 characters")
        if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes)) or len(tags) > 16:
            raise ValueError("tags must be a sequence with at most 16 entries")
        clean_tags = []
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip() or len(tag) > 64:
                raise ValueError("each tag must be a non-empty string of at most 64 characters")
            if tag not in clean_tags:
                clean_tags.append(tag)
        if source is not None and (
            not isinstance(source, str) or not source.strip() or len(source) > 512
        ):
            raise ValueError("source must be a non-empty bounded string when provided")
        if task_ref is not None and (
            not isinstance(task_ref, str) or not task_ref.strip() or len(task_ref) > 160
        ):
            raise ValueError("task_ref must be a non-empty bounded string when provided")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be boolean")
        clean_provenance = _json_copy(dict(provenance or {}), "provenance")
        now = time.time()
        item = {
            "item_id": uuid.uuid4().hex,
            "title": title.strip(),
            "content": content,
            "tags": clean_tags,
            "source": source,
            "provenance": clean_provenance,
            "task_ref": task_ref,
            "enabled": enabled,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            if len(self._state["items"]) >= self.max_items:
                raise RuntimeError("toggle notebook capacity is full")
            self._state["items"][item["item_id"]] = item
            self._state["revision"] += 1
            self._save()
            return _json_copy(item, "notebook item")

    def get(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            item = self._state["items"].get(item_id)
            if item is None:
                raise KeyError(f"unknown notebook item: {item_id}")
            return _json_copy(item, "notebook item")

    def toggle(self, item_id: str, enabled: bool) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be boolean")
        with self._lock:
            item = self._state["items"].get(item_id)
            if item is None:
                raise KeyError(f"unknown notebook item: {item_id}")
            if item["enabled"] != enabled:
                item["enabled"] = enabled
                item["updated_at"] = time.time()
                self._state["revision"] += 1
                self._save()
            return _json_copy(item, "notebook item")

    def update(
        self,
        item_id: str,
        *,
        content: str | None = None,
        title: str | None = None,
        tags: Sequence[str] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            item = self._state["items"].get(item_id)
            if item is None:
                raise KeyError(f"unknown notebook item: {item_id}")
            if content is not None:
                if not isinstance(content, str) or not content.strip() or len(content.encode("utf-8")) > 32768:
                    raise ValueError("content must be non-empty and at most 32 KiB")
                item["content"] = content
            if title is not None:
                if not isinstance(title, str) or len(title) > 256:
                    raise ValueError("title must be at most 256 characters")
                item["title"] = title.strip()
            if tags is not None:
                if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes)) or len(tags) > 16:
                    raise ValueError("tags must be a sequence with at most 16 entries")
                if any(not isinstance(tag, str) or not tag.strip() or len(tag) > 64 for tag in tags):
                    raise ValueError("invalid notebook tag")
                item["tags"] = list(dict.fromkeys(tags))
            if provenance is not None:
                item["provenance"] = _json_copy(dict(provenance), "provenance")
            item["updated_at"] = time.time()
            self._state["revision"] += 1
            self._save()
            return _json_copy(item, "notebook item")

    def delete(self, item_id: str) -> None:
        with self._lock:
            if item_id not in self._state["items"]:
                raise KeyError(f"unknown notebook item: {item_id}")
            del self._state["items"][item_id]
            self._state["revision"] += 1
            self._save()

    def select_for_context(self, *, limit: int = 64) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.MAX_ITEMS:
            raise ValueError("limit must be in [1, 4096]")
        with self._lock:
            enabled = sorted(
                (item for item in self._state["items"].values() if item["enabled"]),
                key=lambda item: item["updated_at"], reverse=True,
            )
            return [_json_copy(item, "notebook item") for item in enabled[:limit]]

    def inspect(self) -> dict[str, int]:
        with self._lock:
            enabled = sum(1 for item in self._state["items"].values() if item["enabled"])
            return {
                "revision": self._state["revision"],
                "total_items": len(self._state["items"]),
                "enabled_items": enabled,
                "disabled_items": len(self._state["items"]) - enabled,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return _json_copy(self._state, "notebook state")


__all__ = ["ToggleNotebook"]
