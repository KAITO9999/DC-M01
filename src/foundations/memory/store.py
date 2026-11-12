"""Small JSON-backed persistent state store for DC-M01 experiments."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_VALID_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


class MemoryStore:
    """Persist JSON-compatible state snapshots with atomic replacement."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, name: str) -> Path:
        if not isinstance(name, str) or not _VALID_NAME.fullmatch(name):
            raise ValueError("Snapshot name must use letters, digits, dot, underscore or hyphen")
        if name in {".", ".."}:
            raise ValueError("Invalid snapshot name")
        path = (self.root / f"{name}.json").resolve()
        if path.parent != self.root:
            raise ValueError("Snapshot path escapes memory root")
        return path

    def save_snapshot(self, name: str, state: dict[str, Any]) -> Path:
        if not isinstance(state, dict):
            raise TypeError("Snapshot state must be a dictionary")
        destination = self._path_for(name)
        payload = json.dumps(
            state, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        ) + "\n"
        fd, temp_name = tempfile.mkstemp(prefix=".snapshot-", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, destination)
        except BaseException:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise
        return destination

    def load_snapshot(self, name: str) -> dict[str, Any]:
        path = self._path_for(name)
        with path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if not isinstance(state, dict):
            raise ValueError("Snapshot file must contain a JSON object")  # noqa: TRY004 -- preserve established ValueError validation API.
        return state
