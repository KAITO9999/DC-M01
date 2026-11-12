"""Persistent tool-use demonstrations and costed, bounded memory retrieval."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

try:
    import fcntl
except ImportError:  # Windows fallback: thread-level serialization only.
    fcntl = None

from src.self_reflection import _format_number, safe_calculate


class ToolExperienceStore:
    """Append-only record of forced/guided/autonomous tool-use experiences."""

    ALLOWED_TOOLS: ClassVar[set[str]] = {"calculator"}

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, tool: str, prompt: str, tool_input: Any, tool_result: Any, *,
               forced: bool, model_candidate: str = "", virtual_cost: float = 1.0,
               model_metadata: dict[str, Any] | None = None,
               model_observation: dict[str, Any] | None = None) -> dict[str, Any]:
        if tool not in self.ALLOWED_TOOLS:
            raise ValueError("tool is not in the allow-list")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
            raise ValueError("prompt must be a non-empty string of at most 8192 characters")
        if isinstance(virtual_cost, bool) or not isinstance(virtual_cost, (int, float)) \
                or not math.isfinite(float(virtual_cost)) or virtual_cost < 0:
            raise ValueError("virtual_cost must be a finite non-negative number")
        try:
            encoded_input = json.dumps(tool_input, ensure_ascii=False, allow_nan=False)
            encoded_result = json.dumps(tool_result, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("tool input and result must be finite JSON-compatible values") from exc
        if len(encoded_input.encode("utf-8")) > 8192 or len(encoded_result.encode("utf-8")) > 8192:
            raise ValueError("tool input and result must each fit within 8 KiB")
        row = {
            "schema_version": 1, "id": "tool-" + uuid.uuid4().hex[:16],
            "timestamp": time.time(), "tool": tool,
            "mode": "forced" if forced else "observed", "forced": bool(forced),
            "prompt": prompt, "model_candidate": str(model_candidate)[:1024],
            "model_metadata": dict(model_metadata or {}),
            "model_observation": dict(model_observation or {}),
            "tool_input": tool_input, "tool_result": tool_result,
            "candidate_was_correct": str(model_candidate).strip() == str(tool_result).strip()
            if model_candidate else None,
            "virtual_cost": float(virtual_cost), "verified": True,
            "observation_status": "recorded_for_future_training", "training_status": "pending",
            "training_target": {"action": "use_tool", "tool": tool,
                                "input": tool_input, "then_observe": tool_result},
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        return row

    def list_experiences(self, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 1000:
            raise ValueError("limit must be an integer between 0 and 1000")
        if not self.path.is_file():
            return []
        rows = []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        for line in lines[-limit:] if limit else []:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("schema_version") == 1:
                rows.append(row)
        return rows


def force_calculator(expression: str, *, model_candidate: str = "",
                     store: ToolExperienceStore,
                     model_metadata: dict[str, Any] | None = None,
                     model_observation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute calculator even if the candidate is already correct; save its observation."""
    result = _format_number(safe_calculate(expression))
    return store.record(
        "calculator", f"数値 {expression} に対して応答せよ。",
        {"expression": expression}, result, forced=True, model_candidate=model_candidate,
        virtual_cost=1.0, model_metadata=model_metadata, model_observation=model_observation,
    )


class MemoryAccessController:
    """Charge virtual credits for old/archived memory while recent sessions stay free."""

    def __init__(self, cache, ledger_path: str | Path, *, initial_balance: float = 100.0,
                 free_recent_count: int = 8, old_cost: float = 1.0,
                 archived_cost: float = 3.0, quantized_cost: float = 5.0):
        if isinstance(initial_balance, bool) or not math.isfinite(float(initial_balance)) or initial_balance < 0:
            raise ValueError("initial_balance must be finite and non-negative")
        if isinstance(free_recent_count, bool) or not isinstance(free_recent_count, int) or free_recent_count < 0:
            raise ValueError("free_recent_count must be a non-negative integer")
        for value in (old_cost, archived_cost, quantized_cost):
            if isinstance(value, bool) or not math.isfinite(float(value)) or value < 0:
                raise ValueError("memory access costs must be finite and non-negative")
        self.cache = cache
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.RLock()
        self._lock_path = self.ledger_path.with_suffix(self.ledger_path.suffix + ".lock")
        self.free_recent_count = free_recent_count
        self.costs = {"old": float(old_cost), "archived": float(archived_cost),
                      "quantized": float(quantized_cost)}
        with self._ledger_lock():
            if not self.ledger_path.exists():
                self._save({"schema_version": 1, "balance": float(initial_balance), "transactions": []})
            self._state()

    @contextmanager
    def _ledger_lock(self):
        """Serialize ledger read-modify-write transactions across threads/processes."""
        with self._thread_lock, self._lock_path.open("a+b") as lock_stream:
            if fcntl is not None:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    def _state(self):
        state = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        if (not isinstance(state, dict) or state.get("schema_version") != 1
                or not isinstance(state.get("balance"), (int, float))
                or not math.isfinite(float(state["balance"]))
                or not isinstance(state.get("transactions"), list)):
            raise ValueError("invalid memory access ledger")
        return state

    def _save(self, state):
        payload = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        fd, temporary_name = tempfile.mkstemp(
            prefix=".memory-access-", suffix=".tmp", dir=self.ledger_path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.ledger_path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        try:
            self.ledger_path.chmod(0o600)
        except OSError:
            pass

    def _rows(self):
        return [row for row in self.cache.list_entries(include_archived=True)
                if row.get("kind") == "session"]

    def _tier(self, row, recent_ids):
        if row.get("id") in recent_ids:
            return "recent_free", 0.0
        if row.get("quantized") or row.get("precision") in {"Q4", "Q8", "IQ4_XS"}:
            return "quantized", self.costs["quantized"]
        if row.get("archived"):
            return "archived", self.costs["archived"]
        return "old", self.costs["old"]

    def list_available(self, limit: int = 100) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        rows = self._rows()
        recent = sorted(rows, key=lambda x: float(x.get("timestamp", 0)), reverse=True)
        free_ids = {x.get("id") for x in recent[:self.free_recent_count]}
        entries = []
        for row in recent[:limit]:
            tier, cost = self._tier(row, free_ids)
            entries.append({"id": row.get("id"), "timestamp": row.get("timestamp"),
                            "importance": row.get("importance"), "active": row.get("active", True),
                            "archived": bool(row.get("archived")), "tier": tier, "cost": cost})
        with self._ledger_lock():
            balance = self._state()["balance"]
        return {"entries": entries, "balance": balance, "cost_policy": dict(self.costs)}

    def read(self, identifier: str, *, now: float | None = None) -> dict[str, Any]:
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", identifier):
            raise ValueError("invalid memory identifier")
        rows = self._rows()
        row = next((x for x in rows if x.get("id") == identifier), None)
        if row is None:
            raise KeyError("memory entry not found")
        ordered = sorted(rows, key=lambda x: float(x.get("timestamp", 0)), reverse=True)
        free_ids = {x.get("id") for x in ordered[:self.free_recent_count]}
        tier, cost = self._tier(row, free_ids)
        root = self.cache.root.resolve()
        path = (root / row["path"]).resolve()
        if root not in path.parents:
            raise ValueError("memory path escapes cache root")
        raw = path.read_bytes()
        if row.get("archived"):
            import gzip
            raw = gzip.decompress(raw)
        content = raw.decode("utf-8")
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != row.get("sha256"):
            raise ValueError("memory content integrity check failed")
        user = re.search(r"## User\n\n(.*?)\n\n## Assistant\n\n", content, re.DOTALL)
        assistant = re.search(r"## Assistant\n\n(.*)\Z", content, re.DOTALL)
        if not user or not assistant:
            raise ValueError("memory session format is invalid")
        transaction = {"timestamp": float(time.time() if now is None else now),
                       "memory_id": identifier, "tier": tier, "cost": cost}
        # The balance check and debit must be one transaction. Otherwise two
        # readers can both spend the same virtual credits and overwrite a debit.
        with self._ledger_lock():
            state = self._state()
            available = float(state["balance"])
            if available < cost:
                raise ValueError(f"insufficient virtual credits: need {cost:g}, have {available:g}")
            state["balance"] = round(available - cost, 6)
            state["transactions"].append(transaction)
            self._save(state)
            balance = state["balance"]
        return {"id": identifier, "tier": tier, "cost": cost, "balance": balance,
                "prompt": user.group(1).strip(), "content": assistant.group(1).removesuffix("\n")}

    def status(self) -> dict[str, Any]:
        with self._ledger_lock():
            state = self._state()
            snapshot = {"balance": state["balance"], "transactions": list(state["transactions"])}
        return {**snapshot, "cost_policy": dict(self.costs), "free_recent_count": self.free_recent_count}


def tool_cli_command(action: str, args: list[str], root: Path) -> None:
    from src.tool_learning_cli import tool_cli_command as run_tool_command
    run_tool_command(action, args, root)


def memory_view_cli_command(action: str, args: list[str], root: Path) -> None:
    from src.markdown_history_cache import MarkdownHistoryCache
    cache = MarkdownHistoryCache(root / "memory" / "md_cache")
    access = MemoryAccessController(cache, root / "memory" / "memory_access_ledger.json")
    if action == "list":
        print(json.dumps(access.list_available(limit=int(args[0]) if args else 100),
                         ensure_ascii=False, indent=2))
    elif action == "read" and len(args) == 1:
        print(json.dumps(access.read(args[0]), ensure_ascii=False, indent=2))
    elif action == "status":
        print(json.dumps(access.status(), ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: memory-view list [LIMIT] | read ID | status")
