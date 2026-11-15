"""Persisted user-demonstrated operation histories with optional SFT export.

Manual demonstrations are reference traces, not verified tool executions. They
never grant execution permissions and are kept separate from VerifiedToolTrace.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from src.context_compression import lexical_terms


class DemonstrationStore:
    SCHEMA_VERSION = 1
    MAX_SESSIONS = 10000
    MAX_STEPS = 256
    MAX_SESSION_BYTES = 1024 * 1024

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.sessions = self.root / "sessions"
        self.sessions.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
            self.sessions.chmod(0o700)
        except OSError:
            pass

    @staticmethod
    def _bounded_text(value: Any, label: str, limit: int) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be non-empty text")
        if len(value.encode("utf-8")) > limit:
            raise ValueError(f"{label} exceeds {limit} UTF-8 bytes")
        return value.strip()

    @staticmethod
    def _json_object(value: Any, label: str, max_bytes: int = 8192) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError(f"{label} must be a JSON object")
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > max_bytes:
            raise ValueError(f"{label} exceeds {max_bytes} bytes")
        return value

    def _path(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-f]{32}", session_id):
            raise ValueError("session_id must be a 32-character lowercase hex id")
        return self.sessions / f"{session_id}.json"

    def _load(self, session_id: str) -> dict[str, Any]:
        path = self._path(session_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("demonstration session schema is invalid")
        if data.get("id") != session_id or not isinstance(data.get("steps"), list):
            raise ValueError("demonstration session content is invalid")
        return data

    def _save(self, data: dict[str, Any]) -> None:
        path = self._path(data["id"])
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + chr(10)
        raw = encoded.encode("utf-8")
        if len(raw) > self.MAX_SESSION_BYTES:
            raise ValueError("demonstration session exceeds 1 MiB")
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=self.sessions, prefix=f".{data['id']}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, path)
            try:
                path.chmod(0o600)
            except OSError:
                pass
        finally:
            temporary.unlink(missing_ok=True)

    def start(
        self,
        goal: str,
        *,
        learn: bool = True,
        importance: float = 0.7,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        goal = self._bounded_text(goal, "goal", 8192)
        if not isinstance(learn, bool):
            raise TypeError("learn must be boolean")
        if isinstance(importance, bool) or not isinstance(importance, (int, float)) or not 0.0 <= float(importance) <= 1.0:
            raise ValueError("importance must be within [0, 1]")
        if len(list(self.sessions.glob("*.json"))) >= self.MAX_SESSIONS:
            raise RuntimeError("demonstration session capacity reached")
        metadata = self._json_object(metadata, "metadata")
        session_id = uuid.uuid4().hex
        now = time.time()
        data = {
            "schema_version": self.SCHEMA_VERSION,
            "id": session_id,
            "goal": goal,
            "learning_enabled": learn,
            "importance": float(importance),
            "source": "user_demonstrated",
            "trust": "user_demonstrated_unverified",
            "execution_authority": "none",
            "status": "recording",
            "metadata": metadata,
            "steps": [],
            "created_at": now,
            "completed_at": None,
        }
        self._save(data)
        return self._summary(data)

    def append_step(
        self,
        session_id: str,
        *,
        action: Any,
        observation: str,
        result: str = "",
        evidence: dict[str, Any] | None = None,
        state_delta: dict[str, Any] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        data = self._load(session_id)
        if data["status"] != "recording":
            raise ValueError("steps can only be appended while the demonstration is recording")
        if len(data["steps"]) >= self.MAX_STEPS:
            raise ValueError("demonstration step limit reached")
        action = self._json_object(action, "action", max_bytes=8192) if isinstance(action, dict) else self._bounded_text(action, "action", 4096)
        observation = self._bounded_text(observation, "observation", 8192)
        if not isinstance(result, str):
            raise TypeError("result must be text")
        if len(result.encode("utf-8")) > 8192:
            raise ValueError("result exceeds 8192 UTF-8 bytes")
        evidence = self._json_object(evidence, "evidence")
        state_delta = self._json_object(state_delta, "state_delta")
        if artifacts is None:
            artifacts = []
        if not isinstance(artifacts, list) or len(artifacts) > 8:
            raise ValueError("artifacts must be a list of at most eight references")
        safe_artifacts = []
        for item in artifacts:
            if not isinstance(item, dict) or set(item) - {"path", "sha256", "mime_type", "description"}:
                raise ValueError("artifact references may contain only path, sha256, mime_type, description")
            safe_artifacts.append(self._json_object(item, "artifact"))
        step = {
            "index": len(data["steps"]),
            "action": action,
            "observation": observation,
            "observed_result": result,
            "evidence": evidence,
            "state_delta": state_delta,
            "artifacts": safe_artifacts,
            "status": "observed_unverified",
            "recorded_at": time.time(),
        }
        data["steps"].append(step)
        self._save(data)
        return {"session_id": session_id, "step_count": len(data["steps"]), "step": step}

    def finish(self, session_id: str, *, status: str = "completed", notes: str = "") -> dict[str, Any]:
        if status not in {"completed", "partial", "aborted"}:
            raise ValueError("status must be completed, partial, or aborted")
        data = self._load(session_id)
        if data["status"] != "recording":
            raise ValueError("demonstration is already finalized")
        if notes:
            notes = self._bounded_text(notes, "notes", 4096)
        data["status"] = status
        data["notes"] = notes
        data["completed_at"] = time.time()
        self._save(data)
        return self._summary(data)

    @staticmethod
    def _summary(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": data["id"],
            "goal": data["goal"],
            "learning_enabled": data["learning_enabled"],
            "status": data["status"],
            "step_count": len(data["steps"]),
            "trust": data["trust"],
            "execution_authority": "none",
            "created_at": data["created_at"],
            "completed_at": data["completed_at"],
        }

    def show(self, session_id: str) -> dict[str, Any]:
        return self._load(session_id)

    def list(self, *, limit: int = 50) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be within [1, 500]")
        rows = []
        for path in self.sessions.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("schema_version") == self.SCHEMA_VERSION:
                    rows.append(self._summary(data))
            except (OSError, json.JSONDecodeError):
                continue
        rows.sort(key=lambda row: (row["created_at"], row["id"]), reverse=True)
        return rows[:limit]

    def search(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        query = self._bounded_text(query, "query", 4096)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            raise ValueError("limit must be within [1, 50]")
        query_terms = lexical_terms(query)
        ranked = []
        for summary in self.list(limit=500):
            data = self._load(summary["id"])
            text = " ".join(
                [data["goal"]]
                + [
                    str(step.get("action", "")) + " " + step.get("observation", "") + " "
                    + step.get("observed_result", "")
                    for step in data["steps"]
                ]
            )
            terms = lexical_terms(text)
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            substring_bonus = 0.15 if query.casefold() in text.casefold() else 0.0
            score = 0.8 * overlap + 0.2 * float(data["importance"]) + substring_bonus
            if score > 0:
                ranked.append((score, data))
        ranked.sort(key=lambda row: (-row[0], -row[1]["importance"], row[1]["id"]))
        results = []
        for score, data in ranked[:limit]:
            summary = self._summary(data)
            summary["score"] = score
            summary["reference_steps"] = [
                {
                    "action": step["action"],
                    "observation": step["observation"],
                    "observed_result": step["observed_result"],
                    "status": step["status"],
                }
                for step in data["steps"][:32]
            ]
            results.append(summary)
        return results

    def training_pairs(self, *, limit: int = 10000) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100000:
            raise ValueError("limit must be within [1, 100000]")
        pairs: list[dict[str, Any]] = []
        for summary in reversed(self.list(limit=500)):
            data = self._load(summary["id"])
            if not data["learning_enabled"] or data["status"] != "completed":
                continue
            history: list[str] = []
            for step in data["steps"]:
                prompt = (
                    "Goal: " + data["goal"] + chr(10)
                    + "Observed demonstration history:" + chr(10)
                    + (chr(10).join(history) if history else "(no earlier operations shown)")
                    + chr(10)
                    + "Infer the next operation that advances the goal. "
                    + "Return only the next action as JSON or a concise action string."
                )
                action = step["action"]
                completion = (
                    json.dumps(action, ensure_ascii=False, sort_keys=True)
                    if isinstance(action, dict) else action
                )
                pairs.append({
                    "prompt": prompt,
                    "completion": completion,
                    "metadata": {
                        "source": "user_demonstrated_unverified",
                        "demonstration_id": data["id"],
                        "step_index": step["index"],
                        "learning_signal": "NEUTRAL_DEMO",
                        "evaluator_status": "not_verified",
                    },
                })
                history.append(
                    "Action: " + (
                        json.dumps(action, ensure_ascii=False, sort_keys=True)
                        if isinstance(action, dict) else action
                    )
                    + chr(10) + "Observation: " + step["observation"]
                    + chr(10) + "Observed result: " + step["observed_result"]
                )
                if len(pairs) >= limit:
                    return pairs
        return pairs

    def export_training_candidates(self, destination: str | Path, *, limit: int = 10000) -> dict[str, Any]:
        destination = Path(destination).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        rows = self.training_pairs(limit=limit)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + chr(10))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        try:
            destination.chmod(0o600)
        except OSError:
            pass
        return {
            "path": str(destination),
            "rows": len(rows),
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "active_training_data_modified": False,
            "included_only_learning_enabled_completed_demos": True,
            "manual_demos_are_verified_traces": False,
        }


def demonstration_cli_command(action: str, args: list[str], root: str | Path) -> None:
    store = DemonstrationStore(Path(root) / "memory" / "demonstrations")
    if action == "start":
        parser = argparse.ArgumentParser(prog="dc-m demo start")
        parser.add_argument("goal")
        parser.add_argument("--no-learn", action="store_true")
        parser.add_argument("--importance", type=float, default=0.7)
        parsed = parser.parse_args(args)
        print(json.dumps(store.start(parsed.goal, learn=not parsed.no_learn, importance=parsed.importance), ensure_ascii=False, indent=2))
    elif action == "step":
        parser = argparse.ArgumentParser(prog="dc-m demo step")
        parser.add_argument("session_id")
        parser.add_argument("--action", required=True, help="JSON object or plain action text")
        parser.add_argument("--observation", required=True)
        parser.add_argument("--result", default="")
        parser.add_argument("--evidence", default="{}")
        parser.add_argument("--state-delta", default="{}")
        parsed = parser.parse_args(args)
        try:
            action_value = json.loads(parsed.action)
        except json.JSONDecodeError:
            action_value = parsed.action
        try:
            evidence = json.loads(parsed.evidence)
            state_delta = json.loads(parsed.state_delta)
        except json.JSONDecodeError as exc:
            raise SystemExit("evidence and state-delta must be JSON objects") from exc
        print(json.dumps(store.append_step(
            parsed.session_id, action=action_value, observation=parsed.observation,
            result=parsed.result, evidence=evidence, state_delta=state_delta,
        ), ensure_ascii=False, indent=2))
    elif action == "finish" and args:
        status = args[1] if len(args) > 1 else "completed"
        notes = " ".join(args[2:]) if len(args) > 2 else ""
        print(json.dumps(store.finish(args[0], status=status, notes=notes), ensure_ascii=False, indent=2))
    elif action == "list":
        print(json.dumps(store.list(limit=int(args[0]) if args else 50), ensure_ascii=False, indent=2))
    elif action == "show" and len(args) == 1:
        print(json.dumps(store.show(args[0]), ensure_ascii=False, indent=2))
    elif action == "search" and args:
        count = int(args[-1]) if args[-1].isdigit() else 5
        query = " ".join(args[:-1]) if count != 5 or len(args) > 1 and args[-1] == "5" else " ".join(args)
        print(json.dumps(store.search(query, limit=count), ensure_ascii=False, indent=2))
    elif action == "export":
        destination = args[0] if args else "data/candidates/demonstration_candidates.jsonl"
        print(json.dumps(store.export_training_candidates(destination), ensure_ascii=False, indent=2))
    else:
        raise SystemExit(
            "usage: demo start GOAL [--no-learn] [--importance 0..1] | "
            "step ID --action JSON_OR_TEXT --observation TEXT [--result TEXT] "
            "[--evidence JSON] [--state-delta JSON] | finish ID [completed|partial|aborted] [NOTES...] | "
            "list [LIMIT] | show ID | search QUERY [LIMIT] | export [FILE]"
        )


__all__ = ["DemonstrationStore", "demonstration_cli_command"]
