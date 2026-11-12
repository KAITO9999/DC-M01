"""Bounded curiosity, information-seeking actions, and verified intrinsic learning."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
from pathlib import Path
from typing import Any, ClassVar

ACTIONS = (
    "identify_unknowns",
    "retrieve_related_memory",
    "decompose_problem",
    "seek_counterexample",
    "design_discriminating_test",
    "compare_alternatives",
    "inspect_failure",
    "run_safe_calculator",
    "request_missing_information",
    "self_quiz",
    "generate_transfer_exercise",
)

_ACTION_INFO = {
    "identify_unknowns": (0.9, 0.15, "未確定の前提・変数・境界条件を洗い出す"),
    "retrieve_related_memory": (0.8, 0.25, "過去の類似問題と解決記録を検索する"),
    "decompose_problem": (0.75, 0.25, "問題を独立した小問題へ分解する"),
    "seek_counterexample": (0.95, 0.35, "仮説が成立しない条件や反例を探す"),
    "design_discriminating_test": (0.95, 0.45, "複数仮説を区別できる最小実験を設計する"),
    "compare_alternatives": (0.8, 0.35, "代替仮説・解法の差分を比較する"),
    "inspect_failure": (0.85, 0.2, "失敗原因と未確認の前提を分離する"),
    "run_safe_calculator": (0.7, 0.15, "安全なローカル計算機で数値候補を検証する"),
    "request_missing_information": (0.65, 0.1, "結論を左右する不足情報を特定する"),
    "self_quiz": (0.85, 0.2, "自分の理解を短い問いで検査する"),
    "generate_transfer_exercise": (0.9, 0.3, "理解した内容を別条件へ転用する練習を作る"),
}


def _signal(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")
    return result


class CuriosityMemoryStore:
    """Append-only event log for exploration plans and observations."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def append(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict) or len(event) > 40:
            raise ValueError("event must be a bounded object")
        encoded = json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 32768:
            raise ValueError("event exceeds 32 KiB")
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with self._lock, lock_path.open("a", encoding="ascii") as lock_stream:
            if fcntl is not None:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            try:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(encoded + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def list_recent(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if not self.path.is_file():
            return []
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with self._lock, lock_path.open("a", encoding="ascii") as lock_stream:
            if fcntl is not None:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_SH)
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
        rows = []
        for index, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt curiosity event at line {index}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"invalid curiosity event at line {index}")  # noqa: TRY004 -- preserve established ValueError validation API.
            rows.append(row)
        return rows[-limit:][::-1]


class CuriosityController:
    """Select relevant information-gathering actions under a bounded exploration budget.

    This is a runtime policy prototype, not a trained neural curiosity module.
    Only explicitly validated observations update action values.
    """

    _RELEVANCE: ClassVar[dict[str, re.Pattern[str]]] = {
        "identify_unknowns": re.compile(r"未知|不明|分から|わから|不足|未確定|unknown|uncertain", re.IGNORECASE),
        "retrieve_related_memory": re.compile(r"過去|以前|類似|記憶|既知|経験|再利用|similar|history", re.IGNORECASE),
        "decompose_problem": re.compile(r"複合|複数|分解|手順|構造|条件|complex|multiple", re.IGNORECASE),
        "seek_counterexample": re.compile(r"仮説|主張|証明|成立|反例|矛盾|常に|必ず|hypothesis|claim", re.IGNORECASE),
        "design_discriminating_test": re.compile(r"実験|検証|比較|区別|確かめ|テスト|test|compare", re.IGNORECASE),
        "compare_alternatives": re.compile(r"候補|代替|選択|比較|方式|案|alternative|compare", re.IGNORECASE),
        "inspect_failure": re.compile(r"失敗|エラー|誤差|間違|不具合|failure|error|bug", re.IGNORECASE),
        "run_safe_calculator": re.compile(r"\d+\s*[+\-*/%]\s*\d+", re.IGNORECASE),
        "request_missing_information": re.compile(r"不足|不明|分から|わから|条件|前提|missing|unknown", re.IGNORECASE),
        "self_quiz": re.compile(r"理解|学習|覚え|知識|能力|練習|弱点|learn|practice|knowledge|understand", re.IGNORECASE),
        "generate_transfer_exercise": re.compile(r"応用|転用|別条件|練習|学習|一般化|transfer|practice|generalize", re.IGNORECASE),
    }

    def __init__(
        self,
        *,
        state_path: str | Path | None = None,
        event_path: str | Path | None = None,
        learning_rate: float = 0.18,
    ):
        if isinstance(learning_rate, bool) or not math.isfinite(float(learning_rate)) or not 0.001 <= learning_rate <= 1:
            raise ValueError("learning_rate must be within [0.001, 1]")
        self.state_path = Path(state_path) if state_path else None
        self.events = CuriosityMemoryStore(event_path) if event_path else None
        self.learning_rate = float(learning_rate)
        self._values: dict[str, float] = {}
        self._pending: dict[str, dict[str, Any]] = {}
        self._recent: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("invalid curiosity state")
        for action, value in state.get("values", {}).items():
            if action not in ACTIONS or not math.isfinite(float(value)) or not -1 <= float(value) <= 1:
                raise ValueError("invalid curiosity action value")
            self._values[action] = float(value)
        pending = state.get("pending", {})
        if not isinstance(pending, dict) or len(pending) > 200:
            raise ValueError("invalid pending curiosity actions")
        now = time.time()
        self._pending = {
            key: value for key, value in pending.items()
            if isinstance(value, dict)
            and isinstance(value.get("created_at"), (int, float))
            and now - float(value["created_at"]) <= 86400
        }
        if len(self._pending) > 180:
            self._pending = dict(sorted(
                self._pending.items(),
                key=lambda item: float(item[1]["created_at"]),
                reverse=True,
            )[:180])
        recent = state.get("recent", [])
        if not isinstance(recent, list):
            raise ValueError("invalid curiosity recent history")  # noqa: TRY004 -- preserve established ValueError validation API.
        self._recent = recent[-100:]

    @contextmanager
    def _state_transaction(self):
        with self._lock:
            if self.state_path is None:
                yield
                return
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")
            with lock_path.open("a", encoding="ascii") as lock_stream:
                if fcntl is not None:
                    fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
                try:
                    self._load()
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    def _save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": 1,
            "values": self._values,
            "pending": self._pending,
            "recent": self._recent[-100:],
        }
        temp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, self.state_path)

    def action_value(self, action: str) -> float:
        if action not in ACTIONS:
            raise KeyError(action)
        with self._lock:
            return self._values.get(action, 0.0)

    def plan(
        self,
        problem: str,
        *,
        uncertainty: float = 0.5,
        novelty: float = 0.5,
        relevance: float = 0.75,
        learning_potential: float = 0.7,
        budget: int = 3,
        memory_matches: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(problem, str) or not problem.strip() or len(problem) > 8192:
            raise ValueError("problem must be non-empty and at most 8192 characters")
        uncertainty_value = _signal("uncertainty", uncertainty)
        novelty_value = _signal("novelty", novelty)
        relevance_value = _signal("relevance", relevance)
        learning_value = _signal("learning_potential", learning_potential)
        if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 5:
            raise ValueError("budget must be between 1 and 5")
        if memory_matches is not None and (not isinstance(memory_matches, list) or len(memory_matches) > 50):
            raise ValueError("memory_matches must be a list of at most 50 records")

        text = problem.strip()
        candidates = []
        with self._state_transaction():
            for action in ACTIONS:
                pattern_match = bool(self._RELEVANCE[action].search(text))
                if action == "identify_unknowns":
                    action_relevance = max(0.35, relevance_value, uncertainty_value)
                elif action == "retrieve_related_memory":
                    action_relevance = max(0.2, relevance_value * (0.5 + 0.5 * novelty_value))
                elif action == "request_missing_information":
                    action_relevance = max(0.15, uncertainty_value * (0.6 if pattern_match else 0.25))
                elif action == "decompose_problem" and pattern_match:
                    action_relevance = max(0.95, relevance_value)
                else:
                    action_relevance = relevance_value * (1.0 if pattern_match else 0.28)
                info_gain, cost, _description = _ACTION_INFO[action]
                prior_value = self._values.get(action, 0.0)
                problem_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                recent_failures = sum(
                    1 for row in self._recent[-30:]
                    if row.get("action") == action and row.get("validated") is True
                    and row.get("problem_sha256") == problem_hash
                    and row.get("reward", 0.0) < 0
                )
                repeat_penalty = min(0.75, recent_failures * 0.55)
                score = (
                    0.27 * novelty_value
                    + 0.24 * uncertainty_value
                    + 0.19 * action_relevance
                    + 0.18 * info_gain
                    + 0.12 * learning_value
                    + 0.10 * prior_value
                    - 0.18 * cost
                    - repeat_penalty
                ) * (0.20 + 0.80 * relevance_value)
                candidates.append({
                    "action": action,
                    "score": round(max(0.0, min(1.0, score)), 6),
                    "relevance": round(action_relevance, 6),
                    "expected_information_gain": info_gain,
                    "estimated_cost": cost,
                    "learned_value": round(prior_value, 6),
                    "repeat_penalty": round(repeat_penalty, 6),
                    "matched_problem_pattern": pattern_match,
                    "description": _ACTION_INFO[action][2],
                })
            candidates.sort(key=lambda row: (row["score"], row["relevance"], row["action"]), reverse=True)
            selected = []
            for row in candidates:
                if row["score"] < 0.08 or len(selected) >= budget:
                    continue
                action_id = "cur-" + uuid.uuid4().hex[:16]
                item = {**row, "id": action_id}
                selected.append(item)
                self._pending[action_id] = {
                    "action": row["action"],
                    "problem_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "created_at": time.time(),
                    "relevance": row["relevance"],
                }
            plan = {
                "plan_id": "plan-" + uuid.uuid4().hex[:12],
                "problem": text,
                "budget": budget,
                "selected_actions": selected,
                "candidate_count": len(candidates),
                "signals": {
                    "uncertainty": uncertainty_value,
                    "novelty": novelty_value,
                    "relevance": relevance_value,
                    "learning_potential": learning_value,
                },
                "memory_match_count": len(memory_matches or []),
                "policy": "information_gain_x_relevance_x_learning_progress_minus_cost_and_repeat_penalty",
                "autonomous_model_generation": False,
            }
            self._recent.append({
                "event": "plan",
                "plan_id": plan["plan_id"],
                "problem_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "selected": [row["action"] for row in selected],
                "timestamp": time.time(),
            })
            self._recent = self._recent[-100:]
            self._save()
        if self.events:
            self.events.append({"event": "plan", **plan, "timestamp": time.time()})
        return plan

    def observe(
        self,
        action_id: str,
        *,
        outcome: str,
        validated: bool,
        information_gain: float,
        capability_gain: float,
        cost: float = 0.3,
    ) -> dict[str, Any]:
        if not isinstance(action_id, str) or not action_id or len(action_id) > 80:
            raise ValueError("action_id is required")
        if not isinstance(outcome, str) or not outcome.strip() or len(outcome) > 4096:
            raise ValueError("outcome must be non-empty and at most 4096 characters")
        if not isinstance(validated, bool):
            raise TypeError("validated must be boolean")
        info = _signal("information_gain", information_gain)
        capability = _signal("capability_gain", capability_gain)
        cost_value = _signal("cost", cost)
        with self._state_transaction():
            pending = self._pending.pop(action_id, None)
            if pending is None:
                raise ValueError("unknown, expired or already observed curiosity action")
            action = pending["action"]
            reward = max(-1.0, min(1.0,
                0.55 * info + 0.35 * capability - 0.25 * cost_value
            ))
            old = self._values.get(action, 0.0)
            learned = bool(validated)
            if learned:
                self._values[action] = max(-1.0, min(1.0, old + self.learning_rate * (reward - old)))
            event = {
                "event": "observation",
                "action_id": action_id,
                "action": action,
                "problem_sha256": pending["problem_sha256"],
                "outcome": outcome.strip(),
                "validated": validated,
                "information_gain": info,
                "capability_gain": capability,
                "cost": cost_value,
                "reward": round(reward, 6),
                "learned": learned,
                "previous_value": old,
                "action_value": self._values.get(action, old),
                "timestamp": time.time(),
            }
            self._recent.append(event)
            self._recent = self._recent[-100:]
            self._save()
        if self.events:
            self.events.append(event)
        return {
            "learned": learned,
            "reason": "validated_observation" if learned else "unvalidated_observation_not_used_for_learning",
            "reward": round(reward, 6),
            "previous_value": old,
            "action_value": self.action_value(action),
            "action": action,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "action_values": dict(self._values),
                "pending_actions": len(self._pending),
                "recent_events": len(self._recent),
                "available_actions": list(ACTIONS),
            }


def execute_local_action(
    action: str,
    problem: str,
    *,
    specialist_store: Any | None = None,
) -> dict[str, Any]:
    """Execute one bounded local exploration adapter; never invokes shell/network."""
    if action not in ACTIONS:
        raise ValueError("unsupported curiosity action")
    if not isinstance(problem, str) or not problem.strip() or len(problem) > 8192:
        raise ValueError("problem must be non-empty and at most 8192 characters")

    text = problem.strip()
    if action == "retrieve_related_memory":
        if specialist_store is None:
            return {"status": "skipped", "reason": "specialist_memory_store_unavailable",
                    "validated_operation": False}
        rows = specialist_store.retrieve(text, top_k=5)
        useful = [row for row in rows if row.get("raw_text_exact") is True
                  and row.get("similarity", 0.0) >= 0.70]
        return {
            "status": "completed",
            "matches": useful[:5],
            "match_count": len(useful),
            "validated_operation": bool(useful),
            "information_gain": min(1.0, 0.2 * len(useful)),
            "capability_gain": 0.15 if useful else 0.0,
        }

    if action == "decompose_problem":
        from src.problem_solving import _specialist_analysis, assess_problem
        assessment = assess_problem(text)
        result = _specialist_analysis("decomposition", text, assessment)
        return {"status": "completed", "analysis": result, "validated_operation": False}

    if action == "run_safe_calculator":
        from src.problem_solving import CalculatorCharacterReader
        try:
            result = CalculatorCharacterReader().execute(text)
        except ValueError as exc:
            return {"status": "skipped", "reason": str(exc), "validated_operation": False}
        return {
            "status": "completed",
            "calculator_input": result["calculator_input"],
            "result": result["result"],
            "trace": result["trace"],
            "validated_operation": True,
            "information_gain": 0.8,
            "capability_gain": 0.5,
        }

    if action == "identify_unknowns":
        markers = re.findall(r"未知|不明|分から|わから|不足|未確定|条件|前提|unknown|uncertain", text, re.IGNORECASE)
        return {
            "status": "proposal",
            "detected_markers": list(dict.fromkeys(markers)),
            "questions": [
                "結論を左右する前提のうち、まだ確認できていないものは何か",
                "成立範囲・境界条件・例外条件は定義されているか",
                "現時点で事実として確認できたことと仮定を分離できているか",
            ],
            "validated_operation": False,
        }

    if action == "seek_counterexample":
        return {
            "status": "proposal",
            "counterexample_probes": [
                "前提のうち1つだけを反転させた場合",
                "境界値・最小値・最大値を与えた場合",
                "例外条件や反対のケースが存在する場合",
                "同じ結論に至らない別の入力を与えた場合",
            ],
            "note": "候補の提示であり、反例を発見・証明したという意味ではない",
            "validated_operation": False,
        }

    if action == "design_discriminating_test":
        return {
            "status": "proposal",
            "test_design": {
                "hypotheses": ["仮説A", "仮説B"],
                "control": "両仮説で共通の条件を固定する",
                "variable": "結論の差が出る変数を1つだけ変更する",
                "measurement": "事前に定義した評価値を測定する",
                "decision": "どちらの仮説が予測結果に一致したか比較する",
            },
            "validated_operation": False,
        }

    if action == "compare_alternatives":
        return {
            "status": "proposal",
            "comparison_axes": [
                "前提条件", "予測結果", "必要資源", "失敗条件",
                "検証可能性", "既存記憶との整合性",
            ],
            "validated_operation": False,
        }

    if action == "inspect_failure":
        markers = re.findall(r"失敗|エラー|誤差|間違|不具合|failure|error|bug", text, re.IGNORECASE)
        return {
            "status": "proposal",
            "failure_markers": list(dict.fromkeys(markers)),
            "investigation_order": [
                "入力と期待値の差分",
                "直近に変更した前提・状態",
                "再現条件と発生頻度",
                "原因仮説ごとの反証",
            ],
            "validated_operation": False,
        }

    if action == "self_quiz":
        return {
            "status": "learning_probe",
            "questions": [
                "この問題の中心概念を、元の文章を見ずに説明できるか",
                "結論を支える前提をすべて列挙できるか",
                "条件を1つ変えた場合に結果がどう変わるか予測できるか",
                "自分の説明に反例や未検証の仮定が残っていないか",
            ],
            "validated_operation": False,
        }

    if action == "generate_transfer_exercise":
        return {
            "status": "learning_exercise",
            "exercise": {
                "task": "問題の構造を保ったまま、条件・数値・制約のいずれか1つを変更して解き直す",
                "transfer_check": "元の解法が使える条件と、変更が必要になる条件を説明する",
                "answer_key_required": True,
            },
            "validated_operation": False,
        }

    return {
        "status": "proposal",
        "missing_information_questions": [
            "判断に必要だが未提示の条件は何か",
            "どの情報が得られれば結論が変わるか",
            "不足情報を安全に取得できる方法は何か",
        ],
        "validated_operation": False,
    }
