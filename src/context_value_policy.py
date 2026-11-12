"""Private paired-outcome policy for long-horizon context-use experiments."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from src.foundations.learning.memory import quantize_feedback_level


class ContextValuePolicy:
    """Learn measured context utility and permit controlled exploration.

    This is a controller/API scaffold. TinyCharGRU does not autonomously invoke it;
    a future action policy must make the decision and supply matched comparisons.
    """

    def __init__(
        self,
        private_root: str | Path,
        *,
        exploration_interval: int = 5,
        high_difficulty_threshold: float = 0.7,
    ):
        if isinstance(exploration_interval, bool) or not isinstance(exploration_interval, int) or exploration_interval < 1:
            raise ValueError("exploration_interval must be a positive integer")
        if not math.isfinite(high_difficulty_threshold) or not 0.0 <= high_difficulty_threshold <= 1.0:
            raise ValueError("high_difficulty_threshold must be in [0, 1]")
        self.root = Path(private_root)
        self.path = self.root / "context_value_policy.json"
        self.exploration_interval = exploration_interval
        self.high_difficulty_threshold = float(high_difficulty_threshold)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"version": 1, "decision_count": 0, "task_families": {}}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("task_families"), dict):
            raise ValueError("invalid context value policy file")  # noqa: TRY004 -- preserve established ValueError validation API.
        if data.get("version") != 1:
            raise ValueError("unsupported context value policy version")
        return data

    def _save(self, data: dict[str, Any]) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)
        try:
            self.root.chmod(0o700)
            self.path.chmod(0o600)
        except OSError:
            pass

    @staticmethod
    def _score(value: float, label: str) -> float:
        result = float(value)
        if not math.isfinite(result) or not -1.0 <= result <= 1.0:
            raise ValueError(f"{label} must be finite and normalized to [-1, 1]")
        return result

    def observe_comparison(
        self,
        task_family: str,
        *,
        score_without_context: float,
        score_with_context: float,
        difficulty: float = 0.0,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(task_family, str) or not task_family.strip():
            raise ValueError("task_family must be non-empty")
        without = self._score(score_without_context, "score_without_context")
        with_context = self._score(score_with_context, "score_with_context")
        if not math.isfinite(difficulty) or not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        data = self._load()
        key = task_family.strip()
        stats = data["task_families"].setdefault(key, {
            "trials": 0,
            "sum_without_context": 0.0,
            "sum_with_context": 0.0,
            "sum_context_benefit": 0.0,
            "sum_difficulty": 0.0,
            "last_timestamp": 0.0,
        })
        benefit = with_context - without
        stats["trials"] += 1
        stats["sum_without_context"] += without
        stats["sum_with_context"] += with_context
        stats["sum_context_benefit"] += benefit
        stats["sum_difficulty"] += float(difficulty)
        stats["last_timestamp"] = float(time.time() if timestamp is None else timestamp)
        self._save(data)
        return {
            "task_family": key,
            "trials": int(stats["trials"]),
            "benefit_level": quantize_feedback_level(max(-1.0, min(1.0, benefit))),
        }

    def decide(
        self,
        task_family: str,
        *,
        immediate_penalty: float,
        expected_reuse_value: float = 0.0,
        difficulty: float = 0.0,
        allow_high_difficulty_exploration: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(task_family, str) or not task_family.strip():
            raise ValueError("task_family must be non-empty")
        penalty = float(immediate_penalty)
        reuse = float(expected_reuse_value)
        if not math.isfinite(penalty) or penalty < 0.0:
            raise ValueError("immediate_penalty must be finite and non-negative")
        if not math.isfinite(reuse) or not -1.0 <= reuse <= 1.0:
            raise ValueError("expected_reuse_value must be in [-1, 1]")
        if not math.isfinite(difficulty) or not 0.0 <= difficulty <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        data = self._load()
        data["decision_count"] = int(data.get("decision_count", 0)) + 1
        stats = data["task_families"].get(
            task_family.strip(), {"trials": 0, "sum_context_benefit": 0.0}
        )
        trials = int(stats.get("trials", 0))
        estimated_benefit = float(stats.get("sum_context_benefit", 0.0)) / trials if trials else 0.0
        long_horizon_utility = estimated_benefit + reuse - penalty
        exploratory = (
            bool(allow_high_difficulty_exploration)
            and float(difficulty) >= self.high_difficulty_threshold
            and data["decision_count"] % self.exploration_interval == 0
        )
        use_context = long_horizon_utility > 0.0 or exploratory
        data["last_decision"] = {
            "task_family": task_family.strip(),
            "use_context": use_context,
            "long_horizon_utility": long_horizon_utility,
            "estimated_benefit": estimated_benefit,
            "reuse_value": reuse,
            "immediate_penalty": penalty,
            "difficulty": float(difficulty),
            "exploratory": exploratory,
            "timestamp": time.time(),
        }
        self._save(data)
        return {
            "use_context": use_context,
            "feedback_level": quantize_feedback_level(max(-1.0, min(1.0, long_horizon_utility))),
            "mode": "high_difficulty_exploration" if exploratory else (
                "estimated_long_horizon_value" if use_context else "immediate_cost_exceeds_estimate"
            ),
            "observed_trials": trials,
        }


    def select_context(
        self,
        region: Any,
        task_family: str,
        current_prompt: str,
        *,
        immediate_penalty: float,
        expected_reuse_value: float = 0.0,
        difficulty: float = 0.0,
        allow_high_difficulty_exploration: bool = False,
        current_record_id: str | None = None,
        max_context_records: int = 2,
    ) -> dict[str, Any]:
        """Decide whether to compose retrieved raw context into a task prompt.

        The returned prompt is a protocol for a future task executor. It does
        not imply that TinyCharGRU has been trained to interpret these delimiters.
        Context retrieval charges its access penalty through ContextMemoryRegion.read.
        """
        if not isinstance(current_prompt, str) or not current_prompt.strip():
            raise ValueError("current_prompt must be a non-empty string")
        if isinstance(max_context_records, bool) or not isinstance(max_context_records, int) or max_context_records < 0:
            raise ValueError("max_context_records must be a non-negative integer")
        decision = self.decide(
            task_family,
            immediate_penalty=immediate_penalty,
            expected_reuse_value=expected_reuse_value,
            difficulty=difficulty,
            allow_high_difficulty_exploration=allow_high_difficulty_exploration,
        )
        contexts = []
        if decision["use_context"] and max_context_records:
            excluded = {current_record_id} if current_record_id else set()
            contexts = region.retrieve_recent(
                task_family=task_family,
                exclude_ids=excluded,
                limit=max_context_records,
                query=current_prompt,
            )
        if contexts:
            from src.context_compression import query_aware_trim
            compressed_contexts = []
            for item in contexts:
                compressed, compression_stats = query_aware_trim(
                    item["raw_text"], current_prompt, keep_ratio=0.72
                )
                compressed_contexts.append({"id": item["id"], "text": compressed,
                                            "compression": compression_stats})
            context_text = "\n".join(
                f"[{index}] {item['text']}" for index, item in enumerate(compressed_contexts, start=1)
            )
            composed_prompt = (
                "関連コンテキスト:\n" + context_text
                + "\n現在の依頼:\n" + current_prompt
            )
        else:
            composed_prompt = current_prompt
        realized_cost = sum(float(item["access_penalty"]) for item in contexts)
        charged_total = (
            region.accrue_external_access_penalty(current_record_id, realized_cost)
            if current_record_id is not None and realized_cost > 0.0 else None
        )
        return {
            **decision,
            "context_selected_count": len(contexts),
            "context_record_ids": [item["id"] for item in contexts],
            "realized_access_penalty": realized_cost,
            "current_record_cumulative_penalty": charged_total,
            "composed_prompt": composed_prompt,
        }


    def public_summary(self) -> dict[str, Any]:
        data = self._load()
        last = data.get("last_decision")
        return {
            "decision_count": int(data.get("decision_count", 0)),
            "task_families": {
                name: {"trials": int(stats.get("trials", 0))}
                for name, stats in data["task_families"].items()
            },
            "last_action": last.get("use_context") if isinstance(last, dict) else None,
        }
