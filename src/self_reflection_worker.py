"""Continuous, ground-truth-verified correction loop for the numeric seed set."""
from __future__ import annotations

import inspect
import json
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

from src.foundations.evaluation.model_evaluator import evaluate_model_outcome
from src.foundations.learning.evidence_weighting import (
    SourceReliabilityLedger,
    estimate_fast_evidence_weights,
    evidence_rows_for_training_sample,
)
from src.reward import answer_error_key, progress_between_answers


class SelfReflectionWorker:
    def __init__(self, infer: Callable[[str], str], learner, tasks: list[dict], *,
                 max_updates_per_task: int = 3, pause_seconds: float = 0.05,
                 status_path: str | Path | None = None,
                 infer_batch: Callable[[list[str]], list[str]] | None = None,
                 max_batch_size: int = 128, reward_ledger=None,
                 max_execution_retries: int = 2, cost_per_compute_second: float = 1.0,
                 enable_meta_weighting: bool = False,
                 source_reliability_ledger: SourceReliabilityLedger | None = None):
        if not tasks:
            raise ValueError("self-reflection task pool must not be empty")
        if not 1 <= max_updates_per_task <= 20:
            raise ValueError("max_updates_per_task must be between 1 and 20")
        self.infer, self.learner, self.tasks = infer, learner, tasks
        self.infer_batch = infer_batch
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or not 1 <= max_batch_size <= 128:
            raise ValueError("max_batch_size must be between 1 and 128")
        self.max_batch_size = max_batch_size
        if isinstance(max_execution_retries, bool) or not isinstance(max_execution_retries, int) or not 0 <= max_execution_retries <= 10:
            raise ValueError("max_execution_retries must be between 0 and 10")
        if isinstance(cost_per_compute_second, bool) or not math.isfinite(float(cost_per_compute_second)) or cost_per_compute_second < 0:
            raise ValueError("cost_per_compute_second must be finite and non-negative")
        if not isinstance(enable_meta_weighting, bool):
            raise ValueError("enable_meta_weighting must be a boolean")
        self.enable_meta_weighting = enable_meta_weighting
        if source_reliability_ledger is not None and not isinstance(
            source_reliability_ledger, SourceReliabilityLedger
        ):
            raise TypeError("source_reliability_ledger must be a SourceReliabilityLedger")
        self.source_reliability_ledger = source_reliability_ledger
        self.reward_ledger = reward_ledger
        self.max_execution_retries = max_execution_retries
        self.cost_per_compute_second = float(cost_per_compute_second)
        self.max_updates_per_task = max_updates_per_task
        self.pause_seconds = max(0.0, float(pause_seconds))
        self.status_path = Path(status_path) if status_path else None
        self.stop_event = threading.Event()
        self.lock = threading.RLock()
        self.stats = {
            "cycles": 0, "tasks": 0, "correct": 0, "incorrect": 0,
            "updates": 0, "unrepresentable": 0, "last_task": None,
            "last_result": None, "running": False, "started_at": None, "updated_at": None,
            "batch_size": 1, "last_batch_error": None,
            "recent_window": [], "recent_accuracy": 0.0, "recent_window_size": 0,
            "reward_drive": 1.0, "reward_objective": "maximize_verified_motivation_score",
        }
        if self.reward_ledger is not None:
            self.stats["learning_economy"] = self.reward_ledger.snapshot()
            self.stats["reward_drive"] = self.stats["learning_economy"]["reward_drive"]

    def _publish(self):
        if self.status_path is None:
            return
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.status_path.with_suffix(self.status_path.suffix + ".tmp")
        temp.write_text(json.dumps(self.stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.status_path)

    def run_task(self, index: int, *, initial_answer: str | None = None,
                 initial_compute_cost: float = 0.0) -> dict:
        task = self.tasks[index]
        prompt, expected = task["prompt"].strip(), task["completion"].strip()
        if not prompt or not expected:
            raise ValueError(f"invalid self-reflection task at index {index}")
        pending_cost = float(initial_compute_cost)
        if not math.isfinite(pending_cost) or pending_cost < 0:
            raise ValueError("initial_compute_cost must be finite and non-negative")
        attempts, updates, execution_failures = [], 0, 0
        repeated_wrong_count = 0
        seen_wrong_answers: dict[str, int] = {}
        previous_prediction: str | None = None
        last_progress_delta = 0.0
        total_task_cost = 0.0
        task_recorded = False

        def record_outcome(outcome: str, amount: float, cost: float = 0.0):
            nonlocal total_task_cost
            total_task_cost += cost
            if self.reward_ledger is not None and (amount != 0.0 or cost > 0.0):
                self.reward_ledger.record(outcome, amount, cost=cost)

        def record_task_outcome(outcome: str, amount: float, *, correct: bool):
            nonlocal task_recorded
            if self.reward_ledger is not None and not task_recorded:
                self.reward_ledger.record_task(
                    outcome, amount, cost=total_task_cost, correct=correct,
                    progress_delta=last_progress_delta, same_error_count=repeated_wrong_count,
                )
            task_recorded = True

        def infer_with_retry() -> str:
            nonlocal execution_failures, pending_cost
            for retry in range(self.max_execution_retries + 1):
                started = time.perf_counter()
                try:
                    answer_value = str(self.infer(prompt)).strip()
                    pending_cost += (time.perf_counter() - started) * self.cost_per_compute_second
                    return answer_value
                except Exception as exc:
                    execution_failures += 1
                    elapsed_cost = (time.perf_counter() - started) * self.cost_per_compute_second
                    terminal = retry >= self.max_execution_retries
                    record_outcome("execution_error", -1.0 if terminal else 0.0,
                                   cost=pending_cost + elapsed_cost)
                    pending_cost = 0.0
                    attempts.append({
                        "answer": None, "correct": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "execution_failure": True,
                    })
                    if retry >= self.max_execution_retries:
                        raise
            raise RuntimeError("unreachable inference retry state")

        try:
            answer = str(initial_answer).strip() if initial_answer is not None else infer_with_retry()
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            record_task_outcome("execution_failed", -1.0, correct=False)
            return {
                "index": index, "prompt": prompt, "expected": expected,
                "answer": None, "correct": False, "updates": updates,
                "execution_failures": execution_failures, "attempts": attempts,
                "status": "execution_failed", "error": f"{type(exc).__name__}: {exc}",
            }

        attempts.append({"answer": answer, "correct": answer == expected})
        last_progress_delta = max(
            -1.0, min(1.0, last_progress_delta + progress_between_answers(
                previous_prediction, answer, expected
            ))
        )
        previous_prediction = answer
        if answer == expected:
            record_outcome("exact_answer", 1.0, cost=pending_cost)
            pending_cost = 0.0
        else:
            record_outcome("intermediate_wrong_attempt", 0.0, cost=pending_cost)
            pending_cost = 0.0
            error_key = answer_error_key(answer)
            repeated_wrong_count = seen_wrong_answers.get(error_key, 0)
            seen_wrong_answers[error_key] = repeated_wrong_count + 1

        while answer != expected and updates < self.max_updates_per_task:
            update_started = time.perf_counter()
            try:
                weight = self.reward_ledger.learning_weight() if self.reward_ledger is not None else 1.0
                supports_meta_weighting = (
                    self.enable_meta_weighting and self._supports_verified_meta_examples()
                )
                replay_task_rows = self._replay_task_rows(
                    index, reserve_meta=supports_meta_weighting
                )
                replay_examples = [
                    {"prompt": row["prompt"], "completion": row["completion"]}
                    for row in replay_task_rows
                ]
                learn_kwargs = {
                    "learning_weight": weight,
                    "replay_examples": replay_examples,
                }
                evidence_weighting = self._evidence_weights(
                    [task, *replay_task_rows]
                )
                if evidence_weighting is not None and self._supports_evidence_weights():
                    learn_kwargs["evidence_weights"] = evidence_weighting["weights"]
                elif supports_meta_weighting:
                    learn_kwargs["verified_meta_examples"] = self._meta_examples(
                        index, replay_examples
                    )
                self.learner.learn(prompt, expected, **learn_kwargs)
                pending_cost += (time.perf_counter() - update_started) * self.cost_per_compute_second
            except ValueError as exc:
                pending_cost += (time.perf_counter() - update_started) * self.cost_per_compute_second
                if "vocabulary" in str(exc):
                    record_outcome("unrepresentable_target", 0.0, cost=pending_cost)
                    pending_cost = 0.0
                    record_task_outcome("unrepresentable_target", 0.0, correct=False)
                    return {
                        "index": index, "prompt": prompt, "expected": expected,
                        "answer": answer, "correct": False, "updates": updates,
                        "execution_failures": execution_failures, "attempts": attempts,
                        "status": "unrepresentable_target",
                    }
                record_outcome("learning_update_error", -1.0, cost=pending_cost)
                pending_cost = 0.0
                record_task_outcome("learning_update_failed", -1.0, correct=False)
                return {
                    "index": index, "prompt": prompt, "expected": expected,
                    "answer": answer, "correct": False, "updates": updates,
                    "execution_failures": execution_failures, "attempts": attempts,
                    "status": "learning_update_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                pending_cost += (time.perf_counter() - update_started) * self.cost_per_compute_second
                record_outcome("learning_update_error", -1.0, cost=pending_cost)
                pending_cost = 0.0
                record_task_outcome("learning_update_failed", -1.0, correct=False)
                return {
                    "index": index, "prompt": prompt, "expected": expected,
                    "answer": answer, "correct": False, "updates": updates,
                    "execution_failures": execution_failures, "attempts": attempts,
                    "status": "learning_update_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }

            updates += 1
            try:
                answer = infer_with_retry()
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                record_task_outcome("execution_failed", -1.0, correct=False)
                return {
                    "index": index, "prompt": prompt, "expected": expected,
                    "answer": None, "correct": False, "updates": updates,
                    "execution_failures": execution_failures, "attempts": attempts,
                    "status": "execution_failed", "error": f"{type(exc).__name__}: {exc}",
                }
            attempts.append({"answer": answer, "correct": answer == expected})
            last_progress_delta = max(
                -1.0, min(1.0, last_progress_delta + progress_between_answers(
                    previous_prediction, answer, expected
                ))
            )
            if answer != expected:
                error_key = answer_error_key(answer)
                repeated_wrong_count = seen_wrong_answers.get(error_key, 0)
                seen_wrong_answers[error_key] = repeated_wrong_count + 1
            else:
                repeated_wrong_count = 0
            previous_prediction = answer
            if answer == expected:
                record_outcome("exact_answer", 1.0, cost=pending_cost)
                pending_cost = 0.0
                repeated_wrong_count = 0
            else:
                if updates >= self.max_updates_per_task:
                    reward_level = evaluate_model_outcome(
                        answer, expected, repeated_wrong_count=repeated_wrong_count
                    )["reward_level"]
                    record_outcome("terminal_wrong_answer", reward_level, cost=pending_cost)
                    pending_cost = 0.0
                else:
                    record_outcome("intermediate_wrong_attempt", 0.0, cost=pending_cost)
                    pending_cost = 0.0

        if answer == expected:
            record_task_outcome("verified", 1.0, correct=True)
        else:
            terminal_reward = evaluate_model_outcome(
                answer, expected, repeated_wrong_count=repeated_wrong_count
            )["reward_level"]
            record_task_outcome("retry_limit", terminal_reward, correct=False)

        result = {
            "index": index, "prompt": prompt, "expected": expected,
            "answer": answer, "correct": answer == expected, "updates": updates,
            "execution_failures": execution_failures, "attempts": attempts,
            "status": "verified" if answer == expected else "retry_limit",
        }
        if self.reward_ledger is not None:
            result["learning_economy"] = self.reward_ledger.snapshot()
        return result

    def _supports_evidence_weights(self) -> bool:
        try:
            parameters = inspect.signature(self.learner.learn).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.name == "evidence_weights"
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    @staticmethod
    def _task_evidence(task: dict) -> list[dict]:
        return evidence_rows_for_training_sample(task)

    def _evidence_weights(self, training_tasks: list[dict]) -> dict | None:
        if self.source_reliability_ledger is None:
            return None
        samples = [
            {"evidence": self._task_evidence(row)}
            for row in training_tasks
        ]
        if not any(sample["evidence"] for sample in samples):
            return None
        return estimate_fast_evidence_weights(samples, self.source_reliability_ledger)

    def _supports_verified_meta_examples(self) -> bool:
        try:
            parameters = inspect.signature(self.learner.learn).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.name == "verified_meta_examples"
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    def _replay_task_rows(
        self,
        current_index: int,
        limit: int = 8,
        *,
        reserve_meta: bool = False,
    ) -> list[dict]:
        """Select a deterministic spread of task rows while preserving provenance."""
        if len(self.tasks) <= 1 or limit <= 0:
            return []
        candidates = [index for index in range(len(self.tasks)) if index != current_index]
        reserved = 1 if reserve_meta else 0
        count = min(limit, max(0, len(candidates) - reserved))
        selected = []
        for offset in range(count):
            candidate_position = ((offset + 1) * len(candidates)) // (count + 1)
            index = candidates[min(candidate_position, len(candidates) - 1)]
            selected.append(self.tasks[index])
        return selected

    def _replay_examples(
        self,
        current_index: int,
        limit: int = 8,
        *,
        reserve_meta: bool = False,
    ) -> list[dict[str, str]]:
        return [
            {"prompt": row["prompt"], "completion": row["completion"]}
            for row in self._replay_task_rows(
                current_index, limit, reserve_meta=reserve_meta
            )
        ]

    def _meta_examples(
        self,
        current_index: int,
        replay_examples: list[dict[str, str]],
        limit: int = 4,
    ) -> list[dict[str, str]]:
        """Select disjoint verified task examples as the meta-update proxy batch."""
        if limit <= 0 or len(self.tasks) <= 1:
            return []
        used = {
            (str(row.get("prompt", "")).strip(), str(row.get("completion", "")).strip())
            for row in replay_examples
        }
        current = self.tasks[current_index]
        used.add((str(current["prompt"]).strip(), str(current["completion"]).strip()))
        candidates = [
            row for index, row in enumerate(self.tasks)
            if index != current_index
            and (str(row["prompt"]).strip(), str(row["completion"]).strip()) not in used
        ]
        count = min(limit, len(candidates))
        selected = []
        for offset in range(count):
            candidate_position = ((offset + 1) * len(candidates)) // (count + 1)
            row = candidates[min(candidate_position, len(candidates) - 1)]
            selected.append({
                "prompt": row["prompt"],
                "completion": row["completion"],
            })
        return selected

    def _record_result(self, index: int, result: dict) -> None:
        self.stats["tasks"] += 1
        self.stats["updates"] += result["updates"]
        if result["status"] == "unrepresentable_target":
            self.stats["unrepresentable"] += 1
        elif result["correct"]:
            self.stats["correct"] += 1
        else:
            self.stats["incorrect"] += 1
        self.stats["last_task"] = index
        self.stats["last_result"] = result
        recent = self.stats["recent_window"]
        recent.append(bool(result["correct"]))
        if len(recent) > 100:
            del recent[:-100]
        self.stats["recent_window_size"] = len(recent)
        self.stats["recent_accuracy"] = sum(recent) / max(1, len(recent))
        if self.reward_ledger is not None:
            economy = self.reward_ledger.snapshot()
            self.stats["learning_economy"] = economy
            self.stats["reward_drive"] = economy["reward_drive"]
        self.stats["updated_at"] = time.time()
        self._publish()

    def run_forever(self):
        self.stats.update(running=True, started_at=time.time())
        self._publish()
        while not self.stop_event.is_set():
            if self.infer_batch is not None:
                prompts = [str(task["prompt"]).strip() for task in self.tasks]
                with self.lock:
                    try:
                        initial_answers: list[str] = []
                        batch_costs: list[float] = []
                        total_batch_cost = 0.0
                        for offset in range(0, len(prompts), self.max_batch_size):
                            chunk = prompts[offset:offset + self.max_batch_size]
                            started = time.perf_counter()
                            try:
                                chunk_answers = self.infer_batch(chunk)
                            finally:
                                elapsed_cost = (time.perf_counter() - started) * self.cost_per_compute_second
                                total_batch_cost += elapsed_cost
                            if (not isinstance(chunk_answers, (list, tuple))
                                    or len(chunk_answers) != len(chunk)
                                    or any(not isinstance(answer, str) for answer in chunk_answers)):
                                raise RuntimeError("batch inference returned an invalid result list")
                            initial_answers.extend(chunk_answers)
                            batch_costs.extend([elapsed_cost / max(1, len(chunk))] * len(chunk))
                        self.stats["batch_size"] = min(len(prompts), self.max_batch_size)
                        self.stats["last_batch_error"] = None
                    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                        self.stats["batch_size"] = 1
                        self.stats["last_batch_error"] = f"{type(exc).__name__}: {exc}"
                        self.infer_batch = None
                        if self.reward_ledger is not None:
                            self.reward_ledger.record("batch_execution_error", -1.0, cost=total_batch_cost)
                        initial_answers, batch_costs = [], []
                for index, initial_answer in enumerate(initial_answers):
                    if self.stop_event.is_set():
                        break
                    with self.lock:
                        result = self.run_task(index, initial_answer=initial_answer,
                                               initial_compute_cost=batch_costs[index])
                        self._record_result(index, result)
                    if self.pause_seconds:
                        self.stop_event.wait(self.pause_seconds)
            else:
                self.stats["batch_size"] = 1
                for index in range(len(self.tasks)):
                    if self.stop_event.is_set():
                        break
                    with self.lock:
                        result = self.run_task(index)
                        self._record_result(index, result)
                    if self.pause_seconds:
                        self.stop_event.wait(self.pause_seconds)
            self.stats["cycles"] += 1
            self.stats["updated_at"] = time.time()
            self._publish()
        self.stats["running"] = False
        self._publish()

    def stop(self):
        self.stop_event.set()


def load_task_pool(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
                raise ValueError(f"invalid task record at line {line_number}")  # noqa: TRY004 -- preserve established ValueError validation API.
            rows.append({"prompt": row["prompt"], "completion": row["completion"]})
    if not rows:
        raise ValueError("self-reflection task pool is empty")
    return rows
