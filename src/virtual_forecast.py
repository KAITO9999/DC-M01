"""Read-only scenario forecast for reward, operating cost, learning pressure and accuracy."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from src.foundations.learning.memory import encode_feedback_qat


def _number(value: Any, label: str, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric")  # noqa: TRY004 -- preserve established ValueError validation API.
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be numeric") from exc
    if not math.isfinite(number) or (low is not None and number < low) or (high is not None and number > high):
        raise ValueError(f"{label} is outside its permitted range")
    return number


class ForecastEngine:
    def __init__(self, *, loss_pressure_scale: float = 0.10,
                 accuracy_pressure_scale: float = 0.50,
                 min_learning_weight: float = 1.0, max_learning_weight: float = 1.5):
        if not math.isfinite(loss_pressure_scale) or loss_pressure_scale <= 0:
            raise ValueError("loss_pressure_scale must be finite and positive")
        if not 1.0 <= min_learning_weight <= max_learning_weight <= 1.5:
            raise ValueError("learning weight bounds must satisfy 0 < min <= max <= 1")
        if not math.isfinite(accuracy_pressure_scale) or accuracy_pressure_scale < 0:
            raise ValueError("accuracy_pressure_scale must be finite and non-negative")
        self.loss_pressure_scale = float(loss_pressure_scale)
        self.accuracy_pressure_scale = float(accuracy_pressure_scale)
        self.min_learning_weight = float(min_learning_weight)
        self.max_learning_weight = float(max_learning_weight)

    def _weight(self, balance: float, accuracy: float | None,
                incorrect_streak: float = 0.0, motivation_score: float = 0.0,
                task_count: int = 0) -> float:
        observed_accuracy = 0.5 if accuracy is None else max(0.0, min(1.0, accuracy))
        accuracy_pressure = self.accuracy_pressure_scale * (1.0 - observed_accuracy)
        streak_pressure = min(0.10, 0.025 * max(0.0, incorrect_streak))
        score_scale = max(10.0, math.sqrt(max(1, task_count)) * 2.0)
        reward_momentum = 0.10 * math.tanh(max(0.0, motivation_score) / score_scale)
        value = 1.0 + accuracy_pressure + streak_pressure + reward_momentum
        return max(self.min_learning_weight, min(self.max_learning_weight, value))

    @staticmethod
    def _expected_reward(scenario: dict[str, Any], index: int) -> tuple[float, float | None]:
        if "expected_reward" in scenario:
            return _number(scenario["expected_reward"], f"scenario {index} expected_reward", -1.0, 1.0), None
        success = _number(scenario.get("success_probability", 0.0), f"scenario {index} success_probability", 0.0, 1.0)
        failure = _number(scenario.get("execution_failure_probability", 0.0), f"scenario {index} execution_failure_probability", 0.0, 1.0)
        if success + failure > 1.0 + 1e-9:
            raise ValueError(f"scenario {index} success and execution failure probabilities exceed 1")
        wrong = 1.0 - success - failure
        correct_reward = _number(scenario.get("correct_reward", 1.0), f"scenario {index} correct_reward", -1.0, 1.0)
        wrong_reward = _number(scenario.get("wrong_reward", -0.5), f"scenario {index} wrong_reward", -1.0, 1.0)
        failure_reward = _number(scenario.get("failure_reward", -1.0), f"scenario {index} failure_reward", -1.0, 1.0)
        return success * correct_reward + wrong * wrong_reward + failure * failure_reward, success

    @staticmethod
    def _expected_cost(scenario: dict[str, Any], index: int) -> float:
        component_keys = ("inference_cost", "update_cost", "context_cost", "media_cost", "tool_cost")
        if "cost" in scenario:
            return _number(scenario["cost"], f"scenario {index} cost", 0.0, 1_000_000.0)
        total = sum(_number(scenario.get(key, 0.0), f"scenario {index} {key}", 0.0, 1_000_000.0)
                    for key in component_keys)
        expected_updates = _number(scenario.get("expected_updates", 0.0), f"scenario {index} expected_updates", 0.0, 1_000_000.0)
        per_update_cost = _number(scenario.get("per_update_cost", 0.0), f"scenario {index} per_update_cost", 0.0, 1_000_000.0)
        return total + expected_updates * per_update_cost

    def simulate(self, current: dict[str, Any], scenarios: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(current, dict) or not isinstance(scenarios, list) or len(scenarios) > 10000:
            raise ValueError("current must be an object and scenarios a list of at most 10000 entries")
        task_account = "task_balance" in current
        legacy_attempt_balance = _number(current.get("balance", 0.0), "balance")
        if task_account:
            reward_balance = _number(current.get("task_reward_balance", 0.0), "task_reward_balance")
            total_cost = _number(current.get("task_total_cost", 0.0), "task_total_cost", 0.0)
            balance = reward_balance - total_cost
            gross_profit = _number(current.get("task_gross_profit", max(0.0, balance)), "task_gross_profit", 0.0)
            gross_loss = _number(current.get("task_gross_loss", max(0.0, -balance)), "task_gross_loss", 0.0)
            events = int(current.get("task_events", 0))
            tasks = int(current.get("task_count", 0)) + int(current.get("baseline_task_count", 0))
            correct = float(current.get("task_correct", 0)) + float(current.get("baseline_correct", 0))
        else:
            reward_balance = _number(current.get("reward_balance", legacy_attempt_balance), "reward_balance")
            total_cost = _number(current.get("total_cost", 0.0), "total_cost", 0.0)
            balance = reward_balance - total_cost
            gross_profit = _number(current.get("gross_profit", max(0.0, balance)), "gross_profit", 0.0)
            gross_loss = _number(current.get("gross_loss", max(0.0, -balance)), "gross_loss", 0.0)
            events = int(current.get("events", 0))
            tasks = int(current.get("tasks", 0)) + int(current.get("baseline_task_count", 0))
            correct = float(current.get("correct", round(tasks * float(current.get("accuracy", 0.0))))) + float(current.get("baseline_correct", 0))
            legacy_attempt_balance = None
            if ("reward_balance" in current or "total_cost" in current) and not math.isclose(balance, _number(current.get("balance", balance), "balance"), rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError("current balance must equal reward_balance - total_cost")
        if not math.isclose(balance, gross_profit - gross_loss, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("current task balance must equal task gross profit/loss")
        if events < 0:
            raise ValueError("current events must be non-negative")
        if tasks < 0 or correct < 0 or correct > tasks:
            raise ValueError("current task/correct counters are inconsistent")
        baseline_accuracy = correct / tasks if tasks else None
        motivation_score = _number(current.get("motivation_score", 0.0), "motivation_score")
        int(current.get("correct_streak", 0))
        incorrect_streak = int(current.get("incorrect_streak", 0))
        points = [{
            "step": 0, "balance": balance, "reward_balance": reward_balance,
            "total_cost": total_cost, "gross_profit": gross_profit, "gross_loss": gross_loss,
            "events": events, "learning_weight": self._weight(balance, correct / tasks if tasks else None,
                incorrect_streak, motivation_score, tasks),
            "motivation_score": motivation_score, "expected_motivation_reward": 0.0,
            "expected_reward": 0.0, "expected_cost": 0.0, "net_delta": 0.0,
            "expected_success_probability": None,
            "expected_accuracy": correct / tasks if tasks else None,
            "qat_reward_code": None, "repetitions": 0,
        }]
        for index, scenario in enumerate(scenarios, 1):
            if not isinstance(scenario, dict):
                raise ValueError(f"scenario {index} must be an object")  # noqa: TRY004 -- preserve established ValueError validation API.
            reward_per_task, success_probability = self._expected_reward(scenario, index)
            cost_per_task = self._expected_cost(scenario, index)
            raw_repetitions = _number(scenario.get("repetitions", 1), f"scenario {index} repetitions", 1, 1_000_000)
            repetitions = int(raw_repetitions)
            if repetitions != raw_repetitions:
                raise ValueError(f"scenario {index} repetitions must be an integer")
            reward = reward_per_task * repetitions
            cost = cost_per_task * repetitions
            net = reward - cost
            reward_balance += reward
            total_cost += cost
            balance += net
            gross_profit += max(0.0, net)
            gross_loss += max(0.0, -net)
            events += repetitions
            expected_motivation_reward = 0.0
            if success_probability is not None:
                tasks += repetitions
                correct += success_probability * repetitions
                projected_accuracy = correct / tasks if tasks else 0.5
                expected_correct_streak = max(1.0, success_probability * 5.0)
                expected_streak_bonus = min(2.0, 0.12 * (expected_correct_streak ** 1.2))
                expected_correct_value = 1.0 + 2.5 * (projected_accuracy ** 4) + expected_streak_bonus
                wrong_probability = max(0.0, 1.0 - success_probability)
                expected_motivation_reward = (success_probability * expected_correct_value
                    - wrong_probability * 1.25)
                motivation_score += expected_motivation_reward * repetitions
                incorrect_streak = max(0.0, (1.0 - success_probability) * 5.0)
            points.append({
                "step": index, "balance": balance, "reward_balance": reward_balance,
                "total_cost": total_cost, "gross_profit": gross_profit, "gross_loss": gross_loss,
                "events": events, "learning_weight": self._weight(balance, correct / tasks if tasks else None,
                    incorrect_streak, motivation_score, tasks),
                "motivation_score": motivation_score,
                "expected_motivation_reward": expected_motivation_reward * repetitions,
                "expected_reward": reward, "expected_cost": cost, "net_delta": net,
                "expected_reward_per_task": reward_per_task,
                "expected_cost_per_task": cost_per_task, "repetitions": repetitions,
                "expected_success_probability": success_probability,
                "expected_accuracy": correct / tasks if tasks else None,
                "qat_reward_code": encode_feedback_qat(max(-1.0, min(1.0, reward_per_task)))["qat_code"],
            })
        compact_keys = ("step", "balance", "reward_balance", "total_cost", "learning_weight",
                        "motivation_score", "expected_motivation_reward",
                        "expected_reward", "expected_cost", "expected_accuracy", "qat_reward_code",
                        "repetitions")
        compact = {key: [point[key] for point in points] for key in compact_keys}
        return {
            "kind": "virtual_learning_economy_forecast", "is_prediction": True,
            "live_ledger_modified": False, "scenario_count": len(scenarios),
            "accounting_basis": "terminal_task_reward_and_operating_cost_reported_separately" if task_account else "legacy_attempt_or_supplied_account",
            "legacy_attempt_balance": legacy_attempt_balance,
            "baseline_accuracy": baseline_accuracy,
            "baseline_task_count": int(current.get("baseline_task_count", 0)),
            "baseline_source": current.get("baseline_source"),
            "projected_task_count": tasks,
            "points": points, "compact_curve": compact, "final": points[-1],
            "assumptions": {
                "reward_model": "one terminal reward per task; intermediate retries are traces and their compute time is cost",
                "repetitions": "each scenario can represent repeated independent tasks with the same expected probabilities/costs",
                "net_balance": "diagnostic P/L only; it is not the motivation objective",
                "motivation_objective": "maximize verified motivation_score; operating cost does not reduce motivation reward or learning drive",
                "cost_model": "explicit cost or inference/update/context/media/tool cost components",
                "learning_weight": "accuracy pressure + incorrect-streak pressure + positive reward momentum; operating cost is excluded",
                "motivation_score": "convex accuracy bonus + correct-streak bonus - escalating incorrect-streak and broken-streak penalties; operating cost is excluded",
                "qat_reward": "2-bit ordinal feedback label; not 2-bit model-weight quantization",
                "accuracy": "updated only for scenarios carrying success_probability; otherwise left unchanged",
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a virtual reward/P&L curve without changing live learning state")
    parser.add_argument("--ledger", default="runtime/learning_economy.json")
    parser.add_argument("--scenario", default=None, help="JSON array or @path")
    parser.add_argument("--compact", action="store_true", help="emit compact QAT-friendly curve")
    parser.add_argument("--svg", default=None, help="write a detailed external SVG curve")
    parser.add_argument("--compact-output", default=None, help="write compact curve JSON")
    parser.add_argument("legacy_scenario", nargs="?", help="legacy positional JSON array")
    args = parser.parse_args()
    ledger_path = Path(args.ledger)
    from src.foundations.learning.economy import LearningRewardLedger
    current = LearningRewardLedger(ledger_path).snapshot()
    status_path = ledger_path.parent / "status.json"
    if current.get("task_count", 0) == 0 and status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        current["baseline_task_count"] = int(status.get("tasks", 0))
        current["baseline_correct"] = int(status.get("correct", 0))
        current["baseline_source"] = "runtime/status.json (pre-v3 cumulative accuracy)"
    source = args.scenario or args.legacy_scenario
    if not source:
        parser.error("provide --scenario JSON_OR_@FILE")
    scenario_text = Path(source[1:]).read_text(encoding="utf-8") if source.startswith("@") else source
    result = ForecastEngine().simulate(current, json.loads(scenario_text))
    if args.svg:
        from src.forecast_visualizer import write_forecast_svg
        write_forecast_svg(result, args.svg)
    if args.compact_output:
        destination = Path(args.compact_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result["compact_curve"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.compact:
        result = {"kind": result["kind"], "is_prediction": True,
                  "live_ledger_modified": False, "compact_curve": result["compact_curve"],
                  "final": result["final"]}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
