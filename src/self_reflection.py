"""Bounded self-reflection, arithmetic tool use, and explicit logical memory moves."""
from __future__ import annotations

import ast
import math
import os
import time
from pathlib import Path
from typing import Any

from src.foundations.evaluation.model_evaluator import evaluate_model_candidate
from src.foundations.evaluation.tool_evaluator import verify_tool_result

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_ALLOWED_UNARY = {ast.UAdd: lambda x: x, ast.USub: lambda x: -x}


def safe_calculate(expression: str) -> int | float:
    """Evaluate a small arithmetic expression without eval/exec or names/calls."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 160:
        raise ValueError("expression must be a non-empty string of at most 160 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid arithmetic expression") from exc

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 12 or abs(left) > 100_000):
                raise ValueError("exponentiation exceeds the safe bound")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValueError("division by zero")
            value = _ALLOWED_BINOPS[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            value = _ALLOWED_UNARY[type(node.op)](visit(node.operand))
        else:
            raise ValueError("only numeric constants and basic arithmetic operators are allowed")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or abs(value) > 1_000_000_000:
            raise ValueError("arithmetic result is outside the safe bound")
        return value

    return visit(tree)


def _format_number(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class SelfReflectionController:
    """A deterministic controller for self-checking and bounded tool selection.

    This provides the runnable control path; TinyCharGRU does not itself emit
    tool calls yet. The action source is therefore the controller/policy, not an
    assertion of model-autonomous agency.
    """
    REGIONS = ("priority", "working", "archive")

    def __init__(self, audit_path: str | Path | None = None):
        self.regions: dict[str, dict[str, Any]] = {name: {} for name in self.REGIONS}
        self.audit_path = Path(audit_path) if audit_path else None
        self.failure_counts: dict[tuple[str, str], int] = {}
        self._load_failure_counts()
        self.last_decision: dict[str, Any] = {"reasoning_on": False, "reason": "not_started"}
        self.last_result: dict[str, Any] = {}
        self.action_count = 0
        self._resource_status: dict[str, Any] = {}

    def _load_failure_counts(self) -> None:
        """Restore repeated-wrong-answer counts from the private audit ledger."""
        if self.audit_path is None or not self.audit_path.is_file():
            return
        import json
        try:
            lines = self.audit_path.read_text(encoding="utf-8").splitlines()[-5000:]
        except OSError:
            return
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") != "self_reflection_result":
                continue
            attempts = row.get("attempts", [])
            if not isinstance(attempts, list) or not attempts:
                continue
            first = attempts[0]
            if isinstance(first, dict) and first.get("correct") is False:
                key = (str(row.get("expression", "")).strip(), str(first.get("answer", "")).strip())
                self.failure_counts[key] = self.failure_counts.get(key, 0) + 1

    def _audit(self, event: dict[str, Any]) -> None:
        if self.audit_path is None:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        row = {"timestamp": time.time(), **event}
        with self.audit_path.open("a", encoding="utf-8") as stream:
            import json
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        try:
            self.audit_path.chmod(0o600)
        except OSError:
            pass

    def write_memory(self, key: str, value: Any, *, region: str = "working") -> None:
        if region not in self.regions or not isinstance(key, str) or not key:
            raise ValueError("invalid memory region or key")
        import json
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("memory values must be finite JSON-compatible data") from exc
        if len(encoded.encode("utf-8")) > 65_536:
            raise ValueError("a memory value may not exceed 64 KiB")
        self.regions[region][key] = value
        self._audit({"event": "memory_write", "key": key, "region": region})

    def read_memory(self, key: str, *, region: str = "working") -> Any | None:
        if region not in self.regions:
            raise ValueError("invalid memory region")
        self._audit({"event": "memory_read", "key": key, "region": region, "found": key in self.regions[region]})
        return self.regions[region].get(key)

    def reallocate(self, key: str, *, source: str, destination: str) -> dict[str, Any]:
        if source not in self.regions or destination not in self.regions:
            raise ValueError("invalid memory region")
        if source == destination:
            return {"moved": False, "reason": "same_region", "key": key}
        if key not in self.regions[source]:
            return {"moved": False, "reason": "source_missing", "key": key}
        if key in self.regions[destination]:
            raise ValueError("destination already contains this key; refusing to overwrite memory")
        value = self.regions[source][key]
        self.regions[destination][key] = value
        if self.regions[destination][key] != value:
            raise RuntimeError("memory reallocation verification failed")
        del self.regions[source][key]
        self.action_count += 1
        result = {"moved": True, "key": key, "source": source, "destination": destination,
                  "readback_verified": True, "action_count": self.action_count}
        self._audit({"event": "memory_reallocation", **result})
        return result

    def choose_reasoning(self, *, uncertainty: float, recent_failures: int,
                         available_memory_percent: float | None = None) -> dict[str, Any]:
        uncertainty = min(1.0, max(0.0, float(uncertainty)))
        failures = max(0, int(recent_failures))
        memory_tight = available_memory_percent is not None and float(available_memory_percent) < 12.0
        enabled = not memory_tight and (uncertainty >= 0.65 or failures >= 2)
        self.last_decision = {
            "reasoning_on": enabled,
            "reason": "memory_budget_guard" if memory_tight else ("uncertainty_or_repeated_failure" if enabled else "low_uncertainty_and_no_recent_failures"),
            "uncertainty": uncertainty,
            "recent_failures": failures,
            "available_memory_percent": available_memory_percent,
            "mode": "tool_verified_self_reflection" if enabled else "direct_inference",
        }
        self._audit({"event": "reasoning_switch", **self.last_decision})
        return dict(self.last_decision)

    def solve_numeric(self, expression: str, *, model_answer: str = "", allow_tools: bool = True) -> dict[str, Any]:
        # The evaluator computes the target independently; allow_tools controls whether
        # the agent may invoke the calculator as a corrective tool.
        expected = _format_number(safe_calculate(expression))
        failure_key = (expression.strip(), str(model_answer).strip())
        repeat_count = self.failure_counts.get(failure_key, 0)
        candidate_score = evaluate_model_candidate(model_answer, expected, repeated_wrong_count=repeat_count)
        attempts = [{"method": "direct_candidate", "answer": str(model_answer).strip(),
                     "correct": candidate_score["exact_match"], "score": candidate_score}]
        if candidate_score["exact_match"]:
            answer = str(model_answer).strip()
            status = "direct_verified"
        elif not allow_tools:
            self.failure_counts[failure_key] = repeat_count + 1
            answer, status = str(model_answer).strip(), "direct_unverified"
        else:
            self.failure_counts[failure_key] = repeat_count + 1
            tool_answer = _format_number(safe_calculate(expression))
            tool_score = verify_tool_result(tool_answer, expected)
            attempts.append({"method": "calculator_tool", "answer": tool_answer,
                             "correct": tool_score["exact_match"], "score": tool_score})
            answer, status = tool_answer, "tool_verified" if tool_score["exact_match"] else "verification_failed"
        # score_answer already applies the bounded same-error penalty. Do not
        # charge the same repetition a second time in the action-level reward.
        extra_stagnation_penalty = 0.0
        penalty = min(1.0, float(candidate_score["far_error_penalty"] + candidate_score["repeat_penalty"] + extra_stagnation_penalty))
        import json
        used_bytes = len(json.dumps(self.regions, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        resources = resource_status(memory_used_bytes=used_bytes, memory_budget_bytes=65_536)
        if candidate_score["exact_match"] or not allow_tools:
            verified_score = candidate_score
        else:
            verified_score = tool_score
        efficiency_multiplier = resources["working_set_efficiency_multiplier"] if verified_score["exact_match"] else 1.0
        verified_result_reward = float(verified_score["total_reward"]) * efficiency_multiplier
        # Keep tool recovery from masking a bad model action in the learning signal.
        agent_action_reward = float(candidate_score["total_reward"]) - extra_stagnation_penalty
        final_reward = verified_result_reward if candidate_score["exact_match"] else agent_action_reward
        self._resource_status = resources
        self.last_result = {
            "expression": expression,
            "answer": answer,
            "expected": expected,
            "status": status,
            "penalty": penalty,
            "attempts": attempts,
            "reflection": "direct candidate failed; independent calculator result verified" if not candidate_score["exact_match"] else "direct candidate exactly matches calculator",
            "concept_verified": status in {"direct_verified", "tool_verified"},
            "tool_used": bool(allow_tools and not candidate_score["exact_match"]),
            "verified_base_reward": float(verified_score["total_reward"]),
            "verified_evaluation_channel": verified_score["evaluation_channel"],
            "verified_result_reward": verified_result_reward,
            "agent_action_reward": agent_action_reward,
            "efficiency_multiplier": efficiency_multiplier,
            "final_reward": final_reward,
            "resource_status": resources,
        }
        self._audit({"event": "self_reflection_result", **self.last_result})
        return dict(self.last_result)

    def status(self) -> dict[str, Any]:
        return {
            "reasoning_on": bool(self.last_decision.get("reasoning_on", False)),
            "reasoning_mode": self.last_decision.get("mode", "direct_inference"),
            "reasoning_decision": dict(self.last_decision),
            "regions": {key: {"record_count": len(value), "keys": sorted(value)} for key, value in self.regions.items()},
            "action_count": self.action_count,
            "resource_status": dict(self._resource_status) if self._resource_status else resource_status(),
        }


def resource_status(*, memory_used_bytes: int = 0, memory_budget_bytes: int = 1_048_576) -> dict[str, Any]:
    """Return device headroom and bounded working-set usage as explicit percentages."""
    mem_total = mem_available = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                mem_available = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    disk = os.statvfs(".")
    disk_total = disk.f_blocks * disk.f_frsize
    disk_free = disk.f_bavail * disk.f_frsize
    budget = max(1, int(memory_budget_bytes))
    used = max(0, int(memory_used_bytes))
    result = {
        "ram_total_bytes": mem_total or None,
        "ram_available_bytes": mem_available or None,
        "ram_available_percent": round(100.0 * mem_available / mem_total, 2) if mem_total else None,
        "storage_free_bytes": disk_free,
        "storage_free_percent": round(100.0 * disk_free / disk_total, 2) if disk_total else None,
        "working_set_used_bytes": used,
        "working_set_budget_bytes": budget,
        "working_set_used_percent": round(100.0 * min(used, budget) / budget, 2),
        "working_set_free_percent": round(100.0 * max(0, budget - used) / budget, 2),
        "working_set_efficiency_multiplier": round(1.0 + 0.05 * max(0, budget - used) / budget, 4),
        "cpu_logical_count": os.cpu_count(),
    }
    return result
