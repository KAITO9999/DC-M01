"""Capability gate for proposed memory tasks; unsupported tasks are refused safely.

This is a deterministic adapter/policy, not a claim that TinyCharGRU already
learns to emit memory programs. It defines the bounded interface a future model
action decoder can target.
"""
from __future__ import annotations

import json
from typing import Any

from src.memory_compute_runtime import run_program


class MemoryTaskGate:
    SUPPORTED = frozenset({"copy", "follow", "neighbor", "compare"})

    @staticmethod
    def _refuse(reason: str) -> dict[str, Any]:
        return {"status": "refused", "reason": reason, "outputs": [], "trace": [],
                "committed": False, "instructions_executed": 0}

    def execute(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, dict) or not isinstance(request.get("task"), str):
            return self._refuse("タスク形式を確認できません")
        task = request["task"]
        if task not in self.SUPPORTED:
            return self._refuse(f"未対応のタスクです: {task}")
        required = {
            "copy": {"task", "source", "target"},
            "follow": {"task", "source", "relation"},
            "neighbor": {"task", "cell_id", "offset"},
            "compare": {"task", "left", "right"},
        }[task]
        if set(request) != required:
            return self._refuse("入力項目が許可された形式と一致しません")
        try:
            if task == "copy":
                program = [{"op": "copy", "source": request["source"], "target": request["target"]},
                           {"op": "read", "cell_id": request["target"], "as": "answer"},
                           {"op": "emit", "register": "answer"}]
            elif task == "follow":
                program = [{"op": "follow", "cell_id": request["source"], "relation": request["relation"], "as": "target"},
                           {"op": "read_ref", "ref": "target", "as": "answer"},
                           {"op": "emit", "register": "answer"}]
            elif task == "neighbor":
                program = [{"op": "neighbor", "cell_id": request["cell_id"], "offset": request["offset"], "as": "target"},
                           {"op": "read_ref", "ref": "target", "as": "answer"},
                           {"op": "emit", "register": "answer"}]
            else:
                program = [{"op": "read", "cell_id": request["left"], "as": "left_value"},
                           {"op": "read", "cell_id": request["right"], "as": "right_value"},
                           {"op": "compare", "left": "left_value", "right": "right_value", "as": "answer"},
                           {"op": "emit", "register": "answer"}]
            return run_program(program)
        except Exception:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            # Do not leak stack traces or implementation details to the model/UI.
            return self._refuse("操作の前提条件を満たせないため実行を見送りました")


def execute_proposal(proposal: str) -> dict[str, Any]:
    """Validate a future model-generated JSON proposal without executing code."""
    if not isinstance(proposal, str) or len(proposal.encode("utf-8")) > 8192:
        return MemoryTaskGate._refuse("提案が空か、サイズ上限を超えています")
    try:
        request = json.loads(proposal)
    except (json.JSONDecodeError, TypeError):
        return MemoryTaskGate._refuse("構造化提案を読み取れません")
    return MemoryTaskGate().execute(request)
