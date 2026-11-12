"""Foreground, persistent DC-M01 agent loop.

The memory graph owns prompt/context/answer state and emits bounded operation
programs. CPU/OpenCL executors perform its numeric primitives; TinyCharGRU token
generation remains a separate CPU/Vulkan neural backend. Logical slot reordering
is not physical RAM relocation.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parents[1]


class PersistentAgentRuntime:
    def __init__(
        self, infer: Callable[[str], str], *, memory_first: bool = True,
        audit_path: str | Path | None = None, online_learner=None,
        feedback_store=None, markdown_cache=None, tokenizer=None,
        memory_executor=None, curiosity_enabled: bool = False,
        curiosity_budget: int = 1, curiosity_directory: str | Path | None = None,
    ):
        from src.foundations.memory.workspace import MemoryWorkspace
        from src.memory_reallocation import MemoryReallocationController
        self.infer = infer
        self.tokenizer = tokenizer
        self.memory_executor = memory_executor
        self.last_input_coverage = None
        self.memory_first = memory_first
        self.workspace = MemoryWorkspace(layout_name="task_packed" if memory_first else "default")
        self.reallocation_controller = MemoryReallocationController(
            self.workspace, Path(audit_path) if audit_path is not None else ROOT / "memory" / "reallocation_actions.jsonl"
        )
        from src.pattern_reasoning import MemoryRegionReasoner
        self.reasoner = MemoryRegionReasoner(
            self.workspace, self.reallocation_controller, tokenizer=tokenizer,
            memory_executor=memory_executor,
        )
        from src.markdown_history_cache import MarkdownHistoryCache
        self.markdown_cache = markdown_cache or MarkdownHistoryCache(ROOT / "memory" / "md_cache")
        self.turn_count = 0
        self.history: list[tuple[str, str]] = self.markdown_cache.recent_sessions(limit=8)
        self.last_prompt: str | None = None
        self.last_answer: str | None = None
        self.online_learner = online_learner
        self.feedback_store = feedback_store
        if not isinstance(curiosity_enabled, bool):
            raise TypeError("curiosity_enabled must be boolean")
        if isinstance(curiosity_budget, bool) or not isinstance(curiosity_budget, int) or not 1 <= curiosity_budget <= 3:
            raise ValueError("curiosity_budget must be between 1 and 3")
        self.curiosity_enabled = curiosity_enabled
        self.curiosity_budget = curiosity_budget
        self.curiosity_directory = Path(curiosity_directory) if curiosity_directory is not None else ROOT / "memory"
        self.last_curiosity: dict | None = None

    def _curiosity_pulse(self, prompt: str, answer: str) -> None:
        """Run a small post-answer exploration pulse without changing the user-facing answer."""
        try:
            from src.curiosity import CuriosityController, execute_local_action
            from src.problem_solving import SpecialistMemoryStore
            specialist_store = SpecialistMemoryStore(
                self.curiosity_directory / "problem_specialists.jsonl"
            )
            previous = specialist_store.retrieve(prompt, top_k=5)
            novelty = 1.0 - previous[0]["similarity"] if previous else 0.9
            uncertainty = 0.72 if re.search(
                r"不明|分から|わから|推測|未確認|確信でき|unknown|uncertain|\?",
                answer, re.IGNORECASE,
            ) else 0.48
            if self.last_input_coverage and self.last_input_coverage.get("unknown_count", 0):
                uncertainty = max(uncertainty, 0.85)
            if novelty < 0.55 and uncertainty < 0.65:
                self.last_curiosity = {
                    "skipped": True,
                    "reason": "known_and_low_uncertainty",
                    "novelty": novelty,
                    "uncertainty": uncertainty,
                }
                return
            controller = CuriosityController(
                state_path=self.curiosity_directory / "curiosity_state.json",
                event_path=self.curiosity_directory / "curiosity_events.jsonl",
            )
            plan = controller.plan(
                prompt,
                uncertainty=uncertainty,
                novelty=novelty,
                relevance=0.85 if len(prompt) >= 8 else 0.45,
                learning_potential=0.65,
                budget=self.curiosity_budget,
                memory_matches=previous,
            )
            outcomes = []
            for selected in plan["selected_actions"]:
                result = execute_local_action(
                    selected["action"], prompt, specialist_store=specialist_store,
                )
                validated = result.get("validated_operation") is True
                observation = controller.observe(
                    selected["id"],
                    outcome=json.dumps(result, ensure_ascii=False, separators=(",", ":"))[:3900],
                    validated=validated,
                    information_gain=result.get("information_gain", 0.0),
                    capability_gain=result.get("capability_gain", 0.0),
                    cost=selected["estimated_cost"],
                )
                outcomes.append({
                    "action": selected["action"],
                    "result": result,
                    "learning": observation,
                })
            self.last_curiosity = {
                "skipped": False,
                "plan": plan,
                "outcomes": outcomes,
                "status": controller.status(),
            }
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            # Curiosity must never break or replace a normal user-facing answer.
            self.last_curiosity = {
                "skipped": True,
                "reason": "curiosity_runtime_error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }

    def close(self) -> None:
        """Release optional accelerator resources; does not stop other services."""
        close = getattr(self.memory_executor, "close", None)
        if callable(close):
            close()

    def respond(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        prompt = prompt.strip()
        from src.context_compression import token_coverage
        if self.memory_first:
            selected_history = self.markdown_cache.retrieve_sessions(
                prompt, limit=8, include_importance=True
            )
            prepared = self.reasoner.prepare(prompt, selected_history)
            self.last_input_coverage = prepared["token_coverage"]
            if prepared["supported"]:
                answer = self.infer(prepared["prompt"])
            else:
                answer = self._unsupported_input_message(self.last_input_coverage)
            self.reasoner.complete(answer)
        else:
            self.last_input_coverage = token_coverage(prompt, self.tokenizer)
            if self.last_input_coverage["unknown_count"] in (None, 0):
                answer = self.infer(prompt)
            else:
                answer = self._unsupported_input_message(self.last_input_coverage)
        self.markdown_cache.append_session(prompt, answer)
        self.markdown_cache.auto_consolidate()
        self.history.append((prompt, answer))
        self.history = self.history[-8:]
        self.last_prompt, self.last_answer = prompt, answer
        self.turn_count += 1
        if self.curiosity_enabled:
            self._curiosity_pulse(prompt, answer)
        return answer

    @staticmethod
    def _unsupported_input_message(coverage: dict) -> str:
        unknown = coverage.get("unknown_count")
        total = coverage.get("token_count")
        ratio = coverage.get("known_ratio")
        percent = "unknown" if ratio is None else f"{ratio * 100:.1f}%"
        return (
            f"モデル語彙外の文字を検出したため推論をスキップしました。"
            f"既知文字率={percent}, 未知文字={unknown}, 総文字={total}。"
            "原文はMarkdown履歴へ保存しました。"
        )

    def correct_last_answer(self, correction: str) -> dict:
        if self.last_prompt is None:
            raise ValueError("訂正対象の回答がありません")
        if self.online_learner is None:
            raise RuntimeError("オンライン学習器が接続されていません")
        if self.tokenizer is not None:
            from src.context_compression import token_coverage
            coverage = token_coverage(correction, self.tokenizer)
            if coverage["unknown_count"]:
                raise ValueError(
                    f"訂正文にモデル語彙外の文字があります: unknown={coverage['unknown_count']}"
                )
        result = self.online_learner.learn(self.last_prompt, correction)
        if self.feedback_store is not None:
            self.feedback_store.record("explicit_user_correction", 1.0, details={"turn": self.turn_count})
        self.markdown_cache.append_session(
            self.last_prompt, correction.strip(), importance=1.0, tags=["verified_correction"]
        )
        self.markdown_cache.auto_consolidate()
        if self.history:
            self.history[-1] = (self.last_prompt, correction.strip())
        self.last_answer = correction.strip()
        return result

    def record_feedback(self, positive: bool) -> dict:
        if self.last_prompt is None:
            raise ValueError("評価対象の回答がありません")
        if self.feedback_store is None:
            raise RuntimeError("フィードバック保存先が接続されていません")
        return self.feedback_store.record(
            "explicit_user_feedback", 1.0 if positive else -1.0,
            details={"turn": self.turn_count, "label": "good" if positive else "bad"},
        )


def run_console(
    runtime: PersistentAgentRuntime,
    *,
    output: TextIO | None = None,
    input_fn: Callable[[str], str] | None = None,
) -> None:
    output = output or sys.stdout
    input_fn = input_fn or input
    output.write("入力してください。終了: :quit / exit / quit / 評価: :feedback good|bad / 訂正学習: :correct <正しい回答>\n")
    output.flush()
    while True:
        try:
            line = input_fn("ユーザー> ")
        except (EOFError, KeyboardInterrupt):
            output.write("\nDC-M01 停止\n")
            output.flush()
            return
        command_line = line.strip()
        lowered = command_line.lower()
        if lowered in {":quit", "quit", "exit", "終了"}:
            output.write("DC-M01 停止\n")
            output.flush()
            return
        if not command_line:
            continue
        if lowered.startswith(":correct "):
            try:
                result = runtime.correct_last_answer(command_line[len(":correct "):])
                output.write(f"オンライン学習更新: loss={result['loss']:.4f}, updates={result['updates_this_session']}\n")
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                output.write(f"学習更新失敗: {type(exc).__name__}: {exc}\n")
            output.flush()
            continue
        if lowered in {":feedback good", ":feedback bad"}:
            try:
                result = runtime.record_feedback(lowered.endswith("good"))
                output.write(f"評価を記録しました: {result['display_level']:+.1f}\n")
                if lowered.endswith("bad"):
                    output.write("正解を学習させる場合は :correct <正しい回答> を入力してください。\n")
            except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
                output.write(f"評価記録失敗: {type(exc).__name__}: {exc}\n")
            output.flush()
            continue
        try:
            answer = runtime.respond(command_line)
        except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
            output.write(f"応答失敗: {type(exc).__name__}: {exc}\n")
            output.flush()
            continue
        output.write(f"AI> {answer}\n")
        output.flush()



def serve() -> None:
    """Compatibility entrypoint; lifecycle and Provider execution are delegated."""
    from src.core_runtime.providers import builtin_registry, load_provider_factory
    from src.core_runtime.supervisor import ProviderSupervisor
    from src.runtime_backends import RuntimeSettings

    settings = RuntimeSettings().load()
    provider_id = str(settings.get("provider_id", os.environ.get("DC_M_PROVIDER", "tinychargru")))
    provider = builtin_registry(ROOT).resolve(provider_id, "chat")
    if "--service" in sys.argv:
        ProviderSupervisor(provider, settings, root=ROOT).run()
        return

    # A small foreground console retained for direct module invocation.
    session = load_provider_factory(provider, ROOT)(settings=settings, root=ROOT)
    try:
        run_console_session(session)
    finally:
        close = getattr(session, "close", None)
        if callable(close):
            close()


def run_console_session(session) -> None:
    print("入力してください。終了: :quit / exit / quit")
    while True:
        try:
            prompt = input("ユーザー> ")
        except (EOFError, KeyboardInterrupt):
            print("\nDC-M01 停止")
            return
        if prompt.strip().lower() in {":quit", "exit", "quit"}:
            print("DC-M01 停止")
            return
        try:
            result = session.handle({"action": "chat", "prompt": prompt})
            print("AI> " + str(result.get("answer", "")))
        except Exception as exc:  # noqa: BLE001 - surface provider failure without killing the console.
            print(f"応答失敗: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    serve()
