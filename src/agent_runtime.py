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
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

ROOT = Path(__file__).resolve().parents[1]


class PersistentAgentRuntime:
    def __init__(
        self, infer: Callable[[str], str], *, memory_first: bool = True,
        infer_batch: Callable[[list[str]], list[str]] | None = None,
        batch_size: int = 8,
        audit_path: str | Path | None = None, online_learner=None,
        feedback_store=None, markdown_cache=None, tokenizer=None,
        memory_executor=None, curiosity_enabled: bool = False,
        curiosity_budget: int = 1, curiosity_directory: str | Path | None = None,
        model_memory_actions_enabled: bool = False,
    ):
        from src.foundations.memory.workspace import MemoryWorkspace
        from src.memory_reallocation import MemoryReallocationController
        if not callable(infer):
            raise TypeError("infer must be callable")
        if infer_batch is not None and not callable(infer_batch):
            raise TypeError("infer_batch must be callable or None")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 128:
            raise ValueError("batch_size must be an integer from 1 through 128")
        self.infer = infer
        self.infer_batch = infer_batch
        self.default_batch_size = batch_size
        self.last_batch_metadata = {"used": False, "batch_size": 0, "fallback": None}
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
        if not isinstance(model_memory_actions_enabled, bool):
            raise TypeError("model_memory_actions_enabled must be boolean")
        self.model_memory_actions_enabled = model_memory_actions_enabled
        from src.foundations.execution.generation_policy import (
            GenerationPolicyController,
        )
        self.generation_policy_controller = GenerationPolicyController()
        self.model_memory_action_gateway = None
        if model_memory_actions_enabled:
            from src.foundations.memory.model_actions import ModelMemoryActionGateway
            self.model_memory_action_gateway = ModelMemoryActionGateway(
                self.reallocation_controller,
                generation_policy_controller=self.generation_policy_controller,
            )
        self.last_model_memory_actions: list[dict] = []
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

    def respond(self, prompt: str, *, runtime_context: str | None = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        prompt = prompt.strip()
        if runtime_context is not None:
            if not isinstance(runtime_context, str) or not runtime_context.strip() or len(runtime_context) > 8192:
                raise ValueError("runtime_context must be a non-empty string up to 8192 characters")
            inference_input = runtime_context.strip() + "\n" + prompt
        else:
            inference_input = prompt
        from src.context_compression import token_coverage
        if self.memory_first:
            selected_history = self.markdown_cache.retrieve_sessions(
                prompt, limit=8, include_importance=True
            )
            prepared = self.reasoner.prepare(inference_input, selected_history)
            self.last_input_coverage = prepared["token_coverage"]
            model_prompt, action_channel_enabled = self._append_model_memory_instruction(prepared["prompt"])
            if prepared["supported"]:
                answer = self.infer(model_prompt)
            else:
                answer = self._unsupported_input_message(self.last_input_coverage)
            answer, self.last_model_memory_actions = self._process_model_memory_actions(
                answer, self.reasoner, self.reallocation_controller,
                enabled=prepared["supported"] and action_channel_enabled,
                continuation_prompt=model_prompt,
            )
            self.reasoner.complete(answer)
        else:
            self.last_input_coverage = token_coverage(inference_input, self.tokenizer)
            if self.last_input_coverage["unknown_count"] in (None, 0):
                answer = self.infer(inference_input)
            else:
                answer = self._unsupported_input_message(self.last_input_coverage)
        # Volatile runtime context conditions inference but is not persisted as user history.
        self.markdown_cache.append_session(prompt, answer)
        self.markdown_cache.auto_consolidate()
        self.history.append((prompt, answer))
        self.history = self.history[-8:]
        self.last_prompt, self.last_answer = prompt, answer
        self.turn_count += 1
        if self.curiosity_enabled:
            self._curiosity_pulse(prompt, answer)
        return answer

    def _append_model_memory_instruction(self, prompt: str) -> tuple[str, bool]:
        if not self.model_memory_actions_enabled:
            return prompt, False
        from src.context_compression import token_coverage
        from src.foundations.memory.model_actions import memory_action_instruction
        instruction = memory_action_instruction(
            current_generation_mode=self.generation_policy_controller.describe()["mode"],
        )
        if self.tokenizer is not None and token_coverage(instruction, self.tokenizer).get("unknown_count") != 0:
            return prompt, False
        expanded_prompt = prompt + instruction
        if len(expanded_prompt.encode("utf-8")) > 16 * 1024:
            return prompt, False
        if self.tokenizer is not None and len(self.tokenizer.encode(expanded_prompt)) > 4096:
            return prompt, False
        return expanded_prompt, True

    def _process_model_memory_actions(
        self, answer, reasoner, controller, *, enabled=True,
        continuation_prompt: str | None = None,
    ):
        if not self.model_memory_actions_enabled or not enabled:
            return answer, []
        from src.foundations.memory.model_actions import (
            ModelMemoryActionGateway,
            parse_model_memory_actions,
            record_model_memory_plan,
        )
        try:
            clean_answer, proposed_actions = parse_model_memory_actions(answer)
            if not proposed_actions:
                return clean_answer, []
            proposal = record_model_memory_plan(reasoner.memory_core, proposed_actions)
            results = ModelMemoryActionGateway(
                controller,
                generation_policy_controller=self.generation_policy_controller,
            ).apply(proposed_actions)
            action_records = [
                {"proposal": row, "result": result}
                for row, result in zip(proposal["checklist"], results)
            ]
            if not clean_answer and continuation_prompt:
                continuation = (
                    continuation_prompt
                    + "\n[DC-M01 HOST-VALIDATED MEMORY ACTION RESULTS]\n"
                    + json.dumps(results, ensure_ascii=False, sort_keys=True)
                    + "\nContinue the original answer using these results. Do not emit another action block."
                )
                if len(continuation.encode("utf-8")) <= 16 * 1024 and (
                    self.tokenizer is None or len(self.tokenizer.encode(continuation)) <= 4096
                ):
                    continued_answer = self.infer(continuation)
                    try:
                        clean_continuation, extra_actions = parse_model_memory_actions(continued_answer)
                    except (TypeError, ValueError):
                        clean_continuation = re.sub(
                            r"<dcm_memory_actions>.*", "", continued_answer, flags=re.DOTALL,
                        ).strip()
                        extra_actions = []
                        action_records.append({
                            "status": "rejected",
                            "error": "invalid_continuation_action_block",
                        })
                    clean_answer = clean_continuation
                    if extra_actions:
                        action_records.append({
                            "status": "rejected",
                            "error": "action_round_limit_reached",
                            "proposals": len(extra_actions),
                        })
            if not clean_answer:
                clean_answer = "メモリ操作は完了しましたが、最終回答を生成できませんでした。"
            return clean_answer, action_records
        except Exception as exc:  # noqa: BLE001 -- invalid model proposals must not break the user response.
            clean_answer = re.sub(
                r"<dcm_memory_actions>.*", "", answer, flags=re.DOTALL,
            ).strip()
            return clean_answer, [{
                "status": "rejected",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }]

    def respond_many(self, prompts, *, max_batch_size: int | None = None) -> list[str]:
        """Pipeline independent turns: prepare the next chunk during current inference."""
        if not isinstance(prompts, (list, tuple)) or not prompts:
            raise ValueError("prompts must be a non-empty list or tuple")
        if len(prompts) > 128:
            raise ValueError("respond_many accepts at most 128 prompts")
        if max_batch_size is None:
            max_batch_size = self.default_batch_size
        if isinstance(max_batch_size, bool) or not isinstance(max_batch_size, int) or not 1 <= max_batch_size <= 128:
            raise ValueError("max_batch_size must be an integer from 1 through 128")
        normalized = []
        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("every prompt must be a non-empty string")
            normalized.append(prompt.strip())
        if self.infer_batch is None:
            self.last_batch_metadata = {
                "used": False, "batch_size": len(normalized),
                "fallback": "batch_backend_unavailable", "overlap_used": False,
            }
            return [self.respond(prompt) for prompt in normalized]

        from concurrent.futures import ThreadPoolExecutor

        from src.context_compression import token_coverage

        def prepare_chunk(start: int) -> list[dict[str, Any]]:
            chunk = []
            for prompt in normalized[start:start + max_batch_size]:
                if self.memory_first:
                    from src.foundations.memory.workspace import MemoryWorkspace
                    from src.memory_reallocation import MemoryReallocationController
                    from src.pattern_reasoning import MemoryRegionReasoner
                    workspace = MemoryWorkspace(layout_name="task_packed")
                    controller = MemoryReallocationController(
                        workspace, self.reallocation_controller.audit_path,
                    )
                    reasoner = MemoryRegionReasoner(
                        workspace, controller, tokenizer=self.tokenizer,
                        memory_executor=self.memory_executor,
                    )
                    history = self.markdown_cache.retrieve_sessions(
                        prompt, limit=8, include_importance=True,
                    )
                    prepared = reasoner.prepare(prompt, history)
                    model_prompt, action_channel_enabled = self._append_model_memory_instruction(prepared["prompt"])
                    chunk.append({
                        "prompt": prompt, "model_prompt": model_prompt,
                        "action_channel_enabled": action_channel_enabled,
                        "supported": bool(prepared["supported"]),
                        "coverage": prepared["token_coverage"],
                        "reasoner": reasoner, "controller": controller,
                    })
                else:
                    coverage = token_coverage(prompt, self.tokenizer)
                    chunk.append({
                        "prompt": prompt, "model_prompt": prompt,
                        "supported": coverage["unknown_count"] in (None, 0),
                        "coverage": coverage, "reasoner": None, "controller": None,
                        "action_channel_enabled": False,
                    })
            return chunk

        def infer_chunk(chunk: list[dict[str, Any]]) -> tuple[list[str], int, str | None, list[int], int]:
            active = [index for index, row in enumerate(chunk) if row["supported"]]
            generated: dict[int, str] = {}
            dispatch_sizes: list[int] = []
            fallback_reason = None
            fallback_single_count = 0
            offset = 0
            while offset < len(active):
                indices = active[offset:offset + max_batch_size]
                if self.tokenizer is not None:
                    longest = max(
                        len(self.tokenizer.encode(chunk[index]["model_prompt"])) + 1
                        for index in indices
                    )
                    safe_count = max(1, 65536 // max(1, longest))
                    indices = indices[:safe_count]
                batch_prompts = [chunk[index]["model_prompt"] for index in indices]
                try:
                    batch_answers = self.infer_batch(batch_prompts)
                    if not isinstance(batch_answers, (list, tuple)) or len(batch_answers) != len(indices) or any(
                        not isinstance(answer, str) for answer in batch_answers
                    ):
                        raise ValueError("batch inference returned an invalid result list")
                    dispatch_sizes.append(len(indices))
                except Exception as exc:  # noqa: BLE001 -- fall back to the established single-request route.
                    fallback_reason = f"{type(exc).__name__}: {exc}"[:300]
                    fallback_single_count += len(indices)
                    batch_answers = [self.infer(prompt) for prompt in batch_prompts]
                generated.update(zip(indices, batch_answers))
                offset += len(indices)
            answers = []
            for index, row in enumerate(chunk):
                answer = generated.get(index)
                if answer is None:
                    answer = self._unsupported_input_message(row["coverage"])
                if self.memory_first:
                    answer, actions = self._process_model_memory_actions(
                        answer, row["reasoner"], row["controller"],
                        enabled=row["supported"] and row.get("action_channel_enabled", False),
                        continuation_prompt=row["model_prompt"],
                    )
                    row["reasoner"].complete(answer)
                    row["model_actions"] = actions
                else:
                    row["model_actions"] = []
                answers.append(answer)
            return answers, len(active), fallback_reason, dispatch_sizes, fallback_single_count

        answers: list[str] = []
        batch_sizes: list[int] = []
        fallback_reasons: list[str] = []
        supported_count = 0
        fallback_single_count = 0
        last_reasoner = None
        last_controller = None
        last_coverage = None
        last_model_actions = []
        starts = list(range(0, len(normalized), max_batch_size))
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dcm-memory-prefetch") as pool:
            current = prepare_chunk(starts[0])
            for chunk_index, start in enumerate(starts):
                next_future = (
                    pool.submit(prepare_chunk, starts[chunk_index + 1])
                    if chunk_index + 1 < len(starts) else None
                )
                chunk_answers, active_count, fallback, dispatch_sizes, fallback_count = infer_chunk(current)
                supported_count += active_count
                fallback_single_count += fallback_count
                batch_sizes.extend(dispatch_sizes)
                if fallback:
                    fallback_reasons.append(fallback)
                # Wait for next preparation before writing history, avoiding a
                # read/write race in MarkdownHistoryCache while still overlapping
                # that preparation with the previous GPU/CPU inference call.
                next_chunk = next_future.result() if next_future is not None else None
                for row, answer in zip(current, chunk_answers):
                    self.markdown_cache.append_session(row["prompt"], answer)
                    self.history.append((row["prompt"], answer))
                    if self.curiosity_enabled:
                        self._curiosity_pulse(row["prompt"], answer)
                    last_reasoner = row["reasoner"]
                    last_controller = row["controller"]
                    last_coverage = row["coverage"]
                    last_model_actions = row.get("model_actions", [])
                answers.extend(chunk_answers)
                current = next_chunk if next_chunk is not None else []

        self.markdown_cache.auto_consolidate()
        self.history = self.history[-8:]
        self.turn_count += len(normalized)
        self.last_prompt, self.last_answer = normalized[-1], answers[-1]
        self.last_input_coverage = last_coverage
        self.last_model_memory_actions = last_model_actions
        if self.memory_first and last_reasoner is not None:
            self.reasoner = last_reasoner
            self.workspace = last_reasoner.workspace
            self.reallocation_controller = last_controller
        self.last_batch_metadata = {
            "used": bool(batch_sizes),
            "batch_sizes": batch_sizes,
            "request_count": len(normalized),
            "fallback": "; ".join(fallback_reasons) if fallback_reasons else None,
            "supported_count": supported_count,
            "unsupported_count": len(normalized) - supported_count,
            "fallback_single_count": fallback_single_count,
            "overlap_used": len(starts) > 1,
            "overlap_strategy": "prepare_next_chunk_during_current_inference",
        }
        return answers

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
