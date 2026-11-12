"""SmolLM2 inference bridged to DC-M01's typed logical memory graph.

This adapter keeps model generation behind the existing GGUF inference boundary,
while DC-M01 owns observation, selected context, turn state, commit verification,
and persistent history. It does not claim to relocate GGUF weights or llama.cpp's
private KV cache in physical memory.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.context_compression import query_overlap
from src.foundations.memory.reasoning import MemoryReasoningCore
from src.foundations.memory.store import MemoryStore


class SmolMemoryRuntime:
    """Run bounded SmolLM2 generations through a persistent DC-M01 memory graph."""

    SNAPSHOT_NAME = "smol_memory_runtime"
    MAX_OBSERVATION_BYTES = 12 * 1024
    MAX_HISTORY = 8

    def __init__(
        self,
        *,
        infer: Callable[..., dict[str, Any]],
        memory_root: str | Path,
        model_id: str = "smollm2-360m-instruct-iq4_nl",
        backend: str = "cpu",
        max_new_tokens: int = 128,
        threads: int = 4,
    ) -> None:
        if not callable(infer):
            raise TypeError("infer must be callable")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if backend != "cpu":
            raise ValueError("SmolMemoryRuntime currently supports verified CPU inference only")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 256:
            raise ValueError("max_new_tokens must be an integer in [1, 256]")
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 16:
            raise ValueError("threads must be an integer in [1, 16]")
        self.infer = infer
        self.store = MemoryStore(memory_root)
        self.reasoning_core = MemoryReasoningCore(max_contexts=8, workbench_store=self.store)
        self.model_id = model_id.strip()
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        self.threads = threads
        self.turn_count = 0
        self.history: list[dict[str, Any]] = []
        try:
            saved = self.store.load_snapshot(self.SNAPSHOT_NAME)
        except FileNotFoundError:
            saved = None
        if saved is not None:
            if saved.get("schema_version") != 1 or saved.get("model_id") != self.model_id:
                raise ValueError("stored Smol memory snapshot schema/model mismatch")
            self.turn_count = int(saved.get("turn_count", 0))
            history = saved.get("history", [])
            if not isinstance(history, list) or any(not isinstance(row, dict) for row in history):
                raise ValueError("stored Smol memory history is invalid")
            self.history = history[-self.MAX_HISTORY :]

    @staticmethod
    def _json_safe_state(observed_state: Any) -> tuple[dict[str, Any], str]:
        if observed_state is None:
            observed_state = {"observation_status": "not_supplied"}
        if not isinstance(observed_state, dict):
            raise TypeError("observed_state must be a JSON-safe object")
        try:
            encoded = json.dumps(
                observed_state, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("observed_state must be a JSON-safe object") from exc
        if len(encoded.encode("utf-8")) > SmolMemoryRuntime.MAX_OBSERVATION_BYTES:
            raise ValueError("observed_state exceeds the 12 KiB byte limit")
        return json.loads(encoded), encoded

    def respond(
        self,
        prompt: str,
        *,
        observed_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        prompt = prompt.strip()
        if len(prompt.encode("utf-8")) > MemoryReasoningCore.MAX_CELL_TEXT_BYTES:
            raise ValueError("prompt exceeds the 16 KiB memory graph cell limit")
        state, state_json = self._json_safe_state(observed_state)

        candidates: list[dict[str, Any]] = [{
            "text": "Observed runtime state (host-provided, not model-inferred):\n" + state_json,
            "importance": 1.0,
            "overlap": max(0.25, query_overlap(state_json, prompt)),
        }]
        for row in self.history[-self.MAX_HISTORY :]:
            memory_text = f"Prior user request: {row['prompt']}\nPrior model response: {row['answer']}"
            candidates.append({
                "text": memory_text,
                "importance": float(row.get("importance", 0.6)),
                "overlap": query_overlap(memory_text, prompt),
            })

        core = self.reasoning_core
        selected = core.rank_contexts(prompt, candidates, limit=min(4, len(candidates)))
        context_text = "\n\n[Retrieved DC-M01 memory]\n".join(row["text"] for row in selected)
        assembled_prompt = core.compose_prompt(context_text)
        # State and history are selected and composed through the graph. Generation
        # remains the actual SmolLM2/llama.cpp inference, not a TinyCharGRU proxy.
        generation = self.infer(
            assembled_prompt,
            backend=self.backend,
            max_new_tokens=self.max_new_tokens,
            threads=self.threads,
        )
        answer = generation.get("text")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("empty SmolLM2 generation; turn was not committed")
        answer = answer.strip()
        commit = core.commit_answer(answer)

        next_turn = self.turn_count + 1
        history_row = {
            "turn": next_turn,
            "prompt": prompt,
            "answer": answer,
            "importance": 0.7,
            "observed_state": state,
            "timestamp_unix": time.time(),
        }
        next_history = (self.history + [history_row])[-self.MAX_HISTORY :]
        snapshot = {
            "schema_version": 1,
            "model_id": self.model_id,
            "turn_count": next_turn,
            "observed_state": state,
            "last_prompt": prompt,
            "last_assembled_prompt": assembled_prompt,
            "last_answer": answer,
            "memory_graph": core.inspect()["snapshot"],
            "memory_trace": core.inspect()["trace"],
            "history": next_history,
            "last_generation": {
                "backend_requested": generation.get("backend_requested", self.backend),
                "backend_actual": generation.get("backend_actual", self.backend),
                "execution_verified": generation.get("execution_verified"),
                "latency_ms": generation.get("latency_ms"),
                "encoding_status": generation.get("encoding_status"),
            },
        }
        self.store.save_snapshot(self.SNAPSHOT_NAME, snapshot)
        self.turn_count, self.history = next_turn, next_history
        return {
            "answer": answer,
            "turn": next_turn,
            "selected_memory_count": len(selected),
            "selected_memory": selected,
            "assembled_prompt": assembled_prompt,
            "memory_commit": commit,
            "memory_trace": core.inspect()["trace"],
            "generation": snapshot["last_generation"],
            "persistence": {"snapshot": self.SNAPSHOT_NAME, "verified": True},
            "claim": (
                "SmolLM2 generation is connected to DC-M01 logical memory selection, "
                "state observation, verified answer commit, and persisted turn history; "
                "llama.cpp internal KV-cache/physical memory relocation is not claimed."
            ),
        }
