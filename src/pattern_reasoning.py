"""Memory-region staged reasoning with tokenizer-aware dynamic input/output gating."""
from __future__ import annotations

import re
from typing import Any

from src.context_compression import lossless_cleanup, query_aware_trim, token_coverage
from src.foundations.memory.reasoning import MemoryReasoningCore
from src.foundations.memory.workspace import MemoryWorkspace
from src.memory_reallocation import MemoryReallocationController

_WORDS = re.compile(r"[\w]+", re.UNICODE)


class MemoryRegionReasoner:
    """Prepare input, select compatible context, then commit output through slots."""

    MAX_CONTEXT_CELL_BYTES = MemoryReasoningCore.MAX_CELL_TEXT_BYTES

    def __init__(self, workspace: MemoryWorkspace,
                 reallocator: MemoryReallocationController,
                 tokenizer: Any | None = None, memory_executor: Any | None = None):
        self.workspace = workspace
        self.reallocator = reallocator
        self.tokenizer = tokenizer
        self.memory_core = MemoryReasoningCore(memory_executor)
        self.last_trace: list[dict[str, Any]] = []

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {part.casefold() for part in _WORDS.findall(text) if len(part) > 1}

    def _transition(self, layout: str, phase: str, evidence: list[str]) -> None:
        if self.workspace.layout_name != layout:
            self.reallocator.apply_action({
                "action": "reconfigure_layout",
                "layout": layout,
                "justification": f"Advance the memory-region pipeline to {phase}.",
                "evidence": evidence[:8] or [f"phase={phase}"],
                "expected_effect": "Reorder logical slots while preserving their values.",
            }, actor="policy")
        self.last_trace.append({
            "phase": phase,
            "layout": self.workspace.layout_name,
            "occupied_slots": self.workspace.describe()["occupied"],
            "evidence": evidence[:8],
        })

    def prepare(self, prompt: str,
                history: list[tuple[str, str] | tuple[str, str, float]]) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        self.last_trace = []
        raw_prompt = prompt.strip()
        clean_prompt, cleanup = lossless_cleanup(raw_prompt)
        if len(clean_prompt.encode("utf-8")) > self.MAX_CONTEXT_CELL_BYTES:
            raise ValueError("prompt exceeds the 16 KiB memory-graph cell limit")
        prompt_coverage = token_coverage(clean_prompt, self.tokenizer)
        prompt_supported = prompt_coverage["unknown_count"] in (None, 0)
        self.workspace.write("prompt", clean_prompt)
        self.workspace.write("metadata", {
            "phase": "ingest", "raw_bytes": len(raw_prompt.encode("utf-8")),
            "token_coverage": prompt_coverage,
        })
        self._transition("context_first", "ingest", [f"prompt_bytes={cleanup['original_bytes']}"])

        query_terms = self._terms(clean_prompt)
        candidates = []
        history_rejected_oov = 0
        history_rejected_oversize = 0
        for item in history[-8:]:
            question, answer = item[:2]
            importance = float(item[2]) if len(item) >= 3 else 0.5
            # The model's input alphabet is fixed by the training corpus. Do not
            # add natural-language role markers or separators outside that alphabet.
            text = f"{question} {answer}"
            if len(text.encode("utf-8")) > MemoryRegionReasoner.MAX_CONTEXT_CELL_BYTES:
                history_rejected_oversize += 1
                continue
            coverage = token_coverage(text, self.tokenizer)
            if coverage["unknown_count"] not in (None, 0):
                history_rejected_oov += 1
                continue
            terms = self._terms(text)
            overlap = len(query_terms & terms) / max(1, len(query_terms))
            candidates.append({"text": text, "importance": importance, "overlap": overlap})
        selected_rows = self.memory_core.rank_contexts(clean_prompt, candidates, limit=3)
        ranked = [(float(row["score"]), str(row["text"]))
                  for row in self.memory_core.last_scores]
        selected = [str(row["text"]) for row in selected_rows]
        context_raw = " ".join(selected)
        prompt_bytes = len(clean_prompt.encode("utf-8"))
        context_budget = max(0, MemoryRegionReasoner.MAX_CONTEXT_CELL_BYTES - prompt_bytes - 1)
        if context_raw and context_budget > 0:
            context_clean, context_stats = query_aware_trim(
                context_raw, clean_prompt, keep_ratio=0.75
            )
            if len(context_clean.encode("utf-8")) > context_budget:
                context_clean, compact_stats = query_aware_trim(
                    context_raw, clean_prompt, keep_ratio=0.25
                )
                if len(context_clean.encode("utf-8")) > context_budget:
                    context_clean = ""
                    context_stats = {
                        "stage": "context_dropped_prompt_budget",
                        "original_bytes": len(context_raw.encode("utf-8")),
                        "compressed_bytes": 0, "compression_ratio": 0.0,
                        "lossy": True, "prompt_preserved": True,
                    }
                else:
                    context_stats = compact_stats
        elif context_raw:
            context_clean = ""
            context_stats = {
                "stage": "context_dropped_prompt_budget",
                "original_bytes": len(context_raw.encode("utf-8")),
                "compressed_bytes": 0, "compression_ratio": 0.0,
                "lossy": True, "prompt_preserved": True,
            }
        else:
            context_clean, context_stats = "", {
                "stage": "no_context", "original_bytes": 0, "compressed_bytes": 0,
                "compression_ratio": 1.0, "lossy": False,
            }
        self.workspace.write("context", context_clean)
        self.workspace.write("scratch", {
            "context_scores": [round(score, 4) for score, _ in ranked[:3]],
            "context_stats": context_stats,
            "history_rejected_oov": history_rejected_oov,
            "history_rejected_oversize": history_rejected_oversize,
        })
        self._transition("task_packed", "attend", [
            f"history_candidates={len(ranked)}",
            f"selected={len(selected)}",
            f"context_bytes={len(context_clean.encode('utf-8'))}",
            f"history_rejected_oov={history_rejected_oov}",
        ])

        routed = self.memory_core.compose_prompt(context_clean)
        plan = {
            "phases": ["ingest", "attend", "memory_compose", "assemble", "verify"],
            "input_channel": "prompt+selected_context",
            "output_channel": "answer_slot",
            "routing": "dynamic_content_gate_no_fixed_experts",
            "context_selected": len(selected),
            "history_rejected_oov": history_rejected_oov,
            "history_rejected_oversize": history_rejected_oversize,
            "input_token_coverage": prompt_coverage,
            "supported": prompt_supported,
            "reasoning_owner": "memory_graph",
            "memory_prompt_composed": True,
            "memory_executor": self.memory_core.inspect()["executor"],
            "memory_operations": sum(
                int(row.get("operation_count", 0)) for row in self.memory_core.last_trace
            ),
        }
        self.workspace.write("plan", plan)
        self.workspace.write("prompt", routed)
        self._transition("default", "assemble", [
            "input_channel=prompt", "output_channel=answer"
        ])
        return {
            "prompt": routed, "plan": plan,
            "context_stats": context_stats, "trace": list(self.last_trace),
            "token_coverage": prompt_coverage, "supported": prompt_supported,
            "memory_reasoning": self.memory_core.inspect(),
        }

    def complete(self, answer: str) -> dict[str, Any]:
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")
        self._transition("answer_first", "verify", [f"answer_chars={len(answer)}"])
        memory_verification = self.memory_core.commit_answer(answer)
        self.workspace.write("answer", answer)
        verified = self.workspace.read("answer") == answer and memory_verification["answer_verified"]
        verification = {
            "answer_slot_roundtrip": verified,
            "memory_graph_roundtrip": memory_verification["answer_verified"],
            "answer_nonempty": bool(answer.strip()),
        }
        self.workspace.write("metadata", {"phase": "complete", "verification": verification})
        self.last_trace.append({
            "phase": "complete", "layout": self.workspace.layout_name,
            "occupied_slots": self.workspace.describe()["occupied"],
            "verification": verification,
            "memory_graph": self.memory_core.inspect(),
        })
        if not verified:
            raise RuntimeError("logical answer region verification failed")
        return verification
