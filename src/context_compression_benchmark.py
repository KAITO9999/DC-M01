"""Deterministic, low-cost comparison of archive and model-context compression.

Archive codecs are measured separately from prompt compression: compressed binary
blobs are never forwarded to the language model as if they were readable tokens.
"""
from __future__ import annotations

import bz2
import json
import lzma
import time
import zlib
from collections.abc import Callable
from typing import Any

from src.context_compression import (
    deduplicate_exact_paragraphs,
    lossless_cleanup,
    token_budget_trim,
)


def _measure(name: str, source: str, transform: Callable[[str], Any], required_facts: list[str], *,
             domain: str, decode: Callable[[Any], str] | None = None) -> dict[str, Any]:
    started = time.perf_counter_ns()
    transformed = transform(source)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    if isinstance(transformed, tuple):
        payload, details = transformed
    else:
        payload, details = transformed, {}
    if isinstance(payload, str):
        encoded_bytes = len(payload.encode("utf-8"))
        readable_output = payload
    else:
        encoded_bytes = len(payload)
        readable_output = decode(payload) if decode is not None else ""
    source_bytes = len(source.encode("utf-8"))
    retained = sum(fact.casefold() in readable_output.casefold() for fact in required_facts)
    missing_facts = [fact for fact in required_facts if fact.casefold() not in readable_output.casefold()]
    retention = retained / max(1, len(required_facts))
    return {
        "name": name, "domain": domain,
        "source_bytes": source_bytes, "compressed_bytes": encoded_bytes,
        "compression_ratio": encoded_bytes / max(1, source_bytes),
        "bytes_saved": max(0, source_bytes - encoded_bytes),
        "information_retention": retention,
        "retained_facts": retained, "required_facts": len(required_facts),
        "missing_facts": missing_facts,
        "transform_cpu_ms": round(elapsed_ms, 5),
        "transform_speed_bytes_per_second": round(source_bytes / max(elapsed_ms / 1000, 1e-9), 2),
        "lossless_roundtrip": (decode(payload) == source) if decode is not None else None,
        "details": details,
    }


def benchmark_context_compression(text: str | None = None, query: str = "Qwen ALPHA-731 memory checklist") -> dict[str, Any]:
    """Compare representative algorithms without external dependencies or large allocations."""
    source = text if text is not None else (
        "DC-M01 Memory Checklist: ALPHA-731 を記憶し、後続の質問で再現できること。\n\n"
        "KV cache uses 512 MiB units and is bounded by MemFree, reclaimable memory, and MemAvailable.\n\n"
        "Execution exclusivity 0.9 reduces positive reward to 1%; at 1.0 reward is zero.\n\n"
        "The same checklist must be used before web search is unlocked.\n\n"
        "Qwen memory recall uses the exact llama.cpp tokenizer endpoint.\n\n"
        "DC-M01 Memory Checklist: ALPHA-731 を記憶し、後続の質問で再現できること。\n\n"
        "```python\nassert kv_budget >= 512 * 1024 * 1024\nprint('ALPHA-731')\n```\n\n"
        "Reference URL: https://example.invalid/dc-m01-memory\n"
    )
    required_facts = ["ALPHA-731", "512 MiB", "execution exclusivity", "web search"]
    rows: list[dict[str, Any]] = []

    rows.append(_measure("raw_text", source, lambda value: value, required_facts, domain="prompt_text"))
    rows.append(_measure("lossless_cleanup", source, lossless_cleanup, required_facts, domain="prompt_text"))
    rows.append(_measure("exact_paragraph_dedup", source, deduplicate_exact_paragraphs,
                         required_facts, domain="prompt_text"))
    rows.append(_measure(
        "dedup_plus_query_budget", source,
        lambda value: (lambda result: (result["text"], {
            "trimmed": result["trimmed"], "token_count": result["token_count"],
            "deduplication": result.get("deduplication", {}),
            "protected_budget_overflow": result["budget_exceeded_by_protected"],
        }))(token_budget_trim(value, query, tokenizer=_ByteTokenCounter(),
                               max_tokens=max(256, int(len(value.encode("utf-8")) * 0.70)))),
        required_facts, domain="prompt_text",
    ))

    for name, level, compressor, decompressor in (
        ("zlib_level_1", 1, zlib.compress, zlib.decompress),
        ("zlib_level_6", 6, zlib.compress, zlib.decompress),
        ("zlib_level_9", 9, zlib.compress, zlib.decompress),
        ("bz2_level_9", 9, bz2.compress, bz2.decompress),
        ("lzma_preset_3", 3, lzma.compress, lzma.decompress),
    ):
        codec = (lambda value, c=compressor, lv=level: c(value.encode("utf-8"), lv)
                 if c is not lzma.compress else c(value.encode("utf-8"), preset=lv))
        decoder = lambda payload, d=decompressor: d(payload).decode("utf-8")
        rows.append(_measure(name, source, codec, required_facts, domain="archive_binary", decode=decoder))

    prompt_rows = [row for row in rows if row["domain"] == "prompt_text"]
    eligible_prompt_rows = [row for row in prompt_rows if row["information_retention"] == 1.0]
    # User priority: compression efficiency > retention > transformation load > speed.
    ranked = sorted(prompt_rows, key=lambda row: (
        row["compression_ratio"], -row["information_retention"],
        row["transform_cpu_ms"], -row["transform_speed_bytes_per_second"],
    ))
    archive_rows = [row for row in rows if row["domain"] == "archive_binary"]
    return {
        "schema_version": 1,
        "benchmark": "context_compression_comparison",
        "query": query,
        "source_bytes": len(source.encode("utf-8")),
        "required_facts": required_facts,
        "prompt_compression_ranking": [row["name"] for row in ranked],
        "eligible_full_retention_ranking": [row["name"] for row in sorted(eligible_prompt_rows, key=lambda row: (
            row["compression_ratio"], row["transform_cpu_ms"],
            -row["transform_speed_bytes_per_second"],
        ))],
        "archive_codecs_are_not_prompt_candidates": True,
        "archive_lossless_all_pass": all(row["lossless_roundtrip"] for row in archive_rows),
        "results": rows,
        "decision": ("keep_exact_paragraph_dedup_plus_query_trim_only_when_all_required_facts_survive"
                     if eligible_prompt_rows else "keep_lossless_context_until_full_retention_is_proven"),
        "limitations": [
            "ByteTokenCounter is a deterministic stress counter, not the Qwen tokenizer.",
            "Required-fact retention is lexical and cannot prove semantic equivalence.",
            "Archive codecs improve storage bytes, not model input tokens or KV cache.",
        ],
    }


class _ByteTokenCounter:
    """Stable byte-ish tokenizer used only for deterministic local stress tests."""

    unk_id = -1

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


def main() -> None:
    print(json.dumps(benchmark_context_compression(), ensure_ascii=False, indent=2))


__all__ = ["benchmark_context_compression"]


if __name__ == "__main__":
    main()
