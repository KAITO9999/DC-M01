"""Token-aware sentence extraction and RECOMP-style selective compression."""
from __future__ import annotations

import math
import re
from typing import Any

from src.context_compression import lexical_terms, lossless_cleanup

_FENCED_RE = re.compile(r"(?ms)^[ \t]*([\x60]{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PROTECTED_RE = re.compile(
    r"(must|required|mandatory|do not|don't|never|禁止|必須|厳守|重要|制約|仕様|"
    r"error|traceback|0x[0-9a-f]+|https?://|\b\d+(?:\.\d+)?(?:%|x|K|MB|GB)?\b)",
    re.IGNORECASE,
)


def sentence_budget_trim(
    text: str,
    query: str,
    *,
    tokenizer: Any,
    max_tokens: int,
    mmr_lambda: float = 0.85,
) -> dict[str, Any]:
    """Select complete source sentences under the real tokenizer budget.

    Code fences and sentences carrying explicit requirements, numbers, URLs,
    errors or negations are mandatory. If mandatory content exceeds the budget,
    it is preserved and overflow is reported instead of being silently cut.
    """
    if not isinstance(text, str):
        raise TypeError("context must be a string")
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        raise ValueError("a real tokenizer with encode() is required")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if isinstance(mmr_lambda, bool) or not isinstance(mmr_lambda, (int, float)):
        raise TypeError("mmr_lambda must be numeric")
    if not math.isfinite(float(mmr_lambda)) or not 0.0 <= float(mmr_lambda) <= 1.0:
        raise ValueError("mmr_lambda must be within [0, 1]")

    cleaned, cleanup = lossless_cleanup(text)
    fenced_blocks: list[str] = []

    def shield_fence(match: re.Match[str]) -> str:
        marker = f"\x00CONTEXT_FENCE_{len(fenced_blocks)}\x00"
        fenced_blocks.append(match.group(0))
        return marker

    protected_text = _FENCED_RE.sub(shield_fence, cleaned)
    paragraphs = [
        part.strip() for part in re.split(r"\n\s*\n", protected_text) if part.strip()
    ]
    query_terms = lexical_terms(query)
    candidates: list[dict[str, Any]] = []
    for paragraph_index, paragraph in enumerate(paragraphs):
        is_fence = "\x00CONTEXT_FENCE_" in paragraph
        if is_fence:
            sentence_parts = [paragraph]
        else:
            sentence_parts = [
                sentence.strip() for sentence in _SENTENCE_SPLIT_RE.split(paragraph)
                if sentence.strip()
            ] or [paragraph]
        for sentence in sentence_parts:
            terms = lexical_terms(sentence)
            relevance = len(query_terms & terms) / max(1, len(query_terms)) if query_terms else 0.0
            protected = is_fence or bool(_PROTECTED_RE.search(sentence))
            cost = len(tokenizer.encode(sentence))
            candidates.append({
                "index": len(candidates),
                "paragraph_index": paragraph_index,
                "text": sentence,
                "terms": terms,
                "relevance": relevance,
                "protected": protected,
                "tokens": cost,
            })

    if not candidates:
        return {
            "text": "", "selected_sentences": 0, "total_sentences": 0,
            "token_count": 0, "max_tokens": max_tokens, "tokens_over_budget": 0,
            "protected_content_exceeds_budget": False, "trimmed": False,
            "method": "sentence_budget_mmr_extractive",
            "lossy": False, "cleanup": cleanup,
        }

    selected: set[int] = set()
    used_tokens = 0
    similarity_cache: dict[tuple[int, int], float] = {}
    mandatory = [item for item in candidates if item["protected"]]
    for item in mandatory:
        selected.add(item["index"])
        used_tokens += item["tokens"]

    remaining = [item for item in candidates if item["index"] not in selected]
    while remaining:
        best: dict[str, Any] | None = None
        best_score = float("-inf")
        for item in remaining:
            if query_terms and item["relevance"] <= 0.0 and not item["protected"]:
                continue
            if used_tokens + item["tokens"] > max_tokens:
                continue
            redundancy = 0.0
            for selected_index in selected:
                pair_key = (
                    (item["index"], selected_index)
                    if item["index"] < selected_index
                    else (selected_index, item["index"])
                )
                similarity = similarity_cache.get(pair_key)
                if similarity is None:
                    other_terms = candidates[selected_index]["terms"]
                    intersection = len(item["terms"] & other_terms)
                    union_size = len(item["terms"]) + len(other_terms) - intersection
                    similarity = intersection / union_size if union_size else 0.0
                    similarity_cache[pair_key] = similarity
                redundancy = max(redundancy, similarity)
            score = (
                float(mmr_lambda) * item["relevance"]
                - (1.0 - float(mmr_lambda)) * redundancy
            )
            score = score / max(1, item["tokens"]) ** 0.35
            if score > best_score or (
                score == best_score and best is not None and item["index"] < best["index"]
            ):
                best, best_score = item, score
        if best is None:
            break
        selected.add(best["index"])
        used_tokens += best["tokens"]
        remaining.remove(best)

    selected_items = [item for item in candidates if item["index"] in selected]
    output = "\n".join(item["text"] for item in selected_items)
    for index, block in enumerate(fenced_blocks):
        output = output.replace(f"\x00CONTEXT_FENCE_{index}\x00", block)
    actual_tokens = len(tokenizer.encode(output))

    while actual_tokens > max_tokens:
        removable = [item for item in selected_items if not item["protected"]]
        if not removable:
            break
        removable.sort(key=lambda item: (
            item["relevance"] / max(1, item["tokens"]) ** 0.35,
            item["index"],
        ))
        remove = removable[0]
        selected.remove(remove["index"])
        selected_items.remove(remove)
        output = "\n".join(item["text"] for item in selected_items)
        for index, block in enumerate(fenced_blocks):
            output = output.replace(f"\x00CONTEXT_FENCE_{index}\x00", block)
        actual_tokens = len(tokenizer.encode(output))

    return {
        "text": output,
        "selected_sentences": len(selected_items),
        "total_sentences": len(candidates),
        "protected_sentences": len(mandatory),
        "token_count": actual_tokens,
        "max_tokens": max_tokens,
        "tokens_over_budget": max(0, actual_tokens - max_tokens),
        "protected_content_exceeds_budget": sum(item["tokens"] for item in mandatory) > max_tokens
        or actual_tokens > max_tokens,
        "trimmed": len(selected_items) < len(candidates),
        "compression_ratio": actual_tokens / max(1, len(tokenizer.encode(cleaned))),
        "method": "sentence_budget_mmr_extractive",
        "lossy": len(selected_items) < len(candidates),
        "query_term_count": len(query_terms),
        "cleanup": cleanup,
    }


def recomp_extractive_compress(
    text: str,
    query: str,
    *,
    tokenizer: Any,
    max_tokens: int,
    min_relevance: float = 0.08,
    mmr_lambda: float = 0.85,
) -> dict[str, Any]:
    """Local extractive baseline inspired by RECOMP's selective augmentation.

    This is not the trained RECOMP model. It selects source sentences and
    returns an empty augmentation when no sentence supports the query.
    """
    if isinstance(min_relevance, bool) or not isinstance(min_relevance, (int, float)):
        raise TypeError("min_relevance must be numeric")
    if not 0.0 <= float(min_relevance) <= 1.0:
        raise ValueError("min_relevance must be within [0, 1]")
    report = sentence_budget_trim(
        text, query, tokenizer=tokenizer, max_tokens=max_tokens,
        mmr_lambda=mmr_lambda,
    )
    selected_terms = lexical_terms(report["text"])
    query_terms = lexical_terms(query)
    relevance = len(selected_terms & query_terms) / max(1, len(query_terms))
    if relevance < float(min_relevance) and not report["protected_sentences"]:
        return {
            **report, "text": "", "token_count": 0,
            "should_augment": False, "selective_empty_reason": "no_query_support",
            "method": "recomp_style_extractive_selective",
        }
    return {
        **report, "should_augment": bool(report["text"]),
        "method": "recomp_style_extractive_selective",
        "selective_empty_reason": None,
    }


__all__ = ["recomp_extractive_compress", "sentence_budget_trim"]
