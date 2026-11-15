"""Lossless early cleanup and query-aware, reversible context trimming."""
from __future__ import annotations

import re
from typing import Any

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")
_FENCED_BLOCK_RE = re.compile(r"(?ms)^[ \t]*([\x60]{3,}|~{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_FENCE_RE = re.compile(r"^\s*([\x60]{3,}|~{3,})")

def lexical_term_stream(text: str) -> list[str]:
    """Extract frequency-preserving English tokens and Japanese/CJK bigrams.

    Unlike lexical_terms(), this stream retains repeated occurrences and is
    suitable for BM25 indexing. Tokens are deterministic and space-separable.
    """
    terms: list[str] = []

    def add_cjk(run: str) -> None:
        if len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[index:index + 2] for index in range(len(run) - 1))

    for token in _TOKEN_RE.findall(text.casefold()):
        matches = list(_CJK_RE.finditer(token))
        if not matches:
            terms.append(token)
            continue
        cursor = 0
        for match in matches:
            prefix = token[cursor:match.start()]
            if prefix:
                terms.append(prefix)
            add_cjk(match.group())
            cursor = match.end()
        suffix = token[cursor:]
        if suffix:
            terms.append(suffix)
    return terms


def lexical_terms(text: str) -> set[str]:
    """Extract unique terms for overlap/set-based retrieval."""
    return set(lexical_term_stream(text))


def query_overlap(text: str, query: str) -> float:
    query_terms = lexical_terms(query)
    if not query_terms:
        return 0.0
    return len(query_terms & lexical_terms(text)) / len(query_terms)


def token_coverage(text: str, tokenizer: Any | None) -> dict[str, Any]:
    if tokenizer is None:
        return {"known_ratio": None, "unknown_count": None, "token_count": None}
    ids = tokenizer.encode(text)
    unknown_id = getattr(tokenizer, "unk_id", 3)
    unknown = sum(int(item) == unknown_id for item in ids)
    total = len(ids)
    return {"known_ratio": (total - unknown) / total if total else 1.0,
            "unknown_count": unknown, "token_count": total}

def lossless_cleanup(text: str) -> tuple[str, dict[str, Any]]:
    if not isinstance(text, str):
        raise TypeError("context must be a string")
    source = text.splitlines()
    cleaned: list[str] = []
    in_fence = False
    fence_char = None
    blank_run = 0
    for line in source:
        marker = _FENCE_RE.match(line)
        if marker:
            fence = marker.group(1)
            if not in_fence:
                in_fence, fence_char = True, fence[0]
            elif fence[0] == fence_char:
                in_fence, fence_char = False, None
        if in_fence:
            cleaned.append(line)
            continue
        normalized = line.rstrip()
        if not normalized.strip():
            blank_run += 1
            if blank_run > 1:
                continue
            cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(normalized)
    output = "\n".join(cleaned).strip()
    original_bytes = len(text.encode("utf-8"))
    compact_bytes = len(output.encode("utf-8"))
    return output, {"stage": "lossless_cleanup", "original_bytes": original_bytes,
                    "compressed_bytes": compact_bytes, "bytes_saved": max(0, original_bytes - compact_bytes),
                    "compression_ratio": compact_bytes / max(1, original_bytes), "lossy": False}

def deduplicate_exact_paragraphs(text: str) -> tuple[str, dict[str, Any]]:
    """Compress repeated non-code paragraphs while retaining occurrence counts.

    Exact text archives remain untouched. For model context only, a repeated
    paragraph is kept once with a compact multiplicity marker. Fenced code is
    never deduplicated because repeated examples may be independent evidence.
    """
    if not isinstance(text, str):
        raise TypeError("context must be a string")
    cleaned, cleanup = lossless_cleanup(text)
    fenced: list[str] = []

    def protect(match: re.Match[str]) -> str:
        marker = f"\x00DEDUP_FENCE_{len(fenced)}\x00"
        fenced.append(match.group(0))
        return marker

    protected = _FENCED_BLOCK_RE.sub(protect, cleaned)
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", protected) if part.strip()]
    counts: dict[str, int] = {}
    order: list[str] = []
    for paragraph in paragraphs:
        if paragraph in counts:
            counts[paragraph] += 1
        else:
            counts[paragraph] = 1
            order.append(paragraph)
    output_parts = [
        paragraph if counts[paragraph] == 1 else f"{paragraph}\n[identical paragraph repeated {counts[paragraph]} times]"
        for paragraph in order
    ]
    output = "\n\n".join(output_parts)
    for index, block in enumerate(fenced):
        output = output.replace(f"\x00DEDUP_FENCE_{index}\x00", block)
    before = len(cleaned.encode("utf-8"))
    after = len(output.encode("utf-8"))
    return output, {
        **cleanup, "stage": "exact_paragraph_deduplication", "original_bytes": before,
        "compressed_bytes": after, "bytes_saved": max(0, before - after),
        "compression_ratio": after / max(1, before), "lossy": True,
        "duplicate_paragraph_count": sum(count - 1 for count in counts.values()),
        "deduplicated_groups": sum(count > 1 for count in counts.values()),
        "fenced_code_blocks_preserved": len(fenced),
        "frequency_signal_preserved": True,
        "archive_source_modified": False,
    }


def query_aware_trim(text: str, query: str, *, keep_ratio: float = 0.7) -> tuple[str, dict[str, Any]]:
    if not 0.1 <= keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be within [0.1, 1.0]")
    cleaned, base = lossless_cleanup(text)
    if not query.strip() or keep_ratio >= 1.0:
        return cleaned, {**base, "stage": "cost_benefit_no_trim", "lossy": False}
    fenced_blocks: list[str] = []

    def protect_fence(match: re.Match[str]) -> str:
        marker = f"\x00FENCED_BLOCK_{len(fenced_blocks)}\x00"
        fenced_blocks.append(match.group(0))
        return marker

    protected_text = _FENCED_BLOCK_RE.sub(protect_fence, cleaned)
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", protected_text) if part.strip()]
    if len(paragraphs) < 2:
        return cleaned, {**base, "stage": "cost_benefit_no_trim", "lossy": False}
    query_terms = lexical_terms(query)
    scored = []
    for index, paragraph in enumerate(paragraphs):
        overlap = (
            len(query_terms & lexical_terms(paragraph)) / max(1, len(query_terms))
            if query_terms else 0.0
        )
        protected = bool(
            "\x00FENCED_BLOCK_" in paragraph
            or re.search(
                r"(must|required|禁止|必須|重要|注意|仕様|厳守|exclusiv|error|traceback|0x[0-9a-f]+|\d{2,})",
                paragraph, re.IGNORECASE,
            )
        )
        score = overlap + (0.25 if protected else 0.0) + (0.05 if index == len(paragraphs) - 1 else 0.0)
        scored.append((score, index, paragraph, protected))
    target_bytes = max(1, int(len(cleaned.encode("utf-8")) * keep_ratio))
    kept_indices: set[int] = set()
    used = 0
    for score, index, paragraph, protected in sorted(
        scored, key=lambda row: (row[0], row[3], -row[1]), reverse=True
    ):
        size = len(paragraph.encode("utf-8")) + 2
        if protected or used + size <= target_bytes or not kept_indices:
            kept_indices.add(index)
            used += size
    trimmed = "\n\n".join(
        paragraph for index, paragraph in enumerate(paragraphs) if index in kept_indices
    )
    for index, block in enumerate(fenced_blocks):
        trimmed = trimmed.replace(f"\x00FENCED_BLOCK_{index}\x00", block)
    compressed_bytes = len(trimmed.encode("utf-8"))
    return trimmed, {
        **base,
        "stage": "cost_benefit_trim",
        "kept_paragraphs": len(kept_indices),
        "total_paragraphs": len(paragraphs),
        "compressed_bytes": compressed_bytes,
        "compression_ratio": compressed_bytes / max(1, base["original_bytes"]),
        "lossy": len(kept_indices) < len(paragraphs),
        "protected_paragraphs": sum(1 for _, _, _, flag in scored if flag),
        "protected_code_blocks": len(fenced_blocks),
        "query_term_count": len(query_terms),
    }


def token_budget_trim(
    text: str,
    query: str,
    *,
    tokenizer: Any | None,
    max_tokens: int,
) -> dict[str, Any]:
    """Trim context to a real tokenizer budget while protecting code and constraints.

    If protected content alone exceeds the budget, it is kept and the overflow
    is explicitly reported. Token counts are never guessed when no tokenizer is
    available.
    """
    if not isinstance(text, str):
        raise TypeError("context must be a string")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        unchanged, cleanup = lossless_cleanup(text)
        return {
            "text": unchanged,
            "token_count": token_coverage(unchanged, None),
            "max_tokens": max_tokens,
            "budget_exceeded_by_protected": False,
            "trimmed": False,
            "reason": "tokenizer_unavailable_no_lossy_trim",
            "cleanup": cleanup,
        }

    cleaned, cleanup = lossless_cleanup(text)
    deduplicated, deduplication = deduplicate_exact_paragraphs(cleaned)
    fenced: list[str] = []

    def protect(match: re.Match[str]) -> str:
        marker = f"\x00TOKEN_FENCE_{len(fenced)}\x00"
        fenced.append(match.group(0))
        return marker

    protected = _FENCED_BLOCK_RE.sub(protect, deduplicated)
    paragraphs = [
        part.strip()
        for part in re.split(r"\n\s*\n", protected)
        if part.strip()
    ]
    if not paragraphs:
        return {
            "text": cleaned,
            "token_count": {"token_count": len(tokenizer.encode(cleaned)), "exact": True, "tokenizer": type(tokenizer).__name__},
            "max_tokens": max_tokens,
            "budget_exceeded_by_protected": False,
            "trimmed": False,
            "reason": "empty_context",
            "cleanup": cleanup,
        }

    query_terms = lexical_terms(query)
    scored: list[dict[str, Any]] = []
    for index, paragraph in enumerate(paragraphs):
        terms = lexical_terms(paragraph)
        overlap = (
            len(query_terms & terms) / max(1, len(query_terms))
            if query_terms else 0.0
        )
        contains_fence = "\x00TOKEN_FENCE_" in paragraph
        protected_rule = bool(re.search(
            r"(must|required|mandatory|禁止|必須|厳守|重要|仕様|制約|exclusiv|error|traceback|0x[0-9a-f]+|\d{2,})",
            paragraph,
            re.IGNORECASE,
        ))
        is_protected = contains_fence or protected_rule
        score = overlap + (0.35 if protected_rule else 0.0)
        if index == 0:
            score += 0.04
        if index == len(paragraphs) - 1:
            score += 0.02
        # Score and budget the actual protected content, not the short marker
        # used internally to shield a code block from paragraph processing.
        expanded_paragraph = paragraph
        for fence_index, block in enumerate(fenced):
            expanded_paragraph = expanded_paragraph.replace(
                f"\x00TOKEN_FENCE_{fence_index}\x00", block,
            )
        scored.append({
            "index": index,
            "paragraph": paragraph,
            "tokens": len(tokenizer.encode(expanded_paragraph)),
            "score": score,
            "protected": is_protected,
            "relevant": overlap > 0.0,
        })

    selected: set[int] = set()
    used = 0
    mandatory = [row for row in scored if row["protected"]]
    for row in mandatory:
        selected.add(row["index"])
        used += row["tokens"]

    # Query-relevant paragraphs are preferred, but not forced over budget.
    priority = sorted(
        (row for row in scored if row["index"] not in selected),
        key=lambda row: (row["relevant"], row["score"], -row["index"]),
        reverse=True,
    )
    for row in priority:
        if used + row["tokens"] <= max_tokens:
            selected.add(row["index"])
            used += row["tokens"]

    # If nothing fits, keep the single highest-value unit rather than returning
    # an empty context. The overflow state remains explicit.
    if not selected and scored:
        best = max(scored, key=lambda row: (row["score"], -row["index"]))
        selected.add(best["index"])
        used = best["tokens"]

    output = "\n\n".join(
        row["paragraph"] for row in scored if row["index"] in selected
    )
    for index, block in enumerate(fenced):
        output = output.replace(f"\x00TOKEN_FENCE_{index}\x00", block)
    actual_count = len(tokenizer.encode(output))
    protected_cost = sum(row["tokens"] for row in mandatory)
    return {
        "text": output,
        "token_count": {"token_count": actual_count, "exact": True, "tokenizer": type(tokenizer).__name__},
        "max_tokens": max_tokens,
        "budget_exceeded_by_protected": protected_cost > max_tokens,
        "trimmed": len(selected) < len(paragraphs),
        "selected_paragraphs": len(selected),
        "total_paragraphs": len(paragraphs),
        "protected_paragraphs": len(mandatory),
        "protected_token_count": protected_cost,
        "actual_token_count": actual_count,
        "tokens_over_budget": max(0, actual_count - max_tokens),
        "reason": (
            "protected_content_exceeds_budget"
            if protected_cost > max_tokens
            else "token_budget_applied"
        ),
        "cleanup": cleanup,
        "deduplication": deduplication,
    }


def prepare_intake_context(
    text: str,
    query: str,
    *,
    tokenizer: Any,
    budget_settings: Any,
    selection_strategy: str = "paragraph",
) -> dict[str, Any]:
    """Read a larger source window, then condense it to the model input budget.

    The paragraph selector remains the compatibility default. Sentence-level
    extractive selection is an opt-in candidate until paired downstream tests
    establish a consistent quality and latency advantage.
    """
    if selection_strategy not in {"paragraph", "sentence"}:
        raise ValueError("selection_strategy must be paragraph or sentence")
    raw_budget = int(budget_settings.raw_intake_tokens)
    model_budget = int(budget_settings.input_tokens)

    def trim(value: str, budget: int) -> dict[str, Any]:
        if selection_strategy == "paragraph":
            return token_budget_trim(
                value, query, tokenizer=tokenizer, max_tokens=budget
            )
        from src.foundations.memory.context_selection import sentence_budget_trim

        selected = sentence_budget_trim(
            value, query, tokenizer=tokenizer, max_tokens=budget,
        )
        return {
            "text": selected["text"],
            "token_count": {
                "token_count": selected["token_count"],
                "exact": True,
                "tokenizer": type(tokenizer).__name__,
            },
            "budget_exceeded_by_protected": selected["protected_content_exceeds_budget"],
            "trimmed": selected["trimmed"],
            "selection_diagnostics": selected,
        }

    intake = trim(text, raw_budget)
    handoff = trim(intake["text"], model_budget)
    return {
        "source_text": text,
        "intake_text": intake["text"],
        "handoff_text": handoff["text"],
        "raw_intake_budget": raw_budget,
        "model_input_budget": model_budget,
        "raw_intake_tokens": intake["token_count"],
        "handoff_tokens": handoff["token_count"],
        "intake_overflow": intake["budget_exceeded_by_protected"],
        "handoff_overflow": handoff["budget_exceeded_by_protected"],
        "leverage": float(budget_settings.intake_leverage),
        "compression_ratio": (
            handoff["token_count"]["token_count"]
            / max(1, intake["token_count"]["token_count"])
        ),
        "selection_strategy": selection_strategy,
        "intake_selection_diagnostics": intake.get("selection_diagnostics"),
        "handoff_selection_diagnostics": handoff.get("selection_diagnostics"),
        "method": (
            "two_stage_token_budget_lexical_structure_preserving"
            if selection_strategy == "paragraph"
            else "two_stage_token_budget_sentence_mmr_extractive"
        ),
        "semantic_blur_applied": False,
    }


def workbench_compress_output(
    draft_text: str,
    query: str,
    *,
    tokenizer: Any,
    output_tokens: int,
    draft_leverage: float = 2.0,
    max_leverage: float = 4.0,
) -> dict[str, Any]:
    """Compress a completed draft and report consistency diagnostics.

    The diagnostic reward/penalty is intentionally not wired to model training;
    a tool or external reviewer must validate semantic consistency first.
    """
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int) or output_tokens < 1:
        raise ValueError("output_tokens must be positive")
    if (
        isinstance(draft_leverage, bool)
        or not isinstance(draft_leverage, (int, float))
        or not 1.0 <= float(draft_leverage) <= float(max_leverage) <= 4.0
    ):
        raise ValueError("draft_leverage must be in [1, max_leverage <= 4]")
    draft_budget = round(output_tokens * float(draft_leverage))
    expanded = token_budget_trim(
        draft_text, query, tokenizer=tokenizer, max_tokens=draft_budget
    )
    compressed = token_budget_trim(
        expanded["text"], query, tokenizer=tokenizer, max_tokens=output_tokens
    )

    def protected_atoms(value: str) -> set[str]:
        code = {match.group(0) for match in _FENCED_BLOCK_RE.finditer(value)}
        urls = set(re.findall(r"https?://[^\s)\]>]+", value))
        numbers = set(re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:%|x|K|MB|GB)?", value))
        return code | urls | numbers

    original_atoms = protected_atoms(draft_text)
    retained_atoms = protected_atoms(compressed["text"])
    missing_atoms = sorted(original_atoms - retained_atoms)
    before = int(token_coverage(draft_text, tokenizer)["token_count"])
    after = int(compressed["token_count"]["token_count"])
    coverage = (
        len(retained_atoms.intersection(original_atoms)) / len(original_atoms)
        if original_atoms else 1.0
    )
    compression_ratio = after / max(1, before)
    # Small diagnostics only. Not a training reward and not proof of semantic equivalence.
    integrity_penalty = min(0.1, 0.02 * len(missing_atoms))
    size_penalty = 0.01 if compressed["tokens_over_budget"] else 0.0
    diagnostic_reward = max(0.0, min(0.05, 0.05 * coverage * (1.0 - compression_ratio)))
    return {
        "text": compressed["text"],
        "draft_text": expanded["text"],
        "draft_budget": draft_budget,
        "output_budget": output_tokens,
        "draft_tokens": expanded["token_count"],
        "output_tokens": compressed["token_count"],
        "compression_ratio": compression_ratio,
        "protected_atom_coverage": coverage,
        "missing_protected_atoms": missing_atoms,
        "integrity_penalty": integrity_penalty,
        "budget_penalty": size_penalty,
        "diagnostic_reward": diagnostic_reward,
        "diagnostic_only": True,
        "semantic_equivalence_verified": False,
        "budget_exceeded_by_protected": compressed["budget_exceeded_by_protected"],
        "target_exactness_required": False,
    }
