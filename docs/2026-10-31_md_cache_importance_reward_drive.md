# 2026-10-31 — Markdown history cache, importance retention and reward drive

## Markdown history cache
MarkdownHistoryCache is separate from KVStateCache and model hidden-state caches.

- Session records are written as Markdown under memory/md_cache/sessions/.
- Default retention is 30 days. retention_days=null means unlimited.
- Retrieval uses 0.55 * importance + 0.45 * query_overlap; age is only a retention boundary, not a relevance bonus.
- Importance defaults to 0.75 for code/research/design/implementation-like content and 0.35 otherwise; callers may set it explicitly.
- Completed artifacts are stored immutably at artifacts/KEY/VERSION.md. Reusing a version is rejected; the manifest stores SHA-256 and read verifies it.
- Artifact versions are excluded from session consolidation, so complete code/research results remain available for version-to-version inspection.

CLI:
```bash
npx DC-M md-cache list
npx DC-M md-cache retention 30
npx DC-M md-cache retention unlimited
npx DC-M md-cache put runtime-code v1 ./result.md --complete --importance 1.0
npx DC-M md-cache show runtime-code@v1
npx DC-M md-cache consolidate initial
npx DC-M md-cache consolidate middle
npx DC-M md-cache consolidate late
npx DC-M md-cache recent 8
```

## Importance-based staged retention
The active context uses importance, verified reward, workload and reuse rather than age-only decay.

- Initial: cutoff 0.05. Clearly low-importance session history is deactivated from retrieval; when gzip is smaller and round-trip verified, it is archived immediately.
- Middle: cutoff 0.30. Low-importance records are gzip-archived but remain retrievable.
- Late: cutoff 0.55. Low-importance archived sessions are excluded from active retrieval. Compressed originals remain recoverable.
- Completed versioned artifacts are preserved outside this pruning path.
- Retention expiry only removes a session from active retrieval; this implementation does not physically erase the archive.
- Runtime runs auto-consolidation after each response. The default pressure thresholds are 128 KiB (initial/middle boundary) and 512 KiB (middle/late boundary); the chosen stage changes by active Markdown-cache bytes, while each decision still ranks by importance. CLI also supports consolidate auto.

AdaptiveMemory now scores importance 0.50, positive verified reward 0.30, work units 0.12 and reuse 0.08. Age alone no longer reduces retrieval or eviction value. Its explicit transient-record rule remains the only initial hard-discard path.

## Reward drive and motivation score (v4)

The previous controller tied learning pressure to task-level net P/L. This made operating cost behave like a reward budget and allowed a negative balance to dominate the objective. In v4, operating cost remains visible as diagnostic telemetry, but it is excluded from motivation score and learning drive.

For each terminal task, the ledger updates global verified accuracy and streaks:

- Correct: 1 + 2.5 * accuracy^4 + min(2.0, 0.12 * correct_streak^1.2).
- Incorrect: -(1.25 + min(1.75, 0.25 * (incorrect_streak - 1)) + min(2.0, 0.15 * broken_correct_streak)).

The convex accuracy^4 term makes verified success increasingly valuable near 100%. A correct streak adds a capped bonus. A wrong answer resets that streak; the first miss also incurs a penalty proportional to the broken streak. Consecutive misses then escalate their penalty. This is a non-monetary motivation score, not currency or an execution budget.

The correction learning multiplier remains bounded to [1.0, 1.5] and is driven by accuracy deficit, current incorrect streak and positive motivation momentum. Compute cost and P/L do not reduce it. The multiplier is applied to verified supervised correction updates.

Ledger v4 adds motivation_score, current/best correct streak and current/best incorrect streak. It migrates v1-v3 ledgers without discarding legacy per-attempt history or existing task totals. Old task_balance and P/L fields remain for diagnostics and compatibility; they are no longer the objective.

The forecast now exposes both diagnostic P/L and a separate expected motivation-score curve, including the compact curve. Expected streak values are approximations in scenario forecasts; only real terminal task outcomes update the persistent streak counters.

This is a measurable optimization pressure, not evidence of model consciousness, autonomous goal selection, or a full policy-gradient system. The TinyCharGRU still learns through verified supervised corrections; the score changes the correction-learning multiplier, not the answer-generation policy itself.

## Staged reasoning / input-output separation
MemoryRegionReasoner continues to use the existing logical MemoryWorkspace and MemoryReallocationController:

1. Ingest prompt into logical input slots.
2. Retrieve Markdown history by query overlap and importance.
3. Attend/select context and prepare the model input.
4. Assemble the input and keep answer output in a separate answer slot.
5. Verify answer-slot round-trip.

The TinyCharGRU itself also has an attention_io_mode: causal multi-head attention is applied over GRU states using identity Q/K/V views, then a content gate mixes direct and attended streams. It adds no trainable Q/K/V projections and is not a full Transformer block. The gate is MoE-inspired dynamic mixing, not a bank of expert subnetworks or a trainable sparse MoE router.

## Limitations
- Markdown cache currently records prompt/answer sessions and exposes an explicit immutable artifact API. It does not automatically detect whether every arbitrary model response is a completed software release; users or a trusted caller must mark a version complete.
- Session archives remain recoverable after they leave the active prompt context.
- Motivation score and streak bonuses alter the correction-learning multiplier, but do not themselves select autonomous actions or implement PPO/GRPO.
- Pixel frame decoding and vision-model input remain separate from the scene-aware timestamp/frame-index planner.


## 2026-11-15 policy update

The original 30-day default is historical. Current Markdown history cache behavior defaults to unlimited retention; explicit `retention_days` remains available as an opt-in policy. Automatic consolidation is now driven by active bytes, accumulated new-session bytes, and observed device resource pressure rather than a one-hour timer. See `docs/2026-11-13_master-implementation-plan.md` section 1.4 and `docs/core_design_philosophy.md` section 7.2.1.
