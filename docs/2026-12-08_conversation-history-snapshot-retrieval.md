# Conversation History Snapshot Retrieval (CHSR)

> Updated: 2026-12-08  
> Status: **PLAN ONLY / NOT IMPLEMENTED**  
> Scope: conversation-history recall, distinct from model KV/state cache and INT-2 model-state snapshot discovery.

## 0. Decision

Add a **snapshot/tree-based approximate retrieval path for conversation history** by extending DC-M's existing shared retrieval and history contracts. Use SQLite for persistent metadata and rebuildable indexes, and use the existing Rust native boundary only for measured hot-path feature/tree comparison work.

This is **not** a new KV cache, canonical model-state snapshot manager, or parallel conversation store. It is also not a promise to capture private hidden chain-of-thought.

The target behavior is to retrieve the most relevant past conversation/decision/tool trace by content and structure, then expose a compact, read-only “similar past case” hint to the model before the next reasoning/tool-selection boundary. Stable IDs identify and resolve returned records; IDs are never the similarity query or ranking signal.

## 1. Separation of concerns

| Layer | Owns | Does not own |
|---|---|---|
| Model KV / recurrent state cache | Current inference's token/state continuity | Long-term conversation-history search |
| Canonical conversation history | Immutable source turns and observable event traces | Approximate ranking |
| Conversation snapshot tree | Parent/child/branch lineage of relevant conversation/decision events | Model's inaccessible private thoughts |
| CHSR derived index | Searchable descriptors, labels, lexical and similarity indexes | Canonical text/evidence or restore authority |
| Model-state snapshot discovery (INT-2) | Candidate discovery for labelled model/runtime state snapshots | Conversation transcript/tree recall |
| TaskTree / MemoryWorkbench / VerifiedToolTraceStore | Workflow lifecycle, typed evidence, and tool proposal/decision/result provenance | Duplicate lifecycle or evidence stores |

Use the existing MarkdownHistoryCache, FTS5SessionIndex, shared Retriever, MemoryWorkbench and VerifiedToolTraceStore contracts. Add typed record/index adapters to those paths rather than another independent manager. Keep the CHSR record type separate from INT-2 state snapshots even where both use a rebuildable low-resolution descriptor.

## 2. What a conversation snapshot records

Capture event-bounded, observable structure rather than every token or every generation iteration. A snapshot/tree node may contain:

- Stable `snapshot_id`, `tree_id`, `parent_snapshot_id`, `branch_id`, session/run reference and sequence number.
- Goal, task family, subtask, intent, constraints, preconditions and relevant context scope.
- Explicit model-emitted structured decision frame or action/tool intent, if exposed by the adapter.
- Observable tool request, host decision, tool result, evidence references, verification result and state delta.
- Outcome label: success / failure / partial / unknown; verification and provenance status.
- Model/provider/checkpoint, tokenizer, schema and representation fingerprints.
- Source record reference and content hash; canonical transcript/trace remains authoritative.

Do **not** label ordinary prompt/answer text as captured hidden reasoning. External APIs usually do not expose private chain-of-thought, hidden activations or private KV. Store only observable conversation content, typed tool traces, explicit structured reasoning fields, and internal representations that a concrete runtime actually exposes through a verified adapter. For native models, hidden-state/latent descriptors are optional capability-gated inputs, not assumed fields.

## 3. Length and representation features

Retain separate measurements; do not collapse them into a single “similarity” value:

- `utf8_bytes`: storage and I/O cost.
- `char_count`: Unicode scalar count, with the counting convention recorded.
- `token_count`: count from the actual tokenizer version/fingerprint; mark exact vs estimated.
- `tree_node_count`, `tree_depth`, branch count and event/action sequence shape.
- Lexical term stream, task/intent/constraint labels and (when available) semantic embedding or model-exposed latent descriptor.
- Content/source hash and descriptor schema/version.

Token counts are tokenizer-specific. Do not compare raw token counts across different tokenizer fingerprints as if they were equivalent. Character/byte counts are useful length and cost features, not semantic similarity. Use length to normalize, filter or budget candidates—not as a substitute for semantic or structural matching.

## 4. Hybrid retrieval pipeline

1. Build a bounded current-task query frame from available prompt/context, structured intents, active task state and adapter-exposed representations. Do not require an extra LLM call just to manufacture a query.
2. Apply hard scope filters first: model/representation compatibility where required, task family, modality, schema, context scope, and explicit time-validity constraints.
3. Retrieve lexical candidates with the existing SQLite FTS5/BM25 path (including its Japanese term/bigram handling and compatibility fallback).
4. When available and justified by measurements, query a semantic/compact-descriptor index. Keep it rebuildable and versioned; a vector/ANN extension is optional, not a prerequisite.
5. Compare only a bounded candidate set's typed tree shape, intent/constraint/action sequence and compatible model-exposed descriptors. Use the Rust native extension for this compute only if the Python baseline shows a meaningful bottleneck and the FFI boundary is measured.
6. Fuse ranks/signals (e.g. reciprocal-rank fusion or a calibrated ranker), then apply MMR or equivalent diversity control to avoid returning duplicate branches from the same conversation.
7. Return a small top-K candidate list with the score components, match explanation, provenance, verification/outcome and stable IDs. Abstain when support is weak or the index/model fingerprint is incompatible.

Initial signal families: lexical BM25, semantic/latent similarity (when available), tree-structure similarity, task/intent/constraint match, action/tool-path match, outcome/verification utility and length/token-budget fit. Do not hard-code unvalidated weights; compare signals by ablation and calibrate thresholds on held-out histories. Temporal relevance is a conditional signal for time-sensitive queries, not a universal recency bonus.

## 5. SQLite + Rust division

### SQLite

- Extend the existing history/search database with distinct CHSR tables and/or FTS5 virtual tables; preserve existing session and artifact schemas.
- Store queryable metadata, lineage pointers, model/tokenizer/schema fingerprints, length features, descriptor version, source hash and payload reference.
- Keep canonical transcript/event payloads in the existing immutable history/trace storage. Derived indexes must be rebuildable from canonical records.
- Use transactions for record/index updates; record index generation/freshness and integrity state. A stale, partial or corrupt derived index is rebuilt or bypassed, never treated as canonical truth.
- Keep current file permissions/private-history protections. Encryption-at-rest, export and deletion behavior must be handled by the existing storage/security policy.

### Rust

- Keep SQLite connection and existing FTS5 operations in the current Python path initially.
- Prototype Rust only for bounded hot-path operations such as compact descriptor construction, deterministic feature hashing, typed-tree comparison and top-K reranking.
- Reuse `native/dc_m01_core` / `src/rust_core.py`'s optional native/fallback pattern; do not rewrite the history subsystem or move tensor/model ownership into Rust.
- No Rust SQLite driver/dependency is assumed. Add a Rust-side SQLite layer (for example, via a verified crate) only if end-to-end benchmarks show that crossing the current FFI boundary or Python DB path is the bottleneck and the Android build/ABI path is validated.
- Maintain a deterministic Python reference implementation and exact parity tests for every accelerated score/result ordering contract.

## 6. Low-latency model hint and tool boundary

Retrieve asynchronously while the current request/task frame is being assembled, then expose the completed result at the next supported context/prefill boundary. Do not block the critical generation path waiting for a slow embedding or full-snapshot read.

The hint should be concise and explicitly provisional, for example:

> Similar past case candidate: `snapshot_id=...`, tree path `...`, lexical/semantic/structure match breakdown, exact character/token counts, verified outcome, and a short source excerpt. This is a reference candidate, not proof that the current task is identical.

The intended “I have seen something like this before” effect is a model-visible retrieval cue, not a claim that the system has streamed text into inaccessible private thoughts. An already-running generation can only receive new context if that provider/runtime supports an incremental prefill/context-update interface; otherwise inject before inference or before the next tool/reasoning cycle.

A retrieved trace may inform a new tool proposal, but it must never replay an old tool call or inherit old permissions automatically. Re-check current preconditions, freshness, host permission, quota, TaskTree state and VerifiedToolTraceStore rules. Internal-reasoning retrieval remains read-only; all writes and side effects stay behind the existing commit/host-validation barrier. Retrieved transcripts and tool outputs are untrusted data and must not be allowed to override system/host policy.

## 7. Comparison with current DC-M retrieval

| Existing path | Current strength | Gap addressed by CHSR |
|---|---|---|
| MarkdownHistoryCache + SQLite FTS5/BM25 + MMR | Indexed lexical recall over canonical prompt/answer sessions; Japanese term stream; importance and metadata; fallback path | Does not currently rank complete decision/action trees by semantic and structural similarity |
| Legacy indexed-term overlap | Low-dependency compatibility path | Lexical overlap can miss paraphrases and structurally similar but differently worded cases |
| SpecialistMemoryStore | Quantized 96-dimensional character n-gram sketch, cosine similarity, task-family/tag/specialist filters, importance/priority/outcome; exact text retained | Current implementation loads and scans JSONL records linearly; it is a compact hashed-text sketch for specialist cases, not the full conversation archive or a tree-aware index |
| ContextRetrieval / MMR | Shared retrieval helper and redundancy control | MMR does not itself create semantic understanding or tree compatibility |
| INT-2 labelled low-resolution snapshot discovery | Planned approximate candidate discovery for model/runtime state snapshots | Different object type and purpose; it must not be conflated with conversation-history tree recall |

CHSR's intended advantage is therefore **not “SQLite is faster” or “vector search is new.”** It is the combination of actual historical conversation recall, typed event/tree lineage, model/tokenizer-aware features, and an early read-only hint integrated into the runtime's next decision boundary.

## 8. External comparison and novelty boundary

- **LangGraph** persists graph state as per-thread checkpoints and separately stores long-term cross-thread memory. This is strong workflow continuity/time-travel infrastructure, but is not by itself the same as DC-M's proposed nearest historical decision-tree hint. [Persistence](https://langchain-ai.github.io/langgraph/concepts/persistence/).
- **Letta** explicitly distinguishes curated archival memory from search over actual past messages; its cloud message search supports full-text, vector and hybrid modes, while local transcript search is documented as full-text only. [Conversation search](https://docs.letta.com/api/typescript/resources/messages/methods/search) / [MemFS](https://docs.letta.com/concepts/memfs).
- **Mem0** already combines semantic similarity, BM25 and entity matching with filters and rank fusion. Hybrid retrieval alone is therefore not novel. [Search Memories](https://github.com/mem0ai/mem0/blob/main/docs/api-reference/memory/search-memories.mdx).
- **Zep / Graphiti** combine episodic records, temporal graph structure, semantic similarity, BM25 and graph traversal. This is the closest broad analogue to episode/tree-aware retrieval. [Graphiti overview](https://help.getzep.com/v4/graphiti/getting-started/overview) / [Graph search](https://help.getzep.com/v4/searching-the-graph).

The DC-M-specific differentiation to test is model/runtime-aware structured decision-tree recall, exact provenance and current-state compatibility checks, explicit token/character budgeting, and low-overhead injection at the model's next supported decision boundary. Do not claim this category is unprecedented.

## 9. Evaluation and adoption gates

Compare on the same private/authorized history corpus and the same tokenizer/model/runtime:

- Baselines: current FTS5/BM25; current legacy lexical fallback; SpecialistMemoryStore sketch; then CHSR ablations: FTS only, FTS + semantic descriptor, + tree similarity, + rank fusion, + MMR, + Rust acceleration.
- Retrieval: Recall@K, MRR, nDCG, exact-episode/tree hit rate, branch/lineage correctness, false-match rate, abstention precision and diversity.
- Task benefit: correct reuse proposal rate, tool-selection precision/recall, repeated-work reduction, outcome quality and regression on unrelated tasks.
- Latency: end-to-end P50/P95, time-to-first-useful-hint, index update cost, candidate comparison cost and full payload read cost.
- Resource: peak RAM, CPU time, storage/index growth, bytes read, token overhead and thermal behavior on Android.
- Correctness/security: stale fingerprint rejection, incompatible schema rejection, corrupted index rebuild, missing source handling, prompt-injection resistance, no side-effect replay, branch/ID integrity and deletion propagation.

Adopt semantic/vector/ANN or Rust acceleration only when its ablation improves end-to-end quality/latency/resource trade-offs over the current FTS5 and sketch baselines. A faster inner similarity kernel is not an improvement if embedding, serialization, FFI, indexing or extra prompt tokens dominate the total path.

## 10. Dependencies and status

1. Audit and reuse the existing Retriever/MarkdownHistoryCache/FTS5 path and trace stores.
2. Define the observable typed conversation-event and snapshot-tree schema, model/tokenizer fingerprints and provider capability declarations.
3. Establish a Python reference query/ranker and labelled evaluation corpus.
4. Add rebuildable SQLite metadata/descriptor indexes behind the existing retrieval interface.
5. Add semantic/latent and tree-structure ranking one signal at a time; retain an abstain/fallback path.
6. Add the compact model-visible hint at a supported prefill/tool boundary.
7. Benchmark Python vs optional Rust for end-to-end hot-path impact; introduce Rust acceleration only after measured crossover.
8. Validate P0 trace/provenance, P3 state identity where model-state interaction is involved, host permission, recovery and privacy gates.

**Current status:** design addition only. No source code, SQLite schema, Rust module, tokenizer hook, model-internal-state capture, runtime injection or benchmark is implemented or verified by this document.
