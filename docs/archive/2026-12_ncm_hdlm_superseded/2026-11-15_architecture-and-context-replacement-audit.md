# 2026-11-15 — Architecture / Internal Representation / Context Pipeline Audit

## 0. Scope and status

This document records a read-only inspection of the current DC-M01 tree and a research comparison of context retrieval/compression alternatives. It is a planning and evaluation artifact, not evidence that a source implementation has been replaced.

- Repository: `/data/data/com.termux/files/home/DC-M01`
- Inspection date: 2026-11-15
- Source tree snapshot: 191 Python files under `src/`; AST parse errors: 0.
- Existing user changes: extensive tracked modifications and untracked files were present. They were not reset or overwritten.
- Focused current-behavior baseline: 37 tests passed across context reasoning, token-budget compression, context compression benchmark, and Markdown history cache.
- No training job, active checkpoint promotion, runtime profile change, destructive operation, or source-code modification was performed.

## 1. Architecture and placement findings

### 1.1 Existing active and experimental boundaries

The current documented primary command entry is `npx DC-M <command>` via `cli/dc-m.js`. The resident service follows:

```text
npx DC-M core start
  -> Python src.agent_runtime --service
  -> ProviderRegistry / ProviderSupervisor
  -> configured provider session (currently qwen35-memory)
```

The Native TinyCharGRU provider remains the native fallback. Native training is a separate job-managed route:

```text
npx DC-M ai native train
  -> LearningJobManager
  -> detached worker
  -> isolated candidate checkpoint
  -> baseline/candidate evaluation
  -> guarded promotion
```

`python -m src.runtime_cli` is documented as a development/compatibility entry, not the primary product entry. These boundaries are already described in `docs/ACTIVE_PATH.md`; future cleanup should shorten and index that document rather than create another competing entrypoint.

Canonical package areas already exist:

| Area | Intended ownership |
|---|---|
| `src/ai/native/` | Native model, tokenizer, model-specific training/inference |
| `src/ai/external/` | External model adapters and their memory/provider bridge |
| `src/foundations/memory/` | Shared typed memory, workbench and workspace |
| `src/foundations/learning/` | Shared feedback, learning records and reward/cost ledger |
| `src/foundations/execution/` | Action protocol, bounded execution and traces |
| `src/foundations/compute/` | Compute capability, workload and backend selection |
| `src/foundations/planning/` | Task/workflow and repository planning |
| `src/core_runtime/` | Provider-neutral runtime lifecycle |

The tree is therefore not a completely flat codebase. The concern is the number of root-level modules, accumulated compatibility paths, and several large multi-responsibility hubs.

### 1.2 Static import and size snapshot

A lightweight AST import scan observed:

- 191 Python files under `src/`, with 0 parse errors.
- 73 Python modules directly under `src/`.
- Highest inbound module counts in this scan: `src.ai.native.model` (24), `src.foundations.runtime.feature_freeze` (22), `src.runtime_backends` (10), `src.context_compression` (9), and `src.foundations.memory.store` (9).
- Highest direct import counts by importer included `src.runtime_cli` (35), `src.ai.native.provider` (33), `src.benchmark_dashboard` (32), `src.ai.native.train_sft` (21), `src.agent_runtime` (20), and `src.ai.external.dcm_memory_runtime` (15).

This is a coarse static graph, not a complete runtime call graph: lazy/dynamic imports, CLI dispatch, plugins, subprocess entrypoints and external invocations are not fully represented.

Current large source files by size include:

| File | Approximate size |
|---|---:|
| `src/ai/native/train_sft.py` | 116 KB |
| `src/ai/external/dcm_memory_runtime.py` | 87 KB |
| `src/problem_solving.py` | 53 KB |
| `src/runtime_cli.py` | 53 KB |
| `src/benchmark_dashboard.py` | 49 KB |
| `src/foundations/memory/workbench.py` | 49 KB |
| `src/foundations/planning/task_tree.py` | 46 KB |
| `src/ai/native/model.py` | 43 KB |
| `src/foundations/compute/executor.py` | 41 KB |
| `src/markdown_history_cache.py` | 37 KB |

### 1.3 Structural decision

Do not perform a directory-wide move or split the large hubs now. The active execution path is identifiable, and current package boundaries already provide a workable base. The next structural task is an ownership/entrypoint map and dependency audit, followed by narrowly scoped changes at the existing P5 -> DC-M v1.0 whole-project gate.

Required deliverables for that gate:

1. A concise package/module ownership map, showing canonical owner, compatibility facade, CLI/subprocess entrypoint, benchmark, or experimental status.
2. One authoritative active-path index linking the primary CLI, resident inference, training job route, data/checkpoint lineage, and test commands.
3. An Experimental inventory with activation conditions, supported callers and retirement/compatibility constraints.
4. A measured import graph and runtime call-path map for central hubs; identify import cycles, excessive fan-in/fan-out, and duplicated responsibility.
5. A split plan for each oversized hub: responsibility groups, public symbols, importers, persisted schemas, CLI/config consumers, compatibility wrappers and migration tests.
6. Apply splits only when the affected boundaries and rollback are proven. Preserve old import paths with thin re-exports where compatibility requires them.
7. Do not change workflow ownership: TaskTree remains the canonical workflow lifecycle; MemoryWorkbench remains typed epistemic memory/evidence/proposal storage.

The old `src/*.py` surface must be classified before deletion or movement. Some files are active CLI entries, subprocess modules, compatibility shims or external invocation points; absence of ordinary static imports is not sufficient evidence that a file is dead.

## 2. H-Net-inspired internal representation and output projection

### 2.1 Proposed shared contract

Use a model-neutral typed internal representation (IR) for facts, intents, hypotheses, state transitions, task nodes, evidence, tool proposals, and learning signals. Treat Markdown, JSON, CLI text, dashboard UI and tool-call payloads as output projections from that state.

The intended separation is:

```text
Canonical typed state + provenance + links
  -> hierarchical grouping / abstraction
  -> domain operation (reason, plan, retrieve, evaluate, execute)
  -> output adapter (Markdown / JSON / tool schema / UI)
```

Rules:

- Keep original source, observations, predictions, confidence, verification and evidence distinguishable. A summary/projection must not overwrite the canonical source.
- Different resolutions may be exposed for different consumers: atomic event, local group, task/semantic frame, global summary.
- Keep modality-specific payloads and adapters. Image, audio or geometry is not forced into a text/byte string just because the language stream is byte-native.
- Tool permission, host approval, resource quota, state-machine transitions and integrity checks remain explicit host-side contracts. Learned abstraction cannot bypass them.
- H-Net is a reference for learned variable-resolution sequence representation. It does not automatically replace workflow trees, evidence graphs, storage formats or tool schemas.

### 2.2 Candidate application areas

| Area | Canonical state | Projection(s) |
|---|---|---|
| Memory | typed placements, source/evidence links, verification and reuse state | query results, short context, full inspection |
| Workflow | TaskTree node graph, dependencies, stage/status/evidence | checklist, progress summary, dashboard |
| Reasoning | global hypothesis, local concepts, observed/predicted distinction, unresolved items | natural-language explanation or structured frame |
| Tool use | typed action proposal, preconditions, arguments, host decision and result | provider-specific JSON/tool-call schema |
| Learning | typed signal events and evaluator provenance | training objective values, metrics, audit history |

Current Workbench and TaskTree already implement part of this principle. The remaining work is to formalize adapters and resolution choices, not to create another parallel workflow or memory store.

## 3. Learning Signal IR schedule contract

The seven signal kinds below preserve the user's categories and distinguish an observed outcome from the control effect applied to a learner or runtime.

| Kind | Meaning | Default scope and application |
|---|---|---|
| `PENALTY` | Pure verified failure / unexpected behavior | Event-local; only after failure is established |
| `PENALTY_AMPLIFIER` | Same-cause repeated failure / failure-rate or efficiency correction | Same task family + error signature; staged and capped |
| `REWARD_DECAY` | Efficiency/resource/occupancy pressure | Apply to the relevant bonus or retention priority, not correctness itself |
| `NEUTRAL_DEMO` | Demonstration or pure supervised imitation without reward/penalty | Explicit bounded training phase; never a permanently resident drive |
| `PENALTY_DECAY` | Local attenuation after repeated verified ideal behavior | Reduce future influence locally; do not erase penalty history |
| `REWARD_AMPLIFIER` | Verified improvement beyond an established baseline | Only after comparable-condition verification |
| `REWARD` | Pure success / meaningful milestone / large task completion | Verified milestone or terminal success |

Every signal should carry, at minimum:

- Stable event ID and schema version.
- Kind, task family, task ID and target subsystem/policy.
- Source/evaluator identity and whether evidence is verified, conflicting or insufficient.
- Measured outcome, metric units and observation window.
- Strength, signed effect where applicable, plus explicit floor/ceiling.
- Decay/lifecycle mode and reset/recovery condition.
- Related error signature, milestone or baseline fingerprint.
- Consumer/applier identity and applied-vs-recorded status.

Policy rules:

1. Unknown, unavailable or unverified is neutral, not a failure.
2. Repeated failure amplification is tied to the same normalized root cause. A new hypothesis or different failed attempt is not automatically the same mistake.
3. Penalty attenuation is local to the task family/operation/error class; preserve the audit event and attenuate its future effect only.
4. Resource and occupancy costs remain separate from answer/task quality. They cannot reduce correctness labels or erase earned outcomes.
5. Do not increase penalties merely because wall-clock time elapsed. Long-running but active work must remain viable; use measured progress/stall evidence and external hard deadlines only where explicitly applicable.
6. Any decay/amplification has a nonzero useful floor, bounded maximum and recovery/reset semantics. A signal must not push the agent into permanent inactivity.
7. Reward, penalty, cost and progress are not collapsed into one global balance before a particular consumer applies its own objective. Historical credits do not discount future resource costs.
8. A successful milestone reward and a terminal large-task reward are distinct from incremental progress shaping.
9. Host evaluators own authoritative correctness/verification; a model cannot self-issue success, rewrite its evaluator, or modify hard limits.
10. Neutral demonstrations are scoped to a dataset/job/phase and disabled outside it.

Current code already contains pieces of this design (`reward.py`, `rl_finetune.py`, `reward_control.py`, `LearningRewardLedger`, `WorkspaceEconomics`, memory retention policies). The task is to map those producers and consumers to the typed contract, not add a second competing reward ledger. The current mismatch to review is especially global earned-credit relief of non-resource penalties versus the desired local penalty-decay scope.

## 4. Context, retrieval and compression inventory

### 4.1 Current modules and responsibilities

| Module | Current behavior | Important boundary |
|---|---|---|
| `src/context_compression.py` | CJK/English lexical terms, overlap, whitespace cleanup, exact paragraph dedup, query paragraph trim, tokenizer-budget trim, two-stage intake and draft compression | Model-context text transformation, not archive encoding or learned latent compression |
| `src/context_compression_benchmark.py` | Local deterministic comparison of cleanup/dedup/trim and zlib/bz2/lzma | ByteTokenCounter and required-fact matching are diagnostic proxies, not semantic quality |
| `src/context_value_policy.py` | Paired with/without-context score ledger and query-aware trim call | Controller/API scaffold; model does not autonomously select it |
| `src/markdown_history_cache.py` | Canonical Markdown session/artifact storage, gzip archive, SQLite lexical term index and ranking | Archive compression is not prompt compression; canonical records remain source of truth |
| `src/foundations/learning/memory.py` | ContextMemoryRegion retrieval and access-cost/outcome accounting | Quality and access cost are separate |
| `src/foundations/runtime/context_budget.py` | Model input/output token allocation | Budget contract, not a summarizer |
| `src/foundations/planning/repository_map.py` | Incremental AST symbol/import map and byte-bounded source context | Reuse for repository planning; do not build a duplicate codebase summarizer |

The existing context path is deterministic and low-dependency. It already provides strong safety invariants: exact tokenizer accounting, protected fenced code/constraints/numbers, explicit protected-content overflow, and a no-lossy-trim fallback when no tokenizer is available. Preserve these invariants.

### 4.2 Established alternatives

| Candidate | Potential improvement | Costs / limitations | Proposed decision |
|---|---|---|---|
| SQLite FTS5 + BM25 | IDF, term frequency, document length normalization and ranked search while staying inside SQLite | Default Unicode tokenization does not solve Japanese morphological segmentation. Current lexical_terms() returns a set and indexed_terms stores one row per record/term, so a real BM25 path must add a frequency-preserving term stream while retaining the old set API; also test index rebuild and Android SQLite capability | **Highest-priority partial replacement candidate** for Markdown history retrieval ranking |
| MMR (Maximal Marginal Relevance) | Reranks relevant results/passages to reduce redundancy and improve topic coverage | Adds a similarity pass; only as good as initial candidate recall and similarity measure | Add after first-stage retrieval; do not replace retrieval itself |
| Token-cost-aware selection | Chooses the highest utility under exact model-token budget rather than relevance-first greedy inclusion | Requires careful treatment of protected mandatory units and deterministic tie-breaks | Candidate improvement to paragraph/sentence selection; keep hard overflow reporting |
| Sentence-level extractive selection (RECOMP-style) | Selects evidence-bearing sentences from retrieved passages; less destructive than free-form summaries | A trained compressor is needed for the paper's gains; a simple local selector is only an approximation | Prototype deterministic sentence selector before trained compressor |
| LongLLMLingua | Query-aware document/token prioritization for long contexts | Perplexity/scoring model overhead, tokenizer/model mismatch and additional local runtime memory | Research baseline for long-context-only path; not default |
| LLMLingua-2 | Bidirectional token classification; published results show 3–6x faster compression than prior methods and 1.6–2.9x end-to-end acceleration in evaluated 2x–5x settings | Requires an encoder compressor (XLM-R/mBERT class) and adds preprocessing/model-memory cost; not proven on Termux/S26+/Qwen configuration | Optional benchmark candidate, not an immediate dependency or wholesale replacement |
| RECOMP abstractive compressor | Task-trained summary can compress multiple retrieved documents and emit empty output when augmentation is not useful | Requires a trained summarizer; may change wording and is not inherently safer for code/numbers/contracts | Lower priority than extractive; retain as a research comparison only |

### 4.3 Preliminary local feasibility

The current Termux Python SQLite is 3.54.1 and an in-memory FTS5 virtual table was successfully created and queried. This confirms local availability in this environment, not universal availability across every packaged/runtime SQLite build.

A six-document synthetic Japanese probe ranked the directly relevant penalty-decay/long-task passage first under both current lexical overlap and FTS5 BM25; it did not demonstrate a ranking win. It only confirmed that custom Japanese bigram terms can be passed to FTS5 as pre-tokenized space-separated terms. The probe used unique terms, so it did not validate term-frequency gains. A frequency-preserving tokenizer/index candidate plus representative held-out corpus and query set are required before selecting a winner.

The repository benchmark was also run on its default 617-byte synthetic fixture: deduplication plus query-budget trimming produced 496 bytes (0.804 ratio), retained all 4 lexical required-fact strings, and explicitly reported protected-content budget overflow. The token counter was the byte-based test counter, and the required-fact check was lexical; this is a local smoke result, not model-token or semantic-equivalence evidence. Archive zlib reached about 0.687 ratio with a lossless round-trip, but that is storage-only and cannot reduce model input tokens/KV cache.

### 4.4 Replacement order and acceptance criteria

1. Keep lossless cleanup, exact deduplication (with fenced-code protection), actual-tokenizer budget accounting, protected-content overflow reporting and archive gzip.
2. Build an isolated FTS5/BM25 candidate index from canonical Markdown records using a frequency-preserving variant of the current deterministic CJK bigram stream. Keep the existing lexical_terms() set API and custom index as rollback/fallback.
3. Compare retrieval top-k with the existing 0.70 overlap / 0.30 importance score. Add MMR only as a second-stage reranker.
4. Compare paragraph selection against sentence-level extractive and token-cost-aware selection. Protect source citations, code, numeric values, requirements, negations, version identifiers and evidence labels.
5. Add held-out task questions and evaluate downstream answers, not just token retention. Include Japanese, English, code, numeric constraints, project-memory recall and tool/evidence tasks.
6. Measure total end-to-end time (retrieval + compression + model prefill + generation), actual tokens, peak memory, quality, protected-atom retention and resource/thermal cost.
7. Only replace an active method when the paired evaluation shows a repeatable quality/latency/resource improvement on the target route, with migration, index rebuild, backward compatibility and rollback tests.

A compressor that reduces input tokens but takes longer than the saved prefill/decode time is not a performance improvement. The benchmark must count its own preprocessing overhead.

## 5. Architecture and context-work schedule

### Immediate research / non-disruptive work (parallel with current P0–P5)

- Keep the current active route and source data untouched.
- Produce a module ownership/entrypoint map and a measured import graph.
- Create an isolated FTS5/BM25 retrieval prototype and paired ranking test set.
- Define a query/context evaluation set and baseline metrics for each task family.
- Compare MMR, token-cost-aware paragraph/sentence selection and existing trim logic.
- Record package compatibility, license, model size, local runtime requirements and actual Termux feasibility for learned compressors.

### P4 design / implementation gate

- Define Learning Signal IR and map current reward/penalty producers and consumers to it.
- Add source/evidence/verification/scope/floor/cap/lifecycle fields.
- Keep the seven signal categories distinct. Do not connect new training signals until host-evaluator provenance and per-scope regression tests exist.
- Continue semantic hierarchy and demo learning using canonical observable state, not hidden chain-of-thought.

### P5 completion -> DC-M v1.0 gate

- Consolidate the authoritative Active Path and Experimental index.
- Complete the architecture ownership/compatibility map.
- Execute only approved low-risk module boundary cleanups.
- Present a per-hub split impact plan before changing `train_sft.py`, `dcm_memory_runtime.py`, `runtime_cli.py`, `benchmark_dashboard.py`, `workbench.py`, or `task_tree.py`.
- Select context retrieval/compression winners only from the paired holdout evidence above.
- Verify full test, static analysis, compile, checkpoint/schema migration, restore/rollback and documented CLI contracts.

### P6 / P7

- P6 placement/backend work may start only after the master plan's P5/DC-M v1.0 gate. Context compression runtime candidates must be measured on the actual selected provider/backend.
- P7 measures integrated quality, latency, resource/thermal behavior, evidence integrity, migration and compatibility. No experimental compressor is promoted solely from an isolated microbenchmark.

## 6. References

- LLMLingua-2: https://arxiv.org/abs/2403.12968
- LLMLingua-2 code: https://github.com/microsoft/LLMLingua
- LongLLMLingua (ACL 2024): https://aclanthology.org/2024.acl-long.91/
- RECOMP (ICLR 2024): https://proceedings.iclr.cc/paper_files/paper/2024/hash/bda88ed2892f5e61c9a9bf215c566913-Abstract-Conference.html
- Prompt Compression in the Wild (2026): https://arxiv.org/abs/2604.02985
- SQLite FTS5: https://www.sqlite.org/fts5.html
- MMR (SIGIR 1998): https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf

## 7. Verification boundary

- Read-only repository inspection and web research completed.
- Focused baseline before documentation update: 37 context/retrieval tests passed.
- No source implementation was replaced. FTS5 is confirmed present in the current Termux Python only; no persistent index migration has been made.
- No model training, checkpoint change, active provider change or long-running benchmark was performed.
- Architecture graph is an AST snapshot; dynamic calls and all external invocation contracts still require runtime inspection before source movement.


## 8. 2026-11-15 resumed implementation follow-up

The earlier read-only boundary in §7 is superseded for the specific low-risk items recorded here. Existing behavior remains the default unless a candidate is explicitly selected.

### Implemented

- src/markdown_history_cache.py: SQLite FTS5/BM25 is integrated as the lexical first-stage ranking path, with the frequency-preserving term stream retained separately from the compatibility set API. MMR is applied as a second-stage diversity reranker. Existing canonical Markdown remains the source of truth; the index is rebuildable.
- src/foundations/memory/context_selection.py is now reachable through prepare_intake_context(..., selection_strategy="sentence"). The default remains paragraph; sentence selection is opt-in until paired downstream tests establish a repeatable win.
- src/media_vision.py, src/adaptive_scene_sampler.py, and src/benchmark_dashboard.py connect bounded local image normalization and scene-aware video keyframes to the existing Qwen Vision provider. The CLI adds media analyze PATH [--prompt TEXT]. The route limits video to 10 minutes / 100,000 frames, dimensions to 50 megapixels, frames per request to four, and total vision payload to the existing bounded request ceiling. It is sparse keyframe analysis, not continuous video understanding.
- FFmpeg/ffprobe subprocesses now use -nostdin and a file,pipe protocol whitelist. The local Termux inventory also exposes FFmpeg 9.0.2, ffprobe, libvips 8.18.7 and ImageMagick 7.1.2. The MCP image/video preview tools return actual media to the ChatGPT-side vision context but do not provide a local Qwen provider adapter; they are therefore not a drop-in replacement for the DC-M01 runtime path.
- Demonstration capture defaults to learnable recording, with an explicit no-learning mode; retrieval remains independent of whether the original demonstration was added to training.
- scripts/train_hnet_lite.py now supports epoch-complete/pre-validation checkpoint saves, same-stage --resume, and new-stage --initialize-from. The resume contract checks data fingerprints and training signature; optimizer/RNG state is restored only for same-stage resume.

### Final code-intent learning candidate

- scripts/prepare_code_intent_dataset.py consumes local CodeXGLUE code-to-text split JSONL and writes a separate candidate directory. It uses source code/docstring pairs as weak supervision; source docstrings may be incomplete or inaccurate and require a held-out human audit, keeps train/valid/test separate, rejects repository split leakage and duplicate code across splits, and samples across foundational/intermediate/advanced heuristic bands.
- Training samples receive a randomized 1–3 total occurrences; valid/test are never repeated. The complexity band is a language-agnostic heuristic, not a human label. Prompt+completion is bounded to 1,450 bytes for the current 1,536-byte HNetLite context.
- The final prompt instruction requests concise abstractive synthesis that retains behavior-critical conditions, side effects, errors, constraints and uncertainty. This is not an implementation of the learned RECOMP abstractive compressor.
- CodeXGLUE's dataset terms are C-UDA computational-use terms, not an open-data license. No source data was downloaded and no dataset output was generated in this session.

### Current limits / pending verification

- The original HNetLite attempt stopped before epoch 1 completed (epochs_completed=0) at the thermal guard. The previous report remains untouched. The device was last observed at battery 39.3 °C, generic device 43.1 °C, CPU 45.9 °C, GPU 44.2 °C and SoC-other 45.1 °C. Generic device is not assumed to mean exterior temperature. Training remains paused.
- Code-intent dataset tests passed 3/3; media/dashboard vision tests passed 8/8; context selection/compression tests passed in focused runs. HNet resume/new-stage initialization tests were added but not rerun after the final change because the device was near the thermal threshold.
- No two-epoch training, external dataset download, real-video decode benchmark, active checkpoint promotion, or full end-to-end quality comparison has been performed.
