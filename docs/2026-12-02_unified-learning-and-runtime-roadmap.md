# DC-M01 統合学習・表現・推論実行ロードマップ
> Updated: 2026-12-09
> Status: PLAN / RESEARCH / EXPERIMENT CANDIDATES ONLY
> Authority: this route is synchronized with `docs/2026-11-13_master-implementation-plan.md` (the master plan, updated 2026-12-09) and `docs/EXECUTION_QUEUE.md`. The master plan controls global dependencies; this file contains the ordered candidate route and acceptance details.

## 0. Decision summary

This revision consolidates current decisions and supersedes conflicting older queue notes. The 2026-12-09 decision makes HMDLM the sole planned hierarchical masked-diffusion architecture; former NCM and HDLM-family plans are historical only:
- Hierarchical generation: **HMDLM only** as the planned position-priority masked-diffusion architecture. Its implementation and acceptance gates are in `docs/2026-12-09_hmdlm-integration.md`.
- Model-controlled compression ratio: expose a learned selection policy for supported (r) values; **default (r=16)**. Train across multiple (r) settings so the model can learn quality/resource trade-offs. This remains independent of HMDLM's per-position priority labels.

- HMDLM denoising-step policy: first reproduce the fixed paper schedule. Only afterward evaluate adaptive stopping against a full-step oracle; do not assume HMDLM's paper includes an adaptive early-exit controller.
- Fast BLT / **BLT-S with fixed (k=16)**: scheduled comparison candidate. Freeze its inference setting initially; do not make (k) adaptive in the first implementation.
- Planning/runtime: **GraphPlan + LLMCompiler-style task fetching and asynchronous DAG execution**. GraphPlan is the unified plan representation; LLMCompiler contributes scheduling/execution mechanics. Rollback/revision history is represented as versioned tree lineage attached to graph nodes.
- Diffusion-aware action dispatch: **P-ReAct** is the selected early-dispatch pattern. Remove standalone ReAct from the planned implementation route; retain it only as a baseline if needed for controlled measurement.
- During internal reasoning, only read-only/query/calculation/inspection tools may run. Write/mutation tools are blocked until the reasoning/plan has reached its commit boundary; then validated writes are executed as a separate post-reasoning phase.
- Add **Conversation History Snapshot Retrieval (CHSR)** as a KV-independent, tree-aware approximate recall path over observable conversation/decision/tool traces. Extend the existing shared Retriever / MarkdownHistoryCache and SQLite FTS5 path; use Rust only for measured bounded descriptor/tree-comparison work. IDs are references, not search keys. Hidden chain-of-thought capture is not assumed. Design: [2026-12-08 CHSR](2026-12-08_conversation-history-snapshot-retrieval.md).
- Training sources listed in §8 are registered as candidates, not automatically approved training inputs. Provenance, row-level licensing, duplication, contamination and task-family splits remain mandatory.

## 1. Quantization research boundary

The former BSQ/LGQ/LFQ text-transfer and Residual-VQ codec experiments belonged to the retired NCM representation path. They are **not part of HMDLM**: HMDLM predicts ordinary token IDs and per-position hierarchy labels and does not require a learned Residual-VQ codec or codebook.

Do not run image-to-text quantizer transfer, codec freezing, codebook training or codebook-collapse gates as prerequisites for HMDLM. Any future vector/latent quantization work for a separate modality must be registered as an independent track with its own owner, objective and evaluation; it must not be described as HMDLM quantization.

## 2. Independent compression-ratio policy (r)

This policy is separate from HMDLM. HMDLM itself does not use a Residual-VQ codec or expose compression ratio r.

### 2.1 Fixed baseline plus learned selection

- Default compression ratio: **(r=16)**.
- The model may select among supported (r) values through a dedicated typed policy/action head or equivalent existing model-controlled configuration path.
- The exact supported candidate set is established by the relevant compression representation's feasibility and measured quality/cost; do not hardcode an untested list in the schedule.
- Train across multiple (r) values, including (r=16), with the same task-family holdouts. Randomized or curriculum sampling across supported values is acceptable only if the selected ratio is recorded in each sample/trace.
- The model's selection objective must distinguish quality loss, compute, memory, latency and task requirements; a lower token count alone is not a success signal.
- Learn the policy from verified outcomes and measured costs, not from self-reported quality. Begin with a bounded policy and retain host hard ceilings.
- The initial runtime must default to (r=16) when the selector is absent, uncertain, out of distribution or returns an unsupported value.

### 2.2 State/sequence consistency

- Select (r) before encoding a sample or at an explicit segment boundary. Do not change (r) mid-codeword or mid-sequence unless the representation explicitly records a boundary and decoder state transition.
- Persist (r), representation/quantizer version, latent dimension and the exact model/checkpoint hash with encoded data and snapshots.
- A ratio change must not silently reinterpret old codes. Decode with the exact representation configuration used to encode.
- Keep (r) policy independent from HMDLM hierarchy labels and reveal schedules.

## 3. HMDLM hierarchy and denoising-step policy

### 3.1 Fixed HMDLM baseline

- HMDLM is the sole planned hierarchical masked-diffusion architecture. Do not compare or stack it with the retired Residual-VQ, HDLM, HC-DLM or H-CDLM routes.
- Use task-specific per-position priority labels and preserve labeler provenance. The hierarchy is not a semantic-cluster vocabulary, a sequence-compression pyramid, or a dependency DAG.
- Implement joint token/hierarchy corruption and the two-stage reverse step: predict/update hierarchy first, then predict tokens conditioned on the updated hierarchy.
- Keep the initial level schedule fixed and paper-aligned. HMDLM's schedule is a soft probabilistic reveal preference.
- See [HMDLM integration plan](2026-12-09_hmdlm-integration.md) for equations, backbone constraints, implementation sequence and acceptance gates.

### 3.2 Denoising-step stopping (DC-M extension)

The paper does not establish a general adaptive early-stop controller. Begin with its fixed reverse-step schedule and use that as the correctness oracle.

- Audit existing terminal/sufficiency predictors; distinguish text EOS, task completion and "additional denoising is unlikely to help" as separate targets.
- Train/evaluate a denoising-step sufficiency estimator only after fixed-step HMDLM has a stable baseline and independent evaluator outcomes.
- Compare early-stop decisions against full-step output. Measure false early exits, missed quality improvements, steps saved, wall-clock saved, calibration and per-task-family regressions.
- On low confidence, OOD labels, failed quality checks or resource pressure, fall back to the fixed HMDLM schedule.
- Keep GraphPlan/Host hard dependencies outside the learned stop policy.

### 3.3 Backbone and structural integration

- Compare a paper-aligned bidirectional Transformer denoiser with bidirectional Mamba / DiffuMamba-H under the same HMDLM objective, labels, schedule and data.
- H-Net remains an optional structural segmentation path. It may be tested only after plain HMDLM baseline is stable.
- H-Net structural depth and HMDLM priority level are separate. Do not copy chunk depth into priority labels without an independently validated labeler.
- Freeze or refresh chunk boundaries per denoising step only as an explicit ablation; measure state/cache invalidation, variable-length batching, batch imbalance and end-to-end cost.

### 3.4 ProSeCo — Progressive Self-Correction (independent masked-DLM research candidate)

**Status: RESEARCH PLAN ONLY.** ProSeCo is an independent masked diffusion language model training/sampling method, not an AR speculative-decoding head and not a hierarchy replacement.

- Paper: *Learn from Your Mistakes: Self-Correcting Masked Diffusion Models* (2026), https://arxiv.org/abs/2602.11590
- Official implementation/checkpoints: https://github.com/kuleshov-group/proseco ; project page: https://yair-schiff.github.io/proseco/
- Core mechanism: reuse denoiser outputs to train both unmasking and correction; at inference interleave ordinary unmasking with corrective loops that can overwrite already-decoded tokens. Corrector frequency and correction-step budget are explicit compute controls.
- First reproduce the official baseline and audit license/data/checkpoint provenance. Then compare standard MDLM vs ProSeCo with identical backbone, data, tokenizer, seed and inference budget.
- Evaluate ProSeCo only as an optional later correction objective around the accepted HMDLM/MDLM denoising path; do not assume compatibility or merge objectives before an isolated ablation. No active model or checkpoint changes are implied.

## 4. Fast BLT / BLT-S

### 4.1 Scheduled candidate

Add **Fast Byte Latent Transformer (Fast BLT)** as an external reference and **BLT-S with k=16** as the initial scheduled candidate.

BLT-S uses the lightweight local decoder to draft bytes past normal patch boundaries and verifies the draft with the full BLT model. On greedy decoding, accepted output matches standard autoregressive BLT output; mismatched draft suffixes roll back to the first mismatch.

In the 3B HumanEval and MBPP results, BLT-S k=16 reports acceptance rates around 84–88%, with substantial memory-bandwidth reduction (about 63–77% across those two tasks). Across the paper's evaluated tasks, BLT-S is reported to preserve baseline task performance while reducing memory bandwidth; exact gains vary by task/model scale.

Paper: https://arxiv.org/abs/2605.08044
OpenReview/PMLR paper: https://openreview.net/pdf/6fb51f7a28147a2cfe42ee7306a2f681caafe648.pdf

### 4.2 Initial freeze rule

- Initial experiment uses fixed (k=16).
- Freeze BLT-S k setting and any associated draft/verification policy for the first matched evaluation. Do not add model-controlled (k), adaptive speculation depth or mixed BLT-S/BLT-D behavior at the same time.
- Compare against standard BLT AR and the accepted Byte/BPE + HMDLM paths with matched output quality and hardware.
- Record acceptance rate, rollback distance, decoder/global NFEs, memory bandwidth, latency, output identity, code/math task quality and long-context stability.
- Only after the fixed k=16 baseline is reproducible may alternative k values or adaptive k be opened as a separate ablation.
- Treat BLT-S as an external byte-level execution candidate, not as an automatic replacement for HMDLM or the Native shared model.

## 5. Unified planning and tool execution: GraphPlan + LLMCompiler + P-ReAct

### 5.1 Unified plan representation

Adopt **GraphPlan** as the canonical plan representation for:
- calculations and computational tools;
- read-only retrieval, search and file inspection;
- task decomposition and dependencies;
- planning, notes and evidence references;
- validation and result verification;
- deferred write/mutation actions.

LLMCompiler-style mechanics are integrated into this representation:
- planner emits nodes with typed action, arguments, expected output, dependencies, cost/budget and acceptance criteria;
- ready nodes are dispatched by a task-fetching scheduler;
- independent nodes execute concurrently;
- dependent nodes wait for referenced results;
- results stream back with task IDs and status;
- bounded retries/replanning route to explicit recovery nodes.

GraphPlan is the plan/data structure; LLMCompiler contributes the planner/task-fetcher/executor scheduling pattern. Do not implement two competing workflow managers.

Research reference: GraphPlan, *Planning as Graphs: Adaptive Agentic Planning for LLM Agents* (2026 preprint): https://ssrn.com/abstract=6502119
LLMCompiler, ICML 2024: https://proceedings.mlr.press/v235/kim24y.html

### 5.2 Tree lineage, rollback and revision

GraphPlan is a directed graph, not necessarily a tree. To make rollback and revision history easy to inspect:
- Each plan revision has an immutable revision ID and parent revision ID.
- A revision tree records branch creation, checkpoint, rollback target, replan and merge.
- Graph nodes carry their own execution attempts and evidence references; a revision tree does not duplicate the task graph.
- Rollback restores a prior plan/state snapshot or creates a new revision from it; it does not erase the failed attempt or its evidence.
- A retry must declare whether it reuses inputs, invalidates dependent outputs or requires a fresh observation.
- Replan branches remain bounded and are subject to ResourceBudget.

### 5.3 P-ReAct and removal of standalone ReAct route

- Use **P-ReAct** as the diffusion-aware early-dispatch pattern: dispatch a validated tool-call span while source-independent denoising continues.
- Remove standalone serial ReAct as an implementation/schedule target. It may remain a benchmark baseline only where needed to quantify the benefit.
- CID remains a research reference only; it is not the primary scheduled tool-runtime architecture in this route. Revisit only if P-ReAct + GraphPlan/DAG measurements show a concrete state-integration bottleneck.
- A tool call may dispatch only after the action span passes strict schema and argument validation.
- Tool results must not be inserted into an actively denoising token array. Integrate observations at explicit synchronization boundaries or through a separate typed Fact/evidence channel.
- Maintain request IDs, model-state generation IDs, freshness, deduplication and stale-result rejection.

P-ReAct reference: https://arxiv.org/abs/2602.07035

### 5.4 Write barrier during internal reasoning

Separate read/query operations from writes:
- **Allowed during internal reasoning:** pure calculations, deterministic local computation, read-only file/source inspection, read-only search/retrieval, read-only status checks and other non-mutating tools.
- **Blocked during internal reasoning:** file creation/edit/delete, code modification, Git commits/pushes, dataset mutation, checkpoint promotion, training launch, external messages, purchases, and other side-effecting writes.
- The model may draft proposed writes as GraphPlan nodes, notes or pending artifacts, but must not execute them during reasoning.
- Once reasoning/plan reaches an explicit commit boundary, the host validates permissions, schema, dependencies, resource budget and user approval where required; then write nodes execute as a separate phase.
- A failed write is recorded and routed through the revision tree; do not silently pretend the write occurred.
- Read-only result freshness must be rechecked before a deferred write if the target may have changed.

This is a model/host protocol rule, not a prompt-only instruction. Host enforcement is required.

### 5.5 Conversation-history snapshot retrieval (CHSR; PLAN ONLY)

- Keep CHSR independent of model KV/recurrent cache and distinct from INT-2 low-resolution **model-state** snapshot discovery. Its searchable objects are immutable conversation/decision/tool-event trees, not model checkpoints.
- Reuse MarkdownHistoryCache, FTS5/BM25, MMR and the shared Retriever contract; do not introduce a parallel history store or memory manager. SQLite holds queryable metadata and rebuildable indexes; canonical transcript/trace remains authoritative.
- Match by lexical, semantic/adapter-exposed representation, typed tree structure, intent/constraints and verified outcome. Store byte/character counts and tokenizer-fingerprinted exact token counts as separate features. Stable IDs only resolve returned candidates.
- Record observable structured frames and tool/evidence traces; do not claim hidden CoT access. Provide a concise read-only candidate hint at a supported prefill/next-decision boundary; never auto-replay prior tools or permissions.
- Rust is optional and limited initially to measured descriptor/tree comparison/reranking hot paths behind the existing native fallback boundary. Python remains the reference; add a Rust SQLite driver only if end-to-end benchmarks justify it.
- Implementation depends on typed trace/provenance, tokenizer/model fingerprints, retrieval evaluation corpus, and host read/write barriers. Full design and acceptance gates: [CHSR design](2026-12-08_conversation-history-snapshot-retrieval.md).

## 6. Ordered route and dependency gates

This is the integrated candidate route; project-wide P0/P0.5/P1 and later gates remain governed by the master plan.

| Order | Stage | Work | Gate / output |
|---:|---|---|---|
| 0 | P0 action boundary | protocol-capable typed ToolIntent; strict parser; fail-closed trace; host write barrier | existing P0 acceptance; no autonomous execution before approval |
| 1 | P0.5 peer-slot foundation | bounded peer slots, lifecycle, typed inbox, occupancy/context accounting | race/stale/restore/resource tests |
| 2 | P1 common data gate | provenance, row-level license, family-disjoint splits, independent holdouts, manifest/hash, resume/restore, frozen reference | no long training before gate |
| 3 | P1 representation baselines | Byte/BPE/AR + ordinary MDLM baseline + HMDLM inputs/labels | token quality, hierarchy calibration, task correctness |
| 4 | P1 HMDLM reproduction | joint token/hierarchy corruption, hierarchy head, token head, two-stage reverse sampler | paper traceability, matched quality/compute/memory, deterministic replay |
| 5 | P1 HMDLM backbone/policy | bidirectional Transformer reference; then Mamba/DiffuMamba-H and optional H-Net ablations; later denoising-step stopping | fixed-schedule parity; false-stop and quality gates |
| 6 | P2/P4 interoperability | H-Net Byte/BPE interoperability; BLT/BLT-S k16 external comparison; separate composition ablations | no architecture stacking without measured complementarity |
| 7 | Planning runtime | GraphPlan + LLMCompiler DAG; P-ReAct early dispatch; revision tree; post-reasoning write phase | task graph correctness, stale-result and rollback tests |
| 8 | P3–P5 | Native state bridge/restore, semantic/evidence/demo learning, topology and matched ablations | preserve existing master-plan dependencies |
| 9 | P6 and promotion | physical backends, OS isolation, candidate promotion and rollback | existing P5→v1.0→P6 and safety gates |

Parallel low-load source/license audits and reference implementations are allowed. Training, active runtime replacement, tool autonomy and checkpoint promotion remain dependency-gated.

## 7. Required cross-cutting evaluation

- Use multiple seeds and independent source/task-family holdouts.
- Keep a frozen pre-training checkpoint and measure old-capability retention separately from new capability acquisition.
- Report training tokens/steps, optimizer state, resume equivalence, checkpoint hash and hardware.
- Keep tokenizer, quantizer, hierarchy, (r), generator and inference-policy versions separately fingerprinted.
- Report matched end-to-end quality and cost; component microbenchmarks are not sufficient.
- Include Japanese text, Unicode, code, mathematics, long sequences and rare symbols.
- Do not promote from aggregate loss, code utilization or throughput alone.
- Preserve rejected/failed candidate results so that future work does not repeat the same experiment.

## 8. Candidate learning sources (HTTP links)

These links are registered for provenance/license audit and possible dataset curation. They are not blanket approval to train on every row. Preserve exact revisions/commit hashes and license metadata in the data manifest.

| Source | Candidate use | Initial notes / gate |
|---|---|---|
| https://huggingface.co/datasets/trjxter/DeepSeek-V4-Flash-0731-Teacher-Distillation-40513x/blob/main/LICENSES.md?code=true | tool-use, agentic, code and reasoning traces | 40,513 retained rows; mixed upstream licenses, including CC-BY-NC-SA and unknown rows. Row-level filtering is mandatory; do not treat dataset-level `other` as permissive. |
| https://huggingface.co/datasets/Phonsiri/Qwen3.5-Distillation-Dataset/blame/5790602a3778daf547cf15c63ff2846aa907fb79/README.md#1 | reasoning, math, coding, general instruction distillation | 7,500 synthetic rows; dataset card declares Apache-2.0. Card describes upstream prompts from OpenR1-Math-220k, ShareGPT and CodeAlpaca; inspect upstream terms and actual content before use. Pin the requested commit. |

| https://huggingface.co/datasets/HachiML/alpaca_jp_math | Japanese math and Python-assisted solution examples | Apache-2.0; 53,393 rows total, with a cleaned v1.0_cleaned split of about 10.3k rows. Synthetic data; audit duplicate/near-duplicate prompts and code correctness. |
| https://openhumanitiesdata.metajnl.com/ | discover humanities datasets and text sources | Journal/repository portal, not one uniform dataset or license. Select individual articles/datasets and audit their own repository, license, language and text rights before ingestion. |
| https://huggingface.co/datasets/globis-university/aozorabunko-clean | Japanese long-form literary text and language modeling | CC BY 4.0; 16,951 records. Dataset card says it filters Aozora works marked public domain and includes metadata/footnotes. Preserve attribution and filter modern orthography where desired. |
| https://huggingface.co/datasets/kunishou/amenokaku-code-instruct | Japanese code generation, code behavior and bug fixing | 5,376 rows; mixed license. The card describes 1,050 generation, 150 behavior-check and 4,000 bug-fix rows; apply row/source license filtering, including the AmenokakuCode License restrictions. |

Additional source notes:
- DeepSeek dataset card exposes structured tool-call and justified-abstention examples; keep both behaviors so the model learns when not to call tools.
- Qwen3.5 distillation set contains only a single train split. Create independent splits by source/prompt family rather than random row-only splits.
- HMDLM reproduction data must be selected by the paper's task-specific split and independently fingerprinted; do not contaminate reported evaluation by using held-out examples as training data.
- Aozora text is useful for Japanese fluency/long-context coverage but does not alone teach modern conversational or instruction-following behavior.
- Amenokaku is valuable for Japanese code tasks but mixed licensing prevents treating the whole archive as a uniform permissive corpus.

## 9. Unified single-model target and parameter budget (2026-12-08)

- Target one shared Native model/backbone/state for text, code, language understanding, affective/literary expression, image/video generation and 3D modeling. Typed modality adapters/decoders may exist inside the same model; do not solve integration by deploying independent full models and loosely chaining their outputs.
- Initial capacity plan: **20M** for the first text/code competence and reproducible training loop; **350M** as the main expansion target for broader language and multimodal competence; **1B maximum** only when sustained handset runtime measurements justify it. These are target stages, not claims of current achieved capability.
- Visual families remain separately measurable: diverse 2D expression; realistic 3D; anime-style 3D; geometry/modeling; video temporal consistency. Do not collapse them into one image-quality metric.
- Do not hard-fix image color representation to RGB16. Compare typed color/pixel/latent encodings with explicit color space, gamut, HDR/range, alpha and source-fidelity metadata. Pixel bit depth is separate from latent embedding width.
- Width selection must be a DC-M matched sweep, not copied from competitor dimensions. Track nominal width, effective rank, participation ratio, covariance spectrum, per-dimension activation/gradient, modality-specific utilization, retention and quality/compute Pareto frontiers. Preserve old capabilities during width expansion and test whether new dimensions actually become useful.
- Video temporal state and 3D geometry/topology/material/pose/camera are distinct representation requirements; share the backbone without flattening away their typed structure.

## 10. Supersession and status

This roadmap supersedes older conflicting implementation notes concerning:
- standalone ReAct as the chosen tool-control path (replaced by P-ReAct);
- independent unstructured tool planners or separate workflow managers (replaced by GraphPlan + LLMCompiler mechanics);
- NCM/HDLM-family hierarchy plans (replaced by the single HMDLM implementation track);
- unfrozen/adaptive BLT-S speculation settings in the first experiment (initial fixed k=16);
- fixed-only (r) policy (replaced by model selection over supported values, default r=16);
- any assumption that BSQ/LGQ/LFQ image metrics prove text transfer.

Status: **schedule and research documentation only**. No HMDLM model, hierarchy labeler, denoiser, (r)-selector, BLT-S path, GraphPlan executor, model weights, tokenizer, training run or active runtime was changed or enabled by this document.

## 11. Adaptive thinking, Neuralese translation and evaluator governance (2026-12-12)

**Detailed plan:** `docs/2026-12-12_adaptive-thinking-neuralese-and-evaluator-plan.md`.

- Add a coarse adaptive reasoning-budget ladder: Instant (512/1,024), NoThink (2,048), Short (4,096), Soft Long (16K, automatic default), Hard Long (32K; High Long is a legacy label), and Plen (no fixed logical ceiling, subject to host/provider/device limits).
- Automatic mode starts at Soft Long and may select a cheaper mode when sufficient; manual mode exposes the coarse selector/slider. User interruption overrides automatic routing and is logged as an explicit user-directed mode change.
- Separate reasoning budget from task phase, Decision vs Output operation, presentation and execution authority. ETA uses measured throughput/dependencies and calibrated uncertainty, not confidence alone.
- Plen is plan-first, with 64K/128K initial targets and explicit 256K then doubling expansions. It requires a plan, resource/acceptance criteria and bounded host-scheduled pause/resume; no unbounded self-triggering loop.
- Add Neuralese-like internal representation only where supported, plus a separately evaluated checkpoint-boundary translator. User-facing explanations are evidence-linked translations, not assumed verbatim access to hidden internal reasoning.
- Add an isolated Decision-only evaluator for critical review, bug/counterexample analysis, range-scoped warnings, stop/escalation and worst-case reporting. It cannot execute tools or modify its own reward policy.
- Blocking warnings stop side effects and move proposed work to a host/OS-enforced sandbox; execution requires explicit approval and immediate pre-action revalidation.
- Route all API credentials through a host-controlled broker. Model-visible code/plan uses numbered aliases such as `API-Key015`; actual secrets remain outside prompts, source, traces and logs.
- Validate the AVA-based reward/evaluator branch before activation: reward placement and arithmetic, success-over-failure ordering, default compatibility, evaluator false-negative/false-positive costs and reward-gaming resistance.
- Preserve the existing GraphPlan + LLMCompiler mechanics + P-ReAct tool-execution route. This plan adds budget, translation and evaluator governance; it does not create a competing planner or workflow manager.

**Status: PLAN ONLY.** No adaptive controller, Neuralese translator, evaluator, sandbox policy, credential broker, reward function, model weight, runtime permission or background scheduler is enabled by this entry.
