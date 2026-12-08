# DC-M01 統合学習・表現・推論実行ロードマップ
> Updated: 2026-12-08
> Status: PLAN / RESEARCH / EXPERIMENT CANDIDATES ONLY
> Authority: this route is synchronized with `docs/2026-11-13_master-implementation-plan.md` (the master plan, updated 2026-12-08) and `docs/EXECUTION_QUEUE.md`. The master plan controls global dependencies; this file contains the ordered candidate route and acceptance details.

## 0. Decision summary

This revision consolidates current decisions and supersedes conflicting older queue notes:
- Quantizer candidates: **BSQ, LGQ, LFQ**. Evaluate on the text latent distribution, not by transferring image metrics.
- Model-controlled compression ratio: expose a learned selection policy for supported (r) values; **default (r=16)**. Train across multiple (r) settings so the model can learn quality/resource trade-offs. This is independent of the frozen NCM hierarchy.
- Hierarchical generation: compare canonical NCM Residual-VQ against HDLM, HC-DLM and H-CDLM before selecting/fixing the representation/generator. Do not assume Residual-VQ is the final winner; keep architecture-specific hierarchy definitions separate.
- NCM termination/refinement stopping: investigate reuse of the project's existing terminal/sufficiency prediction path and environment fallback. Do not claim official NCM contains adaptive early exit; the official NCM description generates one forward pass per level and does not specify input-dependent level termination.
- Fast BLT / **BLT-S with fixed (k=16)**: scheduled comparison candidate. Freeze its inference setting initially; do not make (k) adaptive in the first implementation.
- Planning/runtime: **GraphPlan + LLMCompiler-style task fetching and asynchronous DAG execution**. GraphPlan is the unified plan representation; LLMCompiler contributes scheduling/execution mechanics. Rollback/revision history is represented as versioned tree lineage attached to graph nodes.
- Diffusion-aware action dispatch: **P-ReAct** is the selected early-dispatch pattern. Remove standalone ReAct from the planned implementation route; retain it only as a baseline if needed for controlled measurement.
- During internal reasoning, only read-only/query/calculation/inspection tools may run. Write/mutation tools are blocked until the reasoning/plan has reached its commit boundary; then validated writes are executed as a separate post-reasoning phase.
- Add **Conversation History Snapshot Retrieval (CHSR)** as a KV-independent, tree-aware approximate recall path over observable conversation/decision/tool traces. Extend the existing shared Retriever / MarkdownHistoryCache and SQLite FTS5 path; use Rust only for measured bounded descriptor/tree-comparison work. IDs are references, not search keys. Hidden chain-of-thought capture is not assumed. Design: [2026-12-08 CHSR](2026-12-08_conversation-history-snapshot-retrieval.md).
- Training sources listed in §8 are registered as candidates, not automatically approved training inputs. Provenance, row-level licensing, duplication, contamination and task-family splits remain mandatory.

## 1. Quantizer research: BSQ / LGQ / LFQ

### 1.1 Method differences

| Method | Discrete geometry | Lookup/codebook | Main strength | Main risk / cost |
|---|---|---|---|---|
| BSQ | Project to low-dimensional unit hypersphere, then sign/binary quantize | Implicit binary codebook; no learned embedding table | Parameter-efficient, cheap bit assignment, bounded quantization error in the paper's formulation | Fixed binary geometry may fit heterogeneous text latent distributions poorly; bit usage/correlation must be measured |
| LGQ | Learnable code vectors with temperature-controlled soft-to-hard assignment | Explicit learned code vectors; soft assignment during training, hard assignment at inference | Learns data-dependent geometry; peakedness + global usage regularizers; strong image reconstruction results and 100% usage in reported sweep | Assignment scoring cost scales with code count and latent width; soft assignment can be materially more expensive than sign quantization |
| LFQ | Per-dimension scalar/binary quantization (common form: sign) | Implicit codebook; no nearest-neighbor table | Very simple quantizer and entropy-based utilization regularization; established in MAGVIT-v2 visual tokenization | Fixed per-dimension geometry; bit dependencies and semantic allocation may be weak without a good encoder/objective |

### 1.2 Published image-domain evidence

**BSQ — Image and Video Tokenization with Binary Spherical Quantization (ICLR 2025)**
- Projects the visual latent to a lower-dimensional sphere, binarizes each dimension and maps back to the decoder latent.
- The implicit codebook has (2^L) binary patterns and requires no learned nearest-neighbor codebook.
- Reports up to 100× visual compression with minimal distortion and 2.4× throughput compared with the best prior methods in the paper's visual-tokenizer comparison.
- The paper reports faster convergence and better tokenizer quality than LFQ under its evaluated visual setup.
- The 2.4× figure is an end-to-end image/video tokenizer result, not a guaranteed 2.4× speedup over LGQ or in a text codec.

Paper: https://arxiv.org/abs/2406.07548
ICLR proceedings: https://proceedings.iclr.cc/paper_files/paper/2025/hash/e25198b6a75f74277ee3a2bd4165d9ef-Abstract-Conference.html

**LFQ — MAGVIT-v2 / Language Model Beats Diffusion**
- Uses lookup-free discrete visual codes; each latent dimension is quantized to a small fixed alphabet (binary in the simplest configuration).
- Entropy regularization encourages confident individual assignments and balanced aggregate bit usage.
- Demonstrates that a good visual tokenizer can materially improve downstream visual generation; this is not evidence that image-trained LFQ geometry transfers directly to text.
- Paper: https://arxiv.org/abs/2310.05737

**LGQ — Learnable Geometric Quantization for Image Tokenization (2026)**
- Replaces hard nearest-neighbor selection during training with temperature-controlled soft assignments, converging to hard assignments at inference.
- Uses a token-level peakedness regularizer and global code-usage regularizer; does not depend on EMA, dead-code resets or codebook reparameterization in the reported method.
- Under the paper's controlled VQGAN/ImageNet setup at K=16,384, reports 11.88% better rFID than FSQ and 6.06% better rFID than SimVQ, with 100% code utilization in the reported K sweep.
- The paper's quantizer-only forward/backward benchmark reports LGQ at 12.18 ms/iter and 3,165 MB at K=16,384, versus IBQ at 46.09 ms/iter and 4,700 MB. LGQ is 3.8× faster and 1.5× smaller than IBQ at that matched point.
- However, end-to-end epoch time is similar across methods in that experiment because the quantizer is only part of the full VQ-GAN training step. LGQ is not the cheapest quantizer; FSQ and LFQ have lower quantizer overhead in the reported table.
- The reported image-domain rFID and utilization are not text perplexity, semantic retention or NCM generator quality.

Paper: https://arxiv.org/abs/2602.16086
Official implementation: https://github.com/KurbanIntelligenceLab/LGQ

### 1.3 Text migration evidence boundary

No directly comparable public experiment was located in this research pass that takes image-trained BSQ or LGQ weights and demonstrates a small-retraining transfer into a text NCM codec. Existing literature supports the general use of discrete visual tokenizers and codebook-free quantization, but not the specific cross-modal transfer claim.

Therefore:
- Reuse the **quantizer algorithm/module design**, not the image encoder/decoder weights as if they were modality-independent.
- Treat image-trained projection matrices, code geometry, normalization statistics and loss weights as initialization candidates only.
- Text latents have different anisotropy, temporal dependence, token-frequency distribution, semantic hierarchy and sequence-length statistics. A visual model's good utilization or rFID does not establish text reconstruction or generator utility.
- The user's prior observation that an image-VQ-derived implementation can recover after limited text retraining is a project-local hypothesis to reproduce. It is not promoted to a general literature result until the exact checkpoint lineage, training budget and holdout results are recorded.

### 1.4 Matched text-transfer experiment

Use the same text data, byte/BPE representation, encoder/decoder capacity, sequence lengths, compute budget and downstream generator for all candidates.

Stages:
1. **Reference:** current/canonical NCM residual-VQ codec, with per-level utilization and reconstruction baselines.
2. **Quantizer-only transplant:** swap in BSQ, LGQ or LFQ while keeping interfaces and surrounding encoder/decoder architecture fixed; reinitialize only quantizer-specific state that cannot be transferred.
3. **Light adaptation:** short retraining of encoder/decoder projection and quantizer-specific parameters; record exact steps/tokens/compute.
4. **Strong retraining:** substantial end-to-end retraining with matched budget; report whether quality recovers and at what cost.
5. **From-scratch:** train the codec from scratch with each quantizer, separating true method capability from favorable initialization.
6. **Frozen codec downstream test:** freeze each accepted codec and train the same generator; do not infer downstream quality from reconstruction metrics alone.

Required measurements:
- Text reconstruction: byte-exact / character / token accuracy, edit distance, normalized distortion, UTF-8 validity, whitespace and punctuation fidelity.
- Semantic retention: semantic similarity, factual/detail retention, code syntax/AST/test validity, math equivalence where applicable.
- Quantizer health: per-dimension bit balance, bit correlation, joint entropy, effective code rate, code collisions, dead/rare code behavior, covariance spectrum/effective rank, quantization error and residual energy by level.
- Downstream: NCM generator loss/perplexity, sample quality, task accuracy, length/generalization, long-context stability and generation validity.
- Efficiency: encode/decode latency, train throughput, inference tokens/bytes per second, memory, parameter count, activation/transfer cost, P50/P95 and end-to-end time.
- Robustness: multiple seeds, domain shift, Japanese/English, code, mathematics, rare symbols and long sequences.

Adoption rule: no quantizer is selected by image rFID or utilization alone. Prefer the lowest total training + inference cost that passes text reconstruction, downstream quality and stability gates. Keep the canonical residual-VQ baseline until a candidate beats it on matched holdouts.

### 1.5 ANN index research — RobustiQ / VBLQ (separate from NCM quantizer candidates)

Add RobustiQ's Vector and Bilayer Line Quantization (VBLQ) as a candidate indexing/search method under the existing independent cuVS vector-indexing track. It is not a fourth NCM quantizer alongside BSQ/LGQ/LFQ and does not replace the canonical Residual-VQ codec. VBLQ uses coarse VQ followed by two LQ subdivision levels; the complete RobustiQ system also includes residual PQ encoding and asymmetric-distance query computation.

Use it first for stable vector collections (memory/evidence or other typed embeddings). For NCM codebook lookup, establish the canonical codec and exact-search baseline first; only test approximate VBLQ lookup if measured codebook size and lookup cost justify it. Compare exact search, VLQ, VBLQ/RobustiQ and cuVS-compatible indexes at matched recall and downstream quality. Track recall@k, candidate count, query/build/update latency, memory, index rebuild/version invalidation and downstream retrieval quality. Keep representation family, checkpoint fingerprint, dimensionality, metric and index version in the index contract.

VBLQ's finer partitioning does not remove upper-level route dependence and does not prove prevention of learned codebook collapse. Current Android/Qualcomm support is not assumed; begin with a CPU reference and treat optimized GPU work as a later host-specific gate.

Reference: RobustiQ, ACM ICMR 2019, DOI 10.1145/3323873.3325018, https://users.monash.edu/~yli/assets/pdf/icmr19-sigconf.pdf. Detailed role, implementation difficulty and acceptance gates: `docs/2026-11-28_embedding-representation-and-cuvs-track.md` §3.1.

## 2. Compression ratio policy (r)

### 2.1 Fixed baseline plus learned selection

- Default compression ratio: **(r=16)**.
- The model may select among supported (r) values through a dedicated typed policy/action head or equivalent existing model-controlled configuration path.
- The exact supported candidate set is established by codec feasibility and measured quality/cost; do not hardcode an untested list in the schedule.
- Train across multiple (r) values, including (r=16), with the same task-family holdouts. Randomized or curriculum sampling across supported values is acceptable only if the selected ratio is recorded in each sample/trace.
- The model's selection objective must distinguish quality loss, compute, memory, latency and task requirements; a lower token count alone is not a success signal.
- Learn the policy from verified outcomes and measured costs, not from self-reported quality. Begin with a bounded policy and retain host hard ceilings.
- The initial runtime must default to (r=16) when the selector is absent, uncertain, out of distribution or returns an unsupported value.

### 2.2 State/sequence consistency

- Select (r) before encoding a sample or at an explicit segment boundary. Do not change (r) mid-codeword or mid-sequence unless the representation explicitly records a boundary and decoder state transition.
- Persist (r), quantizer version, latent dimension, hierarchy fingerprint and codec/checkpoint hash with encoded data and snapshots.
- A ratio change must not silently reinterpret old codes. Decode with the exact codec configuration used to encode.
- Keep (r) policy independent from NCM hierarchy depth/level count.

## 3. Hierarchical representation selection and terminal prediction

### 3.1 Candidate hierarchy configuration

- Compare architecture families (canonical NCM Residual-VQ, HDLM, HC-DLM and H-CDLM when reproducible) under the same text/code holdouts; compare configurations within each family only after its basic path is established.
- Select the lowest total training + inference cost candidate that passes reconstruction, semantic/detail retention, downstream quality, stability and resource gates.
- Freeze the selected hierarchy/latent contract after acceptance. Do not expose hierarchy depth/level count as a free per-request model control in the initial runtime.
- Quantizer selection and (r)-selection remain separate axes. BSQ/LGQ/LFQ apply to Residual-VQ codec ablations; they are not generic quantizers for HDLM/HC-DLM/H-CDLM.

### 3.2 Reusing terminal/sufficiency prediction

The official NCM description says coarse-to-fine generation proceeds one forward evaluation per level; it does not document a general adaptive early-exit controller. Therefore the proposed optimization is a **DC-M integration candidate**, not a claimed built-in NCM feature.

- Audit the actual project source for an existing terminal/sufficiency predictor and determine whether it predicts output EOS, completion of a reasoning task, or sufficiency of another refinement level. These are different targets.
- If a compatible predictor exists, reuse it to estimate whether additional refinement is likely to improve the task result enough to justify its cost.
- If it predicts only text EOS, do not repurpose it as a level-sufficiency estimator without a separately trained/validated mapping.
- Connect the predictor to existing environment fallback: when confidence is low, state is out of distribution, output quality checks fail or resource capability is unavailable, use the accepted fixed-depth NCM path.
- Evaluate early-stop decisions against a full-depth oracle. Measure false early exits, missed quality improvements, compute saved, tail latency and per-task-family regression.
- Keep the fixed hierarchy and fixed-depth fallback available even after an adaptive stop policy is introduced.

### 3.3 DLM-based alternatives to NCM — hierarchy-preserving replacement track

The project goal is not to preserve the NCM name or Residual-VQ mechanism at all costs. Preserve the useful properties (coarse-to-fine abstraction, compact global state, progressive refinement and parallel work within a stage), then select the lowest-cost architecture that passes DC-M's text/code and later multimodal gates. Keep the canonical NCM implementation as a reproducible comparator until a replacement passes matched holdouts.

| Candidate | What hierarchy/state it provides | Fit to DC-M | Main limitation / status |
|---|---|---|---|
| **HDLM** — Hierarchical Diffusion Language Models | Discrete token hierarchy: detailed tokens map to coarser semantic cluster ancestors; reverse diffusion predicts progressively finer semantic scales. Standard MDLM is a special case. | Closest discrete DLM alternative when the main value sought is semantic coarse-to-fine hierarchy without a separate Residual-VQ tokenizer/generator pair. | This is a vocabulary/semantic hierarchy, not NCM-style sequence-length compression: token positions remain present. Cluster hierarchy is built from pretrained token embeddings/GIDD in the released reference; the official training example uses 8 GPUs and 512 denoising steps for sample generation. Adaptation to DC-M tokenizer, Japanese/code, small parameter budgets and non-text modalities is unverified. Official MIT-licensed code: https://github.com/zhouc20/HDLM ; paper: https://arxiv.org/abs/2510.08632 |
| **HC-DLM** — Hierarchical Continuous Diffusion Language Models | A persistent continuous latent trajectory is the only generative state; discrete token readouts are re-created each step and fed back as a scaffold for the next latent update. | Strong candidate for retaining global continuous state while enforcing discrete/text validity; directly targets parallel token dependency failures. Published 6M structured-task and 118M LM1B results provide a scale relevant to early DC-M experiments. | Not a multi-level Residual-VQ hierarchy or NCM-style sequence-length pyramid; it couples a continuous latent state (the paper's LM1B setup uses one latent token) with token readouts. LM1B's 118M excludes embeddings and training-only encoder; complete training model is about 200.5M. Training jointly optimizes encoder, denoiser and token predictor. Code/artifact availability must be rechecked before implementation. Paper: https://arxiv.org/abs/2610.02193 ; project: https://hc-dlm.github.io/ |
| **H-CDLM / H-CoBit** — Denoising Hierarchical Representations | Joint continuous diffusion over token representations and coarser semantic-cluster representations, with modality-specific samplers/schedules. | Potentially the closest candidate for a shared latent + multiple semantic granularities, and may map better to multimodal typed representation than discrete-only HDLM. | Current evidence is a recent preprint and reported text benchmarks; sequence-length compression and multi-modal unification are not established. Code release was announced as forthcoming in the paper. Paper: https://arxiv.org/abs/2610.08738 ; repository: https://github.com/matol-16/HCDLM |
| **Cola DLM** | Text VAE → continuous latent sequence → block-causal DiT/Flow-Matching prior → conditional text decoder. | Valuable architecture reference for separating global semantic organization from local token realization; authors explicitly discuss extension toward continuous modalities. | Published comparison/scaling regime is around 2B parameters, above DC-M's 1B ceiling; released inference path/checkpoint is not a ready small-model training recipe. Treat as design reference, not first implementation target. Paper: https://arxiv.org/abs/2605.06548 ; Apache-2.0 code: https://github.com/ByteDance-Seed/Cola-DLM |

**Selection sequence:**
1. Preserve Byte/BPE and current Native code/text baselines; do not train a full new hierarchy before the P1 common data/provenance/holdout/resume gate.
2. Establish a small matched baseline for canonical NCM Residual-VQ and a discrete MDLM baseline. Then prototype **HC-DLM** and **HDLM** separately; use H-CDLM when code and reproduction conditions are available. Do not stack all hierarchy methods in one model.
3. Compare same data exposure, tokenizer/serialization, parameter budget, training compute, sequence lengths, seeds and holdouts. For every candidate, record representation construction cost, inference steps/NFE, per-step FLOPs, actual wall-clock, peak memory, reconstruction/semantic retention, code correctness and task accuracy.
4. Evaluate whether a candidate's hierarchy actually preserves useful coarse information and improves refinement efficiency; measure level/cluster utilization, effective rank, error propagation, cross-position consistency and OOD recovery. A hierarchy label alone is not evidence of useful semantic abstraction.
5. Keep the selected architecture fixed for initial runtime. Revisit adaptive depth/scale only after fixed-structure baselines and full-depth oracle evaluation exist.

**Initial priority inference:** split priority by purpose. **HDLM is the first code-backed reference** because its official MIT-licensed training/evaluation repository is available; use it to establish a reproducible discrete semantic-hierarchy DLM baseline. **HC-DLM is the strongest architecture-fit candidate** for a shared continuous state with token feedback, but requires paper-faithful reproduction unless its implementation assets become available. H-CDLM follows as a multi-granularity candidate when its code/reproduction conditions are ready. This is a research priority, not an adoption decision.

**Important hierarchy distinction:** HDLM preserves semantic abstraction but not NCM's shorter coarse-level sequence; HC-DLM adds a shared continuous state but not NCM's multi-level residual sequence pyramid. H-CDLM adds multiple semantic granularities, but its sequence-compression benefit is not established. Cola DLM is the most relevant continuous-latent / cross-modal architecture reference, but its reported ~2B regime exceeds the current ceiling. Therefore no candidate is a complete drop-in replacement for every NCM advantage.

**Adjacent non-diffusion reference:** Dynamic Large Concept Models (DLCM, ICLR 2026) learns variable-length semantic concepts and reallocates computation into a compressed concept space. It is not a diffusion language model, and its learned semantic segmentation overlaps conceptually with the existing H-Net track. Keep it as a later adjacent comparison, not a direct DLM replacement. Paper: https://arxiv.org/abs/2512.24617 ; ICLR 2026: https://openreview.net/forum?id=vN7HfgJMMh.

**Orthogonal DLM inference optimizations:** after a base DLM is selected, evaluate inference-only schedules/edit refinements separately from architecture selection. DUS reports up to 5.8× over token-by-token MDLM decoding under its evaluated setup (https://proceedings.mlr.press/v306/luxembourg26a.html); RPD reports up to 6.06× throughput on LLaDA-8B MBPP under its benchmark (https://arxiv.org/abs/2609.36452); ME-DLM reports quality gains using one-eighth diffusion steps on its evaluated LLaDA setup (https://proceedings.mlr.press/v306/ren26t.html). These are not universal multipliers and their compatibility with HC-DLM's uniform token kernel or H-CDLM must be tested, not assumed.

### 3.4 ProSeCo — Progressive Self-Correction (independent masked-DLM research candidate)

**Status: RESEARCH PLAN ONLY.** ProSeCo is an independent masked diffusion language model training/sampling method, not an AR speculative-decoding head and not an NCM hierarchy replacement.

- Paper: *Learn from Your Mistakes: Self-Correcting Masked Diffusion Models* (2026), https://arxiv.org/abs/2602.11590
- Official implementation/checkpoints: https://github.com/kuleshov-group/proseco ; project page: https://yair-schiff.github.io/proseco/
- Core mechanism: reuse denoiser outputs to train both unmasking and correction; at inference interleave ordinary unmasking with corrective loops that can overwrite already-decoded tokens. Corrector frequency and correction-step budget are explicit compute controls.
- Reported results include LLaDA-Base 8B SFT and OpenWebText from-scratch generation. The project page reports ProSeCo SFT + Max sampling at HumanEval 72.56, MBPP 69.31, GSM8K 92.19 and MATH 55.06; these are paper-specific 8B setup results, not small-DC-M predictions. The paper reports a 2–4× sampling-speed range against standard MDM baselines in its fast regime, while extra correction compute can improve quality. Verify the exact speed/quality operating point rather than treating both maxima as simultaneous.
- Keep ProSeCo separate from Medusa (AR multi-head speculative verification), Diffusion in Diffusion (block-diffusion draft + global revision), and NCM (multiscale residual-VQ coarse-to-fine generation).
- First reproduce the official baseline and audit license/data/checkpoint provenance. Then compare standard MDLM vs ProSeCo with identical backbone, data, tokenizer, seed and inference budget. Measure correction gain, damage to initially correct tokens, calibration, diversity, OOD/long-sequence retention, NFE, wall-clock throughput, peak memory and training cost.
- Treat adaptation to the Native shared-GRU/NCM path as a later hypothesis, not a direct transplant: the current paper method is an MDM denoising/corrector training path. No Native AR/NCM weights, codec, runtime or active checkpoint are changed by this research item.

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
- Compare against standard BLT AR and the project's accepted byte/NCM path with matched output quality and hardware.
- Record acceptance rate, rollback distance, decoder/global NFEs, memory bandwidth, latency, output identity, code/math task quality and long-context stability.
- Only after the fixed k=16 baseline is reproducible may alternative k values or adaptive k be opened as a separate ablation.
- Treat BLT-S as an external byte-level execution candidate, not as an automatic replacement for NCM or the Native shared-GRU architecture.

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
| 3 | P1 representation baselines | Byte/BPE/AR + canonical NCM Residual-VQ; BSQ/LGQ/LFQ only as Residual-VQ quantizer ablations; multiple (r) values | reconstruction, semantic retention, per-level/bit metrics |
| 4 | P1 hierarchical DLM alternatives | matched HDLM / HC-DLM / H-CDLM candidate prototypes against NCM and MDLM | matched quality/compute/memory; select one fixed representation/generator family |
| 5 | P1 generator and adaptive policies | train the selected fixed hierarchy/generator and (r)-selector; evaluate terminal/sufficiency prediction | fixed fallback parity; false-stop and quality gates |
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
| https://huggingface.co/datasets/hazyresearch/ncm-datasets | NCM reference/evaluation and tokenized text streams | MIT; approximately 22.7 GB. Includes task evaluation sets and tokenized LM1B/TinyStories/OpenWebText streams. Use the intended split/task and respect evaluation holdouts; do not automatically merge evaluation data into training. |
| https://huggingface.co/datasets/HachiML/alpaca_jp_math | Japanese math and Python-assisted solution examples | Apache-2.0; 53,393 rows total, with a cleaned v1.0_cleaned split of about 10.3k rows. Synthetic data; audit duplicate/near-duplicate prompts and code correctness. |
| https://openhumanitiesdata.metajnl.com/ | discover humanities datasets and text sources | Journal/repository portal, not one uniform dataset or license. Select individual articles/datasets and audit their own repository, license, language and text rights before ingestion. |
| https://huggingface.co/datasets/globis-university/aozorabunko-clean | Japanese long-form literary text and language modeling | CC BY 4.0; 16,951 records. Dataset card says it filters Aozora works marked public domain and includes metadata/footnotes. Preserve attribution and filter modern orthography where desired. |
| https://huggingface.co/datasets/kunishou/amenokaku-code-instruct | Japanese code generation, code behavior and bug fixing | 5,376 rows; mixed license. The card describes 1,050 generation, 150 behavior-check and 4,000 bug-fix rows; apply row/source license filtering, including the AmenokakuCode License restrictions. |

Additional source notes:
- DeepSeek dataset card exposes structured tool-call and justified-abstention examples; keep both behaviors so the model learns when not to call tools.
- Qwen3.5 distillation set contains only a single train split. Create independent splits by source/prompt family rather than random row-only splits.
- NCM dataset is primarily a reproducibility/evaluation asset. Do not contaminate reported evaluation by using held-out examples as training data.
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
- mutable NCM hierarchy as a runtime policy knob (replaced by selected fixed/frozen hierarchy);
- unfrozen/adaptive BLT-S speculation settings in the first experiment (initial fixed k=16);
- fixed-only (r) policy (replaced by model selection over supported values, default r=16);
- any assumption that BSQ/LGQ/LFQ image metrics prove text transfer.

Status: **schedule and research documentation only**. No quantizer, NCM hierarchy, (r)-selector, BLT-S path, GraphPlan executor, model weights, tokenizer, training run or active runtime was changed or enabled by this document.
