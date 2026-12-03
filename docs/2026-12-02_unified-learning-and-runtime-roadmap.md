# DC-M01 統合学習・表現・推論実行ロードマップ
> Updated: 2026-12-03
> Status: PLAN / RESEARCH / EXPERIMENT CANDIDATES ONLY
> Authority: this route is synchronized with `docs/2026-11-13_master-implementation-plan.md` (the master plan, updated 2026-12-02) and `docs/EXECUTION_QUEUE.md`. The master plan controls global dependencies; this file contains the ordered candidate route and acceptance details.

## 0. Decision summary

This revision consolidates current decisions and supersedes conflicting older queue notes:
- Quantizer candidates: **BSQ, LGQ, LFQ**. Evaluate on the text latent distribution, not by transferring image metrics.
- Model-controlled compression ratio: expose a learned selection policy for supported (r) values; **default (r=16)**. Train across multiple (r) settings so the model can learn quality/resource trade-offs. This is independent of the frozen NCM hierarchy.
- NCM hierarchy: select the best supported fixed hierarchy from matched tests, then freeze the hierarchy configuration. Do not expose hierarchy depth/level count as a continuously mutable inference control in the first implementation.
- NCM termination/refinement stopping: investigate reuse of the project's existing terminal/sufficiency prediction path and environment fallback. Do not claim official NCM contains adaptive early exit; the official NCM description generates one forward pass per level and does not specify input-dependent level termination.
- Fast BLT / **BLT-S with fixed (k=16)**: scheduled comparison candidate. Freeze its inference setting initially; do not make (k) adaptive in the first implementation.
- Planning/runtime: **GraphPlan replaces TaskTree as the canonical workflow/plan representation**. LLMCompiler contributes task fetching and asynchronous DAG execution mechanics. Rollback/revision history is represented as versioned tree lineage attached to graph nodes. Existing TaskTree data and APIs require a staged migration/compatibility adapter; they are not a second long-term authority.
- Action dispatch: **P-ReAct** is included as the early-dispatch pattern for compatible diffusion-generation paths. Its use is capability-gated; do not force denoising-specific behavior onto H-Net/NCM/PHOTON or other non-DLM paths. Remove standalone ReAct from the planned implementation route; retain it only as a baseline if needed for controlled measurement.
- During internal reasoning, only read-only/query/calculation/inspection tools may run. Write/mutation tools are blocked until the reasoning/plan has reached its commit boundary; then validated writes are executed as a separate post-reasoning phase.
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

## 3. NCM hierarchy freeze and terminal prediction

### 3.1 Hierarchy configuration

- Compare candidate hierarchy configurations using the canonical NCM codec/generator path and the same text holdouts.
- Select the best fixed hierarchy based on downstream quality, inference cost, reconstruction and level contribution.
- Freeze hierarchy depth/level configuration after acceptance. Do not expose it as a free per-request model control in the initial runtime.
- Quantizer selection and (r)-selection remain separate axes; do not conflate a compression ratio change with changing the number of NCM residual levels.

### 3.2 Reusing terminal/sufficiency prediction

The official NCM description says coarse-to-fine generation proceeds one forward evaluation per level; it does not document a general adaptive early-exit controller. Therefore the proposed optimization is a **DC-M integration candidate**, not a claimed built-in NCM feature.

- Audit the actual project source for an existing terminal/sufficiency predictor and determine whether it predicts output EOS, completion of a reasoning task, or sufficiency of another refinement level. These are different targets.
- If a compatible predictor exists, reuse it to estimate whether additional refinement is likely to improve the task result enough to justify its cost.
- If it predicts only text EOS, do not repurpose it as a level-sufficiency estimator without a separately trained/validated mapping.
- Connect the predictor to existing environment fallback: when confidence is low, state is out of distribution, output quality checks fail or resource capability is unavailable, use the accepted fixed-depth NCM path.
- Evaluate early-stop decisions against a full-depth oracle. Measure false early exits, missed quality improvements, compute saved, tail latency and per-task-family regression.
- Keep the fixed hierarchy and fixed-depth fallback available even after an adaptive stop policy is introduced.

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

## 6. Ordered route and dependency gates

This is the integrated candidate route; project-wide P0/P0.5/P1 and later gates remain governed by the master plan.

| Order | Stage | Work | Gate / output |
|---:|---|---|---|
| 0 | P0 action boundary | protocol-capable typed ToolIntent; strict parser; fail-closed trace; host write barrier | existing P0 acceptance; no autonomous execution before approval |
| 1 | P0.5 peer-slot foundation | bounded peer slots, lifecycle, typed inbox, occupancy/context accounting | race/stale/restore/resource tests |
| 2 | P1 common data gate | provenance, row-level license, family-disjoint splits, independent holdouts, manifest/hash, resume/restore, frozen reference | no long training before gate |
| 3 | P1 representation baselines | canonical NCM residual-VQ baseline; BSQ/LGQ/LFQ text transfer stages; multiple (r) values including default 16 | per-level/bit metrics, reconstruction and downstream quality |
| 4 | P1 NCM hierarchy selection | matched hierarchy sweep, select one fixed hierarchy and freeze | quality/resource acceptance; no free hierarchy mutation |
| 5 | P1 generator and adaptive policies | frozen codec + candidate generator backbone (GRU is not the assumed final backbone); train (r)-selector; evaluate terminal/sufficiency predictor | fixed fallback parity; false-stop and quality gates |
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

## 9. Supersession and status

This roadmap supersedes older conflicting implementation notes concerning:
- standalone ReAct as the chosen tool-control path (replaced by P-ReAct);
- independent unstructured tool planners or separate workflow managers (replaced by GraphPlan + LLMCompiler mechanics);
- mutable NCM hierarchy as a runtime policy knob (replaced by selected fixed/frozen hierarchy);
- unfrozen/adaptive BLT-S speculation settings in the first experiment (initial fixed k=16);
- fixed-only (r) policy (replaced by model selection over supported values, default r=16);
- any assumption that BSQ/LGQ/LFQ image metrics prove text transfer.

Status: **schedule and research documentation only**. No quantizer, NCM hierarchy, (r)-selector, BLT-S path, GraphPlan executor, model weights, tokenizer, training run or active runtime was changed or enabled by this document.


## 10. 2026-12-03 Native architecture and planning amendment

This section is the current amendment for Native backbone, planning ownership and H-Net/NCM integration. It supersedes conflicting older statements in this document and older dated plans. It does not promote any candidate to an active runtime or change the global P0–P7 gates.

### 10.1 GraphPlan replaces TaskTree

- **GraphPlan is the target canonical workflow/plan representation**, replacing TaskTree as the long-term owner of task identity, dependencies, lifecycle, ready-state and execution evidence references.
- LLMCompiler contributes planner/task-fetcher/asynchronous DAG execution mechanics. It is not a second workflow manager.
- P-ReAct is a capability-gated dispatch adapter for compatible diffusion-generation paths. It is not a universal execution primitive and must not assume that H-Net/NCM/PHOTON generation is ordinary token denoising.
- Revision history remains a separate immutable revision tree (revision ID, parent ID, branch/merge/rollback metadata). GraphPlan remains a DAG/graph, not a tree.
- MemoryWorkbench continues to own typed epistemic memory, evidence, references and proposals. VerifiedToolTraceStore continues to own verified action traces. ResourceBudget/Host Gateway continue to own resource admission, permission and hard limits.
- Existing TaskTree schemas, persisted records, imports and consumers must be inventoried before migration. Use a one-way, validated import/migration adapter and temporary compatibility facade where required. Do not keep TaskTree and GraphPlan as two independently mutable workflow authorities.
- Migration acceptance requires graph identity/dependency/lifecycle parity, approval and completion semantics, persistence/resume, stale-result handling, rollback/revision lineage and evidence-reference parity. Until that gate passes, existing runtime consumers may still read TaskTree; this is migration residue, not the target architecture.

### 10.2 Encoder / Decoder MoE in one shared model

- Add an Encoder-side and Decoder-side MoE role within the same Native model, backed by a shared expert pool and shared learned expert memory/knowledge. This is not a proposal to deploy two independent resident models.
- Input-side encoding and output-side decoding remain distinct functional roles. Their routing, conditioning and interface may differ; the exact router topology and degree of parameter sharing are not frozen by this amendment.
- Keep the existing Dense path as a matched baseline. Preserve explicit expert identity, routing trace, load/capacity limits and model/checkpoint fingerprint.
- NCM-specific compatibility is a required research gate: test latent distribution drift, encoder/decoder reconstruction agreement, codebook utilization/collapse, gradient interference, expert imbalance, same-level parallel prediction and downstream generation quality.
- Do not assume that shared expert memory guarantees compatible latent representations. Compare Dense, Encoder-only MoE, Decoder-only MoE and shared-pool Encoder+Decoder MoE under matched data/compute/holdouts before promotion.
- This amendment adds the architecture target and evaluation requirement only; it does not select a particular router algorithm or declare the combined design validated.

### 10.3 GRU scope correction

- GRU implementations, including TinyCharGRU and Multi-timescale GRU experiments, are **prototype/test/reference paths**, not the assumed final DC-M backbone.
- Multi-timescale GRU is not a required architecture stage. Preserve its prior notes/results as historical research, but remove it from the main implementation critical path unless a future explicit decision reopens it.
- Replace GRU-specific assumptions in future integration plans with a model-neutral backbone contract. Do not design H-Net/NCM, Effective Neuron, MoE or multimodal interfaces around GRU hidden-state semantics by default.
- Existing GRU tests and checkpoints remain useful as baselines and must not be deleted or migrated without separate evidence and approval.

### 10.4 H-Net, Byte/BPE and tokenizer boundary

- Byte and byte-level BPE are fixed-segmentation baselines. H-Net is a learned, input-dependent segmentation/sequence architecture that can replace the fixed tokenizer-centric segmentation path within its own model route; it is not merely another tokenizer vocabulary.
- H-Net does not make bytes disappear: byte input/output and reversible source-span mapping remain representation concerns. Compare raw Byte, byte-level BPE and H-Net segmentation on reconstruction, boundary statistics, semantic/detail retention, downstream quality and cost.
- Preserve separate identities for source bytes/token IDs, H-Net boundaries/chunks and NCM discrete codes. Never conflate H-Net chunk boundaries with NCM residual hierarchy levels.
- A BPE tokenizer may remain for external providers, baselines or compatibility even if the Native H-Net path does not use it as its primary segmentation mechanism.

### 10.5 NCM replacement / PHOTON-like alternatives

- NCM remains a candidate, not an irrevocable central component. Evaluate whether the H-Net → NCM → H-Net composition introduces material incompatibilities or costs that outweigh its benefit.
- Add a **PHOTON-like hierarchical representation/generation family** as a conditional replacement/comparison research branch, not as an adopted replacement.
- Compare NCM, the PHOTON-like candidate and any proposed hybrid against the same task/sequence/compute conditions. Required measures include reconstruction and semantic/detail retention, long-context state/KV cost, generation quality, parallelism, latency, memory, training cost, recovery and compatibility with shared Expert memory.
- Do not combine two hierarchical compressors by default. Test whether their hierarchy levels duplicate, conflict or compound information loss. Retain the simplest candidate that meets the target gates.
- Keep paper-faithful upstream NCM/PHOTON reproduction distinct from DC-M-specific adaptations (including Mamba-3 or MoE substitutions). A replacement decision requires a written comparison and explicit acceptance; this amendment does not make that decision.

### 10.6 Effective Neuron research boundary

- Continue the existing Effective Neuron research and CPU-reference track as a model-neutral logical state/topology/activation layer. Do not describe it as a proven accelerator or as a replacement for the model backbone.
- Reuse the existing research plan and benchmark record. Evaluate benefits (state identity/persistence, selective activation, topology changes and logical/physical placement separation) against costs (sparse gather/scatter overhead, indexing/scheduling, locality/cache misses, device transfer/synchronization and dense crossover).
- Any claim of speedup requires end-to-end matched measurements on the target backend; logical sparsity or lower active density alone is insufficient.
- Effective Neuron, MoE routing and StarPU/DARTS scheduling retain separate ownership: logical state/topology, parameter expert selection, and physical task/data scheduling respectively.

### 10.7 RQ-MoE / PQ-MoE naming

- RQ-MoE remains the residual-quantization candidate already registered in the research plan.
- Do not add a PQ-MoE implementation target until the exact paper/repository meant by “PQ-MoE” is identified. If PQ means Product Quantization + MoE, register it as a separate candidate and compare its factorized subspace quantization against residual-stage quantization; do not assume the acronym refers to one canonical architecture.

### 10.8 Status

- Adopted planning changes: GraphPlan replaces TaskTree as the target workflow authority; LLMCompiler mechanics and capability-gated P-ReAct are included; Encoder/Decoder roles use a shared expert pool and shared learned expert memory; GRU is prototype-only.
- Conditional research: NCM vs PHOTON-like replacement; NCM/MoE compatibility; H-Net vs Byte/BPE representation comparisons; Effective Neuron benefit/cost evaluation.
- Not adopted: a specific MoE router topology, PHOTON replacement, NCM+PHOTON hybrid, PQ-MoE, or a new Multi-timescale GRU stage.
- Documentation only. No runtime, model weights, checkpoint, tokenizer, TaskTree code, GraphPlan executor or training pipeline is changed/enabled by this amendment.
