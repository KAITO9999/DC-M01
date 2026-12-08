# Sequence, memory, inference and model-efficiency candidates (2026-12-09)

**Status: research / implementation planning only.** This document records selected candidates and their ownership boundaries. It does not claim code integration, model training, checkpoint changes, runtime activation, or permission changes.

## 1. NCM replacement decision — current source of truth

The project goal is to preserve useful properties rather than preserve the NCM name or Residual-VQ mechanism at all costs: coarse-to-fine abstraction, compact global state, progressive refinement, and parallel work within a stage.

Current planned comparison:
1. **HDLM** — first code-backed reference for a reproducible discrete semantic-hierarchy DLM baseline.
2. **HC-DLM** — strongest current architecture-fit candidate for shared continuous state with token feedback; requires paper-faithful reproduction unless implementation assets become available.
3. **H-CDLM** — multi-granularity candidate after its code/reproduction conditions are ready.
4. **Canonical Residual-VQ NCM** — reproducible comparator, not a guaranteed final winner.
5. **PHOTON** — historical adjacent comparison/partial-transfer reference, not the current selected full replacement route.

The selection must be made using matched data exposure, tokenizer/input, parameter and compute budgets, held-out families, reconstruction/semantic retention, generation quality, sequence/latent length, actual forward passes, memory and latency. The hierarchy/latent contract of a winner is frozen/versioned before runtime use. Do not stack candidate architectures before independent baselines demonstrate complementarity.

H-Net remains a distinct dynamic-segmentation / hierarchical-tokenization research path. H-Net chunk hierarchy and NCM/HDLM/HC-DLM semantic or latent hierarchy are not interchangeable; composition is a separate ablation.

## 2. Revision-capable diffusion generation

### PURL — selected comparative training candidate
Paper: *When Should Diffusion Language Models Reconsider Their Commitments?* https://arxiv.org/abs/2611.11551

Jointly learns edit selection, unmask selection and token prediction, allowing a masked diffusion model to revise previously committed tokens. The paper reports up to 47.4% relative accuracy improvement and up to 8× fewer scheduled decoding rounds in its evaluated tasks. Compare against the current NCM generator and existing self-correction candidates; do not treat the result as a DC-M forecast.

### ASRD / Anchor Decoding — selected inference candidate
Paper: *Follow the Latent Roadmap: Navigating Revocable Decoding for Diffusion LLMs with Anchor Tokens* https://arxiv.org/abs/2606.16847

One method under two names, not two separate candidates. Uses temporally stable anchor tokens and embedding-space anchor guidance/perturbed verification to reduce error propagation and local reinforcement. Training-free in the paper. Compare anchor confidence with NCM/H-Net semantic hierarchy confidence; they are different concepts.

### Rider — selected inference optimization candidate
Paper: *Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models* https://arxiv.org/abs/2612.07680

Prediction-streak-based KV reuse with periodic recomputation, invalidation after token changes/rollback, and confidence-drop filtering for rollback. It is a decoder optimization for rollback-capable DLMs, not a general KV cache for arbitrary recurrent or causal models. Evaluate after a rollback-capable baseline exists; compare with PURL and other revision methods.

**Comparison contract:** PURL changes learned revision behavior; ASRD changes anchor-guided inference; Rider reduces recomputation while retaining rollback. Evaluate separately first, then PURL+ASRD, PURL+Rider and all-three only if their cache/state contracts are compatible. Track quality, correction precision/recall, damage to correct tokens, NFEs, rollback count, recomputed positions, KV bytes, latency and peak memory.


### Gram2Token — selected grammar-constrained decoding optimization
Paper: *Gram2Token: Enabling Run-time GPU-Native Grammar-Constrained Decoding for LLMs* https://proceedings.mlr.press/v306/hua26b.html

Compiles grammar/tokenizer transitions into GPU-native token validity masks and transition tables, reducing CPU↔GPU parser synchronization during structured generation. It accelerates enforcement of a grammar; it does not establish semantic correctness. Evaluate only where a supported GPU backend and repeated grammar use justify preprocessing.

### Lookahead-then-Verify (LAVE) — selected diffusion constrained-decoding candidate
Paper: *Lookahead-Then-Verify: Reliable Constrained Decoding for Diffusion LLMs under Context-Free Grammars* https://arxiv.org/abs/2602.00612

Uses sampled lookahead completions to test whether proposed tokens can extend to a valid CFG string while other positions remain masked; includes a recovery path for repeated rejection. It addresses the non-prefix intermediate states of diffusion generation, unlike ordinary autoregressive prefix parsing.

### SASFT — selected multilingual output-control training candidate
Paper: *SASFT: Sparse Autoencoder-guided Supervised Finetuning to Mitigate Unexpected Code-Switching in LLMs* https://proceedings.iclr.cc/paper_files/paper/2026/hash/17826a22eb8b58494dfdfca61e772c39-Abstract-Conference.html

Uses SAE-derived language features to guide SFT against unintended code-switching. Treat as a controllable language-consistency objective, not a universal ban on mixed-language output; explicitly requested code-switching must remain possible. Measure language adherence, intended switching, multilingual competence and regression separately.

## 3. RAG and KV-cache / agent-state systems

### SR-RAG — already selected; primary source router
Paper: https://aclanthology.org/2026.findings-aacl.28/

Existing decision in the knowledge-boundary plan §8.1 is authoritative. No duplicate entry or new retrieval store is introduced here.

### CacheBlend — selected RAG prefill optimization candidate
Paper: *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion* https://arxiv.org/abs/2405.16444

Reuses per-document KV caches and selectively recomputes tokens affected by document/context fusion. Candidate for reducing RAG prefill/TTFT, downstream of SR-RAG's source selection. It is attention-KV-specific and requires cache correctness when document order/context changes.

### PolyKV — selected shared-cache compression candidate
Paper: *PolyKV: A Shared Asymmetrically-Compressed KV Cache Pool for Multi-Agent LLM Inference* https://arxiv.org/abs/2604.24971

Shares one compressed cache across concurrent agent contexts; keys use int8 while values use a 3-bit TurboQuant-style path in the paper. Evaluate cache identity, reader isolation, error accumulation, prompt divergence and quality under DC-M's actual agent/context workloads. Do not assume the paper's reported 2.91× compression / 97.7% memory reduction generalizes.

### ForkKV — selected copy-on-write multi-LoRA cache candidate
Paper: *ForkKV: Scaling Multi-LoRA Agent Serving via Copy-on-Write Disaggregated KV Cache* https://arxiv.org/abs/2604.06370

Separates shared cache portions from adapter-specific cache deltas using CoW and a DualRadixTree, with a specialized reconstruction/attention kernel. Complementary to PolyKV in principle: CoW addresses cache divergence from LoRA variants; PolyKV addresses compression/shared readers. Their composition is unverified and must not be assumed.

### thaw — selected live-session snapshot/fork tool candidate
Project: https://github.com/thaw-ai/thaw

Snapshots model weights, KV cache, prefix-hash/block-table and scheduler state so a live inference session can be restored/forked. Apache-2.0 project; restore path is CUDA-oriented (CUDA 12+), while inspect/diff/log operations are CPU-only. Treat as an external systems reference/tool, not an Android/Termux-ready backend. Audit engine/version compatibility and exact snapshot invariants before any integration.

### Launch-Policy — selected client-side agent scheduling candidate
Paper: *When, Which, and What to Fork: The Launch-Policy Design Space for LLM Agents* https://arxiv.org/abs/2611.35172

Controls when follower agents start and which verified leader checkpoint they inherit, including transcript and modified filesystem state. It acts at agent admission/checkpoint-selection level; thaw acts at engine/session-state snapshot/restore level. Potentially complementary, but checkpoint validity and filesystem/tool-state consistency must be owned by DC-M's host/TaskTree contract.

### ELDR — selected serving-side MoE routing candidate
Paper: *ELDR: Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving* https://doi.org/10.1145/3828523.3857077

Uses prefill expert-activation signatures to route requests to decode workers with overlapping expert usage while balancing load. It changes request placement, not model gate decisions. The evaluated vLLM deployment uses multi-GPU PD-disaggregated MoE serving; not a local single-device inference optimization. Keep as a future serving/cluster candidate.

## 4. SSM, long-context memory and continual learning

### LAMB — selected training-free context-filtering candidate
Paper: https://aclanthology.org/2025.acl-short.96/

Attention-guided token filtering preserves important tokens for long-context SSM inference. Compare against H-Net segmentation, context retrieval and other token selection methods; do not simply stack filters because repeated pruning may discard complementary information.

### MemLLM — explicit read-write memory learned through fine-tuning
Paper: *MemLLM: Finetuning LLMs to Use An Explicit Read-Write Memory* https://arxiv.org/abs/2404.11672 ; TMLR 2025 record: https://mlanthology.org/tmlr/2025/modarressi2025tmlr-memllm/

Fine-tunes an LLM to issue explicit memory read and write operations through a structured memory API, targeting rare facts, changing facts and interpretability beyond implicit parametric storage. This is the specific MemLLM requested here, not the separate 2026 in-storage KV acceleration work with a similar name.

DC-M fit: use it as a reference for model-controlled memory access over the existing typed memory substrate. Do not create a parallel memory store or allow unverified writes to become canonical facts. Reuse MemoryWorkbench / existing memory stores and TaskTree/host write barriers; require provenance, typed fact status, conflict checks, read/write budgets, reversible proposals, and evaluator-confirmed promotion. Compare explicit API access against existing deterministic retrieval and SR-RAG selection on rare-fact recall, update correctness, stale-fact handling, write precision, interpretability and latency.

### HMM — selected hierarchical-memory Mamba candidate
Paper: *Mamba with Hierarchical Memory: Solving Representation Bottleneck in Long Sequence Modeling* https://arxiv.org/abs/2608.02347

Adds paragraph-level semantic working memory and compressed persistent memory to a pretrained Mamba backbone. This is a long-context memory-augmented SSM candidate, not the same as the user's existing six-stage NCM semantic hierarchy or MemLLM's explicit read/write API. Compare memory extraction, update, retrieval, state size and cross-task retention.

### SparseSSM — selected model-compression candidate
Paper: *SparseSSM: Efficient Selective Structured State Space Models Can Be Pruned in One-Shot* https://proceedings.mlr.press/v306/tuo26a.html

Extends second-order OBS-style pruning to selective SSMs, including time-shared/discretized state-transition parameters and FFN components. Reported 50% SSM-weight pruning without fine-tuning is paper-specific. Apply only to an SSM candidate after a frozen baseline and recovery/quality tests exist.

### Inf-SSM — selected continual-learning regularizer candidate
Paper: *Exemplar-Free Continual Learning for State Space Models* https://arxiv.org/abs/2505.18604

Constrains infinite-horizon SSM behavior through extended-observability subspace geometry / Grassmannian regularization, rather than constraining only weight updates. Relevant to exemplar-free retention for SSMs, but its Sylvester-equation and matrix-cost profile must be assessed at DC-M dimensions.

### Mamba-CL — selected continual-learning alternative
Paper: *Mamba-CL: Optimizing Selective State Space Model in Null Space for Continual Learning* https://arxiv.org/abs/2411.15469

Uses null-space projection to update Mamba parameters orthogonally to prior-task feature subspaces. Compare against Inf-SSM as an alternative continual-learning constraint; do not combine both regularizers before measuring their overlapping preservation objectives and compute cost.

### Echo — selected associative-recall architecture candidate
Paper: *Echo: KV-Cache-Free Associative Recall with Spectral Koopman Operators* https://arxiv.org/abs/2605.06997

Spectral Koopman Attention augments SSM blocks with constant-memory sufficient statistics for associative recall, aiming to avoid both Transformer KV growth and the SSM memory cliff. This entry refers to the Spectral Koopman paper, not the separate ECHO KV-cache offloading serving system. Reproduce recall, numerical stability, rank sensitivity and end-to-end language quality.

### Raven — selected sparse-memory SSM candidate
Paper: *Raven: High-Recall Sequence Modeling with Sparse Memory Routing* https://arxiv.org/abs/2607.25357

Maintains a fixed set of memory slots and uses learned input-dependent sparse routing to decay/update only selected slots. It targets the trade-off between dense recurrent-state interference and sliding-window hard eviction. Compare its memory-slot semantics with H-Net/NCM and HMM before composition.

### DART — selected recurrent-state retrieval candidate
Paper: *DART: Decoded Attention over Recurrent States for Efficient Long-Context Sequence Modeling* https://arxiv.org/abs/2608.02032

Retains chunk state contributions from Mamba-2 scans as state memories, decodes token-conditioned keys/values and applies state-memory attention. It is a hybrid retrieval path over recurrent state, not the StarPU/DARTS scheduler already in the project. Keep naming distinct.

## 5. Model definition, MoE specialization, merging and structured inference

### Axon — selected model-specification/toolchain candidate
Paper: *Write Once, Run Everywhere: The Axon DSL for Shape-Safe and Framework-Agnostic LLM Architectures* https://arxiv.org/abs/2608.19889

A strongly typed architecture DSL that generates implementations for PyTorch, Triton, JAX, MLX and vLLM. This is a portability/specification toolchain, not an architecture to add as a second runtime. Audit generated-code correctness, supported operators, export fidelity and dependency costs before use.

### TENP — selected MoE structured-pruning candidate
Paper: *TENP: Trapezoidal Expert Neuron Pruning For Mixture-of-Experts* https://aclanthology.org/2026.findings-acl.1049/

Retains important experts and prunes neurons within less important experts in a layer-dependent trapezoidal pattern. Compare with unstructured pruning and expert removal using quality, activated parameter count, real kernel speed and memory—not sparsity percentage alone.

### NeuronMoE — selected cross-lingual expert-allocation candidate
Paper: *NeuronMoE: Efficient Cross-Lingual Extension via Neuron-Guided Mixture-of-Experts* https://aclanthology.org/2026.eacl-long.117/

Uses measured language-specific neuron diversity to guide per-layer expert allocation. It addresses multilingual extension, not general-purpose dynamic MoE routing. DC-M should first verify whether a shared-backbone/sparse-neuron design is compatible with the one-model target and its multilingual evaluation.

### GS3R — selected continual model-merging candidate
Paper: *Robust and Efficient Continual Model Merging via Global Singular Subspace Separation and Restoration* https://arxiv.org/abs/2611.10881

Preserves task-wise singular subspaces and reallocates rank during repeated task-model merging, with a compact restoration state and pre-merge restoration/flushing. Relevant only if DC-M adopts separate task adapters/checkpoints that need continual merging; it does not by itself solve catastrophic forgetting during a single model's sequential training.

### Neural Dual Bounds — selected structured-inference candidate
Paper: *Neural Dual Bounds: Valid-by-Construction JGLP Warm-Starts for MAP and Constrained MAP* https://arxiv.org/abs/2611.19218

A network predicts dual messages that are valid upper bounds for MAP inference and warm-starts a JGLP optimizer. This is a neuro-symbolic/probabilistic graphical-model solver component, not a general LLM confidence score. Consider only for GraphPlan tasks that can be represented as factor graphs / constrained MAP, and preserve the formal bound certificate.

## 6. Unresolved identifier

### ASSE — not registered as an implementation candidate yet

Searches did not identify a unique paper or implementation matching the exact acronym “ASSE” in the supplied SSM/LLM context. Do not guess an expansion or attach an unrelated method. Add it once the user supplies a title, URL, author, or repository.

## 7. Integration order and acceptance

1. Keep current global P0–P7 and P1 data/provenance/holdout/resume/restore gates unchanged.
2. Complete source/code/license/API audits before training or runtime integration.
3. Establish one reference per functional layer: (a) DLM revision, (b) source routing, (c) memory/state, (d) cache/agent fork, (e) SSM continual learning, (f) MoE pruning/allocation, (g) structured inference.
4. Compare candidates within each layer before stacking: PURL/ASRD/Rider; HMM/Echo/Raven/DART; Inf-SSM/Mamba-CL; PolyKV/ForkKV/thaw/Launch-Policy; TENP/NeuronMoE/GS3R.
5. Reuse MemoryWorkbench, TaskTree, ResidentMemoryStore/TieredCognitiveMemory, SourceReliabilityLedger, BayesianEvidenceAccumulator, Context Retrieval, ResourceBudgetVector and existing checkpoint/restore contracts. No duplicate memory manager, retrieval index, resource governor, or workflow engine.
6. Promotion requires matched held-out task quality, retention/forgetting, resource/latency/energy, cache correctness, rollback/restore and multi-seed reproducibility as applicable.
7. Android/Termux feasibility is a separate gate. Server GPU results, CUDA kernels, vLLM/PD-disaggregation, SSD ISP and multi-GPU cache systems are not assumed portable to the handset.

**Status:** Planning/reference updates only. No code, training data, model weights, checkpoints, runtime, network permission, or active execution path was changed.


## 8. Diffusion denoiser backbone candidate

### DiffuMamba-H — hybrid bidirectional Mamba / attention denoiser

- **Status:** [CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY] [PLATFORM-LIMITED]
- Paper: *DiffuMamba: High-Throughput Diffusion LMs with Mamba Backbone*, ICML 2026 / PMLR 306. https://proceedings.mlr.press/v306/singh26d.html ; arXiv: https://arxiv.org/abs/2511.15927
- Architecture: masked diffusion denoiser using bidirectional Mamba blocks, with DiffuMamba-H interleaving attention layers to retain some global attention capacity. In the reported hybrid configuration, attention is inserted periodically (one attention layer per five Mamba layers in the paper's described setup).
- Reported results: up to 4.3× inference throughput over the Transformer diffusion baseline for DiffuMamba-H on long sequences, across experiments up to 1.3B parameters. The 8.2× figure belongs to the pure DiffuMamba variant, not DiffuMamba-H. These are upstream results, not DC-M estimates.
- **DC-M use:** first evaluate as a denoiser-backbone ablation under HDLM's hierarchical discrete diffusion objective. Keep HDLM's ancestor mapping, hierarchy transition process, time conditioning, reverse transition and ELBO/loss contract separate from the Mamba-H backbone. The denoiser must still produce the required token/cluster-conditioned distributions.
- **Not a hierarchy replacement:** DiffuMamba-H supplies a sequence-mixing/denoising backbone; it does not supply HDLM's semantic hierarchy or NCM's residual-VQ codec.
- **NCM boundary:** do not label a DiffuMamba-H masked-diffusion model as paper-faithful NCM. NCM predicts a sequence of progressively longer residual-code levels, with positions within each level in parallel; DiffuMamba-H is designed for bidirectional masked denoising. An NCM + Mamba generator would be a separate adaptation and must preserve/test same-level parallel prediction.
- **Complexity caveat:** the hybrid attention layers retain attention-related sequence-length costs; do not attribute pure Mamba's linear-time sequence scaling to DiffuMamba-H as a whole. Measure the actual attention/Mamba ratio and block/cache strategy.
- **Required comparison:** HDLM Transformer baseline vs HDLM + bidirectional Mamba vs HDLM + DiffuMamba-H, under identical hierarchy, tokenizer/cluster map, data, parameter budget, diffusion schedule, denoising steps and held-out sets. Measure quality, cluster correction, position consistency, NFE, wall-clock throughput, peak memory, attention fraction, and training cost.
- **Availability/portability:** PMLR proceedings and paper are verified. A clearly attributable official DiffuMamba-H implementation repository was not confirmed in this audit; do not import similarly named unrelated repositories. Upstream results are CUDA/server-scale evidence and do not establish Android/Adreno/Termux support.
