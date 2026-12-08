# DC-M研究・実装参照ソース索引（2026-11-29）

> Purpose: research and existing implementations referenced by the current DC-M source or replacement plans, organized separately from implementation decisions. **A source being listed here does not mean its code, model, weights, datasets or benchmark results are approved for direct reuse.** Check upstream revision, license, operator/platform availability and reproduction conditions before importing code or artifacts.

## 0. Evidence / compatibility labels

- **[ACTIVE-SOURCE]** Current DC-M code path or dependency.
- **[PLAN]** Already recorded in master plan or a current standalone research track.
- **[CANDIDATE]** Existing external implementation/framework worth a matched prototype.
- **[MECHANISM-ONLY]** Only the abstract method is potentially transferable; upstream architecture is not a drop-in.
- **[PLATFORM-LIMITED]** Works for a specific hardware/software family; not portable by assumption.
- **[REFERENCE-ONLY]** Result/implementation is not yet independently reproduced or license/compatibility is unresolved.

## 1. Active DC-M source / project documents

| Source ID | DC-M path | What it supports |
|---|---|---|
| D01 | `src/ai/external/llama_server.py`, `src/ai/external/provider.py` | Persistent Qwen llama-server, loopback client, model load and slot-state ownership |
| D02 | `src/ai/external/dcm_memory_runtime.py`, `src/ai/duplex_inference.py` | Host prompt/context assembly, memory/tool loop, heuristic multi-pass, fixed duplex workers |
| D03 | `src/ai/native/model.py` | Shared GRU, explicit hidden state, cached generation, attention and MoE branches |
| D04 | `src/ai/native/numpy_infer.py` | Checkpoint export, input projection precomputation, CPU GRU parity diagnostic |
| D05 | `src/vulkan_gru_backend.py`, `src/vulkan_gru_batch_backend.py`, `native/vulkan_gru_infer.cpp`, `native/vulkan_gru_batch_infer.cpp` | Current Vulkan dispatch cost and batching baseline |
| D06 | `src/foundations/compute/workload.py`, `adaptive_scheduler.py`, `placement.py`, `placement_ledger.py`, `resident_memory.py` | Workload and placement ownership boundaries; logical ledger versus physical buffers |
| D07 | `src/foundations/compute/executor.py`, `src/rust_wgpu_executor.py`, `native/dc_m01_core/src/wgpu_backend.rs` | OpenCL vector buffer lifetime and persistent WGPU vector executor |
| D08 | `src/foundations/execution/resource_governor.py`, `resource_runtime.py`, `resource_awareness.py`, `context_budget.py` | Host resource/thermal state, current model-conditioning and budget features |
| D09 | `src/foundations/memory/context_retrieval.py`, `context_selection.py`, `src/markdown_history_cache.py` | FTS5/BM25/MMR history retrieval |
| D10 | `src/foundations/memory/workbench.py`, `src/foundations/planning/task_tree.py` | Typed memory/evidence and canonical workflow lifecycle |
| D11 | `docs/2026-11-13_master-implementation-plan.md`, `docs/ACTIVE_PATH.md`, `docs/BACKEND_EXECUTION_MATRIX.md` | Phase order and active/experimental boundaries |
| D12 | `docs/2026-11-28_resource-budget-autonomy-track.md` | ResourceBudgetVector, model-facing resource state, VOC/occupancy and P6 candidate tracks |
| D13 | `docs/2026-11-28_embedding-representation-and-cuvs-track.md` | CCE/FBTT/cuVS and representation-dimension gates |
| D14 | `docs/2026-11-28_self-improvement-learning-track.md` | Learning progress, VOC, failure learning, proposer/solver and training gates |
| D15 | `docs/2026-11-28_research-track-coconut-continuous-thought.md` | Coconut latent hidden-state feedback candidate |
| D16 | `docs/2026-11-28_research-track-lara-vla-iterative-latent-action.md` | LaRA action-oriented iterative latent reasoning candidate |
| D17 | `docs/2026-11-28_research-track-latent-ecot-efficiency.md` | Latent ECoT staged latentization reference and license/evidence caveat |
| D18 | `docs/2026-11-28_research-track-pearl-predictive-embedding.md` | PEARL visual trajectory prediction/internalization candidate |
| D19 | `docs/2026-11-28_research-track-flowagent-tool-planning.md` | FlowAgent trajectory/stop prior candidate |
| D20 | `docs/2026-11-13_p6-learning-method-review.md` | Code curriculum, data quality, execution feedback and training references |
| D21 | `docs/2026-11-13_architecture-audit.md`, `docs/2026-11-15_architecture-and-context-replacement-audit.md` | Older dated architecture/code audits; treat exact current status as superseded where source has since changed |
| D22 | `src/ai/native/hybrid_state_adapter.py`, `src/qwen35_state.py`, `src/qwen35_cache.py` | Qwen3.5-compatible recurrent/conv/KV state primitives and fingerprinted capture/restore into Workbench placement metadata; not connected to llama.cpp slot internals |
| D23 | `docs/2026-11-29_integrated-runtime-reasoning-architecture.md` | Cross-cutting integration order and ownership boundaries for Burn/StarPU/DARTS/Effective Neuron, H-Net/Mamba-3/NCM/RQ-MoE, LRT/DiffuPlan/CID, labelled snapshots and delegated compute/fallback |
| D24 | `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md` | Unified H-Net/NCM latent graph, generation-safe residual path, and staged Burn × StarPU/DARTS replacement procedure |

## 2. Existing inference/runtime implementations

### S01 — llama.cpp server

- Status: **[ACTIVE-SOURCE] [CANDIDATE]**
- Official server: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Relevant capability: persistent HTTP server, quantized CPU/GPU inference, parallel slots, continuous batching, prompt KV cache, multimodal, schema-constrained output and speculative decoding.
- DC-M use: current Qwen GGUF/IQ4_NL serving path. Prefer tuning and measuring the existing runtime before recreating GGUF inference.
- Limitation: API feature presence does not confirm Qwen3.5 hybrid GDN kernels or a chosen backend are all accelerated. Slot/cache state remains inside server ownership.
- Recheck version/build flags and actual offloaded operations for every target device.

### S02 — llama.cpp OpenCL / Qualcomm Adreno

- Status: **[CANDIDATE] [PLATFORM-LIMITED]**
- Official backend: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md
- Current documentation lists Adreno 840 (Snapdragon 8 Elite Gen 5) and IQ4_NL as supported.
- DC-M use: attempt existing Qwen GGUF execution on actual Adreno OpenCL path.
- Does not prove full Qwen3.5 IQ4_NL + Gated DeltaNet + mmproj support/acceleration. Verify model layer/operator placement, fallback, transfer and end-to-end speed.
- Do not confuse generic Vulkan detection with successful OpenCL use.

### S03 — speculative decoding on hybrid Gated DeltaNet

- Status: **[REFERENCE-ONLY]**
- Upstream issue opened 2026-11-22: https://github.com/ggml-org/llama.cpp/issues/32776
- Reporter found draft-model speculative decoding could be slower on Qwen3.5 hybrid Gated DeltaNet than plain decoding on the tested CUDA devices; recurrent state save/restore and replay costs were implicated.
- Why it matters: do not assume a speculative mode accelerates merely because it is enabled. Measure the actual configured MTP mode separately; the reported external draft-model experiment is not the same mechanism as DC-M's configured `draft-mtp`.
- Evidence limit: upstream issue/reproducer, not a controlled DC-M or Adreno result.

### S04 — ExecuTorch Android

- Status: **[CANDIDATE] [PLATFORM-LIMITED]**
- Android integration: https://docs.pytorch.org/executorch/stable/using-executorch-android.html
- Android backends: https://docs.pytorch.org/executorch/stable/android-backends.html
- Backend overview/operator partition: https://docs.pytorch.org/executorch/stable/backends-overview.html
- Official docs list Android XNNPACK CPU, Vulkan GPU, Qualcomm AI Engine and MediaTek NPU backends; unsupported ops may remain on/fall back to CPU depending on partition configuration.
- DC-M use: export TinyCharGRU/GRUCell and test step-state input/output, embedding/readout, and actual delegated operators. XNNPACK CPU is the first baseline.
- Limitation: backend existence is not proof the current TinyCharGRU graph can be exported or efficiently delegated. Test actual `.pte` output, hidden-state continuity and checkpoint conversion.

### S05 — ExecuTorch compile-time memory planner

- Status: **[CANDIDATE]**
- Official docs: https://docs.pytorch.org/executorch/stable/compiler-memory-planning.html
- The planner derives tensor sizes/lifetimes, reuses fixed memory arenas, supports custom memory locations, and can plan CPU and non-CPU buffers separately.
- DC-M use: compare fixed-shape GRU execution and buffer reuse against per-request allocation; extend only after operator/backend export works.
- Limitation: device partition and control-flow submodule restrictions apply. It is not a replacement for DC-M logical memory ownership or the PlacementLedger.

### S06 — Burn 0.22

- Status: **[CANDIDATE]**
- Official API: https://burn.dev/docs/burn/nn/index.html
- GRU module list/API: https://docs.rs/burn/latest/burn/nn/modules/index.html
- Quantization status: https://burn.dev/books/burn/performance/quantization.html
- Burn is a Rust DL framework with tensor/autodiff/model APIs and several compute backends.
- Current public module list documents GRU as unidirectional and stateless; DC-M's explicit hidden-state step contract needs an adapter or GRUCell-level loop.
- Current Burn quantization documentation says QAT is not supported, while PTQ is supported in limited modes. Do not treat Burn as a drop-in replacement for the current QAT training stack.
- Burn 0.22 migration changes recorder/checkpoint formats to burnpack; legacy formats require a migration path. Model parameter export is not optimizer-state migration.

### S07 — Candle GRU state API

- Status: **[CANDIDATE]**
- Official API: https://docs.rs/candle-nn/latest/candle_nn/rnn/struct.GRU.html
- The RNN API exposes `GRUState`, `zero_state`, `step`, `seq`, and `seq_init`.
- DC-M use: functional/stateful CPU GRU candidate comparison.
- Limitation: this API match does not prove Android Vulkan/Qualcomm backend parity or speed. Keep separate from the deprecated historical Burn-Candle integration.

### S08 — IREE

- Status: **[CANDIDATE]**
- Official docs: https://iree.dev/
- Runtime/compiler project for MLIR-based deployment, including CPU and Vulkan targets.
- DC-M use: a secondary graph compiler candidate if ExecuTorch operator export/partition is unsuitable.
- Limitation: no current proof for direct DC-M stateful GRU step/export on target Android device. Compare operator coverage, runtime size, conversion and dispatch overhead.

### S09 — StarPU 1.5 / DARTS

- Status: **[PLAN] [CANDIDATE]**
- Official project/features: https://starpu.gitlabpages.inria.fr/
- Version change log: https://github.com/starpu-runtime/starpu/blob/master/ChangeLog
- Out-of-core DARTS tutorial (June 2026): https://starpu.gitlabpages.inria.fr/tutorials/2026-06-DARTS-OOC/darts.html
- StarPU manages task dependencies, heterogeneous scheduling, data transfers/replicas and asynchronous execution; StarPU 1.5 adds the DARTS scheduler.
- DARTS tutorial demonstrates data-locality advantage for large out-of-core LU workloads where input matrices exceed memory.
- DC-M use: coarse-grained task DAG, multimodal subgraph, large embedding/memory operation, or multi-device PC workloads.
- Limitation: not a per-token RNN engine. Fine-grained recurrent steps may be too small, and scheduler/API/platform/build overhead must be justified.

### S10 — SQLite FTS5 / BM25 / trigram

- Status: **[ACTIVE-SOURCE]**
- Official docs: https://www.sqlite.org/fts5.html
- FTS5 has BM25 ranking and a trigram tokenizer for substring search; the trigram tokenizer does not match full-text substrings shorter than 3 Unicode characters.
- DC-M use: preserve current FTS5/MRR indexed retrieval for large Markdown history; consider it as an adapter under a shared retriever API for same-purpose content.
- Limitation: lexical ranking is not semantic embedding retrieval and must not replace Workbench typed facts, evidence, or TaskTree workflow state.

## 3. Multi-resource scheduling / embedding / quantization references

### S11 — Dominant Resource Fairness (DRF)

- Paper / NSDI 2011: https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types
- PDF: https://people.csail.mit.edu/matei/papers/2011/nsdi_drf.pdf
- DC-M use: a conceptual baseline for independent CPU/GPU/NPU/memory resource budgets.
- Limitation: cluster fair allocation is not a single-device thermal controller. Keep hard ceilings and host resource ownership.

### S12 — Gavel heterogeneous training scheduler

- Paper / OSDI 2020: https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak
- arXiv: https://arxiv.org/abs/2008.09213
- DC-M use: compare device heterogeneity/throughput allocation and utilization-aware scheduling ideas.
- Limitation: cluster workloads / device pools differ from one Android SoC; use as model not drop-in runtime.

### S13 — CCE (Clustered Compositional Embeddings)

- Paper: *Clustering the Sketch: Dynamic Compression for Embedding Tables*, NeurIPS 2023.
- Official implementation: https://github.com/thomasahle/cce
- DC-M use: candidate after learned NCM/H-Net code vocabularies or memory embeddings become large and sparse/dynamic.
- Limitation: recommendation/categorical embedding compression is not semantic LM composition. Current 260 base byte vocabulary / legacy 26-character checkpoint is too small to assume savings.

### S14 — FBTT-Embedding / TT-Rec

- Paper: *TT-Rec: Tensor Train Compression for Deep Learning Recommendation Models*, MLSys 2021.
- Official repository: https://github.com/facebookresearch/FBTT-Embedding
- DC-M use: parameter compression baseline for large embedding tables.
- Limitation: archived CUDA/C++ extension with old PyTorch/CUDA assumptions; does not drop into current Android `nn.Embedding` and does not create semantic concept composition.

### S15 — NVIDIA cuVS

- Official docs:
  - Product Quantization: https://docs.nvidia.com/cuvs/user-guide/api-guides/preprocessing-guide/product-quantization
  - IVF-PQ: https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/ivf-pq
  - Python IVF-PQ: https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-ivf-pq
- DC-M use: optional NVIDIA desktop/server vector index and compression adapter with representation version and producer fingerprint.
- Limitation: CUDA/NVIDIA vector index, not a Qualcomm Android inference engine, not a universal latent codec and not a Qwen/GRU replacement.

### S16 — QAT / straight-through estimator

- PyTorch QAT overview: https://pytorch.org/blog/quantization-aware-training/
- Yin et al., *Understanding Straight-Through Estimator in Training Activation Quantized Neural Nets*, ICLR 2019: https://openreview.net/pdf?id=Skh4jRcKQ
- Burn quantization current status: https://burn.dev/books/burn/performance/quantization.html
- DC-M use: model-facing numeric feature normalization/quantization and independent activation-feature QAT ablation.
- Limitation: quantized model-facing telemetry is not a substitute for raw measurement and host hard limits; Burn's QAT status must be rechecked per version.

## 4. Latent reasoning / self-improvement research

### S17 — Coconut: Continuous Latent Thought

- Paper: https://arxiv.org/abs/2412.06769
- Official implementation: https://github.com/facebookresearch/coconut
- Candidate: iterative hidden-state feedback and continuous latent reasoning on the same model.
- DC-M fit: conceptual use with a stateful shared GRU only after hidden-state alignment and training baseline. Does not replace the canonical NCM codec/generator.

### S18 — LaRA-VLA: Iterative Latent Reasoning for Actions

- Paper: https://arxiv.org/abs/2602.01166
- Official repository: https://github.com/LoveJu1y/LaRA-VLA
- Candidate: latent reasoning before action proposal; compare against explicit typed action proposal.
- Compatibility note: upstream uses VLA/robot action concepts. Do not import DiT action head, dual vision encoders, continuous robot coordinates or robot dataset wholesale. Use only the iterative latent mechanism as a candidate.

### S19 — Latent ECoT

- Repository: https://github.com/Erwin2233/latent-ecot
- Reference papers:
  - Coconut: https://arxiv.org/abs/2412.06769
  - ECoT-Lite: https://arxiv.org/abs/2505.08243
- Candidate: staged explicit-to-latent curriculum and action-oriented efficiency evaluation.
- Evidence/license limit: reported LIBERO-90 results and per-decision time are repository-author claims, not DC-M reproducibility; root repository license is not declared in current plan audit. Reference/reproduction only until verified. MiniVLA/OpenVLA robot architecture is not directly compatible with a single shared GRU.

### S20 — PEARL: Predictive Embedding Alignment

- Paper: https://openreview.net/forum?id=E44oGC9FRV
- Code: https://github.com/Ashutosh-Adhikari/pearl
- Candidate: predict representations of known visual tool trajectories to reduce repeated tool calls on deterministic closed-world tasks.
- DC-M fit: region/crop/box/SceneGraph prediction after a verified trajectory corpus exists.
- Limitation: external fresh information, arbitrary tools, host state mutation and safety-sensitive actions must remain explicit. Embedding alignment alone does not prove downstream accuracy.

### S21 — FlowAgent: Continuous Tool-Path Planning

- Paper: https://arxiv.org/abs/2605.07339
- Official repository: https://github.com/Tairan-Terrian/FlowAgent
- Candidate: flow-matching prior over tool trajectories, with strict action output/stop and observation grounding.
- Limitation: repository license is not declared in current DC-M source audit; database/benchmark results are not general agent results. Transfer only to DC-M typed action traces after non-flow baseline and host approval gate.

### S22 — Learning progress / self-questioning / failure learning / VOC

- ICLR 2026 learning-progress monitoring: https://proceedings.iclr.cc/paper_files/paper/2026/hash/803b9c4a8e4784072fdd791c54d614e2-Abstract-Conference.html
- ICML 2023 Curiosity in Hindsight: https://proceedings.mlr.press/v202/jarrett23a.html
- Self-Questioning Language Models: https://arxiv.org/abs/2508.03682 ; https://self-questioning.github.io/
- Rational Metareasoning for LLMs: https://arxiv.org/abs/2410.05563
- Reflexion: https://papers.nips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html
- AgentDebug: https://arxiv.org/abs/2509.25370
- DC-M use: model choice of when to gather information, run another pass, retry, learn or stop, bounded by host ComputeAllowance/resource hard limits.
- Limitation: source papers motivate candidate mechanisms, not a current DC-M autonomous self-improvement implementation.

## 5. Learning/data research references

### S23 — Curriculum for small code models

- *Curriculum Learning for Small Code Language Models*, ACL 2024: https://aclanthology.org/2024.acl-srw.44/
- Use: difficulty-aware code curriculum candidate, not proof of an optimal universal ordering.

### S24 — Adaptive curriculum

- *What Makes a Good Curriculum? Disentangling the Effects of Data Ordering on LLM Mathematical Reasoning*, ACL 2026: https://aclanthology.org/2026.acl-long.1591/
- Use: treat task-specific ordering and uncertainty/difficulty as separate hypotheses; mathematical results are not direct code-model results.

### S25 — CodeT5

- *CodeT5: Identifier-aware Unified Pre-trained Encoder-Decoder Models for Code Understanding and Generation*, EMNLP 2021: https://aclanthology.org/2021.emnlp-main.685/
- Use: span/identifier auxiliary objective baseline; architecture itself is not the current shared-GRU design.

### S26 — CodeRL

- *CodeRL: Mastering Code Generation through Pretrained Models and Deep Reinforcement Learning*, NeurIPS 2022: https://papers.neurips.cc/paper_files/paper/2022/hash/8636419dea1aa9fbd25fc4248e702da4-Abstract-Conference.html
- Use: host-verified unit test/critic feedback idea after safe isolated runner exists. Not a reason to enable arbitrary execution now.

### S27 — RLEF

- *RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning*, ICML 2025: https://proceedings.mlr.press/v267/gehring25a.html
- Use: multi-step verified execution-feedback training candidate; maintain trace provenance and sandbox gate.

### S28 — Code data and benchmark

- SantaCoder / data filtering: https://www.servicenow.com/research/publication/harm-de-vries-sant-iclr-workshops2023.html
- StarCoder 2 / The Stack v2: https://www.servicenow.com/research/publication/anton-lozhkov-star-arxiv2024.html
- MultiPL-E: https://arxiv.org/abs/2208.08227
- Multi-SWT-Bench (2026-09): https://arxiv.org/abs/2609.34752
- Exercism license policy: https://exercism.org/docs/using/licenses.md
- Use: corpus provenance, deduplication, multilingual holdout and license gate. Do not copy benchmarks or hidden tests into train without permission.

## 6. Security / Android / OS resource enforcement

### S29 — Android isolated process

- Android Service manifest: https://developer.android.com/guide/topics/manifest/service-element
- Use: Android-side isolated helper process candidate for future execution backend.
- Limitation: isolatedProcess is one security boundary component, not proof of filesystem/network/resource isolation by itself.

### S30 — Linux cgroup v2

- Kernel docs: https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html
- Use: enforceable CPU/memory/I/O resource controls on supported Linux environments.
- Limitation: Termux/PRoot availability and Android kernel permission must be checked; a config-only quota is not enforced.

### S31 — NVIDIA MPS

- Official docs: https://docs.nvidia.com/deploy/mps/latest/when-to-use-mps.html
- Use: optional desktop NVIDIA multi-process GPU sharing.
- Limitation: not a mobile Qualcomm feature and not a universal GPU quota mechanism.

## 7. Source use / adoption rules

1. Each candidate must link upstream repo/paper, commit/version, license, target platform, dependencies, required model format and operator list.
2. Paper result, repository README result, upstream benchmark, and DC-M reproduced result must be separate evidence fields.
3. Model, tokenizer, dataset, preprocessing, checkpoint and evaluator hashes must be retained for comparisons.
4. Qwen runtime and shared GRU have different target tasks and state semantics. Their runtime engines may be optimized independently; state must not be conflated.
5. No source or license is inferred from a dependent repository. Vendor code, datasets, model weights, tokenizer, multimodal projector and generated artifacts require separate terms review.
6. For new source references, link to the exact paper or official repository, not a search-result mirror.


## 8. Integrated representation / reasoning-process / tool-interaction research

### S32 — Continuous Interaction Diffusion (CID)

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://arxiv.org/abs/2608.10438
- Proposed contribution: diffusion-native asynchronous tool-augmented reasoning. Typed Cognitive Tensor (TCT) separates Fact, Thought and Display channels; information requests can be raised during internal reasoning, tool execution can overlap continued computation, and returned facts can be bound back to relevant thought state.
- DC-M use: research a CID-style intent/runtime adapter connected to existing TaskTree, MemoryWorkbench evidence, VerifiedToolTraceStore and ResourceBudget/ResourceState. Preserve existing host ownership, provenance, permission and rollback contracts.
- Candidate integration: AP-MDM for editable thought-state operations; DiffuPlan-style targeting for choosing which plan/thought regions to revise; NCM/H-Net for internal representation and hierarchy.
- Evidence limit: paper architecture is not proof of a measured end-to-end speedup or production-ready generic tool runtime. Start with read-only tools. Side-effecting calls require separate host authorization and verification.
- Required measurements: tool-call precision/recall, unnecessary calls, time-to-first-useful-result, end-to-end latency, computation/tool-wait overlap, stale-result rate, revision scope, evidence lineage and resource cost.

### S33 — Any-Process Masked Diffusion Model (AP-MDM)

- Status: **[CANDIDATE] [MECHANISM-ONLY]**
- Paper: https://arxiv.org/abs/2510.06190
- Proposed contribution: learned unmask/remask/insert/delete operations for editable, variable-length generation and adaptive parallelism.
- DC-M use: candidate editor for revising internal thought/plan representations; not a replacement for NCM's hierarchical codec, H-Net segmentation, or Resource/Scheduler.
- Evidence limit: ICLR 2026 paper reports theoretical parallel-time/space results and structured-task accuracy/generalization, but no AP-MDM-specific wall-clock latency or tokens/sec comparison against AR. Delete is argued to reduce wasted FLOPs by freeing sequence space; this is not a measured speedup claim.
- Benchmark requirement: compare end-to-end latency, per-step forward cost, total forward count, FLOPs, peak memory, throughput and matched-quality results against AR, vanilla MDM and AP-MDM. Include edit-induced extra steps and sequence-length changes.

### S34 — Mamba-3

- Status: **[CANDIDATE] [MECHANISM-ONLY] [PLATFORM-LIMITED]**
- Paper: https://arxiv.org/abs/2603.15569
- Official implementation: https://github.com/state-spaces/mamba
- DC-M use: candidate sequence mixer for H-Net sequence modules or a separately versioned NCM generator-backbone adaptation.
- Limitations: not a drop-in replacement for H-Net or NCM; preserve and test NCM's within-level parallel prediction semantics. Verify version, CUDA/build dependencies, operator coverage and target hardware independently. Do not equate upstream GPU results with Android/Adreno execution.

### S35 — RQ-MoE

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://proceedings.mlr.press/v306/zhong26h.html
- Official implementation: https://github.com/KDEGroup/RQ-MoE
- DC-M use: input-dependent residual quantizer/codebook candidate for comparison with vanilla NCM residual-VQ at matched residual stage and decoder contract.
- Limitations: upstream speed/quality results are not DC-M results. Check codebook utilization, routing overhead, reconstruction, per-level information retention and decode cost. Do not assume RQ-MoE is a direct substitute for the full NCM hierarchy.

### S36 — LRT: Latent Recurrent Thoughts

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://aclanthology.org/2026.findings-emnlp.578/
- DC-M use: bounded residual refinement of proposed latent thoughts, first as a shared-state adapter candidate rather than adding a second resident reasoner.
- Naming guard: this is **Latent Recurrent Thoughts**, not the separate Latent Recurrent Transformer work. Compare explicit reasoning, shared-GRU adaptation and NCM→LRT variants independently.
- Limitations: upstream frozen-LLM proposer/reasoner/decoder arrangement is not the DC-M single-shared-GRU architecture; reproduce the relevant task/compute conditions before adopting.

### S37 — DiffuPlan

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://arxiv.org/abs/2610.24717
- DC-M use: select and revise the plan/thought regions affected by new information, expressed as typed revision proposals with dependency scope.
- Limitations: do not overwrite TaskTree's canonical workflow state, verified evidence or host approvals. Measure unnecessary revisions, changed-node scope, stale-plan recovery and end-to-end cost.

### S38 — H-Net

- Status: **[PLAN] [CANDIDATE] [MECHANISM-ONLY]**
- Paper: https://arxiv.org/abs/2507.07955
- Official implementation: https://github.com/goombalab/hnet
- DC-M use: dynamic chunking / hierarchical sequence processing reference for Byte and byte-level BPE paths; evaluate interoperability with the distinct NCM residual-code hierarchy.
- Limitations: chunking and learned residual quantization are different operations. A composed H-Net→NCM path requires independent baselines, alignment and information-retention evidence.

### S39 — Next-Concept Modeling (NCM)

- Status: **[PLAN] [CANDIDATE] [MECHANISM-ONLY]**
- Paper: https://arxiv.org/abs/2610.14162
- Official implementation: https://github.com/HazyResearch/ncm
- DC-M use: paper-faithful multiscale residual-VQ codec and coarse-to-fine generator objective; keep the Transformer generator as an isolated external/non-resident reproduction baseline while separately testing the single-shared-GRU adaptation and any Mamba-3 backbone variant.
- Limitations: upstream results are not DC-M reproduction. Keep codec/codebook, same-level parallel prediction, corruption conditioning, level schedule and decoder fidelity explicit. Do not silently label a sequential adaptation as exact NCM.


## 10. Unified integration schedule pointer (2026-11-29)

The detailed current integration and next-step procedure is `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`. This is a schedule/design reference only; upstream research results remain separate from DC-M reproduced evidence.

### S40 — DiffuMamba / DiffuMamba-H

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY] [PLATFORM-LIMITED]**
- Paper: *DiffuMamba: High-Throughput Diffusion LMs with Mamba Backbone*, ICML 2026, PMLR 306:113484–113504. https://proceedings.mlr.press/v306/singh26d.html ; arXiv: https://arxiv.org/abs/2511.15927
- Architecture: bidirectional Mamba masked-diffusion denoiser; DiffuMamba-H interleaves attention layers with Mamba blocks.
- DC-M use: test DiffuMamba-H as an alternative HDLM denoiser backbone while keeping HDLM's hierarchy, corruption, reverse process and loss unchanged. Compare Transformer, pure bidirectional Mamba and hybrid Mamba-H.
- Evidence: paper reports up to 4.3× long-sequence inference throughput for DiffuMamba-H and up to 8.2× for pure DiffuMamba; do not interchange the figures. Hybrid attention retains attention-related sequence costs.
- Limitation: not a semantic hierarchy, not an NCM residual-VQ tokenizer/generator, and not a drop-in NCM replacement. Official code repository was not confirmed in this audit; no Android/Adreno portability or DC-M reproduction is established.

### S41 — OT-Route

- Paper: OT-Route: Provably Load-Balanced MoE Routing via Optimal Transport, IJCNN 2026. https://doi.org/10.1109/IJCNN69854.2026.11729062
- Mechanism: entropy-regularized optimal transport / Sinkhorn capacity-constrained token-to-expert assignment.
- DC-M use: compare as an alternative to current softmax Top-K plus auxiliary load loss; measure Sinkhorn overhead and specialization under capacity constraints.

### S42 — Memory-Aware Routing (MAR)

- Paper: From Pseudo-Balancing to True Specialization: Memory-Aware Routing for Mixture-of-Experts, Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.857/
- Mechanism: expert-local memory buffers preserve long-term token preferences while maintaining global load balance.
- DC-M use: candidate to add persistent expert preference to LatentExpertPool; reuse model/checkpoint-owned state rather than adding a parallel general memory manager.

### S43 — STAR

- Paper: STAR: Rethinking MoE Routing as Structure-Aware Subspace Learning, ICML 2026 / PMLR 306. https://proceedings.mlr.press/v306/park26u.html ; arXiv: https://arxiv.org/abs/2606.08814
- Code: https://github.com/psmiz/STAR
- Mechanism: learnable routing augmented with an evolving principal subspace tracked by GHA.
- DC-M use: hidden-state structure-aware gate alternative; evaluate rank/numerical stability and distribution-shift adaptation.

### S44 — CoRM

- Paper: Beyond Magnitude: Contrastive Routing for Modular Mixture-of-Experts, EMNLP 2026. https://aclanthology.org/2026.emnlp-main.745/ ; arXiv: https://arxiv.org/abs/2609.01100
- Mechanism: expert affinity of a token is contrasted against an EMA shared hidden-state reference using per-expert projections.
- DC-M use: direct router alternative; do not conflate its EMA reference with routing_context_ids.

### S45 — DataXman

- Paper: DataXman: Selecting and Mixing Pretraining Data via Bilingual Mixture-of-Experts Data Manager, Science China Information Sciences (2026). https://doi.org/10.1360/s11432-025-4980-9
- Mechanism: bilingual data quality/domain annotation, multi-criteria scoring and domain-diverse pretraining mixture selection.
- DC-M use: offline data curation/mixing candidate, not an inference-time token router. The promised code/models/data release and their licenses were not verified.

### S46 — MobileMoE

- Paper: MobileMoE: Scaling On-Device Mixture of Experts, arXiv:2605.27358. https://arxiv.org/abs/2605.27358
- Mechanism: sub-billion active parameter MoE designs with fine-grained/shared experts and on-device profiling on commodity smartphones.
- DC-M use: mobile MoE architecture/performance reference; reported smartphone speedups are upstream measurements, not DC-M results.

### S47 — Branch-Train-MiX (BTX)

- Paper: Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM, arXiv:2403.07816. https://arxiv.org/abs/2403.07816
- Mechanism: branch a seed model into separately trained experts, merge their feed-forward parameters into MoE layers, then fine-tune token-level routing.
- DC-M use: future specialist-expert training/assembly candidate; compare against jointly trained LatentExpertPool, with training cost and shared-parameter compatibility measured.

### S48 — Multi-View MoE (unresolved identity)

- Exact paper not identified from the label alone. MVLGeo is a vision/cross-view geo-localization architecture, not a general HDLM routing method. Hold pending exact title/URL/authors.

### S49 — ELDR (serving placement boundary)

- Existing candidate: Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving, https://doi.org/10.1145/3828523.3857077
- Reaffirmed boundary: routes requests among decode workers based on expert locality; it does not choose token experts. Keep out of single-device router comparisons.


### S50 — OLMo 2 Mix (November 2024)

- Dataset: https://huggingface.co/datasets/allenai/olmo-mix-1124
- Role: large-scale raw-text English pretraining mixture; card reports approximately 3.90T tokens / 7.48 TB repository.
- Declared license: ODC-By 1.0 for the collection/database; component table lists DCLM-Baseline as CC-BY-4.0 and other components as ODC-By; Common Crawl Terms of Use also apply.
- DC-M use: candidate-only streaming/subset source. Preserve component and source-level attribution/terms; ODC-By does not license individual contents wholesale. Pin revision and hashes before acquisition.

### S51 — Tokenized OLMoE Mix (community-hosted)

- Dataset: https://huggingface.co/datasets/iliasslasri/tokenized-OLMoE-mix
- Role: 7.38 GB pre-tokenized .npy token-ID corpus; card reports 4.7B total tokens / 3.689B training tokens and tokenizer allenai/gpt-neox-olmo-dolma-v1_5.
- Declared license: Apache-2.0 Hub metadata tag; no separate LICENSE file was visible in the repository file listing. Card traces data to AI2 Dolma 1 / C4 and specifically a Wikipedia subset from allenai/OLMoE-mix-0924, whose card declares ODC-By and upstream source terms.
- DC-M use: candidate-only small-scale token-loader/reproduction source. Apache tag is not treated as overriding upstream data rights. Resolve source-scope discrepancy, source/document mapping, immutable commit, shard hashes and tokenizer revision before acquisition.

### S52 — HMDLM (Hierarchical Masked Diffusion Language Models)

- Paper: Parul Gupta et al., *Hierarchical Masked Diffusion Language Models*, arXiv:2610.29255 (2026-10-21). https://arxiv.org/abs/2610.29255
- Mechanism: jointly corrupt token identities and per-position hierarchy labels; reverse denoising first predicts/updates hierarchy labels, then predicts tokens conditioned on the updated hierarchy. Level-specific reveal schedules provide soft position priorities.
- Hierarchy meaning: task-dependent priority labels attached to sequence positions. Not a semantic-cluster vocabulary, Residual-VQ code depth, H-Net chunk depth or hard dependency DAG.
- DC-M decision (2026-12-09): sole planned hierarchical masked-diffusion implementation, replacing the former P1-NCM Residual-VQ plan and retiring the former HDLM / HC-DLM / H-CDLM comparison sweep.
- Limitations: task-specific hierarchy construction; soft reveal priority does not guarantee prerequisites; two-stage reverse update adds compute; no multi-billion-scale or universal adaptive-stop result established by the paper.
- Implementation status: no verifiable official HMDLM code repository was identified in the project research pass. Treat DC-M work as paper-based reproduction until code availability is independently verified.
- Integration specification: `docs/2026-12-09_hmdlm-integration.md`.
