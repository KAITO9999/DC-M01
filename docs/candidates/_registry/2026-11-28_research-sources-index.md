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
| D23 [HISTORICAL / SUPERSEDED] | `docs/2026-11-29_integrated-runtime-reasoning-architecture.md` | Cross-cutting integration order and ownership boundaries for Burn/StarPU/DARTS/Effective Neuron, H-Net/Mamba-3/NCM/RQ-MoE, LRT/DiffuPlan/CID, labelled snapshots and delegated compute/fallback |
| D24 [HISTORICAL / SUPERSEDED] | `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md` | Unified H-Net/NCM latent graph, generation-safe residual path, and staged Burn × StarPU/DARTS replacement procedure |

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
- DC-M use: historical quantization candidate; the NCM path is retired or memory embeddings become large and sparse/dynamic.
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
- DC-M fit: conceptual use with a stateful shared GRU only after hidden-state alignment and training baseline. Does not replace HMDLM; the former NCM codec/generator is retired.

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
- Candidate integration: AP-MDM for editable thought-state operations; DiffuPlan-style targeting for choosing which plan/thought regions to revise; H-Net for structural segmentation and HMDLM for per-position reveal priority; no composition is implemented.
- Evidence limit: paper architecture is not proof of a measured end-to-end speedup or production-ready generic tool runtime. Start with read-only tools. Side-effecting calls require separate host authorization and verification.
- Required measurements: tool-call precision/recall, unnecessary calls, time-to-first-useful-result, end-to-end latency, computation/tool-wait overlap, stale-result rate, revision scope, evidence lineage and resource cost.

### S33 — Any-Process Masked Diffusion Model (AP-MDM)

- Status: **[CANDIDATE] [MECHANISM-ONLY]**
- Paper: https://arxiv.org/abs/2510.06190
- Proposed contribution: learned unmask/remask/insert/delete operations for editable, variable-length generation and adaptive parallelism.
- DC-M use: candidate editor for revising internal thought/plan representations; not a replacement for HMDLM, H-Net segmentation, or Resource/Scheduler.
- Evidence limit: ICLR 2026 paper reports theoretical parallel-time/space results and structured-task accuracy/generalization, but no AP-MDM-specific wall-clock latency or tokens/sec comparison against AR. Delete is argued to reduce wasted FLOPs by freeing sequence space; this is not a measured speedup claim.
- Benchmark requirement: compare end-to-end latency, per-step forward cost, total forward count, FLOPs, peak memory, throughput and matched-quality results against AR, vanilla MDM and AP-MDM. Include edit-induced extra steps and sequence-length changes.

### S34 — Mamba-3

- Status: **[CANDIDATE] [MECHANISM-ONLY] [PLATFORM-LIMITED]**
- Paper: https://arxiv.org/abs/2603.15569
- Official implementation: https://github.com/state-spaces/mamba
- DC-M use: candidate sequence mixer for H-Net sequence modules or a separately versioned HMDLM denoiser-backbone adaptation.
- Limitations: not a drop-in replacement for H-Net or HMDLM; preserve HMDLM hierarchy-first and bidirectional semantics. Verify version, CUDA/build dependencies, operator coverage and target hardware independently. Do not equate upstream GPU results with Android/Adreno execution.

### S35 — RQ-MoE

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://proceedings.mlr.press/v306/zhong26h.html
- Official implementation: https://github.com/KDEGroup/RQ-MoE
- DC-M use: historical input-dependent residual-quantizer comparison; not part of the active HMDLM generator.
- Limitations: upstream speed/quality results are not DC-M results. Check codebook utilization, routing overhead, reconstruction, per-level information retention and decode cost. Do not treat RQ-MoE as an HMDLM component; it is a quantizer mechanism, not a masked-diffusion generator.

### S36 — LRT: Latent Recurrent Thoughts

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://aclanthology.org/2026.findings-emnlp.578/
- DC-M use: bounded residual refinement of proposed latent thoughts, first as a shared-state adapter candidate rather than adding a second resident reasoner.
- Naming guard: this is **Latent Recurrent Thoughts**, not the separate Latent Recurrent Transformer work. Historical NCM→LRT comparison only; it is not part of the current HMDLM path.
- Limitations: upstream frozen-LLM proposer/reasoner/decoder arrangement is not the DC-M single-shared-GRU architecture; reproduce the relevant task/compute conditions before adopting.

### S37 — DiffuPlan

- Status: **[CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]**
- Paper: https://arxiv.org/abs/2610.24717
- Official implementation: https://github.com/Jaasssooooonnnnn/DiffuPlan
- Mechanism: one editable planning state; block-causal Action Mode emits plan/search/update/replan/answer actions, while full-canvas Edit Mode reconstructs only selected earlier plan spans using later retrieval evidence. Expansion-Partition Marginalization (EPM) handles variable-length edits.
- DC-M use: select and revise the plan/thought regions affected by new information, expressed as typed revision proposals with dependency scope. The controller/retriever executes the search action; DiffuPlan is not itself a general-purpose tool API or permission system.
- Limitations: the evaluated task is multi-hop QA over fixed retrieval data; this does not establish live-web/coding generality or CID-style asynchronous tool execution during denoising. Do not overwrite TaskTree's canonical workflow state, verified evidence or host approvals. Measure unnecessary revisions, changed-node scope, stale-plan recovery and end-to-end cost.

### S38 — H-Net

- Status: **[PLAN] [CANDIDATE] [MECHANISM-ONLY]**
- Paper: https://arxiv.org/abs/2507.07955
- Official implementation: https://github.com/goombalab/hnet
- DC-M use: standalone paper-faithful dynamic chunking/dechunking track (T8); compare against a conventional byte/BPE autoregressive reference. H-Net/HMDLM composition is deferred until both standalone baselines pass.
- Limitations: H-Net chunk boundaries and HMDLM priority levels are distinct axes. Do not conflate structural depth with reveal priority; composition requires separate baselines and adapter evidence.

### S39 — [HISTORICAL / NOT ACTIVE] Next-Concept Modeling (NCM)

- Status: **[PLAN] [CANDIDATE] [MECHANISM-ONLY]**
- Paper: https://arxiv.org/abs/2610.14162
- Official implementation: https://github.com/HazyResearch/ncm
- DC-M use: standalone published NCM track (T2), with multiscale residual-VQ codec and coarse-to-fine generator with within-level parallel positions. Keep the Transformer paper reproduction separate from Native shared-GRU and Mamba-3 backbone adaptations.
- Limitations: upstream results are not DC-M reproduction. Keep codec/codebook, same-level parallel prediction, corruption conditioning, level schedule and decoder fidelity explicit. Do not silently label a sequential adaptation as exact NCM.


## 10. Unified integration schedule pointer (2026-11-29)

The detailed current integration and next-step procedure is `docs/2026-11-29_unified-hnet-ncm-burn-starpu-execution-plan.md`. This is a schedule/design reference only; upstream research results remain separate from DC-M reproduced evidence.


### S40 — BLT Diffusion (BLT-D)

- Status: **[REFERENCE-ONLY] [DEFERRED]**
- Paper: https://arxiv.org/abs/2605.08044
- Mechanism: retains BLT dynamic entropy-based byte patches and adds an auxiliary block-wise diffusion objective alongside next-byte prediction, enabling parallel byte generation.
- BLT-D remains an independent byte-latent baseline. It is not part of HMDLM and has not been compared against a trained DC-M HMDLM candidate.
- Reopen only with matched H-Net-only / BLT-D / BLT-D+H-Net or other justified ablations on quality, decode latency, memory and compute.


## 2026-11-30 Strata / media / external-teacher additions

### D25 — Strata out-of-core MoE reference

- Status: [CANDIDATE] [MECHANISM-ONLY] [REFERENCE-ONLY]
- Repository: https://github.com/ro99/strata
- License: Apache-2.0.
- Relevant mechanism: exact checkpoint-declared precision, router semantics, expert count and top-k while distributing checkpoint/expert data across VRAM, host RAM and read-only NVMe.
- DC-M use: architecture reference for expert residency, streamed weights, admission and measured cache misses. Do not import the C++20/CUDA runtime as-is; any source-level reuse requires an Apache notice/dependency/compatibility review and a Rust/Burn adapter design.
- Evidence limit: its benchmark figures are hardware/model/workload-specific and are not a direct S26+ or DC-M comparison.

### D26 — Burn 0.22.1

- Status: [CANDIDATE] [ACTIVE-LOCAL-EXPERIMENT]
- Official docs: https://docs.rs/crate/burn/0.22.1 and https://burn.dev/docs/burn/
- Relevant mechanism: Rust tensor/module/autodiff APIs; Flex and CubeCL CPU backends; CubeCL CUDA/ROCm/Metal/Vulkan/WebGPU backends; backend composition through explicit Cargo features.
- DC-M use: Native production runtime target. Current local source still exposes only a matrix-multiplication bridge; GRU recurrent state, attention, model checkpoint, quantization and device path require operation-by-operation parity and restore gates.
- Limitation: backend availability is not proof of a working driver/operator on a target device. Verify the pinned release and feature set. Do not assume QAT support.

### D27 — Wan2.2-TI2V-5B

- Status: [CANDIDATE] [PROVISIONAL-TEACHER]
- Model card: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B
- License: Apache-2.0 model weights. The model card states it claims no rights over generated contents, subject to usage restrictions/AUP.
- DC-M use: text/image-to-video teacher and evaluator candidate.
- Limits: model artifacts are remote/PC scale; verify AUP, input-media rights and whether output training is permitted before adding any generated clip to a training candidate.

### D28 — DeepSeek-V4.1-Flash-1017

- Status: [CANDIDATE] [PROVISIONAL-TEACHER]
- Model card: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- License: MIT model and weights as stated by the model card. Current V4.1-Flash architecture report states a 552B backbone plus 196B Engram conditional-memory parameters, with 8B active per prefill token and 16B active per decode token.
- Distillation rights: the official Open Platform Terms incorporate the main DeepSeek Terms of Use. Section 4.2 assigns output rights to the user and expressly permits use of inputs/outputs to train other models, including model distillation, subject to applicable law and the terms. This is explicit for the hosted service/API route; do not automatically apply it to locally generated outputs from downloaded MIT weights.
- DC-M use: first-choice GPT-independent text/code/agent teacher and blind evaluator through an approved hosted API route. Teacher outputs can be considered for a separate distillation candidate only after source/input rights, ToS version, account/age requirements and model-improvement/privacy settings are recorded.
- Limits: 552B + 196B scale is not viable on a phone. API and main ToU terms apply and can change. DeepSeek may use inputs/outputs in a limited de-identified way to maintain/develop/improve the service; the Japanese ToU describes an opt-out via its model-improvement setting. Confirm the active setting before sending sensitive DC-M data.

### D29 — FLUX.1 [schnell]

- Status: [CANDIDATE] [PROVISIONAL-TEACHER]
- Model card: https://huggingface.co/black-forest-labs/FLUX.1-schnell
- License: Apache-2.0 model card; 12B text-to-image model.
- DC-M use: 2D image generation teacher and visual-output evaluation candidate.
- Limits: do not conflate with FLUX dev/fill/control variants that have separate terms. Confirm output-training and hosted service terms before distillation.

### D30 — Microsoft TRELLIS

- Status: [CANDIDATE] [CONDITIONAL-TEACHER]
- Official repo: https://github.com/microsoft/TRELLIS
- License: repo states models and most code are MIT; specific renderer/submodules have different licenses.
- DC-M use: text/image-to-3D representations and teacher comparison.
- Limits: audit each model, CUDA renderer, modified FlexiCubes and dependent submodule license separately. Do not treat the top-level MIT label as a complete bill of materials.

### D31 — TripoSR

- Status: [CANDIDATE] [PROVISIONAL-TEACHER]
- Model card: https://huggingface.co/stabilityai/TripoSR
- License: MIT model card; single-image-to-3D reconstruction. The model card identifies an Objaverse-derived curated training subset with CC-BY lineage.
- DC-M use: image-to-3D geometry candidate.
- Limits: preserve the dataset lineage and attribution review; model license alone does not settle every output/source content right.

### D32 — Hunyuan3D-2

- Status: [EXCLUDED-FROM-DISTILLATION]
- License: https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE
- The inspected Tencent Hunyuan 3D 2.0 terms prohibit using the covered works or their outputs/results to improve another AI model and include territory restrictions.
- DC-M policy: do not use the covered model, outputs or results as teacher/distillation data. Keep this exclusion scoped to the exact model/license version.

### D33 — PDF/OCR references

- PaddleOCR: https://github.com/PaddlePaddle/PaddleOCR — Apache-2.0 project; PDF/image structured OCR. Check weight and submodule terms.
- Docling: https://github.com/docling-project/docling — MIT; PDF/document layout and OCR reference. Keep Python outside the production inference hot path.
- lopdf: https://docs.rs/lopdf/ — Rust PDF parse/manipulation reference; validate font/encoding and text extraction coverage.
- PDFium Rust bindings: rendering candidate; confirm the chosen binding's current text-extraction limitations before adopting.
- FFmpeg license: https://www.ffmpeg.org/legal.html — LGPL 2.1+ default, but optional GPL components can make the build GPL.
- PyMuPDF: AGPL/commercial terms; not a default dependency for DC-M without an explicit license decision.

### D34 — Drawing / animation procedural references

- Krita perspective assistants: https://docs.krita.org/en/user_manual/painting_with_assistants.html
- Krita layers and masks: https://docs.krita.org/en/user_manual/layers_and_masks.html
- Proko gesture: https://www.proko.com/course-lesson/how-to-draw-gesture
- Proko gesture step-by-step: https://www.proko.com/course-lesson/how-to-draw-gesture-step-by-step
- Proko perspective: https://www.proko.com/course/the-perspective-course/
- Blender animation manual: https://docs.blender.org/manual/en/latest/animation/
- Blender animation fundamentals: https://studio.blender.org/blog/blender-fundamentals-training-update-3d-animation/
- Use these to structure gesture → composition → perspective/blockout → depth/layers → material/light → render → critique/revision; for animation, storyboard → key poses → timing/spacing → interpolation → continuity. These links do not grant rights to copy paid course videos/transcripts or their datasets.

### D35 — Local measured inference baseline

- Status: [ACTIVE-SOURCE] [LOCAL-MEASUREMENT]
- Records: logs/model_tests/qwen35_runtime_4thread_mtp_compare_20261130.json, logs/model_tests/qwen35_iq4nl_thread_compare_2v4_20261130.json, and docs/2026-11-16_native-compute-implementation-status.md.
- Qwen3.5-0.8B IQ4_NL: 4-thread server mean decode 33.13 token/s without MTP vs 23.30 with MTP across two 64-token trials. This is not a sustained thermal benchmark.
- TinyCharGRU: estimated text-path parameter count ~44,036; 8-token in-process NumPy p50/p95 1.984/4.056 ms. This is not full service throughput and its character tokens/task quality are not comparable to Qwen subword tokens.
- No cross-model capability or throughput ranking should be inferred without the matched benchmark contract.


### D36 — Same-generation Android small-model comparison

- Status: [REFERENCE] [EXTERNAL-DEVICE-MEASUREMENT]
- Source: https://huggingface.co/litert-community/Qwen3-0.6B-int4/blob/main/README.md
- Device: Galaxy S26 SM-S942Q, Snapdragon 8 Elite Gen 5; LiteRT-LM v0.16.0; fixed 205-token prompt; two consecutive measurements per backend.
- Qwen3-0.6B INT4 CPU/XNNPACK: regular decode 37.9–42.1 tok/s and no-think 47.2–47.3 tok/s; prefill 221–281 and 311–313 tok/s respectively; peak RSS about 0.98–1.04 GB.
- Qwen3-0.6B INT4 GPU/OpenCL: regular decode 39.5–45.4 tok/s and no-think 44.2–50.0 tok/s; prefill 1383–1396 and 1404–1416 tok/s; peak RSS about 0.73–0.77 GB. GPU primarily improves prefill/TTFT; decode is close to CPU. GPU process startup is materially higher.
- Compare with local Qwen3.5-0.8B IQ4_NL llama.cpp four-thread server mean 33.13 tok/s and llama-bench prefill/decode 55.04/27.09 tok/s, but do not call it a matched benchmark: model, quantization, runtime, prompt and device variant differ.
- Interpretation: 33.13 tok/s is respectable but somewhat behind an optimized same-generation 0.6B mobile path; the larger prefill gap is a higher-value optimization target. Do not infer hardware equivalence between S26 and S26+ solely by product family.

### D37 — DeepSeek hosted output-distillation permission

- Status: [PERMISSION-STATED] [HOSTED-SERVICE-ONLY] [TERMS-VERSION-TRACKED]
- Official Open Platform Terms: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html (release 2026-04-22; effective 2026-04-29).
- Official Terms of Use: https://cdn.deepseek.com/policies/ja-JP/deepseek-terms-of-use.html
- Open Platform Terms §1.1–1.2 apply to DeepSeek API use and incorporate the main Terms of Use. Terms §4.2 assign output rights to the user and explicitly permit use of Inputs and Outputs to train other models, including model distillation, subject to applicable law and all terms.
- Terms §4.3 permit limited de-identified use of Inputs and Outputs by DeepSeek to operate/develop/improve the service; the Japanese ToU describes a model-improvement opt-out.
- Use the hosted deepseek-flash API route as the explicit-output-permission candidate. This finding does not itself authorize unreviewed input datasets, copyrighted prompts, personal data, or local checkpoint output ingestion under a different license.
- The Japanese ToU includes legal-age requirements (under-18/below local age of majority use with guardian). Confirm the applicable account setting and jurisdiction before API use.
- Keep teacher.output.training_ingest frozen until the exact current Terms version, provider route, prompt/input provenance and independent quality review are attached to each candidate sample.

### D38 — Media teacher output terms and exclusions

- Wan2.2 model card: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B — Apache-2.0 weights and no ownership claim over generated contents, subject to the license restrictions. The reviewed text did not explicitly mention output distillation; keep conditional.
- Runway Dev: https://dev.runwayml.com/learn/commercial-use and https://help.runwayml.com/hc/en-us/articles/18927776141715-Usage-rights — states it does not claim output ownership and permits commercial use, but ownership/commercial use is not an explicit distillation grant. Require written training-use permission.
- Stability AI: https://stability.ai/explainers/can-ai-generated-music-be-used-commercially — current terms/AUP prohibit using outputs to develop/train/improve competing or replicating models absent written approval. Exclude Stability outputs from DC-M distillation unless written approval is obtained.
- Hunyuan3D-2 remains [EXCLUDED-FROM-DISTILLATION] under its inspected model license.


### D39 — Gemma 3 and PaliGemma 2 output-distillation terms

- Status: [DISTILLATION-PERMISSION-STATED] [GEMMA-TERMS-OF-USE] [CONDITIONAL-DERIVATIVE-COMPLIANCE]
- Terms: https://ai.google.dev/gemma/terms (last modified 2026-04-01). The Appendix lists Gemma 3 and PaliGemma/PaliGemma 2; it explicitly says Gemma 4 has a separate license.
- Terms §1.1(e) defines Model Derivatives to include another ML model trained by transferring patterns from Gemma Outputs, including synthetic-output distillation. §3.3 says Google claims no rights in Outputs. §3.1 requires downstream notice, a copy of the Agreement and enforceable Section 3.2 use restrictions for distributed Gemma / Model Derivatives.
- Gemma 3 4B IT: https://huggingface.co/google/gemma-3-4b-it — secondary text teacher/judge candidate.
- PaliGemma 2 3B 448: https://huggingface.co/google/paligemma2-3b-pt-448 — gated image+text-to-text VLM. Its model card describes image/short-video captioning, VQA, OCR/text reading, object detection and segmentation; useful as the visual/short-video teacher.
- Caution: if DC-M is trained specifically to perform similarly to Gemma/PaliGemma, DC-M may qualify as a Model Derivative. Keep its lineage and downstream terms explicit; do not treat the Gemma route as license-free or silently remove its use restrictions. Model access is gated and requires accepting Google's usage license.

### D40 — FLUX 3 Image Klein

- Status: [NONCOMMERCIAL-GENERATOR-CANDIDATE] [EXCLUDED-FROM-SIMILAR-IMAGE-MODEL-DISTILLATION]
- Model card: https://huggingface.co/black-forest-labs/flux-3-image-klein-base and https://huggingface.co/black-forest-labs/flux-3-image-klein
- Model: 5.6B image transformer; text-to-image, editing with up to 10 references and bounding-box layout. Base is for fine-tuning/research; distilled 16-step model is for generation.
- Code and prompt upsampler are Apache-2.0; model weights are under FLUX Kommunity License v1.0.
- License: https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE.md. Its Derivative definition covers output-distillation, while its out-of-scope restrictions prohibit using the model, its Derivatives or Outputs to improve another AI model performing a similar FLUX function.
- DC-M: may be evaluated as a noncommercial generator after validating full terms. Do not ingest outputs for DC-M image-generation distillation. Commercial output generation is subject to a qualifying-user exception; this does not authorize commercial fine-tuning/distribution.
- Hardware: published B200/GB300 measurements do not predict a phone or future PC performance; benchmark claims are vendor-specific.

### D41 — Wan2.2 and InternVideo2 for video

- Wan2.2 TI2V-5B: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B — Apache-2.0 model card; text/image-to-video up to 720p/24fps. The model card says it claims no rights over generated contents subject to license/AUP, but does not explicitly state output-distillation permission. Generation/evaluation candidate only; no student-output ingestion yet. Official repo recommends about 24GB VRAM for 720p generation.
- InternVideo2-Stage2-6B: https://huggingface.co/OpenGVLab/InternVideo2-Stage2_6B — MIT model card; video feature extraction, text-video retrieval and classification-oriented use. Source repo is Apache-2.0. No explicit output-distillation permission found; keep evaluation-only. Model files are about 25.5GB.

### D42 — [NOT ACTIVE FOR HMDLM] dKV-Cache

- Status: [MECHANISM-ONLY] [NEURIPS-2025]
- Paper: https://arxiv.org/abs/2505.15781 — delayed per-token K/V reuse for diffusion denoising. It is a mechanism reference only; the NCM adapter is retired and causal K/V reuse is not assumed for bidirectional HMDLM.

### D43 — TSPD + Confidence Extrapolation

- Status: [ICML-2026] [TSPD-LEARNED] [CE-TRAINING-FREE]
- Paper: https://arxiv.org/abs/2605.30753 — temporal-spatial token commitment control using confidence, entropy, momentum and position; CE forecasts confidence/logit trends with uncertainty.

### D44 — TCDA

- Status: [PREPRINT] [OFFLINE-CALIBRATION]
- Paper: https://arxiv.org/abs/2611.25895 — task-calibrated schedule selection using paired calibration, utility tolerance, guardrails and simultaneous one-sided bootstrap certification. Not yet peer-reviewed as of this index update.

### D45 — [NOT ACTIVE AFTER NCM RETIREMENT] RQ-MoE

- Status: [ICML-2026] [QUANTIZER-ABLATION-CANDIDATE]
- Paper: https://arxiv.org/abs/2605.14359; official repository: https://github.com/KDEGroup/RQ-MoE.
- Input-dependent residual quantization with a two-level MoE and dual-stream instruction/quantization path. Retired with the NCM quantizer path; do not integrate into HMDLM without a new same-role benchmark.

### D46 — EntropyCache

- Status: [MECHANISM-ONLY] [TRAINING-FREE]
- Paper: https://arxiv.org/abs/2603.18489 — entropy-guided cache refresh for diffusion LMs; compare against dKV-Cache before further cache optimization.

### D47 — KV Cache Quantization for Diffusion Language Models

- Status: [PREPRINT] [CACHE-QUANTIZATION-CANDIDATE]
- Paper: https://arxiv.org/abs/2610.39853 — cache quantization under trajectory-dependent reuse error. Not applied to exact snapshots in this update.


### D48 — RQ-MoE repository licensing cross-check

- Status: [LICENSE-AMBIGUITY] [NO-CODE-IMPORT]
- Repository: https://github.com/KDEGroup/RQ-MoE
- The repository LICENSE file declares MIT. Its README separately describes the implementation as for research/academic purposes. This is not reconciled by the repository metadata alone; obtain author clarification before importing code/weights or treating the project as unrestricted for commercial use. Independently verify the licenses of training data and checkpoints.

### D49 — HTTP acquisition SSRF and upload-security controls

- Status: [SECURITY-REFERENCE] [TRANSPORT-FROZEN]
- OWASP SSRF Prevention Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html
- OWASP File Upload Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html
- URL host/path validation is only a preflight control. Any future HTTP transport must also pin DNS resolution to public IPs, block private/loopback/link-local/metadata ranges, revalidate or disable redirects, enforce timeouts and streamed byte limits, verify content type/format, and bound decompression/archive expansion. External acquisition remains frozen.


### D50 — [HISTORICAL / NCM ONLY] NCM conditioning-corruption schedule and unresolved endpoints

- Status: [PAPER-TRAINING-OBJECTIVE] [SCHEDULE-ENDPOINTS-UNSPECIFIED]
- Paper: https://arxiv.org/abs/2610.14162
- Official issue #24: https://github.com/HazyResearch/ncm/issues/24
- The paper specifies replacing a fraction of previous-level conditioning codes with uniformly sampled codes from the same level's codebook while keeping target labels clean. Replacement probability decreases linearly across levels; moderate corruption improves quality and excessive corruption harms it. The paper does not state exact endpoints or clarify whether the mean is code-weighted or level-weighted.
- The issue notes that the released LM1B eval YAML contains code_corruption.enabled=true, mode=uniform, random_rate=true, low=0, high=1, skip_level0=true, but no released Python file reads this config. The exact meaning of random_rate/low/high remains unanswered. DC-M uses a configurable provisional schedule (mean 0.5, span 0.5, skip level 0) and must not be described as an exact upstream reproduction.

### D51 — [HISTORICAL / NCM ONLY] Official NCM LM1B config

- Status: [UPSTREAM-CONFIG] [QUANT-RESI] [CORRUPTION-CONFIG]
- https://github.com/HazyResearch/ncm/blob/main/config/eval/lm1b-medium.yaml
- The config enables quant_resi with ratio 0.5, share_mode 0, learnable_ratio false, and contains the code_corruption block described in D50. The eval config is not proof that the released inference code applies training-time corruption.

### D52 — Official H-Net dynamic chunking implementation

- Status: [UPSTREAM-CODE-COMPARISON]
- https://github.com/goombalab/hnet/blob/main/hnet/modules/dc.py
- Routing uses identity-initialized Q/K projections and adjacent-state cosine similarity to form boundary probabilities. ChunkLayer compacts selected boundary states. DeChunkLayer uses a probability-weighted EMA implemented through the Mamba2 SSD scan, with the STE-gated residual path in the stage. The local DC-M H-Net path contains corresponding routing/chunk/dechunk/STE structure; its reference scan is the portable fallback when the Triton Mamba2 kernel is unavailable.


### S52 — Hierarchical Masked Diffusion Language Models (HMDLM)

- Status: [CURRENT ARCHITECTURE] [PAPER-REFERENCE] [DC-M-REFERENCE-IMPLEMENTED]
- Paper: https://arxiv.org/abs/2610.29255
- HMDLM jointly masks token identities and per-position hierarchy labels. Its reverse process predicts hierarchy distributions first, samples hierarchy reveals using per-level schedules, then predicts tokens conditioned on the updated hierarchy state.
- The two prediction heads share a bidirectional backbone. The training objective weights token and hierarchy likelihood terms by the per-level reveal hazard and includes a reveal-rate consistency term.
- This hierarchy represents per-position reveal priority, not semantic cluster tokens (HDLM), residual quantization levels (NCM), H-Net structural depth or a dependency DAG.
- Paper reports LM1B PPL 24.30 vs 27.04 at 33B tokens and 22.88 vs 25.49 at 65B tokens; Sudoku 6M board accuracy 71.69% vs 63.07% for MGDM. These are paper results, not DC-M results.
- No verifiable official public implementation was identified during the current review. DC-M has a small local reference in src/ai/native/hmdlm.py, with data/training/provider support; this is not paper-scale reproduction.
- Integration boundary: H-Net remains a separate structural segmenter; GraphPlan enforces hard dependencies; HMDLM supplies probabilistic per-position reveal priorities. No combined H-Net/HMDLM or GraphPlan labeler is implemented.
- Cache boundary: HMDLM is bidirectional and mask-dependent. Do not reuse causal autoregressive K/V or the retired NCM dKV cache without proving invariance and exact cache identity.
