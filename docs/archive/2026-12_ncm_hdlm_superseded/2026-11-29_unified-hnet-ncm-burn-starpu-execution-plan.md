# 2026-11-29 — Unified H-Net × NCM / Burn × StarPU-DARTS integration and execution plan

> **HISTORICAL / SUPERSEDED — 2026-12-10:** NCM and HDLM are retired from the active DC-M architecture and implementation. HMDLM is the sole hierarchical masked-diffusion path; H-Net remains independent. This document is retained only as historical design/evidence and must not be used as an active implementation plan.


> **Status: PLAN ONLY / schedule clarification.** This document unifies the current H-Net/NCM composition proposal, H-Net residual-path handling, and Burn × StarPU/DARTS runtime migration order. It does not implement code, start training, change checkpoints, select a new runtime, or authorize arbitrary execution.
>
> **Authority:** Project-wide order remains in `docs/2026-11-13_master-implementation-plan.md`. This document specifies the integration design and the next actionable work. The queue is `docs/EXECUTION_QUEUE.md`.

## Scope clarification

This document also contains a **Native shared-GRU NCM** P1-NCM path. That is not the published paper NCM described in the separate learning-sequence T2 track. The current three-track decision in T2/T8/T10 specifically means H-Net-only, published residual-VQ NCM-only, and H-Net + published NCM. Do not silently substitute the Native shared-GRU semantic-NCM path for published NCM in those comparisons.

## 1. Goals and invariants

1. Preserve the Native DC-M single-shared-GRU mainline, existing tokenizer/checkpoint lineage, and Dense reference until a candidate passes the adoption gates.
2. Do not treat H-Net Encoder, Main Network and Decoder as three separately deployed models. They are functional stages of one hierarchical sequence architecture.
3. Treat NCM as a learned multiscale latent-code/codec and coarse-to-fine generation mechanism, not as a replacement name for H-Net chunking.
4. Use one shared latent/representation contract across H-Net segmentation, NCM codes and H-Net reconstruction. Avoid two independent compression hierarchies unless matched ablations show complementary benefit.
5. Keep source evidence, target supervision and inference-available information distinct. No target-side residual, future token or answer-derived state may leak into generation.
6. Keep paper-faithful external Transformer NCM as a reproduction/reference baseline. The Native candidate must separately satisfy the single-shared-GRU constraint; a recurrent adaptation is not labelled paper-faithful NCM.
7. Burn is an execution/kernel candidate; StarPU/DARTS is a coarse task/data runtime candidate. They are complementary layers, not interchangeable alternatives.
8. Effective Neuron owns logical activation/state/topology; ResourceGovernor/ResourceBudget owns resource governance; PlacementLedger/ResidentMemoryStore own DC-M canonical placement identity. External runtimes receive bounded projections, not ownership.

## 2. Unified H-Net × NCM architecture

### 2.0 Three separate evaluation tracks (decision 2026-11-30)

1. **H-Net-only:** learned byte/chunk segmentation and dechunking without NCM codes, BLT-D patching or legacy semantic-NCM conditioning.
2. **Published NCM-only:** paper multiscale residual-VQ tokenizer and level-wise parallel generator on its original token-sequence contract, without H-Net chunking.
3. **H-Net+NCM:** separate composition candidate, opened only after both standalone tracks pass. Preserve both standalone checkpoints as immutable baselines.

BLT-D is excluded from the active path because entropy-based patching overlaps H-Net input segmentation; incremental DC-M benefit is not established. Existing BLT-D/HNetLite files remain historical and untouched.

### 2.1 Functional graph

The target research composition is one connected model graph:

1. **H-Net Encoder / segmentation:** consume Byte or byte-level BPE input, extract contextual features, infer dynamic chunk boundaries and emit chunk/length/boundary metadata.
2. **Shared latent interface:** normalize dimensions, lengths, masks and boundary identity. Preserve original sequence length and reversible mapping from latent positions to source spans.
3. **NCM multiscale residual-VQ codec:** form coarse-to-fine discrete code levels from the H-Net representation. The codebook/level namespace remains separate from Byte/BPE token IDs.
4. **NCM generator:** predict the hierarchical codes coarse-to-fine. Preserve NCM's same-level parallel-position semantics in the paper-faithful reference. The Native adaptation must compare shared-GRU-compatible parallel readout against sequential alternatives without claiming equivalence in advance.
5. **H-Net Decoder / dechunking:** reconstruct the output sequence from generated NCM codes and generated boundary metadata. Decoder receives no unavailable target-side encoder state during free generation.

This is a single end-to-end functional architecture with three major stages (encode, latent generate, decode), not three independent resident models. Internal modules may remain separately testable and checkpointed during research; deployment consolidation is a later optimization, not a prerequisite for architectural integration.

### 2.2 Do not duplicate hierarchy

The methods have different primary mechanisms, but their effects are not perfectly orthogonal:

- H-Net learns content/context-dependent boundaries and changes the number and location of sequence positions passed to its compressed main network, then learns to dechunk/reconstruct.
- Published NCM uses multiscale residual VQ: each level quantizes the remaining latent residual, contributes to cumulative reconstruction, and uses a progressively longer code sequence. Its generator predicts levels coarse-to-fine and positions within each level in parallel.
- Both can restructure sequence resolution. Their representations are not interchangeable, but temporal hierarchy and compression pressure can overlap.

For H-Net+NCM, compare only after both standalone tracks pass:
- **M0 — no cross-alignment (first):** preserve H-Net boundary metadata and NCM residual-level schedule as separate namespaces.
- **M1 — boundary-aware allocation:** the current `HNetNCMContinuousAdapter` implements an explicit chunk-layout adapter. Coarse NCM levels merge adjacent H-Net chunks while preferentially retaining high-confidence boundaries; finer levels preserve each chunk and distribute extra bins by chunk length. NCM pooling, unpooling and generator context use the same layout.
- **M2 — nested/adaptive (deferred):** compose nested H-Net stage boundaries into a multi-level chunk tree only if M1 shows attributable benefit.

Do not silently reuse the NCM-only codec on H-Net hidden states. Validate the input shape/distribution contract; if incompatible, train a separately named composition codec and keep NCM-only frozen. Reject composition if it does not beat the best standalone track at matched cost.

### 2.3 H-Net residual path: generation-safe complement

H-Net's residual/bypass path is useful because it carries fine-grained encoder information around the compressed Main Network. In an H-Net→NCM composition, it must not become a hidden path that supplies the answer to the decoder.

Use three explicit modes:

- **Codec reconstruction mode:** encoder residuals may be used as reconstruction supervision/input for measuring the codec. This mode is not evidence of free-generation capability.
- **Conditional generation mode:** residual information is permitted only for already observed conditioning spans (for example, the prompt/prefix). The target/future span is masked.
- **Free-generation mode:** no target-side encoder residual is available. Fine detail must come from generated NCM residual codes or a decoder-side correction predicted solely from generated codes, generated boundary metadata and valid conditioning context.

Preferred candidate: convert useful target-side residual information into an auxiliary, versioned residual-code target predicted by the NCM generator, or use a lightweight decoder correction head driven only by generated NCM representations. Do not pass raw target encoder activations directly to the decoder at inference.

Required leakage tests:
1. Replace or randomize target-side encoder residuals while holding the valid prompt fixed; generated output must not change through a hidden target path.
2. Compare teacher-forced reconstruction, conditional continuation and free generation as separate tasks.
3. Ensure training and inference masks, residual availability and boundary metadata contracts match.
4. Report quality both with and without residual-code prediction so the benefit is attributable.

### 2.4 Training and integration sequence

**P1-NCM (after the P1 common data/reproducibility gate):**
1. Preserve Byte and byte-level BPE baselines.
2. Train the NCM-style multiscale codec candidate and run per-level reconstruction, code utilization, residual energy, effective-rank and information-retention gates.
3. Freeze only an integrity-passing codec candidate.
4. Train the canonical Native shared-GRU hierarchical generator and fixed discrete corruption baseline. Keep paper-faithful Transformer NCM isolated as an external reference.
5. Preserve generator/codec/tokenizer/checkpoint lineage and rollback.

**Native shared-GRU H-Net interoperability (separate from published NCM T2/T8/T10):**
1. Audit the H-Net source/architecture and establish independent Byte and byte-level BPE baselines.
2. Train/evaluate H-Net Byte and H-Net-on-BPE segmentation independently; report chunk boundary entropy, chunk length distribution, reconstruction and downstream task quality.
3. Test the shared latent interface and mappings M0/M1/M2.
4. Test residual modes and leakage fixtures.
5. Compare H-Net-only, NCM-only, H-Net→NCM with no target residual, and H-Net→NCM with generated residual codes/correction.
6. Only after stable separate baselines, run staged joint fine-tuning. Keep a frozen-codec/frozen-encoder comparison to identify which component causes changes.
7. Record adopt/reject/defer. H-Net composition remains optional; it is not a prerequisite for P5.

### 2.5 Required ablations

- Byte baseline / byte-level BPE baseline.
- H-Net Byte / H-Net byte-level BPE.
- NCM codec + Native shared-GRU generator.
- Paper-faithful NCM Transformer reference (isolated, non-resident).
- Native shared-GRU H-Net + NCM M0 / M1 / M2 (separate from published NCM T2/T8/T10).
- Each composition with residual disabled, observed-prefix-only residual, generated residual codes, and generated-code-conditioned decoder correction.
- Optional Mamba-3 H-Net sequence-module replacement, tested separately for Encoder/Decoder.
- Optional Mamba-3 NCM generator adaptation, separately named and tested for same-level parallelism.
- Optional RQ-MoE quantizer, separately compared with vanilla residual-VQ at matched stage and decoder contract.

Do not stack Mamba-3, RQ-MoE, adaptive levels and residual correction in the first experiment. Isolate one change at a time.

### 2.6 Acceptance metrics

- Reconstruction: byte/token exactness where applicable, normalized reconstruction error, source-span retention and boundary reconstruction.
- Hierarchy: chunk count/length distribution, boundary entropy, per-level code assignment, active-code fraction, dead-code and effective rank, residual energy.
- Generation: task correctness, semantic consistency, local-detail fidelity, unseen length/scale transfer and same-level parallel positions.
- Cost: total and per-stage FLOPs, forward count, wall-clock end-to-end latency, p50/p95/p99, peak host/device memory, padding waste, transfer/synchronization and energy/thermal where measurable.
- Integrity: source/data/tokenizer/model/checkpoint hashes, deterministic replay, resume/restore, target-residual leakage tests and rollback.
- Compare matched quality and compute budgets. Upstream H-Net/NCM speed or quality results are not DC-M measurements.

## 3. Burn × StarPU/DARTS: staged replacement semantics

### 3.1 Separate responsibilities

- **Burn:** tensor/autodiff/kernel execution and a possible Rust inference executor. Candidate replacement target is a specific PyTorch or hand-written kernel execution path, not the scheduler or resource policy.
- **StarPU:** task DAG, dependencies, codelets, data handles/replicas, transfers and worker scheduling.
- **DARTS:** StarPU scheduler candidate for data-aware unlock, locality, transfer overlap and future-use-aware eviction.
- **Effective Neuron:** logical neuron IDs, topology, activation proposals and canonical logical state.
- **ResourceBudget/ResourceGovernor:** hard ceilings, soft budgets, admission, telemetry and thermal policy.
- **PlacementLedger/ResidentMemoryStore:** DC-M-owned logical identity, generation/version, canonical owner, dirty ranges and transfer evidence.

Burn and StarPU/DARTS can be composed, but neither is a drop-in replacement for the other. StarPU CPU codelets may invoke Burn CPU operations only after the CPU adapter proves the ownership and call contracts.

### 3.2 Replacement boundaries

- Burn may replace an existing tensor/kernel executor only per component after output/hidden-state parity, checkpoint conversion/restore, numerical stability, fallback and matched end-to-end performance pass.
- StarPU/DARTS may replace or sit beneath only the coarse task/data scheduling portion of WorkloadAwareScheduler/ComputePlacementPlanner after ResourceBudgetVector and model-plan contracts are stable. Do not move hard limits, logical placement ownership or model intent into StarPU.
- Keep CPU reference and current scheduler as rollback baselines. Do not create a second resource governor, placement ledger or canonical state store.
- Do not create per-token or per-neuron StarPU tasks. Use coarse neuron groups, NCM levels, multimodal subgraphs, embedding/memory batches or other sufficiently large independent tasks.
- Android/Adreno/Qualcomm NPU support is not assumed. PC/Linux proof and Android portability are separate gates.

### 3.3 Ordered procedure

**Burn-first construction (B0-B6):** follow `docs/2026-11-29_burn-first-native-execution-plan.md`. B0 source/ownership audit starts immediately; B1 isolated CPU substrate and B2 operation-level ports may proceed alongside P1 without changing the active Python runtime. B3 shared-GRU state/checkpoint integration waits for the Native state contract/P3 bridge. B4 device backends follow CPU correctness. B5 training/autodiff/quantization is version-gated. B6 promotes components individually after parity, restore, resource and end-to-end gates.

**StarPU/DARTS (optional, deferred):** no Burn-vs-StarPU comparison is scheduled. Only if a later measured coarse task/data-locality bottleneck remains, evaluate a StarPU adapter after ResourceBudget/model-plan ownership is stable. StarPU is not a prerequisite for Burn, does not own canonical state or hard limits, and must not create per-token/per-neuron tasks. Any default runtime replacement, physical placement or OS-isolation work remains behind P5→DC-M v1.0→P6.

### 3.4 Acceptance gates

- Correctness: deterministic output/state parity or a declared and accepted numeric tolerance; checkpoint/hidden-state restore; cancellation and failure recovery.
- Performance: setup, compute, transfer, sync, queue delay and end-to-end latency separately; p50/p95/p99; throughput; peak memory.
- Resource behavior: no hard-budget bypass, no stale mirror promotion, no double accounting, no hidden scheduler override of model task intent.
- Adoption: composed runtime must beat the current baseline and relevant isolated alternatives on matched quality/resource envelopes. If StarPU overhead dominates a fine-grained workload, retain the existing path for that workload.
- Burn QAT remains unsupported until the exact selected version implements and passes a separate QAT parity/effectiveness gate.

## 4. Project-wide order and next action

The master plan remains authoritative. H-Net composition remains P4-gated; Burn B0-B2 may be constructed early in an isolated path, while stateful GRU integration, device promotion and default-path replacement retain their own dependencies.

1. **Immediate: P0 protocol-capable action boundary.** Preserve current checkpoints; produce and validate a candidate with the required structured-output vocabulary/schema; keep tool execution disabled; prove fail-closed behavior and pending approval trace.
2. **Then: P0.5 peer-slot foundation.** Implement bounded slot identity/lifecycle, baseline pool and minimum idle floor, typed inbox, occupancy accounting, immutable snapshot and race/stale/restore/resource tests.
3. **Then: P1 common data/reproducibility gate.** Provenance/license, family-disjoint splits, independent holdout, manifest/hash, deterministic run identity, resume equivalence, candidate restore/rollback and resource preflight.
4. **After the common gate:** P1 code and canonical NCM codec → frozen codec → shared-GRU generator → fixed corruption baseline. SI-0 ownership/reward-path audit can proceed in parallel as low-load source audit.
5. **P2 → P3 → P4 → P5:** preserve the master plan dependency chain. H-Net Byte/BPE and H-Net↔NCM composition are P4 research, after independent baselines; they do not block P5.
6. **Burn-first:** B0-B2 source audit, CPU substrate and stable operation ports begin before P5→v1.0 in an isolated candidate path; B3 waits for the P3 state bridge; B4-B6 follow their device/promotion gates. StarPU/DARTS is optional and deferred. Default-path replacement, physical placement and OS-enforced isolation remain behind P5→DC-M v1.0→P6.
7. **P7:** integrated quality/resource/security/release evaluation.

### Immediate next task for the user/implementation operator

Continue **P0: protocol-capable candidate and trace gate** as the main project-wide critical path. In parallel, start **Burn B0: inspect the actual source tree, Native execution call path, existing Rust crates and ownership contracts**. Do not wait for P5/v1.0 to build the isolated Burn CPU substrate; do not switch the active runtime or alter checkpoints.

Deliverables:
- identify the exact current tokenizer/checkpoint vocabulary and missing structured-output tokens;
- create a separate candidate manifest/checkpoint path without modifying the active checkpoint;
- verify strict schema parse, invalid proposal rejection, pending trace creation and host approval boundary;
- confirm autonomous execution remains disabled;
- record tests, hashes and rollback path.

Once P0 is accepted, proceed to P0.5. Do not start P1 long training until P0/P0.5 and the P1 common data gate are accepted.


## 2026-12-01 — NCM quantizer and variable hierarchy update

- Source comparison identified that the local published-NCM quantizer lacked the paper's per-level Phi residual-refinement path. The active reference implementation now adds the default per-level blend (ratio 0.5) and applies the same refinement in residual initialization, codec forward/decode, and NCM generator teacher-forced/generated cumulative context.
- Added geometric level refinement. Example: [1, 4, 16, 64] → [1, 2, 4, 8, 16, 32, 64]. Every new level requires a matching codebook and a newly trained checkpoint; no checkpoint is silently expanded.
- H-Net chunk boundaries remain content-dependent and variable. They are not mapped one-to-one to NCM code lengths. M0 remains the tested byte-token bridge; M1 boundary-aware allocation/conditioning remains a later ablation after both standalone trained baselines pass.
- The generator/codec latent parity test verifies that generated cumulative context and VQ-VAE decoding apply the same Phi refinement.

## 2026-12-02 superseding architecture decision

This amendment supersedes the Burn-first B0-B6 route and shared-GRU target path in this document. Historical content remains for decision lineage only.

- New target: H-Net dynamic chunking with Mamba-3 SISO sequence mixers → published NCM residual-VQ codec and level-wise parallel Transformer → H-Net decoding.
- Keep NCM's parallel generator semantics; causal Mamba-3 SISO is not a drop-in replacement. Mamba-3 MIMO does not mean parallel prediction across sequence positions.
- M0 H-Net/NCM/H-Net byte-token bridge remains regression-only. M1 requires an explicit continuous-latent adapter; do not assume NCM's token-ID codec accepts H-Net hidden states.
- dKV-Cache remains only in the custom NCM-Diffusion denoising Transformer. Its optimization target is paper-aligned concat_reorder and reduced allocation/synchronization overhead, followed by trained-model quality/latency evaluation.
- Burn is removed from the planned runtime. PyTorch owns tensor/autograd execution, NumPy handles CPU preprocessing/metadata, and StarPU/DARTS is the future coarse task/data runtime. Existing DARTS planner is not actual StarPU execution.
- Reuse existing ResourceGovernor, ResourceAwareExecutionController, WorkloadPerformanceLedger, PlacementLedger, ResidentMemoryStore and DartsTaskScheduler. No duplicate resource tracking stack.
- Full replacement architecture and gates: docs/2026-12-02_hnet-ncm-mamba3-pytorch-starpu-amendment.md.


## 2026-12-07 implementation-status clarification

The earlier statement that the continuous hidden-state interface was blocked is superseded by `docs/2026-12-07_hnet-ncm-m1-integration.md`. The implemented milestone is now **M1-ChunkAligned**: H-Net merged pre-decoder states pass through a continuous NCM codec, and H-Net chunk boundaries determine each NCM level's pooling/unpooling map. The NCM generator uses the same map for level context and code-prefix reconstruction. The target code layout is derived from observed Prefix boundaries only; target-side boundary metadata is not supplied to the generator.

M0 remains the unaligned byte-token baseline. M1 alignment uses root H-Net boundaries; nested H-Net stage composition remains M2/deferred. The new layout changes code semantics and fingerprints, so prior M1 checkpoints are not checkpoint-compatible and need fresh codebook initialization/training.
