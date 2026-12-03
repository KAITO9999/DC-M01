# 2026-11-29 — Unified H-Net × NCM / Burn × StarPU-DARTS integration and execution plan

> **Status: PARTIALLY SUPERSEDED (2026-12-03).** The H-Net/NCM composition and residual-path sections remain research context. The Burn-first execution order is withdrawn and replaced by `docs/2026-12-03_architecture-realignment.md`. This document does not implement code, start training, change checkpoints or authorize arbitrary execution.
>
> **Authority:** Project-wide order remains in `docs/2026-11-13_master-implementation-plan.md`. This document specifies the integration design and the next actionable work. The queue is `docs/EXECUTION_QUEUE.md`.

## 1. Goals and invariants

1. Preserve the Native DC-M single-shared-GRU mainline, existing tokenizer/checkpoint lineage, and Dense reference until a candidate passes the adoption gates.
2. Do not treat H-Net Encoder, Main Network and Decoder as three separately deployed models. They are functional stages of one hierarchical sequence architecture.
3. Treat NCM as a learned multiscale latent-code/codec and coarse-to-fine generation mechanism, not as a replacement name for H-Net chunking.
4. Use one shared latent/representation contract across H-Net segmentation, NCM codes and H-Net reconstruction. Avoid two independent compression hierarchies unless matched ablations show complementary benefit.
5. Keep source evidence, target supervision and inference-available information distinct. No target-side residual, future token or answer-derived state may leak into generation.
6. Keep paper-faithful external Transformer NCM as a reproduction/reference baseline. The Native candidate must separately satisfy the single-shared-GRU constraint; a recurrent adaptation is not labelled paper-faithful NCM.
7. PyTorch + NumPy remains the current execution baseline. Burn is conditional on measured end-to-end superiority; StarPU/DARTS is a separate coarse task/data scheduling candidate and does not depend on Burn.
8. Effective Neuron owns logical activation/state/topology; ResourceGovernor/ResourceBudget owns resource governance; PlacementLedger/ResidentMemoryStore own DC-M canonical placement identity. External runtimes receive bounded projections, not ownership.

## 2. Unified H-Net × NCM architecture

### 2.1 Functional graph

The target research composition is one connected model graph:

1. **H-Net Encoder / segmentation:** consume Byte or byte-level BPE input, extract contextual features, infer dynamic chunk boundaries and emit chunk/length/boundary metadata.
2. **Shared latent interface:** normalize dimensions, lengths, masks and boundary identity. Preserve original sequence length and reversible mapping from latent positions to source spans.
3. **NCM multiscale residual-VQ codec:** form coarse-to-fine discrete code levels from the H-Net representation. The codebook/level namespace remains separate from Byte/BPE token IDs.
4. **NCM generator:** predict the hierarchical codes coarse-to-fine. Preserve NCM's same-level parallel-position semantics in the paper-faithful reference. The Native adaptation must compare shared-GRU-compatible parallel readout against sequential alternatives without claiming equivalence in advance.
5. **H-Net Decoder / dechunking:** reconstruct the output sequence from generated NCM codes and generated boundary metadata. Decoder receives no unavailable target-side encoder state during free generation.

This is a single end-to-end functional architecture with three major stages (encode, latent generate, decode), not three independent resident models. Internal modules may remain separately testable and checkpointed during research; deployment consolidation is a later optimization, not a prerequisite for architectural integration.

### 2.2 Do not duplicate hierarchy

H-Net chunk hierarchy and NCM residual-VQ levels encode different properties:

- H-Net segmentation determines where and at what variable granularity the input is grouped.
- NCM residual-VQ levels determine how progressively refined discrete information is represented and generated.

Compare three explicit mappings:
- **M0 — independent:** H-Net chunk metadata is retained, while NCM keeps its original level schedule.
- **M1 — aligned:** NCM level positions align to H-Net chunk groups through a reversible adapter.
- **M2 — nested/adaptive:** NCM level allocation is conditioned on chunk length, boundary confidence and information demand.

Do not assume M1/M2 are better. Measure padding waste, code count, reconstruction, boundary retention, downstream quality and total compute. If H-Net and NCM compress the same information twice without a measurable benefit, retain only the better path.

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

**P4 H-Net interoperability (after P1-NCM candidate evidence exists):**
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
- H-Net + NCM M0 / M1 / M2.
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

## 3. PyTorch/NumPy, Burn and StarPU/DARTS: conditional execution design

### 3.1 Separate responsibilities

- **PyTorch + NumPy:** current baseline and first-choice execution stack. Use PyTorch for trainable model/tensor modules and NumPy where a lightweight CPU inference/state path is appropriate.
- **Mamba-3:** model-side recurrent/sequence-state backbone candidate. Its logical state is not the same as physical memory placement or a task scheduler.
- **StarPU/DARTS:** coarse task/data scheduling and worker/device placement candidate. It is complementary to model execution, not a replacement for PyTorch, NumPy or Burn.
- **Burn:** optional Rust tensor/kernel executor candidate. It is not a prerequisite and is not the default implementation path.
- **Effective Neuron:** owns logical IDs, topology, activation state and versioned activation proposals.
- **ResourceGovernor / ResourceBudgetVector:** owns host hard ceilings, admission and telemetry confidence.
- **PlacementLedger / ResidentMemoryStore:** own canonical resident-state identity and placement.
- **TaskTree:** owns workflow/task lifecycle and dependency state.

### 3.2 Burn is conditional, not Burn-first

The repository currently contains no Burn execution implementation. The existing Python/PyTorch and NumPy paths are therefore the only code-backed comparison baseline in this repository snapshot. The prior Burn-first decision is superseded.

Do not add a Burn crate merely because it is Rust or offers a unified tensor API. First identify a concrete operation where Python orchestration or boundary overhead is actually material. Compare matched implementations using end-to-end latency, p50/p95/p99, conversion/allocation/copy, transfer/synchronization, memory, sustained performance, state parity and maintenance/build cost. A faster isolated kernel is insufficient if the integration boundary dominates. If PyTorch + NumPy meets the target or Burn fails to improve end-to-end behavior, keep the current stack.

### 3.3 StarPU/DARTS integration boundary

StarPU/DARTS may schedule sufficiently coarse independent work such as H-Net chunk groups, NCM levels, multimodal subgraphs and embedding/memory batches. Do not create one task per token or neuron. TaskTree remains the workflow source of truth; ResourceBudget controls admission; PlacementLedger/ResidentMemoryStore retain canonical ownership. StarPU handles are temporary execution/transfer mappings only.

### 3.4 Ordered procedure

1. Map the actual PyTorch/NumPy/native call graph and state ownership.
2. Establish baseline latency and data-movement measurements.
3. Define Mamba-3 state transitions and snapshot contracts.
4. Add StarPU/DARTS only after a measured coarse-grained scheduling/data-locality bottleneck is demonstrated.
5. Evaluate Burn only for a specific operation where a low-overhead in-process boundary is possible; adopt only if matched end-to-end results justify it.
6. Keep active providers/checkpoints unchanged until candidate parity, restore, resource and rollback gates pass.

### 3.5 Acceptance gates

- Correctness: deterministic output/state parity or an explicitly accepted numeric tolerance; checkpoint/hidden-state restore; cancellation and failure recovery.
- Performance: setup, compute, transfer, sync, queue delay and end-to-end latency separately; p50/p95/p99; throughput; peak memory.
- Resource behavior: no hard-budget bypass, stale mirror promotion, double accounting or hidden scheduler override of model task intent.
- Adoption: the composed runtime must beat the current baseline on matched quality/resource envelopes. If scheduler overhead dominates a fine-grained workload, retain the existing path for that workload.
- No backend, including Burn or StarPU, is assumed to improve performance before measurement.

## 4. Project-wide order and next action

The master plan remains authoritative. H-Net composition remains P4-gated. No Burn-first construction is scheduled; the current PyTorch/NumPy path remains the baseline. StarPU/DARTS evaluation is conditional on a measured coarse-grained scheduling or data-locality bottleneck.

1. **Immediate: P0 protocol-capable action boundary.** Preserve current checkpoints; produce and validate a candidate with the required structured-output vocabulary/schema; keep tool execution disabled; prove fail-closed behavior and pending approval trace.
2. **Then: P0.5 peer-slot foundation.** Implement bounded slot identity/lifecycle, baseline pool and minimum idle floor, typed inbox, occupancy accounting, immutable snapshot and race/stale/restore/resource tests.
3. **Then: P1 common data/reproducibility gate.** Provenance/license, family-disjoint splits, independent holdout, manifest/hash, deterministic run identity, resume equivalence, candidate restore/rollback and resource preflight.
4. **After the common gate:** P1 code and canonical NCM codec → frozen codec → shared-GRU generator → fixed corruption baseline. SI-0 ownership/reward-path audit can proceed in parallel as low-load source audit.
5. **P2 → P3 → P4 → P5:** preserve the master plan dependency chain. H-Net Byte/BPE and H-Net↔NCM composition are P4 research, after independent baselines; they do not block P5.
6. **Execution backend:** keep PyTorch + NumPy as baseline. Evaluate Burn only for a bounded hotspot and only if matched end-to-end measurements justify it. Evaluate StarPU/DARTS independently for coarse task/data placement when an observed bottleneck warrants it. Any active runtime promotion still requires parity, resource and rollback gates.
7. **P7:** integrated quality/resource/security/release evaluation.

### Immediate next task for the user/implementation operator

Continue **P0: protocol-capable candidate and trace gate** as the main project-wide critical path. For this architecture track, map the active PyTorch/NumPy execution path, model-state ownership, KV/cache owners and physical placement interfaces before adding a new executor or scheduler. Do not switch the active runtime or alter checkpoints.

Deliverables:
- identify the exact current tokenizer/checkpoint vocabulary and missing structured-output tokens;
- create a separate candidate manifest/checkpoint path without modifying the active checkpoint;
- verify strict schema parse, invalid proposal rejection, pending trace creation and host approval boundary;
- confirm autonomous execution remains disabled;
- record tests, hashes and rollback path.

Once P0 is accepted, proceed to P0.5. Do not start P1 long training until P0/P0.5 and the P1 common data gate are accepted.
