# 2026-11-29 — Unified H-Net × NCM / Burn × StarPU-DARTS integration and execution plan

> **Status: PLAN ONLY / schedule clarification.** This document unifies the current H-Net/NCM composition proposal, H-Net residual-path handling, and Burn × StarPU/DARTS runtime migration order. It does not implement code, start training, change checkpoints, select a new runtime, or authorize arbitrary execution.
>
> **Authority:** Project-wide order remains in `docs/2026-11-13_master-implementation-plan.md`. This document specifies the integration design and the next actionable work. The queue is `docs/EXECUTION_QUEUE.md`.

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

**Pre-comparison H-Net→NCM→H-Net integration scaffold (build before matched comparison):**
1. Audit the H-Net source/architecture and NCM codec/generator contracts; do not start matched quality comparisons in this phase.
2. Define one typed boundary adapter carrying chunk boundaries, chunk lengths, padding/masks, sequence lengths, NCM level metadata, codebook/version identity and residual-mode metadata.
3. Connect the H-Net Encoder output to the NCM codec/generator input without conflating Byte/BPE token IDs with NCM code IDs.
4. Connect generated NCM codes and generated boundary metadata to the H-Net Decoder/dechunker. Keep observed-prefix residuals distinct from generated residual codes; never expose unavailable target-side residuals during free generation.
5. Add deterministic contract fixtures for variable-length inputs, empty/single/multiple chunks, padding/mask alignment, level count, encode/decode shape, boundary round-trip and target-residual leakage rejection.
6. Verify that the adapter preserves identity/version, rejects stale or incompatible codebook/checkpoint metadata, and can run a deterministic synthetic round-trip without training or benchmark claims.
7. Stop at the pre-comparison integration gate. Only after independent H-Net/NCM baselines and P1 provenance/holdout are ready may matched quality/compute comparisons and joint fine-tuning begin.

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

**StarPU/DARTS (implemented as a complementary layer):** build the coarse task/data scheduling adapter alongside the Burn CPU path. First proof is Burn CPU operation inside StarPU CPU codelet with explicit identity/version, cancellation, failure and parity handling. StarPU/DARTS does not own canonical state or hard limits and must not create per-token/per-neuron tasks. Device-buffer/queue interop remains a separate compatibility gate.

### 3.4 Acceptance gates

- Correctness: deterministic output/state parity or a declared and accepted numeric tolerance; checkpoint/hidden-state restore; cancellation and failure recovery.
- Performance: setup, compute, transfer, sync, queue delay and end-to-end latency separately; p50/p95/p99; throughput; peak memory.
- Resource behavior: no hard-budget bypass, no stale mirror promotion, no double accounting, no hidden scheduler override of model task intent.
- Adoption: composed runtime must beat the current baseline and relevant isolated alternatives on matched quality/resource envelopes. If StarPU overhead dominates a fine-grained workload, retain the existing path for that workload.
- Burn QAT remains unsupported until the exact selected version implements and passes a separate QAT parity/effectiveness gate.

## 4. Project-wide order and next action

The master plan remains authoritative. Build the H-Net→NCM→H-Net adapter/round-trip scaffold before matched comparison; comparison and joint training remain gated by independent baselines and P1 provenance/holdout. Burn and StarPU/DARTS CPU composition may be constructed early in an isolated path, while stateful GRU integration, device promotion and default-path replacement retain their own dependencies.

1. **Immediate: P0 protocol-capable action boundary.** Preserve current checkpoints; produce and validate a candidate with the required structured-output vocabulary/schema; keep tool execution disabled; prove fail-closed behavior and pending approval trace.
2. **Then: P0.5 peer-slot foundation.** Implement bounded slot identity/lifecycle with a total base pool of 2 (reception/idle 1 + execution 1), no separate minimum-idle floor, typed inbox, occupancy accounting, immutable snapshot and race/stale/restore/resource tests.
3. **Then: P1 common data/reproducibility gate.** Provenance/license, family-disjoint splits, independent holdout, manifest/hash, deterministic run identity, resume equivalence, candidate restore/rollback and resource preflight.
4. **After the common gate:** P1 code and canonical NCM codec → frozen codec → shared-GRU generator → fixed corruption baseline. SI-0 ownership/reward-path audit can proceed in parallel as low-load source audit.
5. **P2 → P3 → P4 → P5:** preserve the master plan dependency chain. H-Net→NCM→H-Net adapter/round-trip scaffolding is built before comparison; H-Net Byte/BPE training and matched composition evaluation follow independent baselines and P1 provenance/holdout.
6. **Burn-first:** B0-B2 source audit, CPU substrate and stable operation ports begin before P5→v1.0 in an isolated candidate path; B3 waits for the P3 state bridge; B4-B6 follow their device/promotion gates. StarPU/DARTS is built as the coarse task/data scheduling layer complementary to Burn; the first integration target is Burn CPU inside StarPU CPU codelets. Default-path replacement, physical placement and OS-enforced isolation remain behind P5→DC-M v1.0→P6.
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
