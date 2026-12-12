# 2026-11-29 — Burn-first Native execution construction plan

> **Status: PLAN ONLY.** This plan moves construction of the Burn execution path ahead of StarPU/DARTS. It does not claim that Burn code has been implemented, does not change the active Python runtime/checkpoints, and does not authorize default-path replacement or arbitrary code execution.

## 1. Decision

- Burn is the primary planned Rust tensor/kernel execution path for DC-M Native.
- Do not schedule a Burn-vs-StarPU comparison. StarPU/DARTS is not a competing executor and is not a prerequisite for Burn.
- Keep the current Python implementation as a correctness/reference and rollback path while the Rust/Burn path is brought up. It is not retained merely to preserve compatibility after a component has passed migration and rollback gates.
- Build Burn in useful slices before the whole-project P5/v1.0 gate. Physical default-path replacement, OS isolation and unrestricted execution remain separately gated.
- StarPU/DARTS is deferred to a later optional task/data scheduling layer only if actual coarse-grained scheduling or data-locality needs remain after Burn and the existing DC-M resource contracts are in place.

## 2. Why Burn first

Rust can reduce Python orchestration overhead, object churn, repeated allocation/copying, and boundary crossings when operations are small or stateful. Burn also provides a unified tensor/module API with CPU and GPU backends and kernel-fusion capabilities on supported backends.

This is a plausible optimization direction, not a guarantee that every model becomes faster:
- Python frameworks commonly execute heavy tensor operations in optimized native kernels. Rewriting the wrapper language alone does not make those kernels faster.
- Large GPU matrix operations may remain dominated by backend kernel quality, launch overhead, memory bandwidth and synchronization.
- Native GRU steps, small tensor operations, state updates, memory movement and frequent host/runtime crossings are stronger early candidates for Rust-side gains.
- Burn backend choice, supported operations, shape behavior and actual device interop must be verified for the pinned version.

Official starting points:
- Burn docs: https://burn.dev/docs/burn/
- Burn repository: https://github.com/tracel-ai/burn
- Burn crate/version and backend matrix: https://docs.rs/crate/burn/latest

Pin the exact Burn version and enabled Cargo features in the implementation manifest; do not rely on floating latest dependencies.

## 3. Ownership boundaries

- **Burn:** tensor operations, model modules, supported kernels, autodiff where required, and Rust-side execution.
- **Native GRU / model:** owns recurrent semantics, hidden-state transitions, model behavior and model/checkpoint lineage.
- **Effective Neuron:** owns logical neuron IDs, topology, activation state and versioned logical activation proposals. Burn executes the selected operations; it does not decide which logical neurons should be active.
- **ResourceGovernor / ResourceBudgetVector:** owns host hard ceilings, budgets, telemetry confidence and admission.
- **PlacementLedger / ResidentMemoryStore:** remain the canonical identity and ownership layer for resident state and placement.
- **Python path:** reference/fallback until each migrated component passes its own gate.
- **StarPU/DARTS:** optional later coarse task/data scheduling only; not part of the initial Burn construction.

Do not create a second resource governor, cache manager, placement ledger, hidden-state owner or task lifecycle.

## 4. Construction sequence

### B0 — Existing-path and contract inventory (start immediately)
1. Inspect the repository for existing Rust crates, Python tensor/model entry points, GRU implementations, state containers, checkpoint formats, device adapters and build workflows.
2. Identify the smallest real Native operation with stable input/output/state semantics.
3. Record dtype, shape, layout, sequence/batch behavior, hidden-state ownership, reset semantics, numerical tolerance and checkpoint representation.
4. Pin Burn version, license, backend feature set and target Rust toolchain.

**Gate:** ownership/call-path map and one selected operation contract. No active runtime mutation.

### B1 — Burn CPU substrate (parallel with P1 common data gate)
1. Add an isolated Rust crate/module for Burn; do not replace Python entry points.
2. Start with a CPU backend that can be built and tested reproducibly. Keep a second CPU backend only if it provides a concrete fallback or platform need.
3. Implement tensor construction, shape/layout validation, deterministic seed handling, serialization boundaries and explicit error propagation.
4. Add small deterministic fixtures and a bounded benchmark harness that separates Rust orchestration, tensor compute, allocation/copy and end-to-end time.

**Gate:** build/test on the supported CI target; deterministic fixtures pass; memory and error behavior are bounded. This is a construction gate, not a Burn-vs-StarPU bake-off.

### B2 — Native operation port (after B1; before full GRU bridge where possible)
1. Port one stable operation at a time, beginning with small/stateful operations that have frequent Python boundary crossings.
2. Preserve the Python implementation as the reference oracle for outputs and state transitions.
3. Test shape edge cases, empty/short/long sequences, batch variation, reset, repeated invocation, overflow/NaN/Inf handling and deterministic replay.
4. Avoid premature generic abstractions or a second model implementation.

**Gate:** operation-level parity within declared tolerance and no regression in state semantics.

### B3 — Stateful shared-GRU adapter (connect after Native state contract/P3 bridge is stable)
1. Implement one Burn-backed GRU step and sequence path using the existing shared-GRU semantics.
2. Preserve hidden state across token/time steps and across pause/resume/checkpoint restore.
3. Validate weight conversion and parameter naming/layout; never silently transpose or reinterpret tensors.
4. Compare step-by-step hidden states as well as final logits/output. Test reset, continuation, chunked-vs-full sequence and restore equivalence.
5. Keep the Python path as rollback until the Rust path passes all fixtures.

**Gate:** hidden-state, output, weight-conversion and checkpoint/restore parity; no leakage of scheduler/device decisions into model semantics.

### B4 — Device backends (after CPU correctness is stable)
1. Add one device backend at a time, prioritizing a supported desktop/Linux target for reproducible kernel validation.
2. Evaluate wgpu/Vulkan and other backends only against the actual target device/API and the selected Burn version.
3. Keep CPU fallback and explicit transfer/synchronization accounting.
4. Android/Adreno/Vulkan/WebGPU is a separate portability gate. Do not infer Android support merely from Burn listing Vulkan or WebGPU support; verify driver, shader/compiler, memory-sharing and sustained behavior on device.

**Gate:** real-device execution, parity, transfer/sync correctness, memory safety and end-to-end benefit for the target workload.

### B5 — Training/autodiff and quantization
1. Add autodiff only for operations that require Native training; inference-only modules should not carry unnecessary training cost.
2. Treat PTQ and QAT separately. Current Burn documentation lists quantization support but QAT availability is version-specific and has been documented as unsupported in the current line; do not claim QAT support without verifying the pinned release and tests.
3. Keep resource-telemetry feature quantization separate from weight/activation quantization.
4. Preserve full-precision master weights and reproducible conversion metadata.

**Gate:** gradient parity/effectiveness where applicable, quantized quality and checkpoint conversion/recovery.

### B6 — Component promotion and optional scheduling integration
1. Promote only the components that pass correctness, restore, resource and end-to-end gates.
2. Replace the old Python execution path per component; do not switch the entire application at once.
3. Keep rollback until the new path survives representative sustained workloads.
4. Only if a measured coarse-task/data-locality bottleneck remains, consider StarPU/DARTS as an independent scheduler/data runtime above the Burn operations. No per-token/per-neuron task dispatch.

**Gate:** staged migration, rollback proof, resource-budget compliance and no regression in model behavior.

## 5. Required evidence

Record separately:
- operation and end-to-end latency (p50/p95/p99);
- orchestration, allocation, copy, compute, transfer and synchronization time;
- throughput and peak host/device memory;
- CPU/GPU utilization and attribution confidence;
- numerical error and hidden-state drift;
- checkpoint conversion/restore equivalence;
- thermal/energy behavior on sustained device workloads;
- build reproducibility, pinned dependency versions and rollback identity.

The Python implementation is a reference for correctness and a fallback during migration. It is not a requirement to run a permanent comparative benchmark against StarPU/DARTS.

## 6. Immediate next action

Start B0 by inspecting the actual DC-M repository source tree and locating the existing Native GRU/tensor execution call path. Then create the isolated Burn CPU crate and its first deterministic operation fixture. Do not start with a whole-model rewrite, GPU port, QAT, StarPU integration or active checkpoint conversion.

## 7. Completion boundary

This document defines the new intended order only. No Burn crate, kernel, GRU adapter, benchmark, device backend or runtime switch is claimed complete by this plan.


## 2026-12-01 — resynchronization bottleneck audit

The repeated canonical-to-Vulkan synchronization path was inspected before extending Burn. The no-change hot path previously called CanonicalWeightStore.snapshot() on every sync, which cloned the full state_dict even when no tensor changed. This cost is upstream of the kernel backend and is not fixed by replacing the matmul kernel with Burn.

Implemented:
- CanonicalWeightStore tracks PyTorch tensor version signatures and can skip full tensor fingerprinting when versions are unchanged.
- sync_weights_from_canonical() checks canonical fingerprint/revision first and clones/exports only when the derived Vulkan artifact is stale.
- The derived weight file SHA-256 is still verified on every call; a stat-only cache was rejected after filesystem timestamp granularity failed to detect a same-size in-place mutation.
- force_refresh=True is available for .data mutations that bypass PyTorch version counters.

This is a source-level resynchronization optimization, not a Burn runtime replacement. The current Burn bridge remains matrix-operation-only and does not own persistent GRU weights/state. A Burn port must preserve resident tensor ownership; otherwise per-call host/device uploads may worsen the synchronization cost. HyAI remote lanes were offline, so no Rust/Burn build or physical GPU validation was run.


## 2026-12-01 — measured no-change synchronization path

A small TinyCharGRU microbenchmark (30 iterations, two threads) measured 0.7025 ms mean for the optimized no-change sync path versus 1.0384 ms when forcing a canonical snapshot before every sync (1.48×). This is only a microbenchmark; it does not establish full-model or GPU speedup.

Burn migration should therefore target persistent device-resident model weights and GRU state, keyed by canonical revision. Upload once per revision, execute the full recurrent/scan operation in Burn, and synchronize only changed outputs/state. Replacing isolated matmul calls without persistent ownership is likely to move rather than remove the host/device synchronization cost.
