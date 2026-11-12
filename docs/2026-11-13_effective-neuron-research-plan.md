# DC-M / Effective Neuron: research and implementation plan (2026-11-13)

## Hypotheses to test

1. Contiguous typed state arrays and stable integer IDs reduce object/indirection overhead and improve locality compared with per-neuron Python objects or string-keyed maps.
2. Scheduling only changed/active neurons reduces work when the active set is sparse.
3. Sparse event scheduling and dense/vectorized execution have a workload-dependent crossover; select by measured active density, not assumption.
4. Persistent GPU/NPU tiles can reduce repeated upload/readback only when saved transfers exceed setup, synchronization, indexing and coherence costs.
5. Model-directed state/edge/placement changes may increase flexibility, but do not prove higher intelligence or speed; proposals need bounded validation and rollback.

“Memory only” does not mean DRAM performs arithmetic without an execution unit. The near-term testable claim is that memory-resident state, compact addressing and locality-aware scheduling reduce work and data movement.

## Candidate comparison

| Candidate | Evidence and fit | Limits | Decision |
|---|---|---|---|
| Dense recurrent baseline (PyTorch GRU) | Mature correctness baseline; preserves one shared recurrent core | Dense work remains at low activity; not memory-first | Keep as reference |
| SoA + CSR + active frontier | Compact stable IDs, explicit edges, contiguous state, event scheduling; GraphBLAS establishes sparse graph algebra primitives | Irregular gathers/scatters and index construction can dominate; sparse is not automatically faster | **First implementation** |
| GraphBLAS / SuiteSparse | Mature sparse graph primitives for CPU/GPU | Native dependency/ABI and Android/Termux portability; lacks DC-M state lifecycle and model proposal contract | Optional later comparator, no core dependency yet |
| SNN / neuromorphic events | Dynamic sparsity and local state reuse are established research directions | DC-M need not be spike-timing based; hardware results do not transfer to phone CPU | Reuse state/event ideas, not wholesale SNN conversion |
| CHESS / DIP / structured N:M sparsity | CHESS reports up to 1.27x on its evaluated model/tasks. DIP reports 40% throughput gain and 46% memory reduction on simulated Phi-3-Medium settings. Structured RigL reports real CPU/GPU gains for structured sparsity | Model/task/quality specific; does not prove arbitrary graph mutation is faster | Reuse threshold and quality-evaluation methodology |
| Persistent GPU kernels | Persistent RNNs show recurrent weights can be reused on-chip across timesteps | Register/shared-memory pressure, occupancy, launch and transfer cost | Later for regular tiles, not arbitrary pointer chasing |
| NNAPI Memory Domains | Android docs cite sequence-model state tensors as candidates for driver-resident opaque memory | NNAPI deprecated from Android 15; driver-specific and not a mutable graph store | Optional legacy path only |
| Qualcomm QNN HTP shared buffers/VTCM | QAIRT documents shared buffer registration to avoid host copies | SDK/runtime/permissions/FastRPC/model compatibility; shared buffer is not general coherent CPU memory | Preferred Snapdragon-specific investigation if verified accessible |
| Vulkan device-local / UMA host-visible | Existing Vulkan buffer path can keep reusable state resident; spec distinguishes host-visible/coherent/device-local | Cache visibility and barriers still required; existing executor lacks CSR/active-neuron kernel | Reuse for later blocked kernels |
| CAM / PIM / near-memory | Relevant long-term path for associative lookup and low-data-movement compute | Specialized hardware and no generic deployable path on current Android/PC | Research-only |

## Chosen architecture

- Canonical logical state: one versioned SoA/CSR address space; not identified with a GPU/NPU allocation.
- State arrays: activation, potential, bias, threshold, status, and pending-active IDs.
- Connections: CSR row offsets, target IDs, weights.
- State lifecycle: ACTIVE, PARTIAL, DORMANT, SUPPRESSED.
- Scheduler: event frontier at low density; dense scan when activity is high; auto mode chooses from measured density.
- Initial physical owner: host-process memory. A device mirror is a separately versioned copy/opaque handle; do not call it shared/coherent without API/driver guarantees.
- Accelerators receive stable regular tiles/CSR blocks and retain them across multiple operations; no per-neuron upload/readback.
- First runtime is deterministic and host-driven. Model-directed changes come later through typed proposals validated by the host.
- MoE is not required. Existing expert code remains an optional comparator and is not removed until ablation proves it unnecessary.

## P0 implementation result (2026-11-13)

Implemented:

- `src/foundations/compute/effective_neuron_runtime.py`: contiguous IDs, NumPy structure-of-arrays state, CSR connections, four states, suppression/unsuppression, bounded run/resume, event/dense/auto modes, state/topology versions and byte-level ndarray footprint.
- Event path does not scan the full state array to rebuild the next frontier; `_propagate()` returns next active IDs and a state-count ledger tracks counts incrementally. Dense mode deliberately scans the state array and is the reference comparison.
- `src/foundations/compute/effective_neuron_benchmark.py`: interleaved mode ordering, wall p50/p95, process CPU time, CPU-core-equivalent percentage, aggregate `/proc/stat` sample where accessible, edge visits, node scans, frontier density, resident array bytes and dense-reference parity.
- Runtime state persistence: `state_dict` / `load_state_dict` plus atomic NPZ `save_snapshot` / `load_snapshot`; validates schema, topology fingerprint, exact array dtypes/shapes, finite values, suppression map and active/pending frontier parity before state mutation. Snapshot excludes model weights and other DC-M workspaces.
- `scripts/benchmark_effective_neurons.py`: deterministic synthetic-graph benchmark with configurable activity density and dense cutovers.
- 17 targeted unit tests cover parity, no full event scans, state transitions, suppression, resume, ID validation, memory layout, benchmark reporting, and snapshot validation.

Current measurement:

- Workload: 4,096 nodes, 12,288 directed edges, fanout 3, 8 max steps, warmup 1, 9 interleaved repeats, four input densities (approximately 0.1%, 1%, 10%, 40%) and four auto cutovers (5%, 10%, 25%, 50%).
- State reset is timed separately from scheduler execution. The per-mode execution time excludes the reset; a separate `wall_latency_including_reset` includes it. The reset measured around 0.03–0.04 ms for this 4,096-node state.
- Event/dense/auto parity passed for all recorded workloads.
- At approximately 0.1% input density, event median execution wall latency was about 2.00 ms vs dense 2.18 ms. At approximately 1%, event was about 8.64 ms vs dense 9.49 ms. At 10% and 40%, event/dense results were effectively close in this sample and did not establish a stable crossover. These are prototype measurements, not universal thresholds.
- `process_time / wall_time` provides per-process CPU-core-equivalent load (roughly one busy core for this single-threaded reference path). `/proc/stat` aggregate system CPU sampling returned `None` in this environment, so system-wide CPU busy was unavailable and is not inferred. No per-mode system-wide load is claimed.
- Report: `reports/effective_neuron_cpu_baseline_20261113.json`.

Current target-device capability probe (Termux, 2026-11-13):

- CPU: available, 8 logical CPUs.
- Vulkan: detected software `llvmpipe` adapter; runtime reports `Vulkan_GPU=WARNING`. This is not physical Adreno GPU execution.
- OpenCL: no platform detected.
- Android NNAPI: one `nnapi-reference` CPU device, zero accelerator devices; execution not verified.
- Qualcomm QNN: no loadable QNN client runtime; Termux cannot open `/dev/fastrpc-cdsp` (permission denied); QNN HTP/System client libraries are absent from the checked client paths. Vendor stub/skeleton/provider artifacts are not a usable HTP executor.
- Therefore this device/Termux route can validate CPU reference logic only. GPU/NPU execution requires a separately validated Android app/native runtime path or another host. Do not use this probe as a claim that the silicon itself lacks GPU/NPU hardware.

Boundary:

- This is a deterministic graph-state CPU reference, not yet a trainable neural model, not the current GRU hidden state, and not the complete DC-M cognition loop.
- `resident_bytes` counts typed NumPy backing arrays only; it does not measure total RSS, cache residency, DRAM pinning, GPU VRAM, NPU SRAM or physical PIM.
- Existing `ResidentMemoryStore` and Vulkan resident buffers support float32 vector buffers/operations, not this runtime's typed CSR graph, scatter update or active frontier. The present Termux path only sees llvmpipe, no OpenCL platform, NNAPI reference CPU and no usable QNN client/FastRPC access; GPU/NPU execution is therefore not implemented and no accelerator speedup is claimed.
- `auto` cutover is an experimental density heuristic. Current measurements are too variable to declare a universally optimal threshold; keep it configurable and profile on real target workloads.

## Implementation phases

1. **P0 — logical runtime:** SoA/CSR, state machine, event/dense/auto scheduler, resume at max-step boundary, parity tests, CPU benchmark.
2. **P1 — placement ledger:** logical ID, generation/version, canonical owner, device mirrors, dirty regions, synchronization, transfer bytes and allocation lifetime. Extend the existing resident store only after a multi-buffer contract is specified.
3. **P1 — locality:** topology reordering/partition by connection locality and activation frequency; compare identical behavior before/after.
4. **P2 — GPU:** CSR-segment or blocked kernel over existing Vulkan resident-buffer facilities; compare wall, host CPU, device time, transfer, correctness, memory and thermals. Do not use llvmpipe as physical-GPU evidence.
5. **P2 — NPU:** investigate QNN HTP shared buffers/device residency at an accessible app/runtime boundary; verify real operation/model dispatch. NNAPI remains optional legacy.
6. **P3 — model agency:** typed activate/suppress/connect/reweight/relocate proposals, budget and approval, rollback, then verified-trace training.
7. **P3 — plasticity:** bounded weight/threshold/topology updates with stability, forgetting and quality tests.
8. **P4 — PIM/neuromorphic:** only with actual target hardware or an explicit simulator.

## Benchmark contract

Compare event, dense and auto on identical graphs, seeds and inputs:

- warmup; repeated wall p50/p95/min/mean; state-reset time separated from scheduler execution, plus total time including reset;
- process CPU time and CPU-core-equivalent load (process CPU time / wall time), with reset CPU time separately reported;
- system-wide CPU busy percentage from `/proc/stat` when readable, clearly marked as noisy/system-wide;
- active density, node scans, edge visits and per-step scheduler;
- state-array bytes and exact parity of activation/potential/status;
- fixed workload fingerprint.

This first benchmark is CPU execution over host-resident arrays, not a CPU/GPU/NPU benchmark. Accelerators are not reported as tested until a real kernel is dispatched.

## Acceptance criteria

- Event/dense/auto produce equivalent state under equal graph/input within documented tolerance.
- Suppression, partial accumulation, resume, max-step termination, invalid IDs and non-finite values are tested.
- Wall time, process CPU, optional system CPU, edge/node work and resident bytes are distinct fields.
- No accelerator is declared faster without real dispatch, parity, transfer and timing evidence.
- Existing model checkpoints, runtime provider, and expert configuration are not silently replaced.

## References

- Zhou et al., *Exploiting neuro-inspired dynamic sparsity for energy-efficient intelligent perception*, Nature Communications (2025): https://www.nature.com/articles/s41467-025-65387-7
- He et al., *CHESS: Optimizing LLM Inference via Channel-Wise Thresholding and Selective Sparsification*, EMNLP (2024): https://aclanthology.org/2024.emnlp-main.1038/
- Federici et al., *Efficient LLM Inference using Dynamic Input Pruning and Cache-Aware Masking*, MLSys (2025): https://proceedings.mlsys.org/paper_files/paper/2025/file/afd6374c7f2839cba22f537f15f4f760-Paper-Conference.pdf
- Lasby et al., *Dynamic Sparse Training with Structured Sparsity*, ICLR (2024): https://proceedings.iclr.cc/paper_files/paper/2024/hash/8c5f30296296d2ae402ebbd09aaa9c12-Abstract-Conference.html
- Diamos et al., *Persistent RNNs: Stashing Recurrent Weights On-Chip*, ICML (2016): https://proceedings.mlr.press/v48/diamos16.html
- Android NDK, *Neural Networks API / Memory Domains* (NNAPI deprecated from Android 15): https://developer.android.com/ndk/guides/neuralnetworks
- Qualcomm QAIRT, *HTP backend* / *HTP Shared Buffer Tutorial*: https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html ; https://docs.qualcomm.com/nav/home/htp_shared_buffer_tutorial.html
- Khronos, *Vulkan Memory Allocation*: https://docs.vulkan.org/spec/latest/chapters/memory.html
- GraphBLAS Forum: https://graphblas.org/
