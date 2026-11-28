# P6 compute-side implementation: workload-local placement runtime

Date: 2026-11-13

## Scope

This change implements the compute-placement primitives requested ahead of the original P5/DC-M v1.0 dependency gate. It does **not** mark P6 complete: real hardware dispatch, NPU integration, OS-enforced isolation, adversarial sandbox tests, and the P0 90% code benchmark gate remain open.

## Architecture

- `WorkloadDescriptor` describes one local operation or subgraph: task family, operation type/count, estimated FLOPs, input/output/temporary bytes, dependency depth, parallelism, dtype, shape, layout, sparsity, subgraph ID, and statefulness.
- `WorkloadPerformanceLedger` stores up to 64 execution samples per `(workload profile, backend)` with atomic file replacement and in-process locking.
- `WorkloadAwareScheduler` chooses independently for each profile. It accepts a model-proposed backend, but only if that backend is capability-qualified, has at least three verified samples, has at least an 80% completion rate by default, has no recorded parity failure for that profile, and meets resource limits.
- `dispatch()` intersects the supplied executor map with `BackendCapabilityRegistry`, applies `FeatureFreezeController`, runs the selected callable, records its measurement, and falls back to CPU only after an explicit rollback callback succeeds. Optional commit callbacks apply a scratch result only after verification; unverified/failed accelerator output is withheld.
- `PlacementLedger` tracks canonical owner, generation, backend mirror versions, coalesced dirty byte ranges, sync tokens, transfer bytes, failed syncs, and stale sync completions. It records state transitions; it does not move memory itself.
- `ResidentMemoryStore` can optionally use `PlacementLedger`. A ledgered host upload requires an explicit `element_size_bytes` and full buffer initialization; the GPU mirror version is committed only after the resident buffer upload and logical-handle attachment succeed. Empty generation-zero scratch allocations remain accessible, but an initialized allocation cannot be replaced by an empty buffer. Stale mirrors cannot be read, releasing a noncanonical mirror invalidates it, and a device that owns canonical state cannot be released until its state is downloaded.

## Workload classification (initial heuristics)

These are conservative profile buckets, not trained thresholds:

- Complexity: `simple` at <=128 operations and dependency depth <=4; `complex` at >=100,000 operations, >=1 GFLOP, or depth >=32; otherwise `moderate`.
- Volume: `small` at <=64 KiB and <=1,024 operations; `large` at >=64 MiB or >=1,000,000 operations; otherwise `medium`.
- Compute pattern: `control_bound`, `irregular`, `memory_bound` (arithmetic intensity <=8 FLOP/byte), `compute_bound` (>=32 FLOP/byte and parallelism >=8), or `mixed`.
- Profile identity includes task family, operation type, complexity/volume/pattern, dtype, exact shape, layout, dense/sparse bucket, magnitude buckets for operation count/FLOPs/bytes/dependency depth/parallelism, subgraph ID, and statefulness. Operation names are omitted so equivalent nodes in the same subgraph can share evidence.

## Measurement contract

`ExecutionMeasurement` records:

- startup, compute, transfer, synchronization, and end-to-end milliseconds;
- process CPU time;
- peak host/device memory and transferred bytes;
- energy, CPU/device utilization, and temperature;
- completion, output equivalence, and failure reason.

Host wall/process timing is measured directly by `measure_execution`. Device-only timing, memory, power, utilization, and thermal values must come from the backend's telemetry callback. Unavailable metrics remain `None`, not invented zeroes. A successful call without an explicit parity comparator is `unverified` and cannot become positive routing evidence.

The balanced policy scores end-to-end/compute/transfer/sync/startup time, CPU time, memory, energy, CPU/device utilization, temperature, transferred bytes, throughput, and completion rate. Completion rate counts executions that returned normally, including unverified or parity-mismatched outputs; execution failure rate counts calls that raised, and verified success rate separately counts explicit parity-verified successes. A parity mismatch still quarantines that backend for the workload profile. The default qualification floor is three verified samples and 80% completion; both are configurable. Additional `latency`, `throughput`, `energy`, `memory`, and `thermal` policies are available. A metric is compared only when all candidates have that metric; missing telemetry cannot give one backend an artificial advantage. Resource limits are hard filters and are not bypassed by CPU fallback.

## Model choice boundary

`choose(..., model_choice="GPU")` and `dispatch(..., model_choice="GPU")` provide the model-facing proposal interface. The scheduler validates the proposal against capability, feature freeze, parity-qualified evidence, and resource limits. The scheduler can also choose automatically from measured evidence when no model proposal is supplied.

The current TinyCharGRU output/action path is **not yet connected** to emit this structured backend proposal. The new API accepts a model-produced choice from a future host/model adapter; it does not claim that the current checkpoint autonomously selects hardware. The new `WorkloadAwareScheduler` is now optionally integrated into the legacy `ComputePlacementPlanner` through `plan_workload()` and `dispatch_workload()`. The active provider/model action path is still not wired to this planner, and dispatch tests use injected executors rather than real hardware adapters.

## Verification added

- Workload classification, signature separation, input validation.
- Execution completion/failure measurement and explicit parity requirement.
- Persistent multidimensional evidence, sample qualification, parity quarantine, and resource-limit filtering.
- Different local workload profiles selecting different backends.
- Model proposal acceptance/rejection, capability and feature-freeze enforcement, dispatch, verified commit callbacks, rollback-gated CPU fallback, and refusal to fallback when rollback is unavailable.
- `ComputePlacementPlanner` can optionally delegate workload-local planning/dispatch to the same `BackendCapabilityRegistry` and `FeatureFreezeController`; planner/scheduler mismatches are rejected at construction. CPU planner bridge tests cover verified selection and dispatch.
- Canonical owner/mirror version updates, dirty-range coalescing, failed/stale sync handling, and resident upload integration.

## Current environment limits (observed 2026-11-13)

- `RustWgpuExecutor.probe()` selected llvmpipe (LLVM 21.1.8) and rejected it as a hardware GPU. No hardware GPU dispatch was verified in this session.
- `bwrap` and `nsjail` were not found. `unshare` exists; user/network/PID namespace creation succeeds independently, and the Landlock ABI query reports version 6. However, the combined Landlock + seccomp + namespace child prototype failed to execute its target (`EACCES`) and was not integrated. The process reports `CapEff=0`, `NoNewPrivs=1`, and `Seccomp=2`; individual capability presence is not evidence of a working security boundary.
- A direct Termux/Android experiment reproduced a Python 3.14 re-exec hang after setting `RLIMIT_AS`, including with an 8 GiB limit. The child bootstrap now deliberately skips `RLIMIT_AS` on Android and reports `memory_rlimit=false`; CPU time, file size, open-file and core-dump limits remain separately reported. This restores process execution but leaves a real memory quota unimplemented. A cgroup or Android isolated-process host is still required for that gate.
- The NPU backend remains unavailable until a real integrated executor is present. Device/SDK detection alone is insufficient.

## Remaining P6 gates

1. P5 and DC-M v1.0 prerequisite/ablation gates.
2. Real CPU-vs-hardware-GPU execution using the new local scheduler and a supported workload; llvmpipe is not accepted as GPU evidence.
3. Android app/native NPU execution (e.g. QAIRT/HTP) with shared-buffer, permission, parity, and lifecycle validation.
4. Wire `ComputePlacementPlanner` into the active provider route and connect structured model proposals without allowing the model to bypass capability/evidence gates.
5. Backend adapter integration with real scratch buffers and device-loss/OOM/timeout fault injection. Generic commit/rollback hooks exist, but actual device adapters do not yet use them.
6. OS-enforced Android isolatedProcess or Linux namespaces + seccomp + resource quotas, with adversarial path/network/process/resource tests.
7. P0 blind code benchmark gate >=90% before enabling educational Virtual Linux execution.

## Final validation (2026-11-13)

- `python -m unittest discover -s tests -q`: **1,243 tests passed, 7 skipped**, exit code 0 (37.627 s).
- Changed-file Ruff: passed (`All checks passed!`).
- `python -m compileall -q src tests scripts`: passed.
- `git diff --check`: passed.
- Regression fix: an empty device-awareness domain now retains `cpu_count: null` while its domain status remains `unavailable`; no missing telemetry is represented as zero.
- The seven skips are retained as existing environment-dependent skips; no test failure occurred. Termux emitted existing linker visibility warnings for `/vendor/lib64/libSNPE.so` and a Python 3.14 multiprocessing `fork()` deprecation warning; neither changed the test result.
 
## 2026-11-28 target architecture transition — Resource Budget Autonomy (PLAN ONLY)

The preceding sections document the implemented 2026-11-13 workload-local single-backend placement baseline. They remain valid as historical implementation evidence and rollback/comparison baseline, but the `model_choice="CPU|GPU|NPU"` / `selected_backend` interface is **not the target model-facing architecture**.

The future target is defined in `docs/2026-11-28_resource-budget-autonomy-track.md`:

- CPU/GPU/NPU and their memory/transfer domains become independent resource-budget domains that may be used concurrently.
- Host provides ResourceBudgetVector (soft budget, hard ceiling, burst reserve, usage, headroom, telemetry confidence); the model controls its compute plan, task decomposition, concurrency, precision, cache/prefetch and pause/defer behavior within those budgets.
- Physical device capability and per-device kernel adapters remain. Internal worker dispatch may resolve compatible implementations, but it must not turn the model-facing decision back into a single backend choice or override the model's resource plan.
- `WorkloadPerformanceLedger` remains useful as per-domain performance/transfer evidence. It is no longer the authority that chooses one backend for each workload.
- `ResourceGovernor` currently observes system-wide utilization and thermal state; it does not yet attribute occupancy to DC-M. `ResourceAwareExecutionController` currently enforces cooperative CPU slot/Affinity changes, not a general CPU/GPU/NPU quota.
- Sustained model-attributable occupancy cost must be separated from global pressure and execution failure, then connected through existing Learning Signal IR / REWARD_DECAY and VOC. It must not reduce verified correctness reward.

This is a design target only. The existing planner/scheduler code, tests, and active runtime path are unchanged until RB-0 through RB-7 acceptance gates pass. Do not remove the current baseline before a new resource-budget path has matched quality, resource accounting, and rollback evidence.
