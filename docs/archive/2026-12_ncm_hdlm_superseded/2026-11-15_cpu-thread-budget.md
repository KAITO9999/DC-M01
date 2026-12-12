# CPU execution and shared thread budget (2026-11-15)

## Contract

`configs/sandbox_profile.json` → `profile.cpu_cores` is the configured maximum compute-thread count for cooperating execution paths. The existing default remains 2; no configuration value was changed by this implementation.

## Applied paths

- `CPUThreadBudget` provides a process-local, FIFO, shared slot budget. Duplex background inference and deterministic specialist parallel retrieval use the same budget, so their concurrent worker sections cannot exceed the configured number of slots. `set_admission_limit()` can lower or raise future admissions while active slots drain safely; existing work is never interrupted.
- Native TinyCharGRU `chat` and action proposal now sample thermal/load telemetry per request and adjust this cooperative admission cap. The result is reported as worker slots, not actual CPU threads; the legacy `recommended_cpu_threads` field remains as a compatibility alias.
- Native TinyCharGRU provider startup validates the resource profile, configures the shared budget, and sets PyTorch intra-op threads to `cpu_cores` and exports common numerical-library thread limits before loading the model.
- Qwen3.5 provider startup configures the same shared budget and clamps llama.cpp `--threads` to `min(profile.runtime.threads, cpu_cores)`. Its `parallel_slots` remains a separate request-concurrency setting.
- Virtual Linux child processes retain the existing best-effort CPU affinity and receive common OpenMP/MKL/OpenBLAS/NumExpr/BLIS/VECLIB/TBB thread-pool environment limits derived from `cpu_cores`.
- Native runtime awareness reports the configured thread ceiling and current active shared slots.

## Limits and honest scope

- The shared slot budget is process-local and applies only to code paths that cooperate with it. It does not coordinate independent applications or unrelated processes.
- Runtime thermal scaling changes cooperative admission only. It does not change PyTorch intra-op threads after startup, dynamically cap arbitrary native pools, or impose an OS CPU-time quota.
- `cpu_cores` is a core/thread concurrency ceiling, not a percentage CPU-time quota. A busy thread can still use 100% of one allowed core.
- Android/PRoot currently has no verified cgroup CPU quota path. `RLIMIT_CPU` is a cumulative CPU-time termination limit, not a throttle. CPU frequency and thermal policy remain OS-controlled.
- Environment variables are read by supported numerical runtimes at initialization; arbitrary native libraries may ignore them.
- Changing the profile does not mutate an already running process. Restart the resident provider to apply Native/Qwen settings; each Virtual Linux child receives the latest validated profile at launch.

## Verification

- `tests/test_cpu_thread_budget.py`: shared concurrent slot ceiling, validation, safe reconfiguration, and numerical-library environment values.
- Focused regression: 95 tests passed across CPU budget, Duplex inference, problem-solving workers, Virtual Linux runner/provider, external provider context, Native provider status, provider registry, Qwen memory operations and sandbox-profile paths. `compileall`, Ruff, `node --check cli/dc-m.js`, and `git diff --check` passed.
- This change does not launch training, promote checkpoints, or modify the active resource profile.
