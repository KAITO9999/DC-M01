# DC-M01 Agent Training Plan — 2026-10-30

> **Historical / superseded (2026-11-21):** This is a 2026-10-30 planning snapshot. Its runtime status, metrics and next-step ordering are not current. Current architecture authority: `docs/core_design_philosophy.md`; current project order: `docs/2026-11-13_master-implementation-plan.md`; current runtime state: `docs/ACTIVE_PATH.md`. Retained for the original bounded-agent and host-interpreter design notes.

## Current verified state

- `start` completes training/backend initialization without automatically invoking the inference health test. Use `npx DC-M health [CPU|GPU|NPU|AUTO] [1..10]` separately.
- `src/state_observation.py` retains a read-only state response and an independent bounded 12–120 item snapshot acquisition route.
- `src/media_observation.py` provides bounded PNG/JPEG/GIF metadata intake, GIF frame counting and evenly spaced frame-index planning. Video metadata is optional via ffprobe/ffmpeg. Pixel export, actual vision inference, and state-response integration are not implemented.
- Route selection is currently a deterministic runtime policy over measured, output-parity-verified CPU/GPU evidence. TinyCharGRU does not yet emit route actions. NPU is unavailable until an executor and parity test exist.
- Current `MemoryWorkspace` layout changes reorder logical slots while preserving values. They do not rewrite model activations, relocate OS RAM pages, or directly switch hardware execution graphs.
- Full test suite: 151 tests passed, 1 CUDA-dependent test skipped. Node syntax and Python compile checks passed.

## Target architecture

The model should choose a bounded typed pattern/layout state. A host interpreter translates that state into allow-listed memory operations and an execution plan. Do not expose arbitrary memory addresses or arbitrary code. Keep the model's proposal, the host capability gate, execution, verification, and reward accounting as separate stages.

## Recommended learning environment

Start with a local synthetic Gymnasium environment, not a browser/desktop benchmark. Each episode contains task family, input/output shape, capability manifest, available executors, measured latency, transfer/setup cost, memory budget, and correctness constraints. The action space is a small discrete set such as CPU, GPU, NPU, memory operation, or refuse. The environment executes deterministic tasks and rewards correctness first, then low end-to-end latency and resource use. Wrong outputs must not receive a positive speed reward.

Use a contextual-bandit baseline first because choosing a compute route is initially a one-step decision. Keep the existing `BackendRewardRouter` as a teacher/baseline. Add Stable-Baselines3 PPO only if tests demonstrate that multi-step stateful planning is needed. Split train/validation/test by unseen workload profiles to prevent memorizing benchmark entries.

## Acceptance metrics

- Exact output correctness and refusal precision/recall.
- Route-choice regret versus the fastest eligible correct executor.
- p50/p95 end-to-end latency including setup and transfer costs.
- Peak and budgeted memory usage.
- Generalization to unseen task shapes and model revisions.
- No route receives a positive reward unless output parity/correctness is verified.

## Next steps

1. Define a capability manifest for operation types, preconditions, output types, memory budgets and executor availability.
2. Add a task-family benchmark matrix and train/validation/test profile split.
3. Add pixel decoding/frame materialization to the separate media adapter after Pillow/ffmpeg availability is resolved; keep `state-response` read-only.
4. Build the synthetic route-selection environment and evaluate a contextual bandit against the current deterministic router.
5. Train the model to emit schema-constrained pattern/action proposals; validate/refuse at the host gate before execution.
6. Add a real NPU backend only after runtime/API availability, parity and latency have been verified.
