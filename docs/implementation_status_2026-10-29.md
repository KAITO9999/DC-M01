# DC-M01 implementation status — 2026-10-29

> **Historical status snapshot (2026-11-21):** The implementation list and verification counts below describe 2026-10-29/30 only. They must not be used as the current feature/status inventory. See `docs/ACTIVE_PATH.md` for current runtime facts and `docs/2026-11-13_master-implementation-plan.md` for current phase gates. Retained as dated evidence/history.

## Implemented

### UI and inference route

- The compute backend and inference route are independent settings.
- Settings menu items 1–3 set CPU/GPU/NPU. Item 4 toggles DC_MEMORY and MODEL_NATIVE explicitly; it does not automatically select a hardware backend. Item 5 toggles the standard/numeric-smoke test prompt.
- DC_MEMORY is enabled by default. For CPU inference, DC_MEMORY uses the DC MemoryWorkspace and cached GRU hidden state. MODEL_NATIVE bypasses the workspace and uses full-prefix generation.
- Backend statuses are shown as readable available/warning/unavailable states. A compute fallback is reported separately and does not rewrite the persistent selection.
- Health output distinguishes execution-path success from answer correctness. It reports inference execution target/count separately from 成功目標回数 / 成功回数（回答完全一致）. This prevents a healthy inference loop from being mistaken for a correct answer.
- Training prints validation example count / exact-success count, with reward, penalties, and elite-pool status.

### Reward-guided training

- Existing bounded reward remains: micro reward 0.1×, exact-correctness reward 1.0×, distance/far-answer penalty up to 0.2, and repeated wrong-answer penalty 0.05 per repeat up to 0.2.
- SFT remains the default and uses cross-entropy gradients.
- A minimal, opt-in REINFORCE phase is available through --rl-steps N. It samples output tokens, applies the answer reward through a moving reward baseline, includes a small entropy term, clips gradient norm, and logs policy/validation metrics. The configured default is 0 steps.
- Do not describe this small REINFORCE experiment as GRPO, PPO, or production RLHF.

### Elite snapshot selection

- Up to five distinct weight snapshots are retained by default under checkpoints/elite/.
- Existing active and best checkpoints are re-evaluated against the current validation split before training.
- A snapshot is admitted only when there is at least one exact validation answer; zero-success models are never labelled successful.
- Ranking order: exact validation matches descending, mean total reward descending, validation loss ascending, earlier epoch.
- State-dict weights are hashed, the manifest is written atomically, and the stored checkpoint hash is verified before promotion.
- An empty manifest is created even if no checkpoint has yet earned a place. The existing active and reward-best checkpoints were re-evaluated against the current 20-record validation split: both scored 0 exact matches and were rejected. The archive at checkpoints/elite/manifest.json is therefore present but intentionally empty; no successful snapshot exists yet.
- With --promote-best, a successful elite wins when available; otherwise the reward-best checkpoint is used as a fallback.

## Verification results

- Node CLI syntax check: PASS.
- Python AST parse: PASS for 28 source/test files.
- Unit suite: 45 tests passed.
- Temporary training integration test: one SFT epoch followed by one REINFORCE step completed; checkpoints and history were written in a temporary directory, not over the active production checkpoint.
- Interactive settings test: item 4 switched DC_MEMORY → MODEL_NATIVE → DC_MEMORY while preserving the CPU compute backend. Temporary config changes were restored.
- Live route checks: both routes executed without exceptions. DC_MEMORY used CPU_GRU_cached_state; MODEL_NATIVE used CPU_GRU_full_prefix.
- Correctness result: both routes still produced "75" for the standard prompt expecting "7". Execution-path PASS is therefore separate from exact-answer FAIL. This shows the runtime route works but the existing tiny GRU has not solved the numeric generalization task.

The one-second route sample intentionally counted repeated inference executions, not correct answers. The runtime also counts exact answer matches separately. Do not interpret execution throughput as answer accuracy or a rigorous benchmark.

## Current observed runtime configuration

- Compute backend: CPU.
- Inference route: DC_MEMORY enabled.
- Model ID: tiny-char-gru.
- Test profile: standard.
- REINFORCE steps: disabled by default.

## Related documentation

- architecture_plan.md — architecture direction and performance baseline.
- reward_learning_research_2026-10-29.md — literature index and recommendations.
- elite_rl_design.md — detailed reward, REINFORCE, and snapshot policies.
- gpu_feasibility_audit_2026-10-29.md — GPU feasibility evidence.


## Adaptive self-model implementation update (2026-10-29)

- Added `src/adaptive_core.py`: bounded persistent self-memory with zlib-compressed archive and restore, importance/reward/workload/age-based retrieval, revision-keyed GRU prefix-state cache, reward latency decay, adaptive expert-routing scores, reasoning mode controller, and `ModelSelfAccess` for model parameter inspection and bounded reversible in-process edits.
- Runtime writes result history to `memory/adaptive_memory.json`. Records include answer, expected value, exact-match flag, reward before/after latency decay, per-answer latency, backend and route. Low-value old entries can be compressed and restored.
- DC_MEMORY CPU inference passes a 32-entry prefix-state cache to `generate_cached`. Cache signatures include model parameter revision; returned states are copied to avoid caller mutation.
- Added `python -m src.runtime_cli memory inspect [KEY]`, `retrieve [TOP_K]`, `write KEY JSON`, `compress KEY`, and `restore KEY` for explicit state operations.
- Historical baseline at this date: 60,000 ms half-life, with zero/negative rewards unchanged. Superseded on 2026-11-15 by the user-specified piecewise-linear, success-only schedule documented in `2026-11-15_tool-help-and-manual-token-candidates.md`. The historical smoke reward was -0.133333 and correctly stayed unchanged.
- The parameter edit API clamps scalar changes (default |delta| <= 1e-4) and supports in-process undo. Runtime does not automatically edit model weights, and edits are not saved into the active checkpoint.
- ApE is currently a score-based router over strategy names, not separate neural experts. Reasoning ON/OFF uses normalized next-token entropy and prior failures, but is only a recorded policy decision; TinyCharGRU has no deliberation executor or autonomous tool-call output yet.
- Latest live CPU + DC_MEMORY smoke: 2,846 inference calls in one second, zero exceptions, one cached prefix state, and persistent memory readback succeeded. This is a throughput-only smoke measurement, not a stable benchmark. Correctness remains unresolved: expected `7`, actual `75`, 0/2,846 exact matches.
- Verification: 55/55 unit tests passed; live runtime smoke and memory retrieval passed; Python AST parse, Node CLI syntax check and mirrored-document comparisons passed.


## Transactional self-improvement update (2026-10-29)

- Added `src/self_improvement.py` with before/candidate/accepted/rollback checkpointing, tensor-level weight-diff summaries, JSON diff records, and append-only attempt history.
- `ModelSelfAccess.apply_evaluated_edit()` wraps bounded parameter edits in evaluation. If the candidate worsens any configured guard metric, or candidate evaluation fails, the candidate is saved first and the prior weights are restored.
- Added explicit group score disparity reporting through `analyze_group_bias()` and metric-direction guards so overall improvement cannot mask subgroup accuracy regressions or loss increases.
- Added persistent, bounded self-tuning settings for context/scratch pruning cadence, active/archive memory capacities, and GRU state-cache capacity; runtime health testing now consumes these settings. CLI: `python -m src.runtime_cli self-tuning show` and `python -m src.runtime_cli self-tuning set KEY INTEGER`.
- Repeat-output penalty behavior was checked: it remains conditional on incorrect answers; correct answers do not receive a diversity penalty.
- Verification: Python compile check passed; full suite 61/61 passed after the metric-guard addition; `python -m src.runtime_cli self-tuning show` returned the validated defaults.
- Boundary: this is a transactional self-edit API, not autonomous self-editing. A caller still needs to supply the edit and a representative evaluator; no gradients are learned by the transaction manager itself.


## Model-directed logical memory reallocation (2026-10-30)

- Added `src/memory_reallocation.py` as a bounded action executor for workspace inspection, logical layout reconfiguration, bounded writes to non-prompt/non-answer slots, and scratch-only clearing.
- Mutating actions require a justification, evidence list, and expected effect. Layout changes verify all stored values and roll back to the prior layout if verification fails. Action provenance and decisions are appended to `memory/reallocation_actions.jsonl`.
- Connected `ContextValuePolicy.select_context()` to the live `DC_MEMORY` health route. When the policy selects previous context, runtime feeds the composed prompt to inference and changes the logical layout to `context_first`. CPU-only paired context/baseline scores update the policy estimate. Only exact-match answers are promoted as reusable context.
- `context_reallocation_enabled=true` by default; `context_exploration_enabled=false` by default. This avoids context injection until measured benefit exceeds cost unless exploration is deliberately enabled.
- Verification: `python -m compileall -q src tests` passed; full unit suite passed 83 tests after the scratch-isolation and justification-gate refinement. Standard one-second CPU + DC_MEMORY smoke completed 1,635 runs without exceptions, but answered `75` for expected `7` (0 exact matches). A separate isolated integration run forced a context-selection decision, confirmed the live route selected one prior context and switched to `context_first`, and completed 1,791 runs without exceptions. In that trial the context answer was `65` versus expected `7`; paired reward comparison marked the context benefit negative (`benefit_level=-0.5`). This is evidence the route is wired, not evidence context improves reasoning.
- Boundary: this is an executable control interface and policy-driven runtime integration, not yet model-autonomous memory control. `TinyCharGRU` does not emit structured action calls; `actor=model` is a caller-supplied audit label, not cryptographic proof of model origin. It also remains logical application-memory rearrangement, not physical RAM/tensor relocation.


## Self-reflection, outcome-first reward, and concept trials (2026-10-30)

- Reworked `src/reward.py`: exact correctness dominates, character similarity is diagnostic with a 0.05 weight, numeric/edit distance can incur up to 0.85 penalty, and repeated wrong answers incur up to 0.20 additional penalty. `75` vs `7` receives the maximum numeric-distance penalty despite containing the target character. Tool recovery is reported separately from the model-action reward, so a correct tool result cannot turn a far wrong model candidate into a positive learning signal.
- Added `src/self_reflection.py`: safe AST-based calculator (no `eval`/`exec`), explicit record moves between `working`/`priority`/`archive` regions with readback checks, persisted wrong-answer counts from the private audit ledger, adaptive reasoning switch, device headroom percentages, and a capped 1.05 efficiency multiplier only for exact verified results.
- Added `src/concept_benchmark.py`: native CPU/GPU, tool-assisted CPU/GPU, memory-reallocated CPU/GPU, and mixed CPU+GPU trials. GPU is initialized and warmed before steady-state timing; initialization is reported separately. The native/reallocated variants use identical model prompts to avoid prompt-length confounding. Inference-only and end-to-end latencies are reported separately.
- Updated `cli/dc-m.js` and `src/runtime_cli.py`: self-reflection switch has `adaptive` and `direct` modes; the CLI exposes `self-reflection status|solve|benchmark`; UI distinguishes compute backend, memory route, and adaptive reflection switch.
- Verified with `python -m compileall -q src tests`, `node --check cli/dc-m.js`, and `python -m unittest discover -s tests -v`: 96 tests passed.
- First actual Vulkan-initialized exploratory run (8 tasks, 1 repeat each): GPU initialization was 195.101 ms and excluded from steady-state measurements. Vulkan GPU detection was `OK` on Adreno 840. Pure native CPU median inference was 3.291 ms with 0/8 exact answers; pure Vulkan median was 167.567 ms with 0/8 exact answers. Tool-assisted modes reached 8/8 calculator-verified results but that does not imply the model learned arithmetic. Logical reallocation readback was 8/8. This first run had unequal prompts between native and reallocated modes and is superseded for memory-overhead conclusions by the corrected identical-prompt benchmark.
- Boundary: memory relocation currently moves application-level records between logical regions; it does not move physical OS RAM pages or PyTorch tensors. The TinyCharGRU still does not autonomously emit tool calls; the controller owns the policy/tool invocation.

### Corrected-prompt benchmark result (2026-10-30, 3 repeats)

- GPU initialization succeeded on Adreno 840 / Vulkan; initialization latency was 198.818 ms and excluded from steady-state inference samples.
- The native and reallocated variants now use the same model prompt. Results across 8 arithmetic expressions × 3 repeats: native CPU median inference 4.898 ms / end-to-end 4.944 ms; native Vulkan GPU 180.443 / 180.568 ms; native CPU + tool 4.122 / 4.712 ms; native GPU + tool 194.508 / 195.677 ms; reallocated CPU + tool 2.688 / 3.228 ms; reallocated GPU + tool 191.950 / 193.052 ms; mixed CPU+GPU reallocation 192.693 / 194.319 ms.
- Direct exact accuracy was 0% for every route, including reallocated routes. Calculator-verified output was 100% for all tool-enabled routes, and memory readback was 100% for all reallocated routes. This indicates the tool is solving the arithmetic; memory relocation by itself has not improved the TinyCharGRU's concept/answer accuracy.
- Peak serialized application working set was 116 bytes within a 65,536-byte budget (0.18%); RAM available was 20.14%; storage free was 7.90%. The configured efficiency multiplier was 1.0499.
- Timing caveat: the corrected benchmark uses identical prompts but executes mode blocks sequentially, so timing differences of a few percent may still reflect warmup/thermal order. Treat accuracy and readback as stronger evidence than small latency differences; a paired round-robin latency run remains a follow-up.


## Sparse in-RAM weight delta implementation (2026-10-30)

- Added `src/weight_delta.py` with `WeightDeltaStore`: sparse changed-index/target-value patches, schema checks, base and target state fingerprints, patch integrity hashing, atomic writes, and transactional refusal before live model mutation if the base or patch is invalid.
- Integrated delta persistence into `SelfImprovementManager.run_candidate()`. Each candidate now produces `weight_deltas/<attempt-id>.pt` alongside existing snapshots and JSON audit history. Full snapshots remain for rollback; the sparse patch is an additional replay mechanism.
- Added `ModelSelfAccess.apply_saved_weight_delta()` to apply a saved patch to live model tensors only when the exact base fingerprint matches; it clears the GRU state cache after application to prevent stale hidden states from being reused.
- Tests cover exact weight reconstruction, wrong-base refusal without mutation, corrupted-patch rejection, and replay of an accepted candidate from its original baseline.
- Boundary: this changes the live PyTorch model state held in application RAM. It does not yet synchronize that state to the separate native Vulkan weight buffer or unify CPU/GPU/NPU dispatch, and it does not prove autonomous learning. Full snapshots are intentionally retained for rollback.


## Canonical weight source, state response, measured route policy (2026-10-30)

- Added `src/canonical_weights.py`: one per-process canonical CPU-RAM model object, revision/fingerprint tracking, cloned backend snapshots, state-schema inspection, and delta application with cache invalidation listeners. The canonical state is not OS-level shared memory and not a physically shared CPU/GPU address space.
- Updated `src/vulkan_gru_backend.py`: serialize the live canonical model into the native Vulkan weights file, record canonical revision/fingerprint and SHA-256 in a manifest, refresh the derived file on fingerprint mismatch, and reject/rebuild a corrupted derived file. Runtime health and route benchmarking now pass the canonical store to Vulkan inference.
- Added `src/capability_routing.py`: CPU/GPU/NPU executor registry, model/task/workload-specific route profiles, warmup + interleaved same-prompt benchmarking, JSON/JSONL persistence, and speed rewards only for output-equivalent, successful samples. Execution failures reduce reliability reward; mismatched outputs exclude that route; routes with no CPU reference remain unverified. NPU is expressly unavailable until a real executor is integrated.
- Added `native/dc_m01_core` and `src/rust_core.py`: optional Rust FFI for bounded snapshot count validation, speed reward, and selection among eligible measured routes. Python fallback is kept for environments where the Rust library is not built. The neural model, tensor state, and platform adapters are not yet ported to Rust.
- Added `src/state_observation.py`: read-only state-response service and independent 12–120 item snapshot-acquisition interface. Snapshot memory budgets are enforced, state response does not initiate acquisition, and video/GIF/image detection remains disconnected.
- Added `src/agent_actions.py` and CLI commands for a restricted set of model-facing controls: state inspect, capability inspect, snapshot count update, and route choice. Each action is allow-listed and audited; arbitrary shell, code execution, arbitrary files, and free-form model-weight edits are not exposed. CLI callers currently invoke this surface explicitly; TinyCharGRU does not generate the actions.
- New Node CLI commands: `state-response`, `route status|benchmark|choose|auto`, and `agent-action`. Route scores and action decisions persist under private `memory/` paths; the route benchmark report is written under `build/`.
- Verification coverage: unit tests cover canonical snapshot revision tracking, Vulkan derived-file synchronization and corruption repair, snapshot count/byte budgets, route reward/parity gates, profile separation, action allow-list validation, and patch rollback/replay. NPU hardware execution and cross-process shared-memory operation remain out of scope.

### Live measurement and final verification (2026-10-30)

- Runtime Vulkan compute check passed on Adreno 840. Warmup + interleaved route benchmark (3 prompts × 2 repeats; 6 measured samples each) measured CPU median latency at 1.1207 ms and Vulkan GPU at 160.7420 ms. Both routes returned identical outputs for all measured prompts. Speed rewards were CPU 1.0 and GPU 0.006972; route selection chose CPU. This measures the current tiny-GRU task end-to-end, including launching the Vulkan executable; it is not generalized to video/image tasks.
- `health AUTO 1` selected CPU from the persisted, model/workload-specific rewards and completed 1,931 inference executions in 1 second with no execution exceptions. Expected answer was `7`, final answer was `72`, and exact-match remained 0. Thus the routing and execution paths work, but model quality has not improved.
- Final verification: `python -m compileall -q src tests` passed; `node --check cli/dc-m.js` passed; full Python unit suite: 119 tests, 118 passed, 1 skipped because CUDA is unavailable; `cargo test` passed 3/3 Rust tests; `cargo build --release` succeeded. Live Node CLI smoke tests for `state-response` and `agent-action state.inspect` returned valid responses.


## Spatial memory computation prototype (2026-10-30)

- Added `src/memory_compute.py` for the mixed architecture: direct memory operations (B) over a spatial/relational memory representation (A).
- Implemented trusted typed regions, coordinate placement, orthogonal-neighbor lookup, semantic relation links, a strict operation allow-list, scalar value validation, instruction/cell limits, read-only regions, output registers, and explicit refusal.
- Program execution uses a detached working copy and commits only after successful completion. Invalid programs raise and leave persisted in-memory state unchanged; explicit refusal returns a refusal status without committing changes.
- Added `tests/test_memory_compute.py` covering copy/output, adjacency, relation traversal, comparison, allow-list enforcement, rollback, read-only inputs, refusal rollback, allocation constraints, budgets, and unresolved references.
- Boundary: the module is not yet connected to TinyCharGRU-generated actions or the live runtime. It does not move physical RAM pages and is not hardware CiM; its interpreter runs as ordinary host software. Unit tests must pass before describing the prototype as verified.


## Japanese result surface, task gate, and benchmark (2026-10-30)

- Added `src/memory_compute_runtime.py`: concise Japanese status/result/refusal/benchmark formatting, JSONL diagnostics, task sandbox initialization, and direct-Python-vs-memory-interpreter microbenchmark.
- Added `src/memory_compute_agent.py`: constrained adapter contract for structured proposals. Supports `copy`, `follow`, `neighbor`, and `compare`; unknown intents, invalid JSON, extra fields, and unsupported preconditions return refusal without executing arbitrary code.
- Added CLI subcommands `memory-compute status|run|solve|benchmark` and Japanese-facing benchmark summaries. Detailed records remain in `logs/runtime_events.jsonl`, CLI raw stdout/stderr in `logs/cli_diagnostics.jsonl`, and reports in `build/`.
- Measured on current Termux session: memory-operation microbenchmark, 50 repeats × 4 cases × 2 modes = 400 samples; both reference and memory interpreter reached 100% exact correctness. Observed median latency: direct Python reference 0.0004 ms; memory interpreter 0.0947 ms. This is expected interpreter/sandbox overhead, not an acceleration result; it is not a physical CiM or neural-inference benchmark.
- Existing tiny-GRU backend benchmark (20 repeats) measured CPU median 1.203 ms, cached-state CPU 0.916 ms (1.313×), and Vulkan 165.924 ms; GPU output matched CPU. This confirms CPU is the appropriate route for this tiny workload.
- Existing arithmetic/reflection benchmark (2 repeats across 8 tasks per mode) showed 0.0% direct exact accuracy for the tested TinyCharGRU modes. Tool-verified output may still be correct after calculator intervention, but that does not demonstrate learned arithmetic ability.
- Tests added for Japanese result trimming, full diagnostic retention, refusal policy, supported task compilation, and microbenchmark correctness. Final full-suite status is recorded after the last verification run.
- Explicit limitation: TinyCharGRU-generated structured memory proposals and learned refusal are not yet integrated. The capability gate is deterministic host-side enforcement, not a trained model behavior.


## Persistent start runtime (2026-10-30)

- npx DC-M start now enters a foreground input/response loop instead of training a numeric task, printing one health-test answer, and exiting. The checkpoint is loaded once for the process; exit is :quit, exit, quit, EOF, or Ctrl+C.
- Initial/offline training is explicit via npx DC-M train [--epochs=N]. The `start --train` option was removed; startup no longer performs a hidden inference warm-up/health prompt. Online learning occurs in the persistent loop through explicit feedback and user corrections.
- src/agent_runtime.py routes prompt/context/answer through MemoryWorkspace in DC_MEMORY mode and records layout transitions through MemoryReallocationController. The current conversation context is process-local and limited to recent turns.
- Important boundary: this is not yet memory-emergent reasoning. Logical reallocation changes the application workspace layout and the selected prompt context; GRU computation still runs on CPU or the Vulkan executor. NPU remains unavailable.
- Earlier verification before online-learning changes: full suite passed (154 tests, 1 CUDA-dependent skip), CLI syntax and Python compilation passed, and the persistent console smoke test succeeded. Online-learning changes require a new full verification pass before being considered complete.

- Online-learning limitation: corrections are restricted to characters in the active tokenizer vocabulary; this is a small-model scaffold, not broad continual learning. Feedback labels are logged, but weights are only updated from an explicit target correction.
