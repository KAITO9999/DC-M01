# Architecture Plan

> **Historical / superseded (2026-11-21):** This document records the 2026-10-29 architecture and numeric-model baseline. It is retained for historical measurements and the original typed-task-state proposal, not as the current architecture or execution plan. Current design authority: `docs/core_design_philosophy.md`; current phase order and completion gates: `docs/2026-11-13_master-implementation-plan.md`; current runtime facts: `docs/ACTIVE_PATH.md`. Older checkpoint sizes, metrics, reward rules and phase suggestions below must not be treated as current values without re-verification.

**最上位の設計思想:** [core_design_philosophy.md](core_design_philosophy.md) を設計判断の正本とする。報酬管理の実装仕様は [2026-10-31_reward_control.md](2026-10-31_reward_control.md) を参照する。本書は言語非依存のtask/state設計、実装段階、次の検証項目、履歴を扱い、長期構想と現状実装を混同しない。

## Goal

Keep CLI presentation language separate from model learning. Internal runtime represents tasks, typed values, memory slots, and operations in a language-independent form; natural language is an input adapter and output renderer, not the internal state format.

## Current verified baseline before anti-stagnation changes (2026-10-29)

- Model: character-level TinyCharGRU, embedding dimension 32, hidden dimension 64, 21,338 parameters in the current numeric-only checkpoint.
- Vocabulary: 26 entries including special tokens.
- Generation: autoregressive next-character logits followed by greedy argmax; deterministic for fixed checkpoint/input.
- Training: 80 numeric-response examples; validation uses 20 unseen numbers.
- Latest numeric-only retraining: best validation-loss checkpoint at epoch 4; held-out exact match 0/20, repeatedly predicting 55. This does not demonstrate number-copy generalization.
- CPU full-prefix inference median 1.442 ms; cached GRU hidden-state inference 0.527 ms (2.736x); Vulkan median 163.546 ms. CPU/Vulkan outputs matched.
- Logical workspace timings: default 1.286 ms, task_packed 0.858 ms (1.499x observed), but these reorder logical slots only; they do not move OS RAM pages or PyTorch tensors.
- Exact-answer ResponseMemory and improvised Japanese SFT records were removed. CLI supports --lang=ja and --lang=en; this is presentation localization only.

## Reward design (2026-10-29)

R = 0.1 × micro_reward + 1.0 × correct_reward − far_error_penalty − repeat_penalty

- micro_reward: normalized character similarity in [0, 1], weighted at 0.1.
- correct_reward: 1 only for exact normalized answer, otherwise 0; weighted at 1.0.
- far_error_penalty: numeric answers use relative absolute error; penalty begins above 50% relative error and is capped at 0.2. Nonnumeric answers use normalized string distance.
- repeat_penalty: consecutive identical wrong outputs in a validation pass add 0.05 each, capped at 0.2. Correct answers receive no error penalties.
- Exact answers receive up to 1.1; wrong answers cannot earn the exact-answer reward and may receive negative total reward if far/repeated.
- The reward is used for validation metrics and best-checkpoint selection, not a policy-gradient/RL update. It does not directly alter training gradients; do not describe this as reinforcement learning.
- Repetition count currently measures consecutive repeated wrong outputs in validation order. It is an anti-stagnation diagnostic, not persistent learned memory.

## Recommended architecture direction

1. **Typed task state first.** Define a small language-neutral structure such as task=copy_integer, arg0={type:int, value:7}, result_type=int. Do not encode the state as an English or Japanese sentence.
2. **Memory as mutable working state, not an answer dictionary.** Store typed values and state transitions in named slots. The model/controller should choose operations or slot references; it should not retrieve a prewritten answer for a matching prompt.
3. **Learn operation selection separately from value transport.** A copy/pointer operation or explicit typed-value path is needed to generalize to unseen integers. A character GRU that must regenerate each digit is currently failing this task.
4. **Add language adapters later.** English/Japanese input parsers map into the same task-state schema. The renderer converts the resulting typed output to the selected UI/output language.
5. **Benchmark real memory effects.** Separate logical slot-order changes, data structure/cache locality, tensor/state reuse, and physical allocation/placement. Keep measurements and conclusions distinct.

## Dataset candidates researched (not imported)

- yasutoshi-lab/ranunculus-sft: 36,072 records, about 173 MB, Apache-2.0, Japanese and English. Contains human-source conversations plus model-generated reasoning on about half the final turns. Its card warns that reasoning quality is not verified and Japanese prompts derive from translated OASST2. Potential compact bilingual SFT candidate only after replacing the current model/tokenizer; not needed for UI localization.
- llm-jp/oasst2-33k-en and llm-jp/oasst2-33k-ja: 32,702 records each; about 62 MB and 73.8 MB; Apache-2.0. Japanese side is translated using DeepL.
- OysterCoreAI/SFT-General-Japanese-60K: 60,000 Japanese records, Apache-2.0, community-maintained derivative.
- tokyotech-llm/Swallow-Nemotron-Post-Training-Dataset-v1: English/Japanese reasoning SFT, CC-BY-4.0, 2.4M+ rows and reported 1.9 TB repository size; too large for current Termux workflow.

## Language-order finding

There is no universal evidence that English-first inherently creates better general behavior. Research indicates cross-lingual transfer depends on the base model, task mix, and training budget. For DC-M01, the first internal “language” should be a compact typed task protocol, not English or Japanese.

## Next implementation step

Prototype the typed task-state path for numeric response:
- parse a numeric prompt into task_id, typed integer input, and expected output type;
- keep the value in a mutable memory slot;
- train/evaluate a small controller to select an operation or slot reference;
- render the resulting integer in the UI/output layer;
- test on unseen values and varied English/Japanese phrasings, with no exact-prompt answer lookup.

Acceptance criterion: held-out integer exact match must improve over the current 0/20 baseline, and the same internal state must work with both output locales without retraining the core controller.

## Research index

See reward_learning_research_2026-10-29.md for papers on reward shaping, reward hacking, RLHF/RLVR, DPO, algorithmic generalization, and pointer networks.


## Implementation update: explicit inference route and elite selection (2026-10-29)

- Compute backend selection (CPU/GPU/NPU) is now independent from the inference route. Legacy DC_CPU/DC_GPU/DC_NPU settings are read as a compute target; the memory route remains controlled by memory_first. Missing settings default to CPU with DC memory routing enabled.
- Settings menu item 4 explicitly toggles DC_MEMORY and MODEL_NATIVE; it does not choose CPU/GPU/NPU from detection. The route is ON by default. Item 5 toggles the test prompt profile.
- DC_MEMORY stores prompt/context/answer in MemoryWorkspace and uses incremental GRU hidden-state generation on CPU. MODEL_NATIVE bypasses the workspace and uses full-prefix CPU generation. This is application-level routing; no physical RAM movement is claimed.
- UI output names every backend status, reports inference execution success, and separately reports exact-answer correctness. Training logs display validation example count / exact-success count.
- The elite snapshot pool retains up to five weight-hash-distinct checkpoints with at least one exact validation answer. Selection order is exact validation successes, total reward, validation loss, then earlier epoch. Existing checkpoints are re-evaluated before they are admitted. The pool manifest is checkpoints/elite/manifest.json. The initial audit re-evaluated both current checkpoints and found 0/20 exact matches for each, so both were rejected and the manifest is currently empty.
- An optional REINFORCE update is available through --rl-steps N. It samples token sequences, computes the bounded answer reward, updates sampled-token log probabilities with a moving reward baseline, includes a small entropy term, and clips gradients. SFT remains the default; rl_steps=0 unless explicitly enabled. This is a small experimental REINFORCE baseline, not GRPO/PPO/RLHF.
- If no model has an exact validation success, the elite pool stays empty. The system must not label a high-scoring but entirely incorrect model as a successful individual.
- Detailed behavior and commands: see elite_rl_design.md.


## Adaptive self-model / ApE prototype (2026-10-29)

### Implemented software-level body access

- `src/adaptive_core.py` adds `ModelSelfAccess`: a tool-facing API to inspect model parameter names, shapes, dtypes, devices, norms and revision counters; inspect/read/write its memory; retrieve ranked past results; request a reasoning-mode decision; and route/score expert adapters.
- Parameter edits are deliberately constrained: a scalar edit is clamped to a default maximum absolute delta of 1e-4, and an in-process undo snapshot is available. These edits are not automatically applied by runtime and are not written back to the active checkpoint.
- This is a callable API, not autonomous agency. TinyCharGRU does not currently emit tool calls or independently invoke these methods. A future action-token/tool-call decoder must connect model-generated actions to this API before claiming model-directed self-editing.

### Persistent self-memory and compression

- `AdaptiveMemory` stores JSON-compatible records with key/value, timestamp, work units, importance, reward, access count and last-access time. The active set is bounded (runtime: 64); overflow moves low-value records into a compressed archive (runtime: 256) using zlib. Archived records can be restored.
- Retrieval score uses importance (0.45), positive reward (0.35), workload (0.15), and age (0.05). Age is a small positive contribution rather than an automatic deletion rule, so an old high-value result can remain retrievable.
- Runtime persists records at `memory/adaptive_memory.json`. Inspect/retrieve examples:
  ```bash
  python -m src.runtime_cli memory inspect
  python -m src.runtime_cli memory inspect runtime:consecutive_failures
  python -m src.runtime_cli memory retrieve 5
  python -m src.runtime_cli memory write scratch:example '{"note":"test"}'
  python -m src.runtime_cli memory compress scratch:example
  python -m src.runtime_cli memory restore scratch:example
  ```
- Stored records are software state; they do not themselves move OS physical RAM pages or relocate PyTorch allocations.

### Adaptive GRU state cache (KV-cache precursor)

- `TinyCharGRU.generate_cached(..., state_cache=...)` can reuse the prompt-prefix hidden state and output logits across repeated requests.
- Cache keys include a hash of prompt/tokenizer vocabulary and a revision signature for model parameters. A weight update changes the revision and prevents reuse of stale prefix state.
- Runtime uses a bounded 32-entry cache during one health-test process. The cache is an actual tensor-state reuse path, but it is **not a Transformer key/value cache**; TinyCharGRU has a GRU hidden state, and the current cache does not persist across process restarts.
- Output equivalence against uncached generation and revision invalidation are unit-tested.

### Reward time decay

- After each health-test session, the final answer's bounded reward is decayed against that answer's own inference latency (not the entire benchmark loop duration).
- Historical prototype used a 60-second half-life. The active runtime schedule was superseded on 2026-11-15 by the user-specified piecewise-linear, success-only multiplier (10s/30s/1m/10m/20m/40m/60m anchors); see `2026-11-15_tool-help-and-manual-token-candidates.md`.
- Reward values at or below zero remain unchanged. This prevents a zero/negative reward from being artificially reduced further. The current smoke prompt still produces `75` for expected `7`, giving -0.133333, so the observed negative reward correctly remains unchanged.
- This is reward bookkeeping. With `rl_steps=0`, it does not directly update model weights.

### ApE / adaptive reasoning boundaries

- `AdaptiveExpertRouter` keeps bounded reward-updated scores per context and routes among named strategy adapters. This is an ApE-like routing prototype, **not a neural MoE**: the named experts are not yet separate trained expert networks, and the router scores are not yet persisted across sessions.
- `AdaptiveReasoningController` can decide whether to allocate an extra-token budget from uncertainty, recent failures and available budget. It is a policy/API prototype only. TinyCharGRU has no trained deliberation/action tokens or separate reasoning executor, so the current runtime cannot truthfully claim that a model-selected ON/OFF decision triggers genuine internal reasoning. Connecting a model-generated action to the controller and implementing an actual deliberation path remain open work.
- The prototype does not relocate physical memory. Performance gains currently come from reusing GRU prefix state; on the S26+ smoke test, repeated cached inference remained executable and the one-second loop counted 2,846 runs, but this count is throughput-only and the answer was still incorrect. Do not interpret it as an accuracy or stable end-to-end benchmark.

### Verification update

- Full unit suite: 55 tests passed.
- Runtime smoke test: CPU + DC_MEMORY route completed with zero exceptions; prefix-state cache had one entry; persistent self-memory was written and retrieved; Node CLI syntax check passed.
- Correctness remains unresolved: expected `7`, actual `75`, exact-match failures 0/2,846 in the one-second health loop.


### Transactional self-improvement and bias monitoring (2026-10-29)

- `src/self_improvement.py` provides `SelfImprovementManager.run_candidate()`: it evaluates the current baseline, snapshots pre-edit weights, applies a caller-supplied edit, evaluates the candidate, stores candidate weights and a tensor-level delta, then accepts the candidate or restores the pre-edit weights on regression/evaluation failure.
- Each attempt records `before`, `candidate`, and either `accepted` or `rollback` snapshots, a JSON diff under `diffs/`, and an append-only `history.jsonl`. Candidate weights are persisted before rollback so rejected changes remain inspectable.
- `metric_directions` supports guard metrics (e.g. subgroup accuracy higher-is-better, loss lower-is-better). A primary-metric gain cannot hide a regression in any shared guard metric. Evaluators must supply representative validation data and explicit directions for non-primary metrics.
- `analyze_group_bias()` reports score disparities across explicitly supplied groups. It flags measured differences only; it does not claim causal bias or autonomously discover protected groups.
- `SelfTuningConfig` persists validated runtime controls in `configs/self_tuning.json`. The health-test route currently consumes context/scratch pruning cadence, active/archive memory capacities and GRU state-cache capacity. These are software-level settings, not physical memory controls.
- `ModelSelfAccess.apply_evaluated_edit()` connects bounded scalar parameter edits to the transaction manager. This remains a callable API: TinyCharGRU does not autonomously choose edits or invoke tools.
- The repeat-output penalty in `src/reward.py` is applied only when the answer is incorrect; correct repeated answers are not penalized for lack of diversity.

## Spatial memory computation: B operating on A (2026-10-30)

- Added `src/memory_compute.py`, an independent prototype where trusted region definitions establish the memory layout and the model/controller can propose bounded operations over cells and relations.
- A: cell coordinates give meaning to orthogonal adjacency; explicit whitelisted links encode semantic relations. B: the declarative operation set reads/writes cells, allocates within registered regions, follows references, resolves neighbors, copies values, compares registers, emits values, or refuses.
- The host defines region roles, cell-kind allow-lists, read-only boundaries, relation/operation allow-lists, and instruction/cell budgets. No arbitrary Python, arbitrary process addresses, or unregistered operations are exposed.
- Execution is transactional: malformed or disallowed operations raise without committing any mutations; explicit refusal discards pending mutations and returns `status=refused`.
- This is a software-level semantic prototype, not physical Compute-in-Memory and not proof that memory placement alone performs arithmetic. The interpreter currently runs on the host CPU; model-generated program decoding and live runtime integration remain unimplemented.
- Verification target: compare direct text generation with memory-program execution on held-out copy/reference/layout tasks, measuring exact correctness, operation count, latency, and memory overhead separately.

## User-facing execution layer and capability gate (2026-10-30)

- Added `src/memory_compute_runtime.py` for Japanese user-facing result formatting, JSONL diagnostic retention, task sandbox setup, and a microbenchmark comparing the declarative memory interpreter with direct Python reference operations.
- Added `src/memory_compute_agent.py` as a deterministic capability gate. It accepts a small structured task proposal, compiles only four registered intents (`copy`, `follow`, `neighbor`, `compare`) into allow-listed memory instructions, and refuses unknown tasks, malformed JSON, extra fields, or unmet preconditions. It never evaluates arbitrary code.
- Added CLI commands: `memory-compute status`, `memory-compute run JSON_PROGRAM`, `memory-compute solve JSON_TASK`, and `memory-compute benchmark [REPEATS]`.
- User output is concise Japanese; detailed traces and snapshots are written to `logs/runtime_events.jsonl`, CLI benchmark raw output/stderr to `logs/cli_diagnostics.jsonl`, and structured benchmark reports to `build/`.
- This gate is not the TinyCharGRU's learned policy. Model-generated structured action decoding and confidence-calibrated refusal are not yet integrated. Unsupported operations are reliably refused by the host gate; we cannot yet claim the model itself learned when to refuse.


## Persistent agent-loop boundary (2026-10-30)

start is the resident foreground runtime entry point; training and inference health checks are separate operations. The loop keeps the model loaded, receives prompts, routes the prompt/context through the memory workspace, and emits responses until explicitly stopped. This provides a stable host process for later model-selected pattern-state actions. It does not establish that memory layout changes themselves generate thoughts: current TinyCharGRU math remains CPU/Vulkan executed, model-emitted memory actions are not connected, and NPU execution is unavailable. The future architecture must replace this scaffolding with a typed pattern-state interpreter and verified route selection without conflating logical slot movement with physical memory or neural computation.


## Continuous learning semantics (2026-10-30)

The resident `start` loop must not be a train-then-start workflow. Initial SFT remains an explicit maintenance operation. During runtime, explicit feedback is appended to the private feedback ledger, while a user-provided correction can trigger a bounded online supervised update and atomically persist the active checkpoint. Unverified model outputs are never treated as ground truth. The current online update is limited to the fixed tokenizer vocabulary and a single conservative gradient step; robust continual learning still requires replay/holdout checks, forgetting controls, tokenizer expansion, and route/memory policy feedback integration.

## Terminal goal alignment (2026-11-10)

Memory-first is motivated by hardware independence and by the research hypothesis that a structured internal work-world can form reusable functional units (“effective neurons”) through placement, reference and operation. This is a hypothesis, not a claim of biological or learned-neuron equivalence. Checklist state is intended to become part of the model-facing protocol/internal mechanism and may bind to limited verified commands; host sandbox and capability gates remain mandatory. Resource feedback must distinguish elapsed/execution time, reserved/dedicated capacity, actual use, transfers, idle work and outcome quality. See [canonical terminal goals](TERMINAL_GOALS_memory-world-checklist-hyai.md) for research references, license constraints, acceptance rules and HyAI design synchronization.
