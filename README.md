# DC-M — DC-M01 project

**正式名称:** DC-M。`DC-M01`はプロジェクト／リポジトリ識別子。`TinyCharGRU`は現行の小型GRU実装・checkpoint系列の開発名称であり、DC-M本体の正式名称ではない。名称の語源展開は未確定のため、ここでは補完しない。


### SmolLM2 memory-bridge experiment

Run the installed SmolLM2-360M GGUF through DC-M01's logical memory selection, observed-state composition, answer commit, and persisted turn-history path (CPU only):

```sh
python -m src.runtime_cli smol-memory "What do you observe about the current runtime?"
```

Optional host-observed JSON state can be supplied with `--state '{"runtime":{"backend":"cpu"}}'`. This is an experimental entry and does not switch the default resident TinyCharGRU model. It does not claim direct access to llama.cpp's internal KV cache or physical memory relocation.

## Entry points

- **Primary user-facing entry:** `npx DC-M <command>` (see [Active Path](docs/ACTIVE_PATH.md)).
- **Foundation architecture:** native AI, external AI, and shared memory/compute/learning/execution foundations are separated in [Foundation Architecture](docs/FOUNDATION_ARCHITECTURE.md).
- **Developer/compatibility entry:** `python -m src.runtime_cli <command>` for low-level inspection and internal controls.
- **Training entry:** `npx DC-M train ...`; direct `python src/train_sft.py` is a developer compatibility route.

The primary entry is the supported user workflow; the Python module entry remains available for development and compatibility.


## Purpose

Validate a minimal supervised fine-tuning (SFT) pipeline on Termux while developing persistent, memory-centered AI state.

**最上位の設計方針:** [docs/core_design_philosophy.md](docs/core_design_philosophy.md) — メモリ内の作業世界、メモリ主導命令、CPU/GPU/NPU、スナップショット、資源制御、報酬保険、将来のLLM学習までを定義する。機能追加時は現状実装と長期目標を区別する。

**報酬管理:** [docs/elite_rl_design.md](docs/elite_rl_design.md) と [docs/2026-10-31_reward_control.md](docs/2026-10-31_reward_control.md)。曲線平滑化・EMA基準・報酬準備金・保守的更新・非負進捗報酬を分離して扱う。

**証拠確率・学習サンプル重み:** [docs/2026-11-06_evidence_weighting.md](docs/2026-11-06_evidence_weighting.md)。検証履歴からのBeta事後推定、相関した証拠の重複抑制、SFT/オンライン更新の軽量重み付けを実装（既定OFF）。二階微分のメタ重み推定は任意。小規模A/Bでは学習速度の向上は未確認（全646テスト成功）。

## Scope of this baseline

- Character-level GRU model implemented in PyTorch.
- Completion-only next-token loss: prompt tokens are context; completion and EOS tokens contribute to the training loss.
- JSONL datasets with `prompt` and `completion` string fields plus optional provenance/task metadata; metadata is preserved and included in the dataset fingerprint. Optional `progress_potential` requires an explicit `progress_key`; both are metadata only and cannot issue reward. Row-level progress reward requires separate evaluator-supplied `verified_signals` (not connected in the default training path).
- Atomic model checkpoint replacement and JSONL training logs.
- JSON-backed persistent memory snapshots with path validation.

The current `TinyCharGRU` checkpoint is a development baseline inside the DC-M project, not the final DC-M architecture. This is a pipeline smoke test, not a capable conversational model and not evidence that memory can compute without an execution engine.

## Run

```bash
python -m unittest discover -s tests -v
python src/train_sft.py
python src/train_sft.py --epochs 10 --rl-steps 2 --promote-best
python src/evaluate.py
```

Checkpoint: `checkpoints/dc_m01_tiny.pt`

Training history: `logs/train_history.jsonl` (append-only; each run has a `run_id`)

## Dataset caveat

The current learning target is a controlled numeric-response task: 80 training prompts and 20 validation prompts, where the model must emit the requested number. No ad-hoc English/Japanese post-training dataset is included. The CLI presentation language is independent of model training and can be selected with --lang=ja or --lang=en. The current character-level model is only a small experimental baseline, not a general-purpose language model.

## Fast feedback loop (1-100)

Regenerate numeric-string examples and run a short training pass followed by 100 guarded inference attempts:

```bash
python src/numeric_data.py
python src/rapid_loop.py --epochs 10 --batch-size 16
```

- `data/train.jsonl`: values 1-80 (training only).
- `data/valid.jsonl`: values 81-100 (validation only).
- `data/all_1_100.jsonl`: all 100 prompts for the rapid answer sweep.
- `logs/rapid_answers.jsonl`: every answer and exact-match status.
- `logs/rapid_errors.jsonl`: caught exceptions and wrong answers, for review.

The loop records failures; it does not automatically repair the model from its own wrong answers. `--skip-train` runs the answer sweep against the existing latest checkpoint. This is a fast smoke-test harness, not an autonomous self-improving AI.

## Memory behavior boundary

The original model architecture and dimensions are fixed by configuration. PyTorch/OS allocate runtime tensors as needed, but the current logical layouts do not physically relocate OS RAM pages or model tensors. MemoryWorkspace owns prompt/context/answer state; the selected compute backend performs model inference. TinyCharGRU.generate_cached() retains the GRU hidden state between tokens, avoiding repeated prefix computation. Exact-answer lookup was removed because it bypassed the model instead of testing the intended memory/state architecture.

## Self-reconfigurable memory-layout experiment

```bash
python -m unittest discover -s tests -v
python src/self_memory_test.py --cases 1000 --max-workers 4
```

`src/self_memory.py` provides explicit logical-slot layouts (`default`, `answer_first`, `context_first`, `task_packed`). The smoke test changes layout and checks that prompt/answer values survive a slot lookup. Scratch values are cleared after each case; the reset policy is persisted as a candidate for later removal.

A layout candidate is displayed only after 10 consecutive exact numeric answers from the actual checkpoint. A candidate is logged but not automatically applied. The model's current learned prediction is evaluated; no oracle correction is fed into it. Current layouts reorder logical workspace slots only; they do not relocate OS RAM pages or PyTorch tensors.

## Memory-first CPU / Vulkan inference

The runtime separates the selected compute backend from the inference route:

- CPU/GPU/NPU is the explicit compute-backend setting. A one-run fallback may occur if the selected backend is not ready, but it does not rewrite the saved choice.
- The DC_MEMORY route uses MemoryWorkspace for prompt, context and answer state; MODEL_NATIVE bypasses the workspace.
- CPU performs tokenization, settings, fallback and result decoding; it is also the trusted reference executor for memory arithmetic.
- Vulkan GPU computes the TinyCharGRU GRU cell and output projection in a native Vulkan compute shader.
- The separate memory-operation executor supports CPU or OpenCL. `memory_executor` accepts `AUTO`, `CPU`, or `OPENCL`; AUTO selects OpenCL only after a real OpenCL device is enumerated, otherwise it falls back to CPU. OpenCL results are checked against CPU reference values and a failing/mismatching OpenCL path permanently falls back for that runtime.
- OpenCL compute availability is reported independently as `OpenCL_Compute`. `OpenCL_NPU` is not marked available merely because a generic OpenCL platform exists; DC-M01 has no separately integrated NPU executor yet.

### Memory-graph reasoning and OpenCL arithmetic

`src/memory_reasoning.py` now owns each DC_MEMORY turn as a typed graph: prompt, candidate contexts, importance/overlap values, intermediate scores, selected-context links, an assembled-prompt cell, and committed answer. The trusted planner submits bounded declarative programs to `MemoryComputeSpace`; `calculate` and `calculate_batch` delegate numeric primitives to the selected executor while the memory graph remains the source of truth. Context selection uses three vector batches (importance weighting, overlap weighting, score combination), then a memory-interpreter `topk` instruction applies the threshold and selects records before graph-link retrieval. A bounded `concat` operation constructs the final model prompt inside the graph; answer commit is read back and verified before the turn completes.

The model still supplies natural-language token generation; this does not yet mean TinyCharGRU autonomously invents memory programs. The memory planner is currently a trusted runtime policy, not a learned action decoder. Memory cells and workspace layouts are application-level structures, not physical compute-in-memory hardware or OS RAM-page relocation.

Set the memory arithmetic executor with `npx DC-M -s` item 7 (`AUTO` / `CPU` / `OPENCL`). No Python OpenCL binding or SDK is required: the backend uses `ctypes` with the installed OpenCL ICD loader and compiles a small in-memory OpenCL C kernel. If no platform/device is visible, no package is downloaded and CPU remains active. The existing inference backend setting (CPU/Vulkan/NPU) is independent.

### Build the Vulkan GRU backend

Requires Termux `vulkan-headers`, `vulkan-loader-android`, `glslangValidator`, and `clang++`.

```bash
bash scripts/build_vulkan_backend.sh
python -m src.vulkan_gru_backend
```

The probe returns `Vulkan_GPU=OK` only when native GPU inference succeeds and its greedy output matches the CPU model for the probe prompt. A listed Vulkan device alone remains a warning.

### DC-M CLI — capability-oriented entry points

The public CLI is grouped by **runtime, AI provider, shared foundation, experiment, and interface**. `core start` is the runtime lifecycle entry; it does not mean TinyCharGRU is the conceptual identity of DC-M. The currently wired resident service still uses TinyCharGRU as its default native provider; provider-independent runtime lifecycle is a future integration boundary.

```bash
# Core Runtime
npx DC-M core start|status|stop|config

# AI Providers
npx DC-M ai chat
npx DC-M ai native train --epochs=60
npx DC-M ai native status
npx DC-M ai external memory-test "prompt"

# Shared foundations
npx DC-M foundation memory ...
npx DC-M foundation memory history list
npx DC-M foundation memory compute status
npx DC-M foundation compute health CPU 5
npx DC-M foundation compute benchmark
npx DC-M foundation compute route status
npx DC-M foundation learning self-reflection status
npx DC-M foundation execution action state.inspect

# Experiments and interfaces
npx DC-M experiments external-memory "prompt"
npx DC-M experiments self-reflection benchmark
npx DC-M experiments media inspect PATH
npx DC-M interface dashboard
npx DC-M -html
npx DC-M settings

# Shortcuts (full commands remain supported)
npx DC-M -c status
npx DC-M -m history list
npx DC-M ai native train -c configs/experiment.json -e 60 -b 16
```

`-html` starts the local HTML dashboard. To import external teacher data, select an `.html` file in the dashboard's teacher-data section. The file must declare `dc-m-teacher-id`, `dc-m-model-version`, and `dc-m-source` meta tags and explicit DC-M task records. Imported rows remain unapproved candidates; HTML import never makes them eligible for training by itself. See `docs/2026-11-07_memory-html-qatsplit.md` for the format and safety boundaries.

Flat legacy commands (`start`, `interact`, `status`, `stop`, `train`, `memory`, `route`, etc.) remain compatibility aliases so existing scripts do not break. The new names are the preferred public access paths. The current resident service still initializes TinyCharGRU internally; the command tree does not falsely claim that the external model's private KV cache or hidden activations are available. See `docs/COMMANDS.md` for the command mapping and implementation boundaries.

Startup and health checks are separate: starting the runtime does not assert that the model answers correctly. The installed checkpoint id is `tiny-char-gru` (development implementation name: `TinyCharGRU`; formal AI/system name: `DC-M`). The test profile can be `standard` or `numeric-smoke`; these are prompt profiles, not separate weight files. Health output separates execution-path success from exact-answer correctness, including attempted answers versus exact matches.


If GPU inference is detected but not verified, the startup prompt offers a concise choice to continue with CPU fallback for this run, cancel, or hide the warning in future runs. The saved GPU choice remains unchanged unless the user explicitly edits the compute backend in the settings menu.

### Compare CPU, Vulkan, and memory layout

```bash
npx DC-M benchmark
```

The report measures full-prefix CPU inference, cached-state CPU inference, Vulkan inference on the same prompt/model when GPU parity is verified, and logical-layout timings. The layout timings include workspace bookkeeping plus CPU inference: they are not evidence of physical RAM-layout acceleration. For this tiny GRU, GPU dispatch overhead exceeds the compute savings.

#### Latest S26+ measurement after removing the ad-hoc language data (20 runs per condition)

- Full-prefix CPU inference: median **1.442 ms**.
- Cached-state CPU inference: median **0.527 ms**, **2.736× faster** than full-prefix generation; outputs matched.
- Vulkan GPU inference: median **163.546 ms**, about **113× slower** than full-prefix CPU inference; outputs matched.
- Logical workspace cycle: default **1.286 ms**, answer-first **0.872 ms**, context-first **0.867 ms**, task-packed **0.858 ms**. The best observed result was **1.499×** versus default, but these are logical-slot/bookkeeping timings and may include noise; they do not demonstrate physical RAM relocation.
- Numeric task retraining used 80 training examples and 20 held-out examples. The best validation-loss checkpoint was epoch 4, but exact-match on held-out numbers remained **0/20**; the model predicted “55” repeatedly. This shows that the current character-GRU learns a frequent output pattern rather than a general number-copy operation.

**Interpretation:** The best verified optimization so far is incremental GRU hidden-state reuse. The current memory layouts only reorder logical workspace slots. The next experiment should represent the task and numeric values in a language-independent typed state, then train a controller to select an operation or memory slot; natural-language rendering should remain a separate interface layer. The currently observed runtime config selects CPU for compute and has DC_MEMORY enabled. Benchmark results do not silently rewrite settings.

Benchmark output is written to `build/backend_benchmark.json`. Generated weights and native build outputs live under `build/`.


## Adaptive self-model / memory prototype

The adaptive software layer is in `src/adaptive_core.py`. It adds persistent self-memory with compressed archive/restore, a revision-safe GRU prefix-state cache, latency-based positive-reward decay, an ApE-like strategy router, a reasoning-mode policy, and a tool-facing `ModelSelfAccess` API. `src/self_improvement.py` adds transactional candidate evaluation: baseline and edited weights are separately snapshotted, tensor-level deltas and evaluation metrics are recorded, and a regression or failed evaluation saves the candidate before restoring the prior weights. Explicit guard metrics can prevent an overall score gain from hiding a subgroup accuracy regression or loss increase. `analyze_group_bias()` reports measured score gaps between explicitly supplied evaluation groups; it does not infer causes without evidence.

Runtime memory is stored at `memory/adaptive_memory.json`. Useful commands:

```bash
python -m src.runtime_cli memory inspect
python -m src.runtime_cli memory retrieve 5
python -m src.runtime_cli memory inspect runtime:consecutive_failures
python -m src.runtime_cli memory write scratch:example '{"note":"test"}'
python -m src.runtime_cli memory compress scratch:example
python -m src.runtime_cli memory restore scratch:example
python -m src.runtime_cli self-tuning show
python -m src.runtime_cli self-tuning set context_prune_every_n_turns 12
python -m src.runtime_cli self-tuning set state_cache_capacity 48
```

Important boundary: this is not physical RAM relocation, not a Transformer K/V cache, and not yet autonomous self-modification. The prefix cache stores GRU hidden state/logits and invalidates on model-weight revision. ApE currently routes among strategy labels rather than trained expert networks. TinyCharGRU does not yet emit tool calls or execute an internal deliberation mode; a trusted caller must invoke `ModelSelfAccess.apply_evaluated_edit()` with an evaluator. The transaction manager provides rollback and records the rejected candidate, but it does not itself train weights or invent a valid evaluation set. Runtime housekeeping knobs are persisted in `configs/self_tuning.json`; currently wired controls include context/scratch pruning cadence, active/archive memory capacity, and GRU state-cache capacity. The repeated-output reward penalty remains conditional on an incorrect answer; correct repeated answers are not penalized for low diversity. Current numeric accuracy remains unsolved (the health prompt expects `7`, while the model outputs `75`).

## Model-directed logical memory reallocation (2026-10-30)

`src/memory_reallocation.py` is the action-control boundary for the next architecture step. It connects context selection to the live `DC_MEMORY` health route: when the value policy selects prior context, the runtime composes that context into the prompt and changes the workspace's logical layout to `context_first`. Context selection is recorded in `memory/reallocation_actions.jsonl`; paired CPU comparisons update the private context-value estimate. Only exact-match outputs are promoted as reusable verified context.

The action protocol supports state inspection, bounded writes to `context`/`plan`/`scratch`/`metadata`/`history`, logical layout changes, and clearing only the scratch slot. Every mutating action must provide a bounded justification, at least one evidence item, and an expected effect. The controller rejects prompt/answer overwrites, unknown actions, non-JSON values, and values over 16 KiB. Layout changes verify slot-value preservation before accepting the action. This is the first execution bridge for a future model-generated action decoder, **not evidence that TinyCharGRU can currently generate or choose actions**; the live runtime's context choices are made by `ContextValuePolicy` and are logged as `policy` actions.

`context_reallocation_enabled` defaults to `true`; `context_exploration_enabled` defaults to `false`. Context is used only when measured benefit/reuse value exceeds its cost, unless high-difficulty exploration is explicitly enabled. The current model remains a character-level GRU and cannot reliably interpret the composed context protocol. This change makes the control path executable and auditable, but does not establish semantic reasoning gains or physical RAM relocation. The latest smoke test still returned `75` for expected `7`.


## Self-reflection and memory-reallocation trials (2026-10-30)

- `npx DC-M self-reflection status` shows the current self-reflection controller status and device headroom.
- `npx DC-M self-reflection solve "12 + 7" 75` tests a wrong candidate. In adaptive mode, uncertainty/repeated-error policy may turn the tool-verified reflection pass on; direct mode preserves the unverified candidate.
- `npx DC-M self-reflection benchmark` runs the CPU/Vulkan comparison after GPU initialization and warmup. Results are written to `build/self_reflection_benchmark.json`.
- The reward separates character similarity from exact correctness. Numeric distance is heavily penalized (up to 0.85), repeated errors add a bounded penalty, and only exact verified results receive a small working-set-efficiency multiplier (up to 1.05). A tool-corrected final result does not erase the negative learning signal for the model's wrong candidate; `agent_action_reward` and `verified_result_reward` are separate.
- The benchmark compares native CPU/GPU inference, native inference with calculator verification, logical memory reallocation with CPU/GPU, and a mixed CPU+GPU candidate route. It records direct exact accuracy, tool-corrected accuracy, memory readback integrity, inference latency, end-to-end latency, and resource headroom. GPU initialization is reported separately from steady-state timing.
- Boundary: the memory regions are application-level records moved between dictionaries and read back by the controller. They are not OS physical RAM page or tensor relocation. Calculator-corrected accuracy demonstrates tool reliability, not that TinyCharGRU has learned arithmetic concepts.

## Sparse in-RAM weight deltas (2026-10-30)

`src/weight_delta.py` adds `WeightDeltaStore`, a patch format for model state already loaded as live tensors. It stores only changed flat indices and their target values, plus the exact base/target fingerprints and a patch-integrity fingerprint. Applying a patch is refused if the base weights differ, the patch is corrupted, the state schema differs, or the reconstructed target hash does not match. A verified patch is applied to the live model state in one load operation; `ModelSelfAccess.apply_saved_weight_delta()` also clears cached GRU states so hidden state from an older weight revision cannot be reused.

`SelfImprovementManager.run_candidate()` now writes a sparse patch for every candidate under `<checkpoint-root>/weight_deltas/<attempt-id>.pt`, alongside the existing before/candidate/accepted/rollback snapshots. The full snapshots are deliberately retained for rollback and auditability; sparse deltas are an additional compact replay path, not yet a replacement for all checkpoints. A candidate patch can be replayed only on the exact baseline fingerprint it was generated from.

This is a first implementation of direct, delta-based editing of live model tensors in application RAM. It does not itself train a better model, and a saved patch is not evidence of a learned concept. It also does not yet synchronize updated Python tensors into the separate native Vulkan weight buffer or provide a unified NPU backend; CPU/GPU/NPU switching against one canonical live weight store remains a subsequent integration step. The model still needs held-out evaluation before a candidate is accepted as a quality improvement.

## Canonical RAM weights, state response, and measured route selection (2026-10-30)

- `src/canonical_weights.py` defines `CanonicalWeightStore`, the single source of truth **within a Python runtime process**. It owns the live `TinyCharGRU` model whose parameters must remain on CPU RAM, fingerprints state, increments a revision when externally edited weights change, and can send read-only cloned snapshots to backend adapters. This is an application-level source of truth, not a cross-process shared-memory daemon and not physically shared CPU/GPU address space.
- `src/vulkan_gru_backend.py` treats the native Vulkan weight file as a derived cache. `sync_weights_from_canonical()` regenerates it from the current canonical snapshot only when the state fingerprint changes, and verifies the exported weight file SHA-256 before reuse. The Vulkan inference entry point in `src/runtime_cli.py` and `route benchmark` now pass the live canonical store. The native binary is still a serialized GPU-side copy and is not automatically shared with the CPU.
- `src/capability_routing.py` separates detection, executor availability, and measured speed. Speed rewards are scoped by model fingerprint, task family, input-size bucket, output budget, and batch size. Benchmarks warm up then interleave backends over identical prompts. Only CPU-reference-equivalent results count as successful latency samples. A mismatching output is disqualified; absent a CPU reference, a route remains unverified and earns no speed reward. Execution failures lower the route's reliability-adjusted reward.
- `CPU` and `GPU` are routable for model inference only if their executors pass the runtime capability check. `NPU` intentionally remains unavailable: detecting an OpenCL platform does not establish that a DC-M01 NPU executor has been integrated. Video/GIF/image task families are registered but have no active executor.
- `src/state_observation.py` has an independent response API and a separate snapshot-acquisition interface configurable from **12 to 120** items (default 24). The response reports state/configuration and does not capture snapshots. The acquisition route has per-item and total size budgets and explicitly reports video/GIF detection as disconnected. Neither route is connected to a video, GIF, or image recognizer.
- `src/agent_actions.py` offers a bounded allow-list: inspect state, inspect capabilities, set snapshot count, and request runtime route selection. It rejects unknown actions, unexpected arguments, large JSON inputs, and empty/unbounded justifications; actions are audited. The CLI invocation exercises this API, but TinyCharGRU has **no model-generated action decoder**, so it is not autonomous model operation yet.
- `native/dc_m01_core` is a Rust `cdylib` for small deterministic control-plane work (snapshot-count validation, verified speed reward, eligible route choice). `src/rust_core.py` uses the Rust library when available and has a Python fallback. PyTorch tensor ownership/training and backend execution remain in Python/C++/Vulkan; this is a staged Rust boundary, not a whole-project Rust rewrite.

Commands:

```bash
npx DC-M state-response
npx DC-M state-response --snapshot-count 120
npx DC-M route status
npx DC-M route benchmark 3
npx DC-M route choose
npx DC-M route auto 3
npx DC-M agent-action state.inspect
npx DC-M agent-action snapshot.set_count '{"count":48}'
```

`route benchmark` writes `build/backend_route_benchmark.json`; measured preferences are stored in `memory/backend_route_rewards.json` with an audit trail in `memory/backend_route_actions.jsonl`. Benchmarks characterize the currently integrated inference task only. They do not establish that GPU or NPU will be fastest for every task: snapshot bookkeeping remains CPU-only, and future image/video workloads need their own implementations and independent measurements. The current measured selection policy selects the runtime route; TinyCharGRU itself does not yet learn or emit action calls. Weight synchronization does not demonstrate model-quality improvement; held-out task accuracy must still be evaluated independently.

### Live route measurement and verification (2026-10-30)

- In the live Termux run, the Vulkan compute probe succeeded on Adreno 840. A warmup + interleaved benchmark using 3 identical prompts and 2 repeats produced 6 samples per route: CPU median **1.1207 ms**, GPU/Vulkan median **160.7420 ms**, output parity **100%** for both. The speed rewards were CPU **1.0** and GPU **0.006972**, so the stored measured policy selected CPU. This is end-to-end latency for the current tiny GRU route (including separate Vulkan process invocation), not a universal claim about GPU speed.
- `python -m src.runtime_cli health AUTO 1` used the stored route profile and selected CPU, ran 1 second with 1,931 successful inference executions and zero execution exceptions. Model answer quality did not improve: expected `7`, final answer `72`, exact-match 0. This is why execution success is kept separate from answer correctness.
- Final verification: Python compileall passed; Node CLI syntax check passed; Python suite ran **119 tests** with **118 passing and 1 CUDA-dependent skip**; Rust unit tests **3/3 passed**; Rust release `cdylib` build succeeded. Live Node CLI smoke calls to `state-response` and `agent-action state.inspect` returned valid JSON.

## Spatial memory computation prototype (2026-10-30)

`src/memory_compute.py` adds an isolated memory-layout computation layer. Trusted host configuration defines typed regions, capacity, writability, and allowed operations. Cells have explicit coordinates and semantic links; a bounded declarative program can allocate/write/read/copy cells, follow links, resolve orthogonal neighbors, compare values, emit results, or explicitly refuse a task. The interpreter rejects unknown operations/relations, invalid references, read-only writes, occupied positions, malformed instruction schemas, and over-budget programs. Program mutations are transactional: invalid programs raise without committing; an explicit `refuse` returns a refusal result and discards all pending mutations.

This is the first software prototype for the mixed design **B operating on A**: direct read/write/reference operations (B) act on a spatial/relational memory representation whose placement carries meaning (A). It is not wired to TinyCharGRU action generation; the current model does not emit these programs. It also does not perform physical RAM relocation or hardware Compute-in-Memory. The interpreter itself executes on the host CPU. Tests: `python -m unittest tests.test_memory_compute -v`.

Minimal experiment setup (host-created input is read-only; the model/controller supplies the program):

```python
from src.memory_compute import MemoryComputeSpace, MemoryRegionSpec

space = MemoryComputeSpace([
    MemoryRegionSpec("input", "input", writable=False, allowed_kinds=frozenset({"value"})),
    MemoryRegionSpec("output", "output"),
])
space.seed_cell("n", "input", (0, 0, 0), 73)
space.seed_cell("answer", "output", (0, 0, 0), None)
result = space.execute([
    {"op": "copy", "source": "n", "target": "answer"},
    {"op": "read", "cell_id": "answer", "as": "out"},
    {"op": "emit", "register": "out"},
])
assert result["outputs"] == [73]
```

### Japanese execution results and spatial memory compute

The CLI now provides a compact Japanese result surface for benchmark commands; full raw command output/stderr is kept separately under `logs/cli_diagnostics.jsonl`, while structured benchmark reports remain under `build/`. The spatial-memory runtime writes full traces and snapshots to `logs/runtime_events.jsonl` and shows only outcome, emitted values, instruction count, and commit/refusal status to the user.

Commands:

- `node cli/dc-m.js memory-compute status` — display current capability and integration boundaries.
- `node cli/dc-m.js memory-compute run '[{"op":"copy","source":"input_a","target":"result"},{"op":"read","cell_id":"result","as":"answer"},{"op":"emit","register":"answer"}]'` — run a bounded declarative memory program.
- `node cli/dc-m.js memory-compute solve '{"task":"copy","source":"input_a","target":"result"}'` — use the capability gate for a supported task intent. Supported intents are `copy`, `follow`, `neighbor`, and `compare`; unsupported tasks/extra fields are refused before execution.
- `node cli/dc-m.js memory-compute benchmark 50` — compare four synthetic memory operations with equivalent direct Python references and save `build/memory_compute_benchmark.json`.

**Important integration boundary:** `MemoryTaskGate` and `execute_proposal` remain a constrained adapter contract for future model action decoding; the live `MemoryReasoningCore` uses a trusted runtime planner and does not claim TinyCharGRU has learned to generate structured proposals. The existing TinyCharGRU is still a character-level numeric-task baseline. Model-generated proposal training/decoding, broader typed user-memory ingestion, and confidence-calibrated refusal remain follow-up work. The benchmark is a software microbenchmark, not a measurement of LLM quality or physical Compute-in-Memory. See `docs/2026-11-05_utf8_memory_layout.md` for the nine-layout adaptive reasoning implementation, the 12-case expanded replay, and its boundaries.


## Persistent agent runtime (2026-10-30)

src/agent_runtime.py provides the resident service used by npx DC-M start. The model is loaded once; a background SelfReflectionWorker continuously iterates the numeric seed set while a local Unix-domain socket serves status and interactive requests. Interactive clients connect through npx DC-M interact and share the same model instance. In DC_MEMORY mode, MemoryReasoningCore builds a typed graph for prompt/context/answer state, runs bounded scoring, top-k selection, relation-resolution, and prompt-composition programs through MemoryComputeSpace, and verifies answer commit. MemoryWorkspace and MemoryReallocationController continue to manage the logical slot layout. Recent turns are retained in the process-local conversation context.

This is a persistent process loop, not an Android background service or boot daemon. The memory graph owns state and operation flow, while CPU/OpenCL execute its numeric primitives; TinyCharGRU still generates natural-language tokens on CPU or through the Vulkan GRU adapter. The model does not yet author its own structured memory programs; a trusted runtime planner currently creates them. OpenCL memory arithmetic is independently configurable and falls back to CPU if no device is available or output parity fails. NPU inference remains unintegrated. The service does not run a hidden test prompt at startup, so actual answer quality still needs to be tested separately.


## FPS-adaptive media snapshots

`npx DC-M media inspect PATH` automatically estimates the source FPS/frame count for GIF/video and selects evenly spaced snapshots, defaulting to 12..120. You can bound the automatic choice or force an exact count:

```bash
npx DC-M media inspect clip.mp4
npx DC-M media inspect clip.mp4 --snapshot-range 24:96
npx DC-M media inspect clip.mp4 --snapshot-count 48
npx DC-M media inspect clip.mp4 --snapshot-range 12:120 --frames-per-snapshot 15
```

The current media route reports metadata and frame indices; decoded video pixels are not yet passed to a vision model. See `docs/2026-10-30_fps_adaptive_snapshots_and_model_assessment.md` for the policy and current model comparison.

## Markdown history cache and importance-based retention

The Markdown history cache is independent of the model KV/state cache. Runtime prompt/answer sessions are stored as Markdown with a default 30-day retrieval horizon; use npx DC-M md-cache retention unlimited for an unlimited horizon. Retrieval ranks query overlap and importance, not recency alone.

Completed code or research artifacts can be stored as immutable versions. Reusing an existing key/version is rejected and the manifest verifies the stored SHA-256.

```bash
npx DC-M md-cache list
npx DC-M md-cache retention 30
npx DC-M md-cache put runtime-code v1 ./result.md --complete --importance 1.0
npx DC-M md-cache show runtime-code@v1
npx DC-M md-cache consolidate initial
npx DC-M md-cache consolidate middle
npx DC-M md-cache consolidate late
```

Importance stages:
- Initial: remove clearly low-value sessions from prompt retrieval; gzip archive if it actually saves space and round-trip verification passes.
- Middle: gzip-archive low-importance sessions while keeping them retrievable.
- Late: remove low-importance archived sessions from active retrieval. Original compressed data remains recoverable.
- Versioned artifacts remain outside session pruning.

The self-reflection motivation system (ledger v4) gives increasingly large verified-success rewards as accuracy approaches 100%, adds a capped correct-streak bonus, and applies escalating penalties for consecutive errors and broken streaks. Operating cost remains diagnostic telemetry and is not subtracted from motivation or used as a reward budget. The bounded 1.0–1.5x correction-learning multiplier uses accuracy deficit, incorrect streak and positive reward momentum. This changes supervised correction pressure, not autonomous action selection or policy-gradient RL. See docs/2026-10-31_md_cache_importance_reward_drive.md.

## HTML control plane and tool-use demonstrations (2026-11-01)

Launch the local dashboard with `./DC-M-html` or `npx DC-M -html`. It binds to loopback at `http://127.0.0.1:8878/` and exposes runtime start/stop, the frozen-checkpoint arithmetic benchmark, forced calculator observation, and costed Markdown-history viewing. Dashboard controls are fixed allow-listed operations; the server does not expose arbitrary shell execution.

Force the current checkpoint to use the calculator and observe the result:

```sh
npx DC-M tool force calculator "12 + 7"
```

The command obtains a model candidate, always executes the calculator, then feeds the verified result back through a second inference prompt and records both responses. This demonstrates tool-result observation, but does not yet update weights or train the model to choose tools autonomously. Experiences are stored in `memory/tool_experiences.jsonl` with pending structured training targets.

Memory access is available through `npx DC-M memory-view list`, `read SESSION_ID`, and `status`. The latest eight sessions are free; older, archived, and explicitly quantized entries have increasing virtual costs. Initial balance is 100 credits. Details and limitations: `docs/2026-11-01_tool-use-and-html-control.md`.

## Problem weighting, virtual specialists, and adaptive memory sketches (2026-11-01)

The Problem Lab dashboard (./DC-M-html or npx DC-M -html) now includes separate problem-priority and solution-effort scoring, a virtual Top-K specialist router, bounded parallel first-pass strategy adapters and specialist-memory retrieval, problem/resolution storage, an adaptive codec selector, and an explicit recompression control. The adapters extract arithmetic candidates, logical markers, subproblems, memory requests, and verification checklists; they are deterministic runtime strategies, not separate learned neural experts. Important/high-priority or verified records remain FP32; routine sketches are tested against the TQ4 proxy and IQ4_NL-inspired candidates and only a codec that passes cosine/L2 quality guards can be selected. The original problem and resolution text remain exact and SHA-256 checked.

The random arithmetic benchmark is available from the dashboard or directly:

~~~sh
python -m src.problem_solving random-benchmark --cases 24 --seed 17
python -m src.problem_solving codec-benchmark --records 32 --dimensions 64 --top-k 5 --seed 17
~~~

The calculator input prototype reconstructs the selected expression character-by-character from supplied visible text, records every character and source offset, then executes the reconstructed input through the existing safe calculator. Dashboard invocations are stored as supervised action traces in memory/character_input_experiences.jsonl (TYPE_CHARACTER → PRESS_ENTER → READ_CALCULATOR_RESULT). These examples are pending action-tokenizer integration; they do not train the checkpoint yet. Ambiguous multiple expressions are refused. The 24-case dashboard benchmark produced direct TinyCharGRU 0/24, character reconstruction 24/24, safe-calculator result 24/24: this verifies the deterministic tool path, not learned model arithmetic.

A bounded Curiosity controller is also connected to the runtime and Problem Lab. It scores information-seeking actions by novelty, uncertainty, task relevance, expected information gain, learning potential, cost, and prior validated action outcomes. Its action set includes unknown-premise discovery, specialist-memory retrieval, decomposition, counterexample probes, discriminating-test design, alternative comparison, failure inspection, safe calculator use, missing-information requests, self-quizzing, and transfer exercises. The persistent runtime can perform one local curiosity pulse after a response when novelty/uncertainty is high; the dashboard supports a manual 1–5 action exploration budget. Only validated local outcomes update action-selection values. No shell/network or model-weight update is available through this path. This is a deterministic runtime policy, not a neural curiosity head; generated quizzes/probes are not yet model-answered or SFT-trained. Details: docs/2026-11-01_curiosity-and-exploration.md. The current resident service was already running before this setting was applied, so automatic post-response pulses activate after its next restart; it was not interrupted while its self-reflection worker was active.

**Integration boundary:** this is heuristic strategy/memory routing, not a learned neural MoE. Parallelism is applied to independent specialist adapters and memory retrieval, not concurrent inference on shared TinyCharGRU weights. Character input is not yet model-generated typing or OCR. DCM01_TQ4_PROXY_V1 is not GGUF TQ4, and the IQ4_NL-inspired codec is not GGUF-compatible. The retrieval sketch is currently hashed character n-grams, not semantic embeddings. No training or main-checkpoint mutation is performed. The first synthetic codec run (32×64, seed 17) showed IQ4_NL-inspired lower relative L2 error (0.08887 vs 0.10293), higher retrieval Top-5 recall (0.95 vs 0.90), and lower raw payload (1,170 vs 1,300 bytes), but worse simulated top-importance recall (0.60 vs 0.80); actual store importance metadata remains exact and is not quantized. These are synthetic-vector results, not semantic-memory quality evidence. Full details and metrics: docs/2026-11-01_problem-weighting-specialist-memory.md.

## Delta-state progression and evidence-gated compaction

The research/implementation index and state-transition acceptance contract are in
[docs/DELTA_STATE_PROGRESSION.md](docs/DELTA_STATE_PROGRESSION.md).

`src/delta_progression.py` adds an append-only evidence ledger for weight deltas. Candidate outcomes from
`SelfImprovementManager.run_candidate()` are now recorded alongside the existing snapshots and sparse
weight patches. The ledger requires repeated successes across distinct condition fingerprints before
a delta is eligible for a compression/quantization trial. The default gate is three successful
observations, at least two distinct successful conditions, and no more than 20% failed observations.

This eligibility is not automatic promotion: candidate compression/quantization still needs a
separate reference comparison, behavioral evaluation, and rollback. When no explicit
`condition_fingerprint` is supplied, the manager uses a conservative derived condition key; callers
must provide a distinct condition fingerprint to demonstrate genuinely different evaluation contexts.
The ledger does not modify Qwen3.5 inference or claim that DC-M01's current GRU path is Qwen-compatible.

src/state_transition_cost.py defines the first-pass optimizer penalty contract:
logical state transitions have a zero penalty, while compute execution is priced
by measured latency relative to the fastest observed backend and multiplied by
a load term. This is currently a tested cost-model component, not yet connected
to a Qwen3.5 operation planner or real-time device telemetry.

### Backend selection and measured Android status

The current backend plan and the exact boundary between implemented and planned paths are documented in docs/BACKEND_EXECUTION_MATRIX.md. In short, Python CPU remains the trusted reference; Rust native CPU is a separate selectable path; and wgpu/Vulkan GPU is only selected after a real device is enumerated, an operation executes, and its output matches the CPU reference. AUTO remains conservative until a workload-specific qualified profile exists. OpenCL GPU, Qualcomm QNN/HTP, Kotlin/Jetpack WebGPU, Kotlin GLES/Vulkan NDK, PC providers, and Qwen3.5's native recurrent/KV state executor are not to be treated as implemented merely because their APIs or device libraries are detected.

Android benchmark reports are stored in reports/backend_benchmark_android_2026-11-04_v3.json and reports/backend_benchmark_android_cpu_crossover_2026-11-04.json. The measured Rust in-place crossover is specific to the tested Android aarch64 environment, f64 contiguous buffers, and the arithmetic microbenchmark; it is not a universal dispatch threshold. The wgpu vector benchmark includes host/device transfer and synchronization and does not predict matrix/subgraph or Qwen3.5 inference performance.


## Adaptive symbolic reasoning and variable memory-layout search (2026-11-05)

`src/adaptive_reasoning_controller.py` provides a bounded Plan/Execute/Observe/Evaluate loop over nine logical-memory placement strategies. Normal runs start with four strategies and expand to at most five; an explicit failure-analysis mode unlocks seven through nine. Incomplete scans increase the read budget before strategy breadth. Successful paths stop only after `MemoryComputeSpace.verify_path` accepts them; unsuccessful runs distinguish incomplete evidence from a complete scan with no path in the supplied facts. The dashboard exposes adaptive execution and all-nine-layout comparison. This is structured triple reasoning, not natural-language reasoning or a model-generated thought tree; the implementation and limits are documented in [docs/2026-11-05_utf8_memory_layout.md](docs/2026-11-05_utf8_memory_layout.md).
