# DC-M01: Qwen3.5 and TinyCharGRU runtime review

> **HISTORICAL SNAPSHOT — 2026-12-10:** This review records its original implementation state. The NCM architecture and semantic-triplet route are retired; current status is in `docs/ACTIVE_PATH.md` and `docs/2026-12-09_hmdlm-integration.md`.


Date: 2026-11-14

## Scope and test environment

- Runtime: Termux / Android arm64, llama.cpp `0.9.0` (build 0, commit unknown), CPU backend.
- Model: `Qwen3.5-0.8B-weight-space-programming.IQ4_NL.gguf` with its F16 mmproj. Both paths and profile hashes load successfully.
- Qwen profile: MTP draft max 3, two llama-server slots, reasoning off. Model-facing workbench context/output are disabled for this small model; DC-M01 still owns memory, task state, and persistence.
- The live tests used short prompts and a synthetic 32x32 image. They are integration smoke tests, not a benchmark of general model quality.

## Qwen3.5 observations

| Capability | Live result | Assessment |
|---|---|---|
| Basic arithmetic (raw model) | `17 * 19` returned `343` (wrong; correct is `323`) | Do not trust raw arithmetic |
| DC-M01 verified arithmetic | Runtime returned `323` through `dc_m01_safe_calculate` | Host-side deterministic calculation works |
| Code reasoning | Mutable-default explanation was plausible, but the example omitted a mutable default parameter and generation stopped at the token limit | Weak / unreliable code generation |
| Memory save and recall | Model falsely claimed it could not remember; runtime stored the turn and later recalled `ORBIT-LIME-42` exactly | Host memory works; model acknowledgement needed a guard |
| Explicit save acknowledgement | Runtime now corrects a false “cannot remember” claim only for an explicit save request, after a successful turn commit | Guarded correction added |
| Vision | Synthetic green square returned `green` with MTP enabled; 84.94 s, 1,568 prompt tokens, CPU backend | Functional one-image smoke test only |
| Duplex | Background cache explanation completed in 5.01 s; one shared model instance, one worker | Basic background path works |
| Model-generated tool call | Qwen emitted malformed tool-call markers; strict parser rejected the turn and executed no action | Model tool use is not reliable |
| NCM multi-pass | Four planned and four executed stages. Simplified stage prompts produced a short note-taking answer in 81.48 s, but the proposed PDF/sticky-note/OCR workflow was poorly grounded | Stage orchestration works; output quality is not dependable |

The model can produce short factual text and a simple image-color answer, but the raw arithmetic error, malformed code example, false memory denial, malformed tool request, and weak multi-stage result show that this 0.8B quant should not be treated as a dependable general reasoning or coding model. Use DC-M01's deterministic calculation and host-managed memory for those functions; keep tool execution fail-closed.

## NCM and refinement comparison

`IterativeRefinementPlanner` is a deterministic difficulty router. It counts distinct action signals and clause structure, then selects one, three, or four calls. The external runtime passes each draft to the next stage and commits only the final answer. This is an inference-time orchestration policy, not the learned Next-Concept Modeling tokenizer/generator.

- **Self-Refine** explicitly alternates generation, model feedback, and refinement. DC-M01's current stages hand off the prior draft but do not have a separate feedback/scoring model or an independent acceptance test. See [Self-Refine (NeurIPS 2023)](https://arxiv.org/abs/2303.17651).
- **MAgICoRe** studies coarse-to-fine iterative refinement and highlights over-refinement, poor error localization, and premature stopping. DC-M01 currently uses fixed stage counts after heuristic routing; it does not yet have a quality-based early-stop or candidate-selection gate. See [MAgICoRe (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.1660/).
- The verification stage is model self-check only. It is not an external verifier and does not prove that the preceding answer improved.

The stage prompts were simplified after the Qwen model repeatedly refused benign multi-step tasks or emitted internal workbench text. The 4-stage smoke test now completes without leaking that protocol, but the final content is still weak. The right conclusion is that orchestration is functional while this model is not a strong refiner.

## Multimodal / llama.cpp caveat

The Qwen image content is now ordered as image first, then user text. This follows an upstream-reported workaround for Qwen3.5 M-RoPE position-offset failures when long text precedes image embeddings ([llama.cpp issue #25717](https://github.com/ggml-org/llama.cpp/issues/25717)).

The single-image MTP test completed, but the server still logged 6 `non-consecutive token position` warnings. Related reports describe recurrent-state rollback and long-session instability for hybrid Qwen3.5 models with repeated image turns ([issue #27931](https://github.com/ggml-org/llama.cpp/issues/27931)); full-prompt reprocessing on hybrid recurrent models is also reported ([issue #20225](https://github.com/ggml-org/llama.cpp/issues/20225)). These are upstream reports, not proof that this exact 0.8B build will crash. Multi-image soak testing and long-session stability remain unverified. MTP accepted 0/3 draft tokens on the tested image request, so no image-side speedup was observed.

## Qwen3.5 architecture lessons for the Native route

The useful transfer is in architecture governance and state lifecycle, not in copying Qwen's 24 layers or 1,024-wide hidden size into a phone-resident GRU.

1. **Immutable model identity:** Qwen's profile records architecture dimensions, layer types, quantization, source revision, and artifact hashes separately from interaction history. Native checkpoints should likewise carry a stable architecture/config fingerprint; user memories must not mutate model identity.
2. **Typed state domains:** Qwen separates Gated DeltaNet recurrent state, causal-convolution history, and full-attention KV state. DC-M should keep GRU hidden state distinct from Effective Neuron/logical memory, task state, and workbench records. State inspection is not semantic understanding.
3. **Explicit state layout:** Qwen state adapters consume `layer_types` from model configuration rather than guessing layer type from index arithmetic. Native state restore should validate the model signature, hidden dimensions, dtype, and checkpoint hash before accepting a saved recurrent state.
4. **Bounded recurrent execution:** A GRU-only route has an explicit one-token state transition (`forward_step`) and cached O(T) recurrent generation. The optional parameter-free full-sequence attention route retains historical token states, adds sequence-quadratic work, and blocks the current explicit one-step state bridge. Keep it an ablation, not the default, until it demonstrates a measurable held-out benefit.

The Stage-A candidate config now uses embedding 64 / hidden 128 and disables attention. `stage_a_code_target_attention_ablation.json` holds the same dimensions/data/optimizer/evaluation setup with attention enabled. The active 32/64 checkpoint is not overwritten. An explicit transfer gate is required to widen the GRU and disable attention; it copies the original gate-specific recurrent subspace and token rows, zeros connections from newly introduced dimensions into the old subspace, and leaves new units trainable. This preserves the starting subspace, not full output parity with the former attention-enabled model.

Qwen's Gated DeltaNet/KV primitives remain references only. No Qwen layer execution, state parity, or Qwen-to-GRU weight mapping is claimed.

## Learning-job operations and resource-aware management

The chosen design remains a file-backed single-device job manager: atomic JSON job records, a detached worker, one isolated candidate directory, streamed stdout/stderr files, flushed JSONL epoch history, baseline/candidate evaluation, hash-guarded promotion, and explicit rollback. This matches the current single-user Termux environment without adding a queue server or database. Job `show`/`list` expose a bounded tail-derived progress summary (latest epoch, losses, exact-match count, and whether full validation ran).

Python documents `subprocess.run()` as the recommended interface for cases it handles, with stdout/stderr redirection to existing file handles supported directly; `capture_output=True` instead creates pipes and only exposes output after the process completes. The worker now streams directly to log files and classifies negative POSIX return codes by signal name (for example, `-9` is `SIGKILL`). See the [Python subprocess documentation](https://docs.python.org/3/library/subprocess.html).

SQLite is a standard-library, lightweight, disk-backed option with no separate server process, but a migration is not justified yet: job records are modest in number, writes are already atomic and locked, and the most immediate management deficit was lack of live progress/diagnostics rather than query contention. Reconsider SQLite only if concurrent workers, richer job queries, or transactional scheduling become real requirements. See the [Python sqlite3 documentation](https://docs.python.org/3/library/sqlite3.html).

The current Stage-A experiment and default train CLI now use a 20-epoch cap by default; an explicit `--epochs` override remains possible. The 2026-11-14 job `train-20261114-222807-adfc9ee3` reached epoch 20 and wrote its full 284-row generation evaluation (0 exact matches), but its training child subsequently exited with SIGKILL. It remains a failed job with its epoch-20 candidate preserved; it is not relabeled as a cleanly completed or promoted training run.

## TinyCharGRU persistent training path

A real detached smoke job completed through the persistent job manager:

- Job: `train-20261114-044448-3d0b64b1`
- Config: `configs/experiments/stage_a_code_smoke.json`, 1 epoch, 30 train / 15 validation examples.
- Candidate: `learning/jobs/train-20261114-044448-3d0b64b1/checkpoints/dc_m01_tiny.pt` (547,325 bytes).
- Validation loss: baseline `15.8965` → candidate `8.7119`.
- Exact matches: baseline `0/15` → candidate `0/15`.
- The configured non-regression gate passed because loss improved and exact-match count did not regress. This is a training-pipeline smoke result, not evidence of useful coding ability.
- Candidate was not promoted. The active checkpoint SHA-256 remained unchanged.

The default CLI route now creates a persistent detached candidate job. Worker training writes only to the candidate directory and no longer invokes `--promote-best`; promotion is a separate gated operation. Job status reconciles dead workers, cancellation targets the worker process group, and promotion/rollback are blocked while the resident runtime is alive. Advanced legacy trainer flags require explicit `--direct`.

For the smoke run, only an isolated temporary feature-freeze file enabled `model.student_training` and `model.weight_mutation`. The repository's global `configs/feature_freeze.json` was not changed, and `model.student_promotion` remained frozen. No candidate was copied to the active checkpoint.

## Validation

- After the final NCM prompt/test alignment, the full suite passed: **1,275 tests, 7 skipped, 0 failures** (`logs/model_tests/full_suite_20261114_resumed.log`).
- Focused NCM, Qwen runtime, and learning-job/CLI tests passed: 92 tests.
- Ruff passed for all changed Python implementation/test files in scope.
- `node --check cli/dc-m.js`, `python -m compileall -q src tests`, profile JSON validation, and `git diff --check` all passed.
- Non-fatal environment warnings remain: Android linker cannot expose vendor `libSNPE.so` to Python's `_ctypes`, and Python 3.14 warns about forking a multithreaded process. The test suite still completed successfully.

## Research references

- [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)
- [MAgICoRe: Multi-Agent, Iterative, Coarse-to-Fine Refinement for Reasoning](https://aclanthology.org/2025.emnlp-main.1660/)
- [llama.cpp #25717: Qwen3.5 vision / M-RoPE position-offset issue](https://github.com/ggml-org/llama.cpp/issues/25717)
- [llama.cpp #27931: hybrid recurrent Qwen3.5 multimodal state issue](https://github.com/ggml-org/llama.cpp/issues/27931)
- [llama.cpp #20225: hybrid/recurrent prompt reprocessing issue](https://github.com/ggml-org/llama.cpp/issues/20225)
