# DC-M01 Training Pipeline Audit (2026-11-15)

> **SUPERSEDED (2026-12-09):** This file is retained as historical design/audit evidence only. The active hierarchical-generation plan is HMDLM in `docs/2026-12-09_hmdlm-integration.md`. Do not execute the former NCM Residual-VQ / codec-freeze / generator / corruption-policy steps or the former HDLM-family comparison route. Current decisions in the master plan and HMDLM document override this snapshot.


## Scope and execution safety

Reviewed the Native TinyCharGRU SFT route, tokenizer construction, semantic candidate records, NCM-inspired inference, learning-job lifecycle, checkpoint content, Stage-A data manifests, and related tests. No model training was launched. The full test suite ran in isolated test fixtures only.

## Current strengths

- Completion-only autoregressive SFT with explicit prompt/target masking.
- Char, Byte, HybridByte, experimental byte-BPE and byte-Unigram tokenizers; tokenizer IDs and vocabulary metadata are checkpointed.
- Tokenizer construction uses the training split, not validation text. Manual token candidates are approval-gated and only used when present in training data.
- Length-aware batching, tokenization cache, context-budget validation and a forward-memory estimate.
- AdamW, gradient clipping, reward-controlled learning-rate scaling, optional evidence weighting, optional QAT diagnostics, optional latent-MoE auxiliary loss, and optional conservative REINFORCE updates.
- Validation loss, generation-based exact-match/reward scoring, best-checkpoint selection, elite snapshots and a reward reserve.
- Candidate job isolation, initial-checkpoint snapshots and guarded promotion/rollback.
- Existing Stage-A train/validation groups are disjoint by `source_metadata.template_family`: 185 train families, 61 validation families, overlap 0. Exact `problem_id` and `content_sha256` overlap are also 0.

## Small correction implemented in this audit

`src/ai/native/train_sft.py` now reports completion-language-model loss separately from the total optimization loss and auxiliary loss. `train_loss` remains the compatibility alias for completion loss. Per-epoch gradient norm mean/max, gradient-step count and consumed training-token count are recorded. Gradient clipping now rejects non-finite gradients before `optimizer.step()`. Configured dataset manifests are also checked against train/validation split hashes and row counts when those fields exist; verification status and manifest hash are saved into training history and checkpoints. Legacy manifests without hashes are explicitly marked as not fully hash-verifiable rather than falsely reported as verified.

Tests added in `tests/test_training_diagnostics.py` and `tests/test_training_dataset_manifest.py` cover loss separation, empty-epoch safety, clipping, non-finite gradient rejection, manifest hash/count verification, and modified-data rejection.

## Gaps that require larger changes or a design decision

### 1. Learned variable-resolution semantic hierarchy

The current `NCMInferencePath` is an inference-time heuristic with one, three or four fixed passes (`coarse`, `structure`, `detail`, `verification`). It is not a learned variable-depth hierarchy. `semantic_learning.py` produces candidate-only records for whole-text prediction, observed semantics and prediction revision; these records are not connected to the active SFT loss.

The design target documented for the semantic path is variable-resolution: global hypothesis → macro structure → semantic decomposition → local refinement → integration → verification. Levels may be skipped, subdivided or revisited. Prediction and observation must remain separate epistemic targets, while local concept prediction updates the global hypothesis.

A decision is needed on the representation/training route:
- Shared-GRU hierarchical SFT: serialize variable-depth semantic frames as structured targets and train through the existing GRU/output vocabulary. Lower architectural cost and preserves the single-core design.
- Learned multiscale latent codes: add a learned quantizer/code hierarchy and a corresponding generator objective closer to the published NCM family. Larger model/tokenizer/loss/checkpoint migration and more expensive experiments.

Do not label the existing four-pass adapter as learned NCM.

### 2. Independent test split

The current Stage-A code-only dataset has 595 train rows and 284 validation rows, but no test split. Train and validation are already disjoint by repository/template family. A test set should be carved out by family from the current training pool (or built from a separately collected source) before comparing tokenizer/objective variants. This changes the effective training data and evaluation baseline, so the holdout policy and ratio need approval.

### 3. Exact training resume

Checkpoints contain model and optimizer state, but the SFT CLI has no exact `--resume` path. `--init-checkpoint` is a warm-start/weight-transfer route, not exact continuation. Python/PyTorch RNG state, sampler/permutation position, and a scheduler state are not restored. The learning-job manager controls job lifecycle but does not provide mid-run optimizer/RNG continuation.

A resumable contract should bind model, tokenizer, dataset, resolved config, code version, optimizer, scheduler/controller, RNG and epoch/batch cursor. It should be verified by comparing an uninterrupted run with an interrupted-and-resumed run.

### 4. Learning-rate schedule

The current AdamW route uses reward-curve-based learning-rate scaling. It has no conventional warmup/linear/cosine scheduler. Do not stack another schedule on top without an ablation: compare current controller-only against warmup+decay and define which controller owns the effective LR.

### 5. Training backend

The current `train_sft.py` path is CPU-only. Existing Vulkan/OpenCL/NNAPI components are not proof of an autograd-capable training backend. Keep CPU as the correctness reference; GPU/NPU training requires a verified backward/optimizer path and parity tests. Inference acceleration and training acceleration are separate capabilities.

### 6. Data integrity and evaluation depth

- Manifests that include supported train/validation hashes and row counts are now verified before training. Legacy manifests without hashes remain count-only or unverifiable; near-duplicate decontamination is still not established by exact hashes.
- Current validation is aggregate; language/task-family breakdowns should be added before making claims about multilingual/code generalization.
- Exact-match/reward evaluation is useful but is not a substitute for independent compile/unit-test execution on a safely isolated code-evaluation path.
- Current dataset construction performs exact pair deduplication; near-duplicate decontamination is not established by that check alone.

## Recommended implementation order before the first substantive training run

1. Decide the semantic hierarchy representation and objective contract.
2. Create an independent family-held-out test split and freeze its manifest.
3. Add exact resume with optimizer/controller/RNG/data cursor and an interruption-equivalence test.
4. Add per-language/task-family evaluation and safe code execution metrics where an isolated evaluator is available.
5. Run tokenizer and objective ablations under equal data/token/update budgets; keep CPU as reference until a trainable accelerator backend is verified.

## Verification

- Focused training manifest/diagnostics/integration/history tests: 15 passed.
- Full suite: 1,474 tests passed, 7 skipped, exit code 0.
- `compileall` on the touched training/tokenizer/semantic modules: passed.
- `git diff --check`: passed.
- No training job was started; no active checkpoint was promoted or intentionally rewritten.

## 2026-11-21 follow-up — NCM moved into initial learning

The 2026-11-15 sections above remain a dated audit snapshot. The semantic representation decision has since been refined:

- Initial NCM codec/generator learning is now an explicit **P1-NCM** candidate branch, running from the early Native learning period rather than waiting until P4.
- The first candidate follows the two-stage NCM structure: train a multiscale residual-VQ codec; freeze the selected codec; train a hierarchical generator on clean level codes conditioned on controlled corruption.
- DC-M must adapt the generator to the single shared-GRU architecture. The NCM paper's Transformer and within-level parallel prediction are reference behavior; GRU readout/parallelization or sequential alternatives require direct comparison.
- Existing Byte/BPE and token-level SFT remain independent baselines. No existing tokenizer IDs, active checkpoint, dataset split or SFT loss is changed by this decision.
- Fixed deterministic corruption and fixed scale schedules are the bootstrap baseline. Model-selected initial corrupted state, adaptive scale/scope/strength and early stopping are a later controller-learning stage based on replayable, independently evaluated operation traces.
- NCM paper-style discrete conditioning-code corruption is not Gaussian noise on token IDs and does not make NCM a diffusion model. Continuous latent noise remains a separate candidate.
- Global ordering is now defined by the master plan §3/§4/§6; detailed training, losses, source proposals and artifacts are defined by the NCM integration plan. The current implementation remains unchanged until its P1 prerequisites and candidate gates are executed.
