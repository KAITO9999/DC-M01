# DC-M01 P1–P6 学習経路・研究監査とP0開始計画 (2026-11-15)

> **SUPERSEDED (2026-12-09):** This file is retained as historical design/audit evidence only. The active hierarchical-generation plan is HMDLM in `docs/2026-12-09_hmdlm-integration.md`. Do not execute the former NCM Residual-VQ / codec-freeze / generator / corruption-policy steps or the former HDLM-family comparison route. Current decisions in the master plan and HMDLM document override this snapshot.


## 0. この資料の位置づけ

- 全体の実装順序と完了判定の正本は `docs/2026-11-13_master-implementation-plan.md`。2026-11-21にNCM初期学習をP1-NCMへ接続したため、本資料内の2026-11-15時点のP1〜P6表・順序は時点付きsnapshotとして扱い、後続のNCM gateと最新の全体順はmaster planを参照する。
- 本資料は、P1〜P6で使う学習ソース・データ契約・学習設定・評価・再現性・運用UIを横断して監査し、P0を安全に開始するための実装順と研究根拠をまとめる。
- 既存の作業ツリーにある変更は上書きしない。既存のActive Path、実験設定、job、checkpoint、data manifestを正本として扱う。
- 研究値はDC-M01に対する直接的な最適値ではない。実験設計・仮説・失敗条件を作る根拠として使用する。

## 1. 完了条件

1. P0〜P6の依存・現状・残ゲートを単一の全体予定表から追える。
2. 学習ソース、候補データ、評価データ、診断データ、承認済み教師データ、checkpointを混同しない。
3. 学習パラメーターの採否が、同一データ・同一トークン/更新予算・複数seed・独立評価に基づく。
4. 中断再開で、連続実行と同等の状態を再現できる（少なくともモデル、optimizer、controller/scheduler、RNG、sampler cursor、dataset/config/code fingerprints）。
5. 進捗画面は実際のLearningJobManager状態を表示し、推定値や静的な予定を実行済みと表示しない。
6. Android `DC-M_AI` への配置は自動化し、既存ユーザーファイルやユーザー編集を無断上書きしない。
7. P0の提案生成・拒否・pending trace・host decision・verificationが追跡可能であり、実行権限は無効のまま維持される。

## 2. 現在のActive Pathと既存資産

### 学習経路

- 主モデルは単一共有GRUのNative TinyCharGRU。CPUを正解基準とし、GPU/NPU学習はbackward・optimizer・同期込みの実証まで採用しない。
- Active SFT入口: `src/ai/native/train_sft.py`。
- Job lifecycle: `src/ai/native/learning_jobs.py`。candidate checkpoint、initial snapshot、evaluation、guarded promotion/rollbackを管理する。
- Tokenizer: Char / Byte / HybridByte と実験的byte-BPE / byte-Unigram。Tokenizer ID/vocab metadataはcheckpointへ保存される。
- Data preparation: `scripts/prepare_stage_a_code_only_dataset.py`, `scripts/build_stage_a_code_curriculum.py`, `scripts/prepare_structured_code_answer_demos.py`, `scripts/prepare_generation_policy_demos.py`。
- Data boundary: `learning/README.md`。train/valid/test、demonstrations、diagnostics、candidates、approvals、checkpointsは別責務。
- Current Stage-A code-only data: 595 train / 284 validation。既存family splitはtrain 185 families / validation 61 families、family overlap 0。現状test splitは無い。
- Existing Stage-A exact-pair de-duplication and train-side overlap removal do not prove near-duplicate decontamination.
- Exact resume is not implemented: optimizer state exists in checkpoints, but Python/PyTorch RNG, sampler/permutation cursor and scheduler/controller state are not restored as an exact continuation contract.
- Current AdamW is instantiated with PyTorch defaults. Reward-curve LR scaling is active; conventional warmup/cosine scheduler is absent. Do not stack a scheduler without ablation.
- Current SFT is CPU-only. Vulkan/OpenCL/NNAPI inference/compute paths do not establish autograd-capable training.

### Existing experiment settings to preserve as baselines

| Config | Key values | Interpretation |
|---|---|---|
| `configs/experiments/stage_a_code_target.json` | embedding 64, hidden 128, batch 4, LR 1e-3, 20 epochs, byte tokenizer | Existing candidate baseline; not yet a proven optimum |
| `configs/experiment.json` | embedding 32, hidden 64, batch 2, LR 3e-3, 120 epochs | Historical/general experiment; not comparable without matching dataset/objective |
| Stage-A clean data | 595 train / 284 valid | No independent test split; no full P1 generalization claim |

Do not overwrite these baselines. Create versioned experiment configs for any future sweep.

## 3. Research findings and design implications

### Data quality / leakage

- DataComp-LM compares data curation recipes and includes deduplication/decontamination ablations. It demonstrates that data filtering choices can change benchmark outcomes; no single filter should be treated as universally optimal.
- Exact hashes catch byte-identical rows, not paraphrases, shared problem templates, generated variants or source-family leakage.
- DC-M01 should retain source/license/URL-or-repository identity, retrieval timestamp, content hash, problem/template lineage, transformation recipe and split assignment.
- Train/validation/test split should be group-based (problem/template/source family). The current 595/284 split is useful as an existing baseline, but a test split must be created before comparing variants. Proposed initial holdout: carve a test set by family from the training pool, not random rows. Ratio and exact family assignment remain a data-baseline decision; do not mutate current data until the split policy is frozen.
- Synthetic demonstrations, generated completions and diagnostics remain candidate-only until independent validation and explicit approval.

Sources:
- https://arxiv.org/abs/2406.11794 — DataComp-LM: data curation, deduplication methods and decontamination.
- https://arxiv.org/abs/2107.06499 — Deduplicating Training Data Makes Language Models Better.
- https://arxiv.org/abs/2305.07759 — TinyStories: small-model learning depends on carefully bounded data and task scope.

### Parameter selection / scaling

- Chinchilla-style scaling laws and follow-up work are useful for reasoning about compute/data trade-offs at scale, but their numeric coefficients do not transfer directly to a 32–128 hidden-size GRU trained on hundreds of rows.
- Recent compute-optimal analyses identify optimizer tuning, warmup duration and batch size as confounders; small-batch research finds that low batch sizes can be stable, but Adam second-moment timescale should be considered in token units.
- Current sample-count batch size is not a constant token batch because prompt/completion lengths vary. Report examples, non-padding tokens, completion tokens, optimizer steps, gradient norm and wall time separately.
- Do not change LR, beta2, weight decay, batch size and scheduler simultaneously.

Sources:
- https://arxiv.org/abs/2203.15556 — Training Compute-Optimal Large Language Models (Chinchilla).
- https://arxiv.org/abs/2406.19146 — Resolving Discrepancies in Compute-Optimal Scaling of Language Models.
- https://arxiv.org/abs/2507.07101 — Small Batch Size Training for Language Models (preprint; validate locally).

### Proposed controlled sweep (proposal, not active configuration)

Use the current Stage-A code target as the preserved baseline. First create a group-held-out test manifest and exact-resume capability; then run low-cost proxy sweeps with fixed data/token exposure and at least 3 seeds where compute permits.

1. LR candidates: 1e-4, 3e-4, 1e-3 (baseline). Reject a candidate for non-finite loss/gradient, repeated loss spikes, or validation regression.
2. Batch candidates: 1, 2, 4 examples; report actual completion-token batch and optimizer-step count. Do not infer equivalence from example count alone.
3. Optimizer: retain AdamW defaults as baseline; separately test beta2/token-timescale variants only after token batch statistics are recorded.
4. LR control: compare current reward-curve-only control against a warmup+decay schedule in a separate experiment. Exactly one component owns effective LR in each run.
5. Tokenizer: byte, hybrid-byte, BPE and unigram variants only under identical source split, token budget, model dimensions and evaluation.
6. Objective: completion-only next-token SFT remains baseline. Compare structured target/span/identifier objectives as isolated ablations, not mixed into the baseline.
7. Model size: preserve embedding 64 / hidden 128 as current candidate; compare smaller 32/64 and current size before any width increase.
8. Stop criteria: use validation trend, gradient stability, token budget and thermal/resource abort. Epoch count alone is not a meaningful cross-config budget.

The sweep is not authorized to start until test split, resume equivalence, dataset manifest, thermal gate and checkpoint rollback checks pass.

## 4. P0–P6 readiness map

| Phase | Goal | Existing implementation | Remaining gate / next work |
|---|---|---|---|
| P0 | Host-owned action proposal, trace, logical Virtual Linux policy | Action decoder, strict proposal validation, pending trace, trace store, allowlist policy; execution disabled | Active checkpoint tokenizer has vocab 26 and lacks JSON protocol characters; current decoder correctly fails closed. Establish protocol-capable checkpoint path, host decision/verification integration tests, trace export eligibility and deny tests. No arbitrary process execution. |
| P1 | Language/code curriculum Stage A–D | Curriculum definitions, family metadata, masks, manifests, SFT route | Import licensed independent corpus, freeze test split, exact resume, per-language/task-family metrics, tokenizer/objective ablations and holdout gates. No current generalization pass. |
| P2 | Structured visual learning through shared GRU | SceneGraph schema v2, deterministic synthetic data, rasterizer/target encoder and training/eval path | Broader unseen-seed evaluation, meaningful-scale training, image→structure→render consistency. Existing tiny smoke is not usable visual competence. |
| P3 | Effective Neuron state bridge/checkpoint | CPU reference runtime, state snapshot and restore primitives | Native GRU hidden-state bridge, component codecs, full checkpoint manifest and end-to-end restore equivalence. |
| P4 | Language semantics, evidence, demo snapshots | P0 trace/evidence substrate only; P4 language and demo-learning work remains at plan stage | Intent/constraint decomposition, evidence-grounded truth/suspicion evaluation, verified demo capture and retention/reward ablations. |
| P5 | Dynamic activation/topology/MoE | LatentExpertPool is experimental; dynamic topology learning is not implemented | Quality-aware threshold calibration, structured sparsity/RigL-style tests, Dense vs Effective Neuron vs MoE vs hybrid ablations, routing/load-balance metrics. |
| P6 | Physical placement, backend and OS isolation | Early placement/scheduler/ledger primitives | Hardware GPU/NPU dispatch proof, transfer/sync measurement, OS-enforced sandbox and quota/adversarial tests. P0 execution remains disabled until both isolation and blind code benchmark gates pass. |

Dependencies from the master plan remain authoritative: P2 may progress alongside P0/P1; P3 is prerequisite to P4; P4/P5 and P5→v1.0 integration gates precede full P6. Do not reorder the master plan based on this audit.

## 5. P0 immediate implementation order

1. Keep the active checkpoint unchanged and preserve the fail-closed behavior.
2. Add a protocol-capability diagnostic that reports missing protocol characters and prompt characters against the active checkpoint without generating or executing anything.
3. Prepare a separate candidate tokenizer/model migration route that preserves shared token rows and initializes new protocol rows. Do not promote it automatically.
4. Add a minimal protocol demonstration dataset with source/label metadata; proposals are examples, not executable instructions. Keep train/valid/test lineage separate.
5. Train only in an isolated candidate job after the dataset and checkpoint migration are reviewed; require schema-valid JSON, action allowlist correctness and refusal/unknown behavior on held-out prompts.
6. Wire host approval/rejection and independent verification into trace lifecycle. Only accepted + executed + PASS + evidence traces are exportable; execution remains disabled until OS isolation is proven.
7. Add end-to-end tests for unsupported tokenizer, malformed JSON, extra keys, unknown action, unsafe arguments, host rejection, pending approval, trace corruption, and training export eligibility.
8. Expose a read-only `action_protocol_status` provider action and include the diagnostic in provider status. It checks protocol and full prompt character coverage without generation, trace writes or execution.

Current P0 is **started**: the read-only protocol diagnostic and provider status surface are implemented and tested. The active checkpoint still cannot produce valid JSON proposals because its tokenizer lacks required protocol characters; the decoder remains fail-closed. Host approval/verification closure and normal chat integration remain open.

## 6. Resource and thermal guardrails

- Battery ~40°C is the point to begin reducing nonessential training/benchmark load; it is not a universal stop threshold for every internal thermal sensor.
- Battery 42°C: stop nonessential thermal test/inference and cool.
- Exterior/body 42°C: abort benchmark/test. Do not infer exterior temperature from generic internal thermal zones.
- No verified exterior sensor means exterior temperature is unknown. Missing/stale telemetry and Android thermal-status escalation must force conservative behavior.
- Sustained training should use CI/other host where available. On-device checks should be short, bounded, abortable and preceded by telemetry preflight.
- No long benchmark or full training is started by this plan.

## 7. Dashboard and Android distribution

- `dashboard/admin.html` remains the management surface for model/runtime, teacher candidates, learning jobs, promotion/rollback and advanced diagnostics.
- `dashboard/training-status.html` is the separate read-mostly status view. It shows live jobs, epoch progress, evaluation state, P0–P6 gates and links to management.
- The dashboard status is sourced from `/api/learning-jobs` and `/api/runtime`; it must show unavailable when an endpoint fails, not silently display zero.
- Android deployment target: `$HOME/storage/shared/DC-M_AI` (observed existing and empty at initial audit).
- Deployment is atomic and ownership-aware. If a destination file exists but is not known to be previously deployed by DC-M, preserve it and report a conflict. If the user has edited a managed file since the last deployment, preserve it and report a conflict.
- The dashboard is live only when served by the local DC-M server (default port 8878). Android copies are launch/portable assets; direct `file://` access cannot use same-origin APIs. `open.html` links to the local server endpoints.

## 8. Evidence / verification boundary

- Research papers support hypotheses and experimental controls, not the exact DC-M01 parameter values.
- Existing source/tests prove implementation contracts only where directly exercised; they do not prove model capability, thermal safety under sustained load, or GPU/NPU training.
- No new training job, checkpoint promotion, active config mutation, dataset split mutation or arbitrary code execution is authorized by this document.


## 9. Expected behavior forecasts (hypotheses to test)

| Change / condition | Expected benefit | Likely failure mode / counter-signal | Required observation |
|---|---|---|---|
| Lower LR from 1e-3 toward 3e-4 / 1e-4 | Smaller parameter updates; potentially fewer loss/gradient spikes on small data | Underfitting or slow convergence within a fixed token budget | Train/valid completion loss, gradient norm, exact task score, steps-to-threshold |
| Batch 1 or 2 vs 4 | Lower activation peak and potentially lower instantaneous heat; more frequent parameter updates | Higher gradient variance and more optimizer steps; Adam beta2 timescale changes in token terms | Tokens/update, tokens/second, gradient norm distribution, battery/body/internal telemetry |
| BPE/Unigram vs Byte | Shorter sequences for common code fragments and potentially lower recurrent/attention work | Rare identifier fragmentation, tokenizer transfer cost, changed output vocabulary and exact-match behavior | UTF-8 byte-normalized task score, sequence length distribution, OOV/UNK, memory and latency |
| Longer context with tiled attention | Bounded attention-score memory compared with dense score materialization | Compute remains quadratic in sequence length; tile/checkpoint overhead can dominate short cases | Peak allocation, wall time, backward parity, per-length throughput |
| Structured targets / span objectives | Better supervision for syntax units and semantic structure | Task mixture interference and overfitting to templates | Per-task-family score, held-out family score, syntax validity, loss per objective |
| Synthetic visual data scale-up | More coverage of controlled scene grammar | Seed/template leakage; token loss improves without exact scene decoding | Unseen-seed exact structure, image→structure→render consistency |
| Effective Neuron / MoE specialization | Conditional computation or sparse state updates may reduce work for selective tasks | Router collapse, expert underuse, state drift, overhead exceeding compute saved | Expert utilization/entropy, task-family quality, energy/latency, state restore |
| Demo snapshot learning | Reuse verified action/observation/result sequences | Model memorizes traces or confuses prediction with observation | Independent scenario success, evidence attribution, revision correctness, retention ablation |
| Physical accelerator placement | Lower latency/energy only if transfer/setup costs are amortized | CPU fallback or transfer/sync overhead erases kernel gains | End-to-end latency, transfer/sync time, memory, power and thermal traces |

These are directional hypotheses, not performance promises. Promote a change only when the corresponding counter-signal is absent across independent seeds/windows and the full end-to-end metric improves.


## 10. 2026-11-15 live preflight snapshot

- Active checkpoint `checkpoints/dc_m01_tiny.pt`: tokenizer vocabulary size 26. Read-only `NativeActionDecoder.diagnose()` reports `TOKENIZER_PROTOCOL_UNSUPPORTED`; missing protocol characters include JSON punctuation and multiple ASCII letters. No generation, trace write, or execution occurred during this diagnostic.
- Thermal read-only snapshot: battery 35.3 °C; `sys-therm-0` device-domain reading 38.677 °C; CPU-domain max 44.4 °C; GPU-domain max 41.8 °C; SoC-other max 44.6 °C. `sys-therm-0` is not verified as an exterior/body sensor. No trustworthy exterior/body sensor was identified in this snapshot.
- This is a point-in-time reading, not a sustained trace or certification. No training or sustained benchmark was started. Because CPU/SoC sensors are already warm and exterior temperature is unknown, defer the full test suite and long evaluation; focused low-load tests are the current validation scope.


## 11. Detailed phase schedule and acceptance gates (master-plan alignment)

### P1 — Code curriculum Stage A–D

- **A:** Mix Python / Java / Rust from the start. Include language prediction and UTF-8 byte proportion in completion targets. Require per-language task correctness and language-label accuracy ≥90%, ≥100 examples per language, and two consecutive independent holdout windows.
- **B:** Add C / C++. Keep C++ label hidden; rotate one of Python / Java / Rust / C to unknown each mask round (Python → Java → Rust → C). Require ≥90% task correctness and label/unknown correctness for all five languages and every rotating mask fold, ≥100 examples per language/fold, and two consecutive windows.
- **C:** Reveal C++ label only after B passes. Require ≥95% task correctness and visible-label accuracy for all five languages, ≥100 examples per language, and three consecutive windows before raising hard-task proportion. Hold hard promotion if any window regresses.
- **D:** Add JavaScript / TypeScript and remove all language labels from prompts. Evaluate both blind language prediction and hard-code challenge; all items are hard difficulty. Report task and language-ID metrics for all seven languages and require at least two independent windows.
- Across stages, split by problem ID, template family and source/repository. Keep code correctness separate from language-label prediction; record macro-F1, unknown accuracy, confidence/calibration and error classes. Do not execute generated code until P6 isolation passes.

### P2 — Visual structured learning

SceneGraph v2 (LAYER / PALETTE / CONTOUR / REGION, references, z-order, visibility, opacity) → deterministic SVG renderer and v1 reader → seeded synthetic generator with exact labels/fingerprints → RGB rasterizer and structured target encoder → visual patch adapter into the same GRU/shared vocabulary head → gradient and masked-token/exact-sequence tests → unseen-seed/complexity holdout → image→structure→render cycle consistency → progressively add occlusion, multiple objects, adjacency/containment and natural contours. The current 12-train/4-validation, 3-epoch micro-smoke is only a pipeline smoke, not competence.

### P3 — Effective Neuron ↔ Native state bridge

Maintain CPU SoA/CSR reference and Dense parity → distinguish topology fingerprint from full-model manifest → define restore order for GRU weights, tokenizer, optimizer, Workbench, TaskTree and Effective Neuron state → connect GRU hidden state through typed adapters rather than conflating it with neuron state → host-validated memory proposals → record versions/evidence/budget/rollback → compare prompt-injected memory and native-state memory on identical tasks. Completion requires deterministic update, restore, rollback and resume.

### P4 — Natural language / evidence / demonstration snapshots

Build utterance generation, question understanding, intent/constraint extraction, semantic decomposition, ambiguity/prerequisite detection and response composition. For retrieved information, separate supported, contradicted, insufficient, source-conflict and time-sensitive states; preserve source, date, evidence and uncertainty. Treat retrieved page content as untrusted input. For demo learning, record observable goal/action/observation/result/evidence/state-delta—not hidden chain-of-thought. Start with one host-approved verified trace; deduplicate snapshots and reward verified quality/holdout improvement rather than snapshot count. Tune retention decay and storage cost only by ablation.

### P5 — Dynamic activation / topology / MoE

Calibrate thresholds per layer/channel/task → test structured sparsity/RigL-style updates on small hidden graphs against Dense reference → retain MoE as optional expert parameter bank → compare Dense / Effective Neuron / MoE / combined under same seed/data/compute → measure task quality, active density, edge visits, wall p50/p95, CPU time, memory traffic and energy/thermal. Dynamic topology is a distinct implementation gap; existing expert primitives do not prove it.

### P5 completion → DC-M v1.0 whole-project gate → P6

Before P6, freeze Active Path and Experimental boundaries; record complete model/tokenizer/dataset/curriculum/trace/topology/memory/config/code lineage; demonstrate restore/rollback; fix Dense/Effective Neuron/MoE baselines; run full regression, seed-fixed benchmarks, language/visual/semantic/action evaluations and resource profiles. Only after this first whole-project completion gate may P6 physical placement/backend/OS isolation begin. P6 then requires actual GPU/NPU dispatch proof, transfer/sync-inclusive end-to-end metrics, OS-enforced sandbox, adversarial filesystem/network/process/quota tests and the P0 blind code benchmark gate. P7 is the integrated release gate.

### Batch-size-dependent Adam β₂ hypothesis

The 2025 small-batch paper motivates preserving the second-moment half-life in *tokens*, rather than keeping β₂ constant when effective token batch changes. If the baseline has `β₂_base` and `T_base` trainable tokens/update, a first-order candidate is:

`β₂_new = β₂_base ** (T_new / T_base)`

This is a candidate for an isolated ablation, not a default applied to DC-M01. Measure actual non-padding completion tokens/update; sample count is insufficient. The study's LLM-scale JAX results do not prove the formula optimal for this GRU/SFT regime.


## 12. Cross-cutting architecture / context research (2026-11-15)

The master schedule remains authoritative. H-Net-inspired internal representation and Learning Signal IR are cross-cutting design contracts, not a new phase and not a claim that H-Net is already integrated.

- Canonical typed state keeps original source, observation, prediction, verification, evidence, relations and state transitions separate.
- Hierarchical abstraction may produce task/semantic frames at multiple resolutions; Markdown, JSON, tool schemas and UI are projections that must not overwrite canonical state.
- Host authorization, quotas, evaluator authority and workflow lifecycle remain explicit contracts.
- The seven Learning Signal IR kinds and their required scope/evidence/cap/floor/lifecycle fields are specified in docs/2026-11-15_architecture-and-context-replacement-audit.md.
- Existing reward, memory, workbench and context modules are mapped before any implementation is consolidated; no duplicate ledger or parallel workflow should be introduced.

## 13. Context retrieval / compression method comparison

The current implementation is a deterministic, tokenizer-aware path, not a learned semantic compressor. It combines lossless cleanup, exact paragraph deduplication, lexical overlap, protected paragraph selection, real-tokenizer budget trimming, a SQLite lexical index and gzip archive storage. These functions are different layers and should not be treated as one compressor.

Research candidates:
- FTS5/BM25 for first-stage history retrieval ranking.
- MMR after retrieval to reduce redundant results.
- Token-cost-aware sentence/paragraph selection for exact model input budgets.
- RECOMP-style extractive selection as a quality baseline.
- LLMLingua-2 / LongLLMLingua only as optional long-context candidates after measuring compressor overhead and device memory.

No candidate is declared superior for DC-M01 solely from published results. The 2026 Prompt Compression in the Wild study shows that compression gains depend on the break-even point between preprocessing and reduced model latency. Paired downstream evaluation is required. The full audit and acceptance matrix are in docs/2026-11-15_architecture-and-context-replacement-audit.md.

## 14. Architecture arrangement / placement audit

The current src/ tree already has canonical packages but still contains 73 root-level Python modules, large multi-responsibility files and compatibility/experimental paths. An AST snapshot identified static fan-in/fan-out candidates, but dynamic imports and external entrypoints mean that static counts are not deletion or migration authorization.

Immediate work is an ownership map, entrypoint map, compatibility/experimental inventory and import/runtime call graph. Physical reorganization and large-file splits remain at the P5 -> DC-M v1.0 completion gate, with per-hub public API, CLI, schema, checkpoint, Android distribution, tests and rollback impact plans.

## 2026-11-21 follow-up — P1-NCM planning dependency

This document's detailed tables and readiness statements describe the 2026-11-15 audit point; they are not silently rewritten as current runtime facts. The global plan now adds P1-NCM: train a multiscale residual-VQ codec, freeze it, then train a single-shared-GRU-compatible hierarchical generator, followed by model-controlled discrete corruption/scale policy learning from verified traces. The required data, holdout, resume, lineage, comparison and adoption gates are specified in the master plan and `docs/2026-11-15_ncm-semantic-tokenizer-integration.md`.

The presence of `NCMInferencePath`, semantic candidate-record utilities or HNetLite does not satisfy these gates. No NCM model source or run artifact is claimed as implemented by this planning update.
