# DC-M01 execution queue

> This is a short-term queue and historical work log. The project-wide order is defined only by `docs/2026-11-13_master-implementation-plan.md`; track designs and durable rules live in their respective specification documents.

## 2026-11-21 priority alignment

1. **NCM initial-learning design is now P1-NCM, not a P4-only research item.** Implement the two-stage candidate route (multiscale codec → frozen-codec hierarchical generator) under the single shared-GRU constraint. H-NetLite remains a separate experiment and is not a substitute for NCM.
2. **Before NCM training:** preserve Byte/BPE and Stage-A baselines; establish family-held-out test data, source/license manifests, deterministic experiment identity, interruption/resume equivalence, candidate checkpoint restore/rollback and resource preflight. Do not infer these prerequisites are complete from the existence of HNetLite resume support.
3. **After codec validation:** freeze a candidate codec; compare shared-GRU hierarchical code generation and level-internal parallel/sequential candidates at matched data/token/compute budgets.
4. **Only after fixed-corruption baselines and replayable traces:** train a model-controlled corruption/scale/stop policy. Keep independent host evaluation and hard resource/permission limits.
5. **P4 keeps H-Net Byte/BPE segmentation and NCM↔H-Net interoperability**, not first-time NCM training. These require their independent baselines.
6. Documentation changes do not authorize training, checkpoint promotion, runtime/provider/profile changes or execution. Candidate implementation/training must be separately scheduled against the master plan and actual thermal/resource state.

## Active

1. **Resource/thermal-aware execution control** — complete telemetry/unknown-state handling and verified fallback for CPU/GPU/NPU scheduling. Battery temperature around 40 °C is a progressive-throttling reference, not a blanket user-space stop; Android thermal management remains authoritative. The generic device thermal zone is not a verified exterior/body sensor, so do not claim an automatically enforced 42 °C shell cutoff. Missing/stale accelerator or thermal telemetry must remain unknown and select the conservative path; GPU/NPU utilization availability and NPU execution readiness remain separately reported.
2. **[Implementation complete] Attention memory/compute optimization** — exact tiled/online-softmax computation is connected to the native TinyCharGRU path, with vectorized batch/head operations, causal/context-prior semantics, autograd, checkpoint-schema compatibility, and a dense/fused short-sequence path. See status below; performance evaluation remains item 3.
3. **Attention/runtime evaluation** — low-load parity, gradient, sequence-scaling and allocation-shape tests first; only then controlled benchmark with thermal abort. Compare the existing Python/Torch path with supported native/fused alternatives. Do not replace arithmetic code with Julia/C++/Rust solely because of language claims; require compatible tensor/autograd integration and measured end-to-end improvement.
4. **P1–P6 research-to-change audit** — search current high-efficiency implementations and official platform APIs; map each to DC-M01 source, compatibility, license, migration, tests and measurable acceptance criteria. Implement only low-risk improvements; isolate architecture/training migrations for explicit review. Subtracks: (a) H-Net-inspired internal-state/output-projection contract and Learning Signal IR; (b) package ownership/Active Path/Experimental map and measured import/call graph; (c) context retrieval/compression alternatives including FTS5/BM25, MMR, extractive selection, token-aware budget selection and learned compressors. Run paired holdout and end-to-end measurements before any replacement; major module moves/splits remain at the P5 -> DC-M v1.0 gate with per-hub impact review. See docs/2026-11-15_architecture-and-context-replacement-audit.md.
5. **P0 start (initial slice active)** — add read-only protocol diagnostics and provider status, then continue with tokenizer/checkpoint schema expansion and host approval/verification/trace closure. Normal chat autonomous selection and arbitrary code execution remain disabled until their separate gates pass.

## Ordering / constraints

- Attention blockification is added ahead of large training runs because it reduces peak score storage and improves scalability without changing learned parameter shapes.
- **Original 2026-11-15 queue scope:** this entry did not authorize full training, long benchmarks, provider restart, active profile mutation or checkpoint promotion. Later narrowly scoped authorization and outcomes are recorded in dated entries below; this old constraint does not grant new authorization for NCM training.
- Device thermal testing is opt-in and bounded. Battery temperature around 40 °C is the optimization/early-throttling reference; progressively reduce nonessential work as it rises, with stronger restriction by 42 °C. Handset exterior/device-body temperature may rise above 40 °C, but must never be intentionally driven beyond 42 °C: abort the test at or before 42 °C, on Android thermal-status escalation, or if required telemetry disappears. Confirm that the selected sensor actually represents battery or exterior/body temperature before applying these thresholds; CPU/GPU/SoC junction sensors need separate domain-specific limits. The actual Android thermal controller remains authoritative.
- P1/P2/P3/P4/P5/P6 dependencies and gates remain as defined in `2026-11-13_master-implementation-plan.md`; this queue does not mark any phase complete.

## Thermal-threshold refinement (historical queued proposal; superseded by 2026-11-16 adaptive policy)

- Battery: use approximately 40 °C as an early thermal-budget reference; progressively reduce nonessential concurrency/work. Continue stronger throttling as battery temperature approaches 42 °C rather than applying a user-space temperature-only stop; the Android thermal manager remains authoritative. Critical resource pressure and low storage remain hard stops.
- Handset exterior/body: permit a controlled rise above 40 °C, with 42 °C as the hard maximum. Abort before/at the boundary; do not continue a benchmark or training run to collect more data after reaching it.
- Sensor semantics: keep battery, exterior/body, CPU, GPU, NPU and other SoC/junction readings separate. Never infer exterior temperature from a generic maximum of internal thermal zones. If the phone exposes no trustworthy exterior sensor, use a conservative user-observed/body-temperature guard or omit claims that the exterior limit was measured.
- Recovery: resume nonessential work only after the relevant temperature has fallen below its recovery threshold with hysteresis; missing/stale telemetry or Android thermal-status escalation keeps the conservative state.
- Validation: add threshold-boundary tests at 39/40/41/42 °C, missing-sensor and stale-sensor tests, and a bounded on-device check with immediate thermal abort. Keep these tests separate from long training/benchmark runs.
- Battery-side progressive throttle and Android Thermal API wiring are implemented; exterior/body sensing remains unverified, so no measured handset-body cutoff is claimed.

## Status

- CPU cooperative thread budget: implemented and focused regression passed (95 tests in the previous execution). It is not an OS CPU-time quota.
- Cross-device thermal/load policy: request-time control is now integrated into the Native TinyCharGRU provider. `ResourceAwareExecutionController` samples on `chat` and `propose_action`, updates the shared `CPUThreadBudget` admission cap, and lets active slots drain before enforcing a lower cap. Sampling errors/missing signals preserve the previous cap and remain explicitly unknown. This is cooperative admission control only: it is not an OS CPU quota and does not dynamically reconfigure PyTorch/native thread pools. `WorkloadAwareScheduler` and `ComputePlacementPlanner` now accept a resource snapshot; per-backend thermal/load limits remove throttled backends before selection, and failed accelerator execution can fall back only after rollback and only when CPU remains unthrottled. Shared SoC heat throttles GPU/NPU while preserving CPU reference work unless CPU-local heat/load is itself unsafe. GPU/NPU utilization availability remains partial (KGSL GPU probe; NPU unknown). Current read-only sample: device 40.6 °C, battery 37.7 °C, CPU 44.8 °C, GPU 42.6 °C, SoC-other 44.0 °C; CPU allowed, GPU/NPU throttled, worker admission 2/4. No sustained thermal/load benchmark was run.
- Attention: exact tiled/online-softmax attention is implemented in `src/ai/native/attention.py` and connected to the parameter-free TinyCharGRU attention path. Large score matrices use query/key tiles with activation-checkpointed backward; low-precision K/V are cast per active tile rather than copied as full FP32 sequences. Small workloads use the dense path; PyTorch SDPA is preferred off CPU, while the CPU reference keeps its parity-preserving matmul/softmax path. Causal/context-prior behavior, low-precision parity, autograd, cached/full generation parity, and checkpoint parameter-shape compatibility passed 36 focused tests. Ruff, compileall and diff checks passed. No sustained performance/thermal benchmark has been run; runtime evaluation remains active.


## 2026-11-15 P1–P6 research audit, dashboard and P0 start

- Added `docs/2026-11-15_p1-p6-training-research-and-p0-plan.md` with the current training Active Path, source/data boundaries, literature-backed parameter sweep design, P0–P6 readiness map, thermal guardrails and predicted failure modes.
- Added `dashboard/training-status.html` as a read-mostly P0–P6/job progress page. The existing `dashboard/admin.html` remains the management surface.
- Added `src/dashboard_deployment.py`; dashboard startup now atomically deploys `admin.html`, `training-status.html` and `open.html` into the existing Android `DC-M_AI` folder. It records hashes and preserves unmanaged or user-modified destination files.
- Added `action_protocol_status` to the Native provider. It checks tokenizer coverage for the JSON protocol and full prompt without inference, trace writes or execution; provider status includes the diagnostic.
- Focused tests cover diagnostic no-side-effects, provider status, deployment idempotence, updates, and preservation of user-owned files. This does not promote a checkpoint or enable execution.
- Research/implementation details: `docs/2026-11-15_p1-p6-training-research-and-p0-plan.md`.


## 2026-11-15 resumed implementation state

This section records the user-authorized continuation and supersedes the older statement that no H-Net training was authorized. Authorization is limited to the isolated HNetLite two-epoch candidate; it does not authorize promotion, active-checkpoint replacement, or unrelated long benchmarks.

- **HNetLite warmup:** the original attempt stopped with epochs_completed=0 at the resource guard before completing a training epoch. The current warmup config is embedding 32 / hidden 32, batch 4, 1,536 byte-token context, two epochs, CPU threads 2. The old run directory/report is preserved. Do not overwrite it.
- **Checkpoint recovery:** scripts/train_hnet_lite.py now saves a candidate checkpoint immediately after each completed training epoch and before validation. --resume restores the same stage only when dataset hashes, model config, training signature, optimizer state and RNG state match. --initialize-from loads model weights into a new stage with a fresh optimizer, enabling later curriculum stages without pretending they are same-dataset resumes.
- **Thermal gate:** current last observed sample was battery 39.3 °C, generic device 43.1 °C, CPU 45.9 °C, GPU 44.2 °C and SoC-other 45.1 °C. The generic device sensor is not verified as exterior/body temperature. No HNet training is running. Historical state before the adaptive-throttle correction; the 40 °C battery stop was subsequently removed.
- **Code-intent final stage:** scripts/prepare_code_intent_dataset.py and focused tests were added. It accepts local CodeXGLUE code-to-text train/valid/test JSONL, samples by three heuristic complexity bands, deduplicates normalized code, rejects repository split leakage, randomizes training rows, repeats each training example 1–3 total occurrences, never repeats valid/test, preserves provenance, and caps prompt+completion at 1,450 bytes. The last prompt instruction asks for concise abstractive synthesis while preserving behavior-critical details. This is a prompt instruction, not a trained RECOMP model.
- **Dataset/license gate:** CodeXGLUE is under C-UDA computational-use terms, not an open-data license. No external dataset was downloaded and no candidate dataset was generated. Do not redistribute the derived dataset; review any later model-weight distribution separately.
- **Context path:** FTS5/BM25 and second-stage MMR are integrated in Markdown history retrieval. Sentence-level MMR selection is now an opt-in context_selection_strategy="sentence" path; paragraph remains the compatibility default pending paired downstream quality/latency evidence.
- **Demonstrations:** the demonstration route defaults to recording learnable examples; the explicit no-learning option remains available. A retrieved demonstration can still be used as reference when learning is disabled.
- **Media path:** local image/video attachments route through FFmpeg normalization/scene-aware keyframes into the existing Qwen Vision provider; media analyze PATH [--prompt TEXT] exposes the same path from CLI. FFmpeg/ffprobe calls are non-interactive and protocol-limited to file,pipe. This is sparse keyframe analysis, not continuous video understanding.
- **Verification:** code-intent dataset tests 3/3, media/dashboard vision tests 8/8 plus media CLI tests 2/2, and context compression/selection tests passed in focused runs. HNet checkpoint-resume/initialize-from tests were added but must be rerun after cooldown. No real two-epoch training, real-video decode benchmark, dataset download, or checkpoint promotion has occurred.

### Next execution order

1. Wait for device cooldown; rerun HNetLite focused tests, including pending-validation recovery and new-stage initialization.
2. When the battery and Android thermal state have sufficient margin, run the isolated two-epoch HNetLite warmup into a new retry directory; preserve the old failed report.
3. During/after warmup, complete the remaining low-risk tests and update the architecture ownership/Active Path map.
4. Acquire the CodeXGLUE source only after confirming storage headroom and accepting C-UDA's computational-use-only scope; generate the code-intent candidate and inspect its difficulty/provenance distribution.
5. Run code-intent as the final auxiliary stage from the HNetLite candidate using --initialize-from; do not promote without held-out evaluation.
6. Keep RECOMP-style abstractive prompting as the final instruction/phase. Do not claim RECOMP's trained-compressor performance from this prompt-only adaptation.



## 2026-11-16 handset thermal calibration follow-up

- Read actual /sys/class/thermal/thermal_zone*/trip_point_* data on the connected handset. CPU and GPU zones expose a lowest passive trip around 105 °C; MDMSS/SoC auxiliary zones expose passive trips as low as 102 °C. These are kernel cooling trip points, not recommended operating temperatures. The generic sys-therm-0 zone reports passive trips at 40/78/80 °C and critical at 90 °C, so its 40–55 °C conservative soft curve is retained. No trustworthy exterior-skin sensor was identified; the device label remains a generic thermal-zone maximum, not a measured body temperature.
- Loosened only the internal compute-domain governor curves with margin to the observed kernel trips: CPU 70–95 °C; GPU/NPU 65–90 °C; soc_other 65–90 °C. These are progressive cooperative admission/fallback curves, not hardware temperature limits. The curves now interpolate linearly between points instead of jumping abruptly at each threshold. At the time of this historical calibration entry, the HNetLite 40 °C battery early-stop was still enabled; this was superseded by the adaptive-throttle correction dated 2026-11-16 below.
- soc_other now has a separate curve and penalty rather than inheriting the generic device 40–55 °C curve. This prevents a brief 53 °C modem/DSP-related sensor peak from nearly eliminating GPU/NPU admission while still reducing admission as those zones approach their own trip margin.
- On the current idle/light-sampling snapshot the observed range was battery 36.7–36.8 °C, CPU 47.9–60.8 °C, GPU 44.2–46.9 °C, soc_other 45.9–53.5 °C, generic device 40.55–41.18 °C. Resource pressure remained normal. The samples showed transient CPU/SoC variation over 2-second intervals.
- Android dumpsys thermalservice and getprop were denied from this Termux execution context; therefore Android Thermal Status/Headroom could not be independently queried here. The OS thermal controller remains authoritative. Do not claim a verified 42 °C exterior/body cutoff from these data.
- Historical stop conditions at the time of the first retry included battery >=40 °C. This was superseded by the adaptive-throttle policy below; critical resource pressure and free storage <4 GiB remain stop conditions.



## 2026-11-16 HNetLite thermal-limited warmup result

- Task ID: d025e26dbbc54b4b; environment current (Termux-backed shared home); runtime 265.34 s. The retry output is learning/experiments/hnet_lite_code_warmup_retry_20261116. The earlier 2026-11-15 failed run remains untouched.
- Epoch 1/2 completed over 595 training rows and 284 validation rows. Metrics: train loss 4.3211926; validation loss 3.7442069; validation compression ratio 16.2671; validation supervised tokens 93,070. Checkpoint phase is epoch_validation_complete.
- Epoch 2 reached batch 10/149 but stopped at the next resource guard when battery reached 40.0 °C. Report status is safety_stopped; task exit code 2 is the script's expected non-completed-run exit. epochs_completed=1.
- A valid candidate.pt exists (610,859 bytes; SHA-256 8f14398c1d5598cc334f9166a32d282c386b7100a2c40a97686eb1f8513db6e2). Loaded checkpoint confirms epoch=1, validation_pending=false, optimizer and RNG state present, and matching train/valid data hashes. Epoch-2 partial updates were not checkpointed and must not be counted as retained.
- At final inspection battery was 40.3 °C, CPU 58.9 °C, GPU 53.9 °C, soc_other 57.0 °C, generic device sensor 46.8 °C; resource pressure was normal, RAM available ~1.93 GiB, free storage ~23.32 GiB. This 40 °C stop behavior is historical and was superseded by the 2026-11-16 adaptive-throttle correction below. Resume the same stage from the copied adaptive candidate using --resume, not --initialize-from; do not promote the checkpoint.
- HNet warmup remains incomplete at 1/2 epochs. No checkpoint promotion occurred.


## 2026-11-16 adaptive CPU/thermal and Termux ↔ APK integration (current)

This section supersedes the earlier queued thermal-threshold policy where 40 °C or 42 °C acted as user-space stop gates. Temperature-only stop gates are not used for HNetLite warmup; progressively reduce parallelism and insert bounded cooldown delays instead. Critical resource pressure and free storage below 4 GiB remain hard stops. Android's own thermal manager remains authoritative.

- CPU allocation and CPU distribution are now independently configurable. HNetLite warmup uses allocation ratio 0.25 and distribution ratio 0.75; on the currently observed four-CPU Termux affinity set this means one active CPU-equivalent allowed to migrate across three CPUs. The script applies the selected affinity to existing process threads, newly spawned PyTorch workers inherit the main thread's affinity, and original affinity is restored at exit.
- The shared CPUThreadBudget/ResourceAwareExecutionController also accepts separate allocation and distribution ratios. Its affinity scope was exercised on-device and restored the original allowed CPU set. This is cooperative admission plus thread affinity, not an OS CPU-time quota.
- HNetLite now samples thermal telemetry at batch 1 and every 5 batches. Battery temperature progressively reduces torch thread count and adds up to one second of cooldown; CPU temperature and optional Android thermal status/30-second headroom further reduce load. Battery 40 °C is no longer a training stop gate.
- Android APK integration now starts two Termux-UID-restricted abstract local sockets: OpenCL GPU primitives and LiteRT NPU model inference. The same APK service exposes Android PowerManager thermal status/headroom; the Python resource snapshot reads it opportunistically and retains sysfs telemetry when the APK service is absent. No TCP listener is opened.
- LiteRT NPU path is NPU-only with bounded TFLite model/input frames and no silent CPU/GPU fallback. The handset identifier SCG38 maps to SM8850 / Snapdragon 8 Elite Gen 5; LiteRT lists SM8850 support and qualcomm_runtime_v81 as the matching runtime feature. The Qualcomm dispatch/compiler and QAIRT runtime libraries are not bundled yet, so NPU availability is not claimed until those binaries are packaged under their redistribution terms.
- Android build configuration now declares AGP 8.13.2, Kotlin 2.2.20, Gradle 8.13, JDK 17, API 36, NDK 27.2.12479018 and CMake 3.22.1. The GitHub Actions workflow installs these components and uploads a debug APK. It has not run: this working tree has no Git remote and no matching GitHub repository is connected.
- Focused Python suite: 87 tests passed; Ruff, py_compile, experiment JSON, AndroidManifest XML, whitespace and git diff checks passed. Kotlin/Gradle compilation and APK installation remain unverified because the Termux environment has no Kotlin/Gradle wrapper toolchain.
- The epoch-1 HNetLite checkpoint was copied byte-for-byte into learning/experiments/hnet_lite_code_warmup_adaptive_20261116; the original retry checkpoint remains unchanged. Adaptive epoch-2 resume task ID 06e58835a1b34430 is queued but the Termux task scheduler currently reports scheduler_paused=true; no new training batch has started.

## 2026-11-16 — user-authorized Stage A SFT start
- HNet Lite code warmup is complete at 2/2 epochs. Epoch 2 train loss 3.69237; validation loss 3.62595. The validated checkpoint remains in `learning/experiments/hnet_lite_code_warmup_retry_20261116/candidate.pt`.
- The user explicitly authorized proceeding to full learning. The next main-model stage is `configs/experiments/stage_a_code_only_v2.json` (20 epochs, batch size 4, 595 train rows, 284 validation rows), initialized from the local TinyCharGRU checkpoint `learning/jobs/train-20261115-020835-b737456c/checkpoints/dc_m01_tiny.pt` (SHA-256 `d87d72579697dd47ce2fe852508ad0fe2bcc5e753932bea0b3d113efeaca8df0`). Width expansion 32/64 → 64/128 and attention disable are explicitly enabled by this experiment's checkpoint-transfer settings.
- Dataset split hashes were rechecked against `manifest.json`: train `a793e191cede35be8e47b4d09ee21b1cf1f1bc1614f1773d33da9d0603a0d05e`; valid `e74c5e02022cf0f2a76204f6964534a7f9a7173f6dc8696b51e16a4c3f9720ca`. The source corpus publisher claims CC0/Unlicense, but individual upstream repository licenses have not been audited. Keep this corpus and resulting checkpoints local; do not upload them to GitHub or redistribute until license review is complete.
- SFT now uses the shared adaptive training-load policy: configured CPU allocation ratio 0.25, affinity distribution ratio 0.75, dynamic re-evaluation every five batches and before each REINFORCE step. Battery 40°C is a throttle boundary, not a stop. Critical resource pressure, free storage below 4 GiB, and Android ThermalStatus.SHUTDOWN remain hard stops. No candidate is promoted automatically.
- The generic `device` thermal zone is not verified as handset exterior temperature. No verified exterior sensor is available, so the requested 42°C shell-temperature ceiling cannot be claimed as automatically enforced; the controller reports exterior temperature as unknown.
- Planned output is isolated under `learning/experiments/stage_a_code_only_v2_adaptive_20261116/`; local artifacts remain ignored by Git.
- The host freeze gate also requires `model.student_training` and `model.weight_mutation`. `scripts/run_stage_a_sft.py` creates a temporary process-scoped copy of `configs/feature_freeze.json`, enables only those two features for the child SFT process, preserves the host/global policy, keeps promotion frozen, and deletes the override on exit.

## 2026-11-21 queue maintenance note

The former `Next execution order` under the 2026-11-15 resumed implementation state is a historical plan for that work period. It must not be read as the current project-wide execution order. Its completed and incomplete outcomes remain useful evidence; new task ordering follows the 2026-11-13 master plan with the P1-NCM update dated 2026-11-21.

No model training, tokenizer migration, checkpoint promotion or source implementation was started as part of this queue/documentation realignment.

## 2026-11-21 peer-slot / notebook / timer / snapshot priority

### Build track — implement first
1. Peer-slot registry/lifecycle: ready/idle/active/draining, baseline pool 2, minimum 2 unassigned idle slots in addition to active slots, bounded model-proposed add/remove, cancellation and recovery.
2. Slot occupancy/context/KV accounting, resource/thermal admission, typed inbox with provenance/trust/expiry/result state.
3. Reward attribution: additive resident holding reward reduction above baseline 2; verified attributable failure penalty multiplier 1.05. Keep correctness reward separate and test no double counting.
4. Toggle Notebook, Timer and immutable read-only composite snapshot without duplicating TaskTree/Workbench lifecycle.
5. Parity, race/deadlock/starvation, inbox trust, restore/integrity, thermal/resource and 1/2/3+ slot matched-workload tests.

### Learning track — overlap P1 when ready
1. Prepare common trace/evaluator and offline examples for task partition/merge and assignment (does not require dynamic slot execution).
2. Train task partition/merge and the choice not to parallelize first.
3. After peer-slot APIs and occupancy measurement exist, collect candidate traces for slot add/remove and occupancy choice.
4. After inbox schema stabilizes, train information insertion/consumption/expiry.
5. Train cost-aware policy with additive holding cost and 1.05 attributable-failure penalty.
6. Integrate slot count, occupancy, assignment and information insertion only after individual controls pass holdout.

Notebook/Timer/snapshot usage learning can follow their API stabilization and does not block initial NCM codec/generator learning. This is a plan update only; runtime workers, scheduler, reward ledger and notebook API were not changed here.

## 2026-11-21 clarification — idle floor
The required minimum is two **unassigned idle slots**, in addition to any active slots. It is not satisfied by counting active slots as ready capacity. If resources cannot preserve that idle floor, host admission control pauses new assignments and drains safely. The master plan §19–20 is authoritative for the target architecture and build/learning sequence.

## 2026-11-21 nonlinear curves and learning-readiness slice

1. Implemented isolated nonlinear pressure/duration/objective/assigned-occupancy primitives in src/foundations/execution/curve_policy.py.
2. ResourceFeedbackController now uses the nonlinear per-metric cost curve and exposes duration_seconds. Runtime call sites still need to supply measured duration; default zero preserves compatibility.
3. The assigned-interval helper is not yet wired to peer-slot/KV/memory/storage admission. Do not mark the occupancy policy globally enforced until this integration is tested.
4. The objective progress/regression helper is not yet connected to trusted per-example evaluator signals. Keep existing high-water progress reserve semantics and default SFT reward path unchanged.
5. Keep MoE opt-in: current paired numeric holdout evidence favors a parameter-matched dense FFN. Effective Neuron remains the CPU reference graph plus approved proposal bridge. The combined four-way experiment runner is still required.
6. Existing SFT CLI is blocked by the default feature-freeze. An isolated configs/feature_freeze_candidate_training.json profile now enables only student_training and weight_mutation for a process that explicitly selects it; promotion and autonomous tools remain frozen. The numeric 80/20 dataset is only a smoke test. The combined MoE+Effective Neuron+objective-shaped learning run is not yet ready. No training was started.

Focused tests are configured in .github/workflows/curve-policy-tests.yml. The workflow result, full suite, duration-callsite integration, peer-slot admission integration, and combined architecture ablation remain separate gates.

## 2026-11-21 NCM implementation and learning-start readiness

### Implemented source path (candidate-only)

- `src/ai/native/ncm_data.py`: UTF-8 JSONL provenance validation, required license/source/family metadata, per-split exact-text deduplication, pairwise family/source/text leakage rejection and corpus fingerprint manifest.
- `src/ai/native/ncm_models.py`: multiscale residual-VQ codec, nested level dropout, frozen-codec shared-GRU hierarchical generator, parallel/sequential within-level candidates, deterministic discrete mask/replace corruption and level-weighted loss.
- `src/ai/native/ncm_training.py`: separate codec and generator stages, frozen codec handoff, per-step atomic resume checkpoints, RNG/sampler state, corpus/config/code-revision binding, candidate-only artifacts and no promotion path.
- Configs: `configs/experiments/ncm/shared_gru_candidate.json` and `shared_gru_sequential_candidate.json`.
- Tests: `tests/test_ncm_data.py`, `tests/test_ncm_models.py`, `tests/test_ncm_training.py`. CI covers CPU PyTorch, split/provenance, codec/generator, and resume.
- The generator conditions on same-level corrupted discrete codes while the loss target remains the clean code sequence. Inference uses a discrete mask condition rather than silently omitting the same-level conditioning path.

### Added learning curriculum proposal

- Word-level spans first, then local phrase/clause/semantic spans, then mixed resolution.
- Within each level, answer-visible examples become more common when independently evaluated success is low; answer-hidden examples increase as success rises.
- Keep a non-zero answer-hidden floor, per-family smoothed host-evaluator success, and separate visible/hidden evaluation. Do not use model self-confidence as the scheduling authority.
- Span segmentation is sidecar metadata over the existing ByteTokenizer; no tokenizer IDs are changed. Japanese requires a versioned morphological segmenter or curated spans, not whitespace splitting.
- The proposal is documented in `docs/2026-11-15_ncm-semantic-tokenizer-integration.md` and linked from the master plan. It is not wired into training yet.

### Remaining blockers before a meaningful NCM run

1. **No suitable NCM corpus is currently present in Git.** The existing `data/train.jsonl` / `valid.jsonl` are the small numeric-response SFT smoke data and are not a general text corpus or a suitable NCM corpus. The Stage-A code corpus is separately scoped and its upstream per-repository licenses were not fully audited; do not silently reuse it for general text.
2. Select and document NCM corpus scope (language/domain/task families/sequence lengths), obtain sources with compatible licenses, then create family-and-source-held-out train/valid/test splits and hidden evaluator sidecars.
3. Complete the matched Byte vs BPE codec baseline and codebook-use/collapse diagnostics before selecting a codec.
4. Run the codec candidate, validate reconstruction/retention and freeze only a passing candidate. Then compare parallel vs sequential shared-GRU generator under matched compute and data exposure.
5. Keep fixed corruption and replay traces as the initial baseline. The model-controlled noise/scale/stop policy, duplex exploration, and H-Net↔NCM interoperability remain later experiments and are not blockers for the first codec/generator learning run.
6. The answer-visibility and word-to-local curriculum needs its own data transform, tests and ablation; it is a planned second axis, not already implemented by the NCM byte-code training path.

### Current verification boundary

NCM CPU CI run `44904783108` completed successfully at commit `fd6b9ca218ea891d187d35b0bb8fd4178c030f5c`. It passed:
- family/source/exact-text split and provenance validation, including the new source-overlap rejection;
- codec and shared-GRU generator tests;
- codec interrupted-resume equivalence;
- generator interrupted-resume equivalence with exact final state equality;
- the focused curve/peer-slot/state test job.

The new word-to-local and answer-visibility curriculum is documented only; no transform or scheduler is implemented yet. No real NCM training run, external corpus acquisition, codec selection, generator selection or checkpoint promotion has occurred.

### Candidate training entry points

Once a correctly scoped, licensed corpus and hidden evaluator sidecars exist, the codec stage can be launched with the following shape (replace the paths and revision with immutable run inputs):

```bash
python -m src.ai.native.ncm_training codec \
  --train-jsonl DATA/train.jsonl --valid-jsonl DATA/valid.jsonl --test-jsonl DATA/test.jsonl \
  --config configs/experiments/ncm/shared_gru_candidate.json \
  --output-dir learning/experiments/ncm/CODEC_RUN \
  --code-revision IMMUTABLE_GIT_REVISION
```

After codec validation, freeze the resulting candidate and run the generator stage into a separate directory with the same data split and code revision:

```bash
python -m src.ai.native.ncm_training generator \
  --train-jsonl DATA/train.jsonl --valid-jsonl DATA/valid.jsonl --test-jsonl DATA/test.jsonl \
  --config configs/experiments/ncm/shared_gru_candidate.json \
  --codec-checkpoint learning/experiments/ncm/CODEC_RUN/codec_candidate.pt \
  --output-dir learning/experiments/ncm/GENERATOR_RUN \
  --code-revision IMMUTABLE_GIT_REVISION
```

For bounded execution, use --max-steps N and later --resume with identical data/config/code revision. The pipeline refuses changed corpus/config/revision and writes only candidate artifacts. These are command templates, not executed runs.

## 2026-11-21 P0.5 status reconciliation

The build-track primitives listed above now exist and their focused tests pass:
- PeerSlotRegistry: idle floor, host-bounded proposal lifecycle, assigned occupancy/emergency cap, typed inbox, holding cost and 1.05 attributable-failure multiplier.
- DuplexTaskManager: slot lease, duration measurement, resource budget/usage feedback integration.
- ToggleNotebook, TimerController and ImmutableSnapshotStore: persistence and focused state/integrity tests.

Remaining P0.5 integration is narrower but material: the live DuplexTaskManager executor is still fixed-size; model-proposed slot changes are not connected to normal provider/tool-selection and host-approved executor reconfiguration; occupancy is not yet tied to concrete KV allocator and every physical RAM/SSD path; Notebook/Timer/snapshot are not yet exposed as a complete model-facing context API or learned from verified traces. Keep P0.5 partial, not complete.

The NCM candidate training path is independently ready to accept a correctly scoped corpus. P0.5's remaining model-controlled dynamic execution is not required to smoke-test the codec/generator pipeline, but any NCM run on peer slots must stay within the tested fixed executor/host limits.

