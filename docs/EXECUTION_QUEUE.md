# DC-M01 execution queue

## 2026-12-09 HMDLM replacement decision (CURRENT)

- HMDLM is the sole planned hierarchical masked-diffusion implementation. It directly replaces the former P1-NCM Residual-VQ codec/generator and retires the former HDLM / HC-DLM / H-CDLM comparison sweep.
- Current implementation specification: docs/2026-12-09_hmdlm-integration.md. Current global phase order remains in docs/2026-11-13_master-implementation-plan.md.
- H-Net remains a separate structural chunking candidate; H-Net/HMDLM composition is gated behind a stable plain-HMDLM baseline. GraphPlan owns hard dependencies; HMDLM only supplies soft token-position reveal priorities.
- The historical P1-NCM and HDLM-family entries below are retained as dated records, not executable/current tasks. Do not run their Residual-VQ, codebook, codec-freeze, or competing hierarchy experiments.
- NCMInferencePath has been renamed IterativeRefinementPlanner because it was only a deterministic prompt-refinement heuristic, not an NCM model. This utility is separate from HMDLM.


## 2026-11-29 Burn-first execution order (PLAN ONLY; supersedes earlier Burn/StarPU ordering)

**Decision:** construct the Burn execution path first; no Burn-vs-StarPU comparison is scheduled. Burn is the planned Rust tensor/kernel executor. StarPU/DARTS is deferred as an optional coarse task/data scheduler and is not a prerequisite.

1. B0 source/call-path/ownership audit starts immediately.
2. B1 isolated Burn CPU substrate is built alongside P1 common data/reproducibility work; it does not change the active Python path.
3. B2 ports stable Native operations one at a time, preserving Python as a correctness oracle/fallback.
4. B3 connects the stateful shared GRU after the P3 Native state/checkpoint contract is stable.
5. B4 adds device backends one at a time after CPU correctness; Android/Adreno is a separate real-device gate.
6. B5 adds autodiff/training and quantization only where supported; QAT is not assumed.
7. B6 promotes components individually after parity, restore, resource and end-to-end gates. Default-path replacement and OS isolation remain subject to P5→v1.0→P6.

Detailed sequence: `docs/2026-11-29_burn-first-native-execution-plan.md`. This is a schedule update only; no Burn source code or runtime has yet been implemented.

> This is a short-term queue and historical work log. The project-wide order is defined only by `docs/2026-11-13_master-implementation-plan.md`; track designs and durable rules live in their respective specification documents.

## 2026-11-29 unified architecture and immediate execution pointer (PLAN ONLY)

**Current next action:** complete the P0 protocol-capable candidate/trace gate. Current checkpoints remain unchanged; create a separate candidate lineage with the required structured-output vocabulary, strict schema validation, fail-closed tests and pending approval trace. Autonomous execution stays disabled. After P0 acceptance, proceed to P0.5 peer-slot foundation, then P1 common data/reproducibility gate.

**Do not advance these candidates ahead of their gates:**
- H-Net × HMDLM structural integration: plain HMDLM baseline first; H-Net Byte/BPE and chunk-boundary integration remain a later independent ablation.
- Burn: follow B0-B6 in `docs/2026-11-29_burn-first-native-execution-plan.md`; B0-B2 are allowed before P5→v1.0 because they build an isolated CPU path without switching defaults. GRU stateful integration and device/default-path promotion remain dependency-gated.
- StarPU/DARTS: deferred optional scheduler/data layer. No Burn-vs-StarPU comparison is planned; do not block Burn on StarPU. Consider it only if a later measured coarse scheduling/data-locality bottleneck justifies it.

HMDLM implementation and acceptance steps: `docs/2026-12-09_hmdlm-integration.md`; older H-Net/NCM execution notes are historical.
This queue pointer is documentation only; it does not authorize code, training, checkpoint promotion, runtime switching or arbitrary code execution.

## Active (integrated 2026-11-28)

1. **P0 — protocol-capable action boundary (not complete):** current main exposes explicit propose_action only; model_tool_selection_connected=false and action_execution_enabled=false. The vocab26 checkpoint lacks required JSON characters and fails closed. Preserve current checkpoints while building/testing a protocol-capable candidate.
2. **P0.5 — peer-slot build track (not present in current main):** DuplexTaskManager is a bounded fixed worker pool, not peer-slot. Implement slot identity/lifecycle, baseline pool 2 + minimum idle 2, bounded add/remove/drain/recovery, occupancy/context/KV accounting, typed inbox, separated holding cost/attributable x1.05 failure event, Toggle Notebook, Timer and immutable snapshot. Test races, stale/trust, restore, thermal/resource and 1/2/3+ slot matched workloads before dynamic slot policy learning.
3. **P1 common data gate (not complete):** current active data is a single numeric-string task family (80/20); establish source/license/provenance, family-disjoint train/valid/test, independent holdout, manifest/hash, deterministic run identity, resume equivalence, candidate restore/rollback and resource preflight before long training.
4. **SI-0 source-of-truth audit (parallel, low-load):** identify the actual reward:penalty 0:0 consumer and ownership of reward, progress, efficiency, resource cost and compute allowance. Reuse existing ledgers/controllers; do not change formulas before reproducing the path.
5. **SI-1/SI-2 foundations:** after SI-0, define host-owned VOC/ComputeAllowance separately from reward and add failure taxonomy to existing verified traces. Do not create another trace store or task lifecycle.
6. **P1 Code + HMDLM baseline:** after the common gate, establish Code Stage-A and reproduce HMDLM with joint token/hierarchy corruption, hierarchy-first then token prediction, and a paper-aligned bidirectional denoiser. Compare against ordinary MDLM and Byte/BPE token-level SFT under matched budgets. No candidate is automatically active.
   - **ProSeCo (PLAN ONLY):** after P1 common data/provenance/holdout gates, reproduce it as a separate masked-DLM self-correction candidate. Compare standard MDLM vs ProSeCo first; compare with HMDLM only as a separate denoising/correction ablation after the HMDLM baseline is stable. No checkpoint promotion or active-path change is authorized.
7. **P2 visual holdout + research audits:** complete meaningful SceneGraph/structure-render evaluation. PEA0/LE0/FA0 and Coconut/LaRA contract audits may run in parallel, but corpus creation and training remain dependency-gated.
8. **Cross-track experiments:** Coconut basic latent feedback → LaRA action-oriented iterative feedback comparison → Latent ECoT staged curriculum only if it adds measurable value; PEARL after verified visual tool trajectories; FlowAgent flow prior only after non-flow tool-planning baselines.
9. **P3 → P4 → P5:** close Native state bridge/full restore, then semantic/evidence/demo learning, then Dense/Effective Neuron/MoE matched ablations.
10. **P5 → v1.0 → P6 → P7:** whole-project structure/lineage/rollback/regression gate before physical backend/OS isolation work; finish with integrated quality/resource/security/release evaluation.
11. **P6 research (PLAN ONLY) — StarPU 1.5.0 DARTS:** evaluate data-first task unlock, data-locality-aware prefetch/transfer overlap and future-use-aware eviction against existing DC-M task/placement/resident-memory path. StarPU's internal worker scheduling must respect the ResourceBudget envelope and must not reintroduce model-facing single-backend selection or override model task intent. Reuse DC-M logical identity/PlacementLedger/ResidentMemoryStore; adapter only after P5→v1.0 gate. No Android/Qualcomm NPU support is assumed.
12. **P6 research (PLAN ONLY) — staged Burn migration:** keep PyTorch as reference/training fallback; prototype CPU inference first, then GRU state/checkpoint parity, autodiff/QAT, existing wgpu device/queue sharing and Vulkan, then attention/MoE/visual modules. Integrate Burn devices under ResourceBudgetVector rather than exposing Burn Device selection as DC-M's policy. Current Burn official docs state QAT is not supported; do not count the QAT stage complete until the target version actually implements and passes parity tests. Promote each component only after matched quality, restore, memory and latency tests.
13. **Model-facing ResourceState + ResourceBudgetVector (PLAN ONLY):** expose CPU/GPU/NPU compute budgets, host/device memory, transfer/I/O, residency, generation, data location, pressure, model-attributable usage, soft headroom, burst reserve, cost rate and confidence. Remove single `selected_backend` as the model-facing decision primitive; the model adjusts computation plan, concurrency, granularity, precision, cache/prefetch and pause/defer behavior within Host hard ceilings. Reuse PlacementLedger/ResidentMemoryStore/ResourceGovernor; no duplicate placement or governor.
14. **QAT-aligned numeric benchmark feedback (PLAN ONLY):** add normalized/quantized model-facing ResourceState features for memory, transfer, compute, latency percentiles, throughput, occupancy cost and quality; fake-quantize the feature path with matching STE only in a separate ablation. Preserve raw measurements, units, sample counts and provenance. Do not quantize host safety limits or verified outcome labels. Keep resource-feature quantization separate from weight/activation QAT; current Burn official docs state QAT is unsupported.
15. **P6 inference-first replacement gate (PLAN ONLY):** compatibility is not a goal by itself. If both Qwen inference (including actual GGUF/IQ4_NL model paths) and Native shared-GRU inference load/run/restore correctly and are faster than the matched current paths, allow broad replacement of frameworks, executors, kernels, memory managers, schedulers and backend routing; keep only compatibility adapters that real consumers need. The Resource Budget Autonomy track's matched evaluation/rollback gate is additionally required before retiring the old single-backend selection path. Verify Qwen and GRU independently, then test co-residency/alternating/concurrent workloads. Compare matched model/weights/quantization/input length/batch/hardware and quality; include load/startup, transfer, sync and end-to-end latency, throughput, P50/P95/P99, peak RAM/VRAM, transfer bytes and sustained thermal/power. Require Qwen holdout quality/output integrity and GRU hidden-state/cache/full-sequence + checkpoint restore parity. Preserve raw benchmark evidence, model/checkpoint lineage and rollback, but do not retain a slower legacy runtime solely for internal compatibility.
16. **Resource Budget Autonomy (PLAN ONLY):** follow `docs/2026-11-28_resource-budget-autonomy-track.md` RB-0→RB-7. RB-0/RB-1 ownership/attribution audit can run alongside SI-0/P6 research. RB-2/3 establish per-domain budgets and model-facing ResourceState, RB-4 adds slow-rising scope-local occupancy cost through existing Learning Signal IR/VOC, Burn B0-B2 are constructed early; B3 follows the P3 state bridge; later device/promotion gates follow P5→v1.0→P6. RB-5 StarPU/DARTS is deferred and optional; RB-7 retires single-backend selection only after matched evaluation and rollback. Do not implement a second governor, resource ledger, or placement database.
17. **Cross-cutting replacement audit + source index (PLAN ONLY):** see `docs/2026-11-28_crosscutting-replacement-audit.md` and `docs/2026-11-28_research-sources-index.md`. Highest-value candidates are persistent Native Vulkan GRU execution, Adreno OpenCL verification for Qwen IQ4_NL, NumPy GRU CPU fallback comparison, exact context-token budget work reduction and model-facing data-access/placement features. ExecuTorch/Burn/Candle/StarPU remain candidate-specific; do not replace default paths before P5→v1.0/P6 matched-quality, restore, performance and rollback gates. No code/config/checkpoint/provider change is authorized by these documents alone.

**Parallel work allowed:** SI-0 and track-level license/source audits; P1 dataset curation; PEA0/LE0/FA0 contract audits; offline task-split/merge examples. Parallel work does not waive P0/P0.5/P1 gates for model training, autonomous execution or peer-slot dispatch.

## 2026-11-29 integrated architecture alignment (PLAN ONLY)

The cross-cutting design is recorded in `docs/2026-11-29_integrated-runtime-reasoning-architecture.md`; the master plan remains the only project-wide phase-order authority.

### INT-0 — source / ownership / compatibility audit
- Reuse the current owner contracts: Effective Neuron logical state, ResourceBudget/ResourceGovernor, PlacementLedger/ResidentMemoryStore, TaskTree, MemoryWorkbench and VerifiedToolTraceStore.
- Confirm upstream version, implementation, license, target devices and state/API compatibility before porting. No duplicate cache manager, scheduler, governor, workflow lifecycle or evidence store.

### INT-1 — H-Net / Mamba-3 / HMDLM comparisons

- HMDLM is the sole planned hierarchical masked-diffusion objective; no Residual-VQ codec or competing HDLM-family hierarchy is part of the current route.
- Reproduce a small bidirectional Transformer HMDLM reference first. Compare bidirectional Mamba / DiffuMamba-H as denoiser replacements under the same hierarchy labels, loss and reveal schedule.
- H-Net remains an independent structural chunking mechanism. Test H-Net/HMDLM composition only after the plain HMDLM baseline; preserve separate Structural Level and Priority Level semantics.
- GraphPlan owns hard task dependencies and execution readiness. HMDLM reveal scheduling is probabilistic and cannot authorize execution.
- Training waits for P1 common provenance, holdout, deterministic replay and resource gates. See docs/2026-12-09_hmdlm-integration.md.

### INT-2 — low-resolution cache / labelled snapshot similarity
- Add only a derived low-resolution candidate index over labelled snapshots. Keep canonical snapshots and typed evidence separate.
- Approximate similarity is discovery only. Require full state/model/checkpoint/schema/topology/conditioning/evidence identity and integrity before reuse or restore.
- Start with run-local ephemeral cache; persistent state reuse waits for the P3 full-state bridge, restore and rollback gate.

### INT-3 — LRT / DiffuPlan / CID reasoning
- Stage LRT latent refinement, DiffuPlan selective plan revision, and CID phase-1 asynchronous read-only tool intent separately before composition. Compare LRT against existing Coconut / LaRA / Latent ECoT candidates instead of stacking all latent refiners.
- Reuse TaskTree, MemoryWorkbench evidence, VerifiedToolTraceStore and ResourceBudget. Do not create a second workflow lifecycle or evidence path.
- Model emits typed tool intent/proposal; Host owns permission, approval, hard quotas and execution. Read-only tools first.

### INT-4 — delegated safe compute and fallback learning
- Compare local safe calculators with bounded delegate workers for suitable larger/parallelizable calculations and read-only work.
- Store request, input/output identity, tests, verifier, resource cost, worker outcome and fallback cause in existing TaskTree/verified trace contracts.
- Model-generated arbitrary code/shell remains blocked until P6 OS-enforced isolation, quota/cleanup/security and blind-code gates pass.
- Learn delegate-vs-local choice and fallback only from verified outcomes. Preserve accepted + executed + PASS + evidence eligibility for positive action training; do not turn unverified failure guesses into facts or positive samples.

### INT-5 — Effective Neuron logical activation / placement contract
- Define deterministic logical proposals under fixed IDs, topology/schema, model revision, seed and input; keep actual worker/device execution adaptive within Host hard limits.
- Map active neuron groups/subgraphs to coarse tasks, not one task per token/neuron. Retain dense reference, state identity and rollback.

### INT-6 — Burn × StarPU/DARTS integration
- Keep Burn as a tensor/kernel execution candidate, StarPU as the task/data runtime and DARTS as data-locality-aware scheduling. Effective Neuron remains the logical activation/state owner.
- Prototype Burn CPU parity and invocation through StarPU CPU codelets first. Device-buffer/queue interop and physical placement are later, P5→v1.0→P6-gated steps.
- Do not assume Burn QAT, Android or Qualcomm NPU support. Maintain the current runtime baseline until matched parity, latency, resource and restore tests pass.

### INT-7 — integrated evaluation
- Compare isolated components and composed variants on matched task families/seeds/compute budgets.
- Record task quality, latency/throughput, p50/p95/p99, peak memory, transfers/sync, active density, retrieval precision/false restore, tool-call precision, delegation/fallback success, thermal/energy, lineage and rollback.

This queue entry is a schedule alignment only. It does not authorize code changes, training, checkpoint promotion, provider/runtime replacement, autonomous tool execution or arbitrary code execution. All INT items remain PLAN ONLY pending their phase gates.

## 2026-11-28 Resource Budget Autonomy alignment (PLAN ONLY)

- The current `WorkloadAwareScheduler` / `ComputePlacementPlanner` implementation remains the historical single-backend baseline. It is not removed by this documentation update.
- Target model-facing contract is ResourceBudgetVector + ResourceState + model-owned compute plan. CPU/GPU/NPU remain independent simultaneous resource domains; `selected_backend` is not the model's policy action.
- Current ResourceGovernor occupancy is based on observed system-wide CPU/GPU/NPU utilization and sustained high-load duration; it does not yet measure DC-M-attributable occupancy. ResourceFeedbackController is post-execution budget scoring, not continuous occupancy accounting.
- Current ResourceAwareExecutionController is cooperative CPU worker/affinity control, not a general GPU/NPU budget or OS quota. NPU utilization remains unknown where the platform does not expose it.
- Ordinary occupancy cost should connect through existing REWARD_DECAY/resource-cost semantics, not be misclassified as a verified failure PENALTY. Do not alter correctness reward.
- This entry is a plan alignment only; no runtime path, API, model action, training, or default scheduler was changed.

## 2026-11-21 priority alignment (historical baseline; superseded by 2026-11-28)

1. **NCM initial-learning design is now P1-NCM, not a P4-only research item.** Implement the two-stage candidate route (multiscale codec → frozen-codec hierarchical generator) under the single shared-GRU constraint. H-NetLite remains a separate experiment and is not a substitute for NCM.
2. **Before NCM training:** preserve Byte/BPE and Stage-A baselines; establish family-held-out test data, source/license manifests, deterministic experiment identity, interruption/resume equivalence, candidate checkpoint restore/rollback and resource preflight. Do not infer these prerequisites are complete from the existence of HNetLite resume support.
3. **After codec validation:** freeze a candidate codec; compare shared-GRU hierarchical code generation and level-internal parallel/sequential candidates at matched data/token/compute budgets.
4. **Only after fixed-corruption baselines and replayable traces:** train a model-controlled corruption/scale/stop policy. Keep independent host evaluation and hard resource/permission limits.
5. **P4 keeps H-Net Byte/BPE segmentation and NCM↔H-Net interoperability**, not first-time NCM training. These require their independent baselines.
6. Documentation changes do not authorize training, checkpoint promotion, runtime/provider/profile changes or execution. Candidate implementation/training must be separately scheduled against the master plan and actual thermal/resource state.

## Ordering / constraints

- Attention blockification is added ahead of large training runs because it reduces peak score storage and improves scalability without changing learned parameter shapes.
- **Original 2026-11-15 queue scope:** this entry did not authorize full training, long benchmarks, provider restart, active profile mutation or checkpoint promotion. Later narrowly scoped authorization and outcomes are recorded in dated entries below; this old constraint does not grant new authorization for NCM training.
- Device load is managed by the current adaptive policy: progressively reduce parallelism and add bounded cooldown using domain-specific telemetry; temperature alone is not a blanket stop gate. Critical resource pressure, insufficient storage, missing/stale safety telemetry and Android thermal escalation remain conservative stop/defer conditions. Generic device/SoC sensors must not be presented as exterior/body temperature. Android's thermal manager remains authoritative.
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


## 2026-11-29 CID / editable-reasoning research addition (HISTORICAL RESEARCH; SUPERSEDED AS PRIMARY ROUTE)

> Superseded on 2026-12-02: CID/AP-MDM is not the current primary tool-execution route. Use GraphPlan + LLMCompiler mechanics + P-ReAct as recorded in the latest master-plan §23 and unified roadmap. This historical section is retained for research provenance only; do not treat it as an active implementation instruction.

- Add **Continuous Interaction Diffusion (CID)** as a research candidate for thought-time asynchronous tool access. CID's proposed Typed Cognitive Tensor separates Fact / Thought / Display channels and supports tool-intent detection, asynchronous tool execution while internal reasoning continues, and evidence-linked integration of returned facts. Treat the paper's architecture as a research reference, not a verified speedup or production-ready implementation.
- Position CID beside the existing Tool/Action boundary, MemoryWorkbench evidence, TaskTree planning, VerifiedToolTraceStore and ResourceBudget/ResourceState. Reuse those existing ownership and provenance mechanisms; do not create a second workflow lifecycle, evidence store, or permission system.
- Research questions: (1) whether CID's typed cognitive state can map onto NCM hierarchical representations; (2) whether AP-MDM can serve as the edit operator for thought-state revision; (3) how DiffuPlan-style target selection can localize revisions; (4) whether asynchronous tool latency can overlap useful NCM/Mamba-3 computation; (5) how to attribute tool-result usefulness, waiting cost, duplicate calls and stale evidence.
- Initial scope: read-only retrieval tools first. Side-effecting tools remain host-authorized, allowlisted and independently verified; model intent never grants execution permission.
- Evaluation: matched task/quality, tool-call precision/recall, unnecessary-call rate, time-to-first-useful-result, end-to-end latency, overlap ratio, stale-result rate, revision scope, evidence lineage, resource cost and recovery correctness. Compare sequential ReAct baseline, async CID-style baseline, and CID + AP-MDM editor.
- Dependency: research/prototype only; does not reorder the master implementation plan, activate autonomous tool selection, enable tool execution, change checkpoints, or authorize training. Promote only after source/code/license audit and a small read-only prototype with traceable host decisions.


## 2026-12-02 latest integrated route (supersedes prior tool-execution note)

- **Current route detail:** `docs/2026-12-02_unified-learning-and-runtime-roadmap.md`; global phase authority: `docs/2026-11-13_master-implementation-plan.md` (updated 2026-12-08).
- **Quantizers:** add BSQ / LGQ / LFQ as text-latent candidates alongside canonical NCM residual-VQ. Image-domain results are not text-transfer proof; compare quantizer transplant, light adaptation, strong retraining and from-scratch under matched text holdouts.
- **Compression ratio:** model may choose among supported r values; default r=16. Train across multiple r values. This is independent from NCM hierarchy.
- **NCM:** select the best fixed hierarchy and freeze it. Audit actual source before reusing any terminal/sufficiency predictor; official NCM does not document adaptive level early-exit. Fixed-depth fallback remains.
- **Fast BLT:** add Fast BLT as external reference and BLT-S fixed k=16 as first candidate. Freeze k initially; no adaptive speculation setting until the fixed baseline is evaluated.
- **Planning/runtime:** GraphPlan is canonical plan representation; import LLMCompiler task-fetcher/asynchronous DAG execution mechanics. Record rollback/revision in a versioned tree lineage. Use P-ReAct for diffusion-aware early dispatch; standalone serial ReAct is removed from the implementation route (baseline only if useful).
- **Write barrier:** during internal reasoning, allow calculation and read-only retrieval/inspection only. Queue writes as GraphPlan proposals and execute only after the explicit reasoning/commit boundary through Host validation/approval.
- **Training source links:** seven sources are listed in the integrated roadmap. They are audit candidates only; mixed-license rows and evaluation splits require filtering/provenance review.
- **Dependency order:** keep P0 → P0.5 → P1 common data gate. Representation/quantizer experiments follow P1 data readiness; hierarchy freeze precedes generator/policy learning; later promotion follows the existing P2–P7 gates.
- **Status:** schedule/documentation only. No model, checkpoint, active runtime, tool permissions or training behavior changed.

## 2026-12-08 Conversation History Snapshot Retrieval (CHSR; PLAN ONLY)

- Add a KV-independent approximate retrieval path over immutable conversation/decision/tool-event trees. Keep this separate from INT-2's low-resolution model-state snapshot discovery.
- Extend the existing MarkdownHistoryCache / shared Retriever / SQLite FTS5 path; do not create a parallel conversation store or manager. Keep canonical history/trace authoritative and derived indexes rebuildable.
- Rank by a measured combination of lexical, semantic/adapter-exposed representation, typed tree structure, intent/constraint, action-path and verified-outcome signals. Keep UTF-8 bytes, character count and exact tokenizer-fingerprinted token count separate. IDs are returned references, never retrieval keys.
- Record observable structured reasoning frames and tool/evidence traces only; do not assume hidden chain-of-thought or inaccessible activations can be captured. Present top candidates as read-only model-visible hints at a supported prefill/next-decision boundary; never auto-replay old tool calls or permissions.
- SQLite owns metadata/search indexes. Rust is optional for bounded descriptor/tree-comparison hot paths only after Python-baseline and end-to-end crossover measurement; current Rust control-plane integration does not imply a SQLite binding exists.
- Dependencies: typed trace/provenance + fingerprints, a labelled retrieval benchmark corpus, host read/write barriers, and fallback/abstention behavior. Design and acceptance gates: `docs/2026-12-08_conversation-history-snapshot-retrieval.md`. No source implementation or runtime behavior is changed by this queue entry.

## 2026-12-08 unified model / hierarchical DLM planning alignment (PLAN ONLY)

- Target one shared Native backbone/state for text, code, affective/literary expression, 2D image, realistic/anime 3D, video and modeling. Typed modality adapters/decoders may exist inside the same model; do not use loosely connected independent full models as the final architecture.
- Capacity stages: 20M text/code starting point → 350M main target → 1B maximum only when sustained handset measurements justify it. These are planned budgets, not current model sizes or completed capabilities.
- Do not force visual input/output into RGB16. Compare typed color/pixel/latent encodings with color-space/gamut/HDR/alpha metadata; pixel precision is separate from latent width. Video time/motion and 3D geometry/topology/material/pose remain typed structures.
- NCM is no longer assumed to be the final hierarchy mechanism. Compare NCM Residual-VQ with HDLM, HC-DLM and H-CDLM under matched P1 gates; Cola DLM is a continuous-latent/cross-modal architecture reference above the 1B initial budget. Preserve NCM as a comparator until a replacement passes.
- HC-DLM is the first research prototype priority for the 20M–350M text/code path; HDLM is the discrete hierarchy control; H-CDLM follows when reproducible code/assets are available. No model training, checkpoint change, active runtime replacement or new model implementation was started by this plan update.
