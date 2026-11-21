# 2026-11-15 — Acceleration, long-horizon learning, and generation-policy expansion

## Executive decisions

1. Keep CPU as the always-available reference and fallback.
2. Keep NNAPI only as an explicitly selected legacy compatibility adapter.
3. Continue the OpenCL route through a small Android app/native sidecar. Termux is blocked by Android's linker namespace from loading the vendor OpenCL library; copying vendor binaries into Termux is not the preferred fix.
4. Keep LiteRT GPU as a separate Android-app inference candidate. Its delegate can fall back to CPU when unsupported, but operator partitioning and end-to-end parity must be measured.
5. Qualcomm QNN/HTP is technically relevant to SM8850, but its current Maven artifacts carry Qualcomm AI Hub Model License terms. Do not download, bundle, or execute those artifacts until the user has independently reviewed and accepted the license and eligibility constraints.
6. Add a model-selectable repetition policy with prompt-level effects only. No logit or sampling penalties are introduced. The independent emergency exact-cycle watchdog remains active in every mode.
7. Use the new 1,000-example policy dataset as a controlled first skill exercise, not as evidence of general semantic understanding.
8. Long-horizon learning should be built around typed subgoals, verified execution traces, compact progress folding, and reusable skills. Avoid starting with unconstrained RL on the small GRU.

## Android compute research

### NNAPI deprecation

Google's official migration guidance says NNAPI was deprecated in Android 15. The stated rationale is ecosystem evolution: on-device ML has been advancing quickly, while the developer tooling/runtime path needed to evolve frequently. Google points developers toward updatable LiteRT/Play Services and AICore for supported generative-AI use cases.

This is not an official claim that NNAPI arithmetic is inherently inaccurate or that every NNAPI driver is broken. The implementation consequence is to keep NNAPI behind an explicit legacy flag and avoid using it as the preferred new backend.

Current device observation:
- probe_nnapi_devices() reports a reference CPU device, not an accelerator.
- The NNAPI executor's vector operations can verify compatibility, but do not establish a usable NPU route or GRU support.
- Device enumeration is not model compilation or execution proof.

### OpenCL on Adreno / Android

Current device observations:
- SoC/GPU discovery identifies Adreno 840v2.
- /vendor/lib64/libOpenCL.so, libOpenCL_adreno.so, and the Adreno OpenCL compiler are present.
- Termux clinfo reports zero platforms.
- A direct dlopen of /vendor/lib64/libOpenCL.so from Termux is rejected by Android's default linker namespace. The warning explicitly states the vendor library is not accessible to the Termux process namespace.

Android's native-library namespace documentation explains the boundary: vendor public libraries are exposed to apps only when declared through the uses-native-library manifest entry for apps targeting Android 12/API 31 or later. The Termux app's manifest cannot be changed by this project. Therefore the preferred fix is an Android app/native sidecar declaring libOpenCL.so as optional and exposing a narrowly scoped IPC bridge to Termux.

Do not copy vendor driver binaries into the Termux prefix as a default workaround. It risks dependency/version mismatches and bypasses the intended app namespace boundary.

The sidecar's first milestone should be deliberately small:
1. Load libOpenCL.so by its public soname inside the Android app process.
2. Enumerate platforms/devices and report actual vendor/device/version.
3. Execute one bounded vector-add kernel and compare against CPU.
4. Expose a local authenticated socket to the Termux UID only.
5. Add a Python client and CPU fallback.
6. Benchmark small vector, large vector, and batched matrix workloads with transfer/dispatch/readback included.

The sidecar is not yet implemented. Current code only classifies the Termux namespace failure precisely.

### LiteRT GPU and QNN

Google's LiteRT Android GPU guide documents both Google Play services and standalone LiteRT GPU delegate paths. The standalone route checks CompatibilityList; if the GPU delegate is unsupported, the documented fallback is CPU execution. This is a better-supported Android app route than trying to call vendor OpenCL from the Termux namespace directly.

Google's LiteRT Qualcomm page (last updated 2026-05-28) lists SM8850 / Snapdragon 8 Elite Gen 5 as a supported Qualcomm QNN HTP SoC. It documents Android SDK API 34 and NDK API 28 build requirements and support through the CompiledModel API. This confirms the SoC is in scope; it does not prove the current device firmware/runtime or a particular model will compile.

Qualcomm's older Android QNN delegate example uses qnn-runtime and qnn-litert-delegate. Maven Central currently exposes version 2.50.0 AAR artifacts for both. Their declared license is the Qualcomm AI Hub Model License, not Apache-2.0. That license grants use for application development, benchmarking, and object-code distribution as incorporated into an app, but includes age certification, prohibited-use categories (including education/vocational-training use cases), reverse-engineering restrictions, and other conditions. Do not add these dependencies until the user has reviewed the terms and confirms eligibility. The QNN adapter remains an optional planned route with CPU/LiteRT GPU fallback.

## Generation control and pathological-loop protection

### Runtime policy

GenerationPolicyController supports balanced, allow_repetition, and prefer_progress.

The model can request set_generation_policy through the existing bounded dcm_memory_actions channel. Host validation requires justification, evidence, and expected effect. The policy applies to subsequent turns only. It changes prompt conditioning, not logits, sampling probabilities, or repetition penalties. It cannot disable the emergency guard.

### Emergency-only loop guard

detect_pathological_cycle() detects only a long exact short-period token cycle. The default guard requires:
- at least 256 generated tokens,
- a short exact cycle of at most 10 tokens,
- at least 24 consecutive repeats of that cycle,
- no newline in the cycle.

It never changes token scores. It only stops generation after a high-confidence non-newline cycle. Repeated multiline code is exempt. The model exposes last_generation_stop_reason for diagnostics.

This is intentionally a last-resort defense, not a general anti-repetition decoder.

### 1,000 policy demonstrations

Generated dataset:
- data/demonstrations/generation_policy_v1/
- 20 task-template families × 50 variants = 1,000 examples.
- Train 800, validation 100, test 100.
- Each split has 50/50 allow_repetition and prefer_progress.
- Template families are held out between splits; family names and target labels are not included in prompts.
- Manifest records SHA-256, seed, source type, and split lineage.

The examples teach the model to choose a bounded generation policy, not to solve arbitrary code tasks. They are synthetic, controlled demonstrations, not 1,000 independent real-world tasks. A training config exists at configs/experiments/generation_policy_1000_v1.json; the model has not yet been trained on it.

## Long-horizon learning research and adaptation

The research points toward reusable structure rather than simply increasing token budget:

- HIPIF (2026): explicit subgoal decomposition plus folding completed subgoal histories to reduce long-context interference; hierarchical reflection and subgoal-oriented process rewards.
- HiPER (2026): separate a high-level planner from a low-level executor and assign credit at both levels.
- Strict Subgoal Execution (2025): separate reachable/admissible subgoals from unreachable ones and replay frontier/failure experiences.
- CodeSkill (2026 preprint): extract reusable multi-step coding skills from successful and failed trajectories and learn skill-level abstractions instead of optimizing only raw token sequences.

Adaptation for DC-M01:
1. Convert coding tasks into typed TaskFrame records: goal, constraints, inputs, expected behavior, acceptance tests, dependencies, and stop conditions.
2. Decompose each task into explicit subgoals with observable completion criteria.
3. Execute each subgoal through the existing host tools / virtual Linux boundary.
4. Store only verified tool traces: action, observation, result, evidence, state delta, model/checkpoint version. Do not store hidden chain-of-thought.
5. Fold completed subgoal history into a compact progress summary while retaining the active subgoal and unresolved dependencies.
6. Reuse successful/failed subgoal traces as skill candidates. Retain them only when independent holdout tasks show measurable utility.
7. Start with supervised action/trace learning and replay. Consider hierarchical RL only after stable subgoal boundaries, reliable outcome signals, and a sufficiently diverse execution corpus exist.

Expected scaling mechanism: reusable skills can reduce repeated search and shorten effective decision horizons. Gains may be superlinear when skills compose, but exponential improvement is not guaranteed; measure success rate, tool calls, recovery count, and wall time as task horizon and dependency count increase.

## Language-independent answer representation

A TinyCharGRU next-character model does not have a guaranteed grounded semantic representation. It can learn statistical structure, but current exact-match loss does not establish meaning understanding.

For coding tasks, prefer a structured intermediate representation over free-form prose:
- task frame (goal, constraints, inputs, expected behavior),
- typed operation / patch proposal,
- language-specific AST or syntax tree where a parser exists,
- test vectors and expected outputs,
- verification result and evidence,
- candidate answer versus reference answer,
- structured diff: missing operation, incorrect precondition, wrong branch, wrong output, or unnecessary duplication.

Training should present candidate answer + reference answer + structured difference + corrected answer. This makes the target more language-independent than asking the model to explain the correction in prose. Natural language can remain as an outer interface, but the internal supervision target should be typed and executable.

This is a design direction only; no semantic capability or AST-level learning result is claimed yet.

## Trimming / architecture review policy

The current repository already contains substantial experimental infrastructure. Avoid broad deletion based only on low import counts. Dynamic provider registries, CLI entry points, checkpoint loaders, plugin hooks, and test fixtures can be missed by static import scans.

Trim in this order:
1. Freeze the Active Path from docs/ACTIVE_PATH.md and docs/BACKEND_EXECUTION_MATRIX.md.
2. Build an import/call graph for production entry points and identify code loaded dynamically.
3. Find duplicated helpers, obsolete compatibility aliases, dead configuration fields, and stale documentation.
4. Remove only items with no active/dynamic/test references and no checkpoint/data compatibility role.
5. Run targeted tests, then full suite, compile checks, config validation, and git diff --check.
6. Preserve experiments and historical reports; move them to explicit experimental indexes rather than deleting evidence.

No broad source deletion has been made in this update. A full trim audit remains a separate phase.

## Source references

- Android NNAPI migration: https://developer.android.com/ndk/guides/neuralnetworks/migration-guide
- Android native-library namespaces: https://source.android.com/docs/core/permissions/namespaces_libraries
- Android uses-native-library: https://developer.android.com/guide/topics/manifest/uses-native-library-element
- LiteRT Android GPU delegate: https://developers.google.com/edge/litert/android/gpu
- LiteRT Qualcomm QNN / SM8850: https://developers.google.com/edge/litert/next/qualcomm
- Qualcomm Adreno OpenCL guide: https://docs.qualcomm.com/bundle/publicresource/80-NB295-11_REV_C_Qualcomm_Snapdragon_Mobile_Platform_Opencl_General_Programming_and_Optimization.pdf
- Qualcomm Adreno OpenCL Android guide: https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu
- Qualcomm AI Hub Model License: https://softwarecenter.qualcomm.com/api/download/software/licenses/ai_model_hub/v1/LICENSE.pdf
- QNN Runtime 2.50.0: https://central.sonatype.com/artifact/com.qualcomm.qti/qnn-runtime/2.50.0
- QNN LiteRT Delegate 2.50.0: https://central.sonatype.com/artifact/com.qualcomm.qti/qnn-litert-delegate/2.50.0
- HIPIF: https://arxiv.org/abs/2606.10507
- HiPER: https://arxiv.org/abs/2602.16165
- Strict Subgoal Execution: https://arxiv.org/abs/2506.21039
- CodeSkill: https://arxiv.org/abs/2609.33243

## SFT pipeline waste reduction (implemented and microbenchmarked)

The training path rebuilt token tensors from the same immutable prompt/completion rows on every epoch and padded random-length examples together. The following low-risk optimizations are now in the SFT path:

- Per-tokenizer LRU cache of encoded examples, keyed by row identity and content. It invalidates on row mutation and is capped at 64 MiB.
- Optional length-bucketed batches. New experiment configs use multiplier 8; legacy configs retain their prior ordering unless configured.
- Every sample is still visited exactly once per epoch; no rows are dropped or duplicated.

Measured on the actual 800-row generation-policy training split:
- First tokenization/tensorization pass: 0.5967 s.
- Cached repeat pass: 0.0034 s (173.21x faster for this sub-operation, not the whole training job).
- Cache occupancy: 11,175,800 bytes / 64 MiB; 800 hits, 800 misses, zero evictions.
- Length bucketing multiplier 8 reduced padding-only positions from 11,280 to 1,940 (82.8%). Total recurrent positions fell 1.397%; the approximate batch-max attention work fell 2.763%. Larger buckets improved the proxy only marginally, so multiplier 8 is retained to limit sorting overhead.

These are CPU preprocessing/padding microbenchmarks, not an end-to-end epoch speedup claim. Training throughput still needs a controlled before/after job benchmark.

## First 1,000-demo training run

- Job: train-20261115-020835-b737456c
- Config: configs/experiments/generation_policy_1000_v1.json
- Scope: 6 epochs, 800 training rows, 100 validation rows, no approved-teacher augmentation.
- Candidate checkpoint only; auto-promotion disabled and promotion freeze retained.
- Training/weight-mutation permission is isolated to the job-local feature-freeze file. The global feature-freeze config and active checkpoint are unchanged.
- At initial monitoring, the worker was active with no completed epoch yet. Final metrics and held-out 100-row test evaluation are pending.

## Training memory estimate correction

The first 1,000-demo run logged a forward attention estimate based on the configured 4,096-token context capacity even though the actual longest encoded training example was 849 tokens. Because the attention component scales quadratically, this inflated that component by approximately 23.3x (1,073,741,824 bytes versus approximately 46,131,264 bytes at batch 4 / four heads / float32).

A new SFT-specific estimator now measures actual encoded training-row lengths, passes the maximum batch sequence length to the existing structural estimator, records configured context capacity separately, and labels the estimate as forward-structure-only. It also reports the tokenization-cache occupancy. It does not claim to include autograd/optimizer peak memory. The already-running job imported the old code and retains its original estimate; subsequent jobs use the corrected estimator.

## Safe self-improvement handoff

The existing inspect_state model action now returns a host-authored capability contract alongside the logical-memory state:
- allowed logical-memory actions;
- available generation-policy modes and their prompt-only effect;
- the fact that the emergency exact-cycle guard cannot be disabled by the model;
- direct weight mutation and checkpoint promotion remain host-controlled;
- a self-improvement protocol requiring a falsifiable hypothesis, baseline, held-out metric, host-executed experiment, multi-metric comparison, and rollback condition.

The memory-action instruction tells the model to inspect this contract and record a bounded plan before proposing system changes. This does not give the model shell, arbitrary filesystem/network access, direct checkpoint writes, or authority to promote a candidate. The 1,000-demo policy dataset teaches one narrow decision skill; it does not yet train the full self-improvement protocol.

## Current-device probe snapshot

A fresh Termux-side probe returned:
- OpenCL: platform_count=0, device_count=0; vendor driver present at /vendor/lib64/libOpenCL.so, but dlopen fails specifically with Android default linker namespace not accessible. The reason is now exposed as vendor_driver_present_but_android_namespace_blocked.
- NNAPI: one device, nnapi-reference, type=cpu, driver version SCG38KDU1BZI9, feature level 1000008; accelerator_count=0; execution_verified=false.

This confirms neither Termux OpenCL nor NNAPI currently provides an Adreno/HTP execution route. It does not mean the device lacks an OpenCL driver or Qualcomm NPU hardware.

Clarification on freeze state: this training job did not edit configs/feature_freeze.json. That file already contains pre-existing uncommitted host changes enabling the GPU/NPU execution flags; those were preserved. The candidate-training permissions were applied to the job-local copy only, with model promotion still frozen. The current SFT worker itself is CPU-only.

## 2026-11-15 follow-up status

The initial 1,000-demo policy SFT run and the non-autoregressive policy-head experiment have now completed. The earlier statement that the full validation/test evaluation was pending is superseded by the measured results in docs/2026-11-15_backend-and-structured-output-followup.md. The same addendum records the OpenCL Android sidecar scaffold, NNAPI/LiteRT research conclusion, and current build/device-verification limits.

## 2026-11-21 peer-slot expansion and policy-learning follow-up

The existing shared-model duplex path is bounded fixed delegation. The target is a model-controlled peer-slot pool, not permanent foreground/background roles.

- Build: slot lifecycle/identity, baseline 2/minimum 2 ready, bounded dynamic add/remove, occupancy/context/KV accounting, typed inbox, cancellation/drain/recovery, resource admission and reward attribution.
- Cost: additive resident holding reward reduction for extra slots; verified attributable failure penalty multiplier 1.05. Keep success/correctness reward separate.
- Learn: task partition/merge and assignment first from offline traces; then slot add/remove and occupancy; then typed inbox insertion/consumption; then cost-aware integrated control. The model must learn when not to distribute work.
- Internal primitives: Toggle Notebook (independent ON/OFF reference items, not a mandatory schedule), Timer (monotonic elapsed/deadline observation), immutable read-only state snapshot (revision/hash-bound, no live mutation). These are separate from TaskTree workflow lifecycle.
- Current runtime support for arbitrary peer-slot expansion, minimum-two-ready guarantee, occupancy control and these primitives is not claimed.
