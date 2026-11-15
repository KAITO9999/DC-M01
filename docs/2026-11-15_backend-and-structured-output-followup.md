# 2026-11-15 Backend and Structured-Output Follow-up

This addendum supersedes earlier "pending" statements in the 2026-11-15 acceleration and tool-demo notes where the work below has since been completed.

## 1. NNAPI research conclusion

The NNAPI NDK API is deprecated from Android 15, but the official migration guide does **not** say it has already been removed; AOSP states that the NNAPI HAL interface continues to be supported. The reason is primarily ecosystem and lifecycle, not a single broken API:

- Android's documentation says on-device ML advanced quickly (transformers, diffusion and rapidly changing runtime needs), while NNAPI was a system API whose vendor implementations and feature support varied by device.
- Google moved production recommendations toward an updatable LiteRT/TensorFlow Lite runtime and AICore for supported foundation-model workloads.
- Android explicitly warns that many future devices may execute through the CPU backend, and recommends migrating performance-critical workloads.
- NNAPI can partition graphs and fall back to CPU when a driver cannot compile or execute an operation. Even disabling fallback does not guarantee that every operation runs on an accelerator; CPU may still be selected as a primary executor for unsupported operations.

Therefore, directly implementing NNAPI as the primary compute path would preserve the exact uncertainty the user wants to avoid. It remains a possible legacy compatibility adapter, but it should be runtime-probed, treated as optional, and never be allowed to silently claim accelerator execution.

Preferred model-runtime route:
1. LiteRT 2.x CompiledModel as the modern deployment interface.
2. GPU accelerator through the LiteRT GPU path (Android OpenGL/OpenCL, depending on device/runtime).
3. NPU through a supported vendor delegate/runtime (Qualcomm QNN, MediaTek NeuroPilot, Samsung Exynos AI LiteCore, etc.).
4. Explicit CPU fallback only where the caller permits it and where metrics identify it as CPU.
5. Legacy NNAPI only as an optional compatibility path, not the default.

Qualcomm's LiteRT/QNN documentation lists Snapdragon 8 Elite Gen 5 (SM8850) among supported SoCs. The exact SoC of this handset could not be read from Termux (getprop is denied), so SM8850 support must not be treated as proof that this particular device has a compatible QNN path. The model also needs conversion and per-operation support validation; PyTorch GRU compatibility is not assumed.

## 2. OpenCL sidecar implementation

A device-level probe found:

- /vendor/lib64/libOpenCL.so exists (87,904 bytes).
- /vendor/etc/public.libraries.txt lists libOpenCL.so.
- Direct loading from the existing Termux/PRoot process is still constrained by its linker namespace.
- Android's uses-native-library manifest mechanism is specifically designed to request vendor libraries for an app targeting API 31+.

A new Android sidecar project was added at android/opencl-sidecar/:

- Kotlin foreground service starts a native OpenCL server.
- Manifest requests libOpenCL.so as optional, so the app remains installable if a device lacks it.
- Native server binds only an abstract Unix-domain socket.
- Each client is checked with SO_PEERCRED; only the installed com.termux app UID is accepted.
- Binary protocol is bounded to 4 MiB; vector size is capped at 65,536; matrix dimensions are capped at 256.
- Accepted operations are compiled-in probe, vector_add, and matmul only.
- No TCP listener, shell execution, filesystem access, or caller-supplied OpenCL source is exposed.
- The server requires an OpenCL GPU device. There is no silent CPU fallback.
- Accepted client sockets have a 10-second read/write timeout.

A Python client was added at src/foundations/compute/opencl_sidecar.py. It exposes probe(), vector_add() and matmul().

Verification:
- Native C++ source passes Termux Clang syntax checking with -std=c++20 -Wall -Wextra -Wconversion -Werror.
- Python protocol tests and static manifest/security tests pass.
- Android APK has **not** been built or installed. The current Termux environment lacks Gradle, JDK and Android NDK, and adb devices reports no connected device. A GitHub Actions workflow was added at .github/workflows/opencl-sidecar-android.yml, but it has not run because these changes are still local/uncommitted.
- This is a hardware-access bridge and primitive-compute proof path, not yet a complete GRU inference backend. Actual Adreno identity, GPU parity, latency, energy and thermal effects remain unmeasured.

Next OpenCL stage after APK build/install:
1. Probe the actual device/vendor/driver and confirm the reported device type is GPU.
2. Run vector-add and matrix-multiply correctness/performance checks against CPU reference results.
3. Add a batched GRU-sequence operation only after the primitive route is verified.
4. Compare end-to-end latency and power against CPU and existing Vulkan paths before registering it as an inference backend.

## 3. Generation policy: numeric decision head

A non-autoregressive policy head was added in src/ai/native/generation_policy_head.py and trained by scripts/train_generation_policy_head.py.

- It shares the TinyCharGRU recurrent representation and adds only a small LayerNorm + linear classification head.
- The base GRU is frozen during feature extraction; only the head is trained.
- Output classes are allow_repetition and prefer_progress.
- Low-confidence decisions fall back to the neutral balanced mode. The conservative artifact uses a 0.95 confidence threshold.
- This is policy selection, not a token penalty. It does not add repetition penalties or suppress ordinary repeated code/output.
- The model's existing emergency exact-cycle guard remains a separate last-resort boundary.

Dataset: 800 train / 100 validation / 100 test, with template-family isolation.

The preceding 6-epoch autoregressive SFT candidate job (train-20261115-020835-b737456c) reduced validation loss from 12.0034 to 0.8245, but still produced 0/100 exact action-block matches. Its checkpoint was not promoted. The classifier experiment below therefore tests whether a separate typed head can extract policy intent from the candidate GRU representation; it does not claim that the autoregressive model learned to emit correct actions.

Best candidate metrics:
- Validation: 100/100 correct, macro-F1 1.0.
- Test: 94/100 correct, macro-F1 approximately 0.9398.
- All six raw test errors were in the held-out repeat_template_expansion family. This is evidence of a paraphrase/generalization gap, not proof of broad semantic understanding.
- A 0.95 threshold gives 69/100 test examples accepted and all 69 accepted examples correct; the other 31 fall back to balanced. This is an exploratory selective-coverage diagnostic, not a calibrated guarantee. The threshold is deliberately conservative and still requires a fresh independent holdout before activation.

Artifacts:
- learning/candidates/generation_policy_head_v1.pt — 0.80 threshold diagnostic.
- learning/candidates/generation_policy_head_v1_conservative.pt — 0.95 threshold candidate.
- Both are bound by SHA-256 (d87d72579697dd47ce2fe852508ad0fe2bcc5e753932bea0b3d113efeaca8df0) to the unpromoted SFT candidate checkpoint learning/jobs/train-20261115-020835-b737456c/checkpoints/dc_m01_tiny.pt.
- The active checkpoint is the different 26-token source checkpoint (SHA-256 cd6d7b224bd2f36e7a2232c05c12f15e4162d97ad54460980df740cc173de88a). Its vocabulary contains digits and a small Japanese character set, but no ASCII alphabet; it cannot faithfully encode the English policy prompts used by this dataset. The candidate uses a 271-token hybrid byte vocabulary. The head is therefore **not connected to the active runtime** and must not be loaded against a different base checkpoint.
- No model checkpoint was promoted or overwritten.

The next learning improvement should diversify the train-side paraphrases and create a new family-held-out test set. The six failures show that a head can learn the existing demonstration templates without yet understanding unseen ways of expressing the same intent.

## 4. Structured, language-light code-answer representation

Added:
- src/ai/native/structured_code_answer.py
- scripts/prepare_structured_code_answer_demos.py
- tests/test_structured_code_answer.py
- data/demonstrations/structured_code_answer_v1/

The 30 authored examples contain:
- 18 train, 6 validation and 6 test rows.
- 10 template families with no family crossing splits.
- A typed task frame (input schema, constraints, expected-behavior IDs, acceptance-test IDs and stop-condition IDs).
- Candidate answer and reference answer in the input envelope.
- Numeric output IDs for verdict, difference kind, severity and patch operation.
- A stable code-node target, expected/actual evidence, patch value, corrected answer and verification IDs.

The target is machine-readable and avoids free-form explanatory prose as the primary answer. The code itself remains code text, as it must. The dataset is synthetic/CC0 and is data-only; no training or promotion was started from these 30 examples. This is intentional: the active checkpoint has only 26 tokens and no ASCII alphabet, while the more suitable hybrid-byte checkpoint is still an unpromoted candidate. LearningJobManager currently snapshots the active checkpoint as the sole training base, so a safe candidate-base path (with separate active-baseline and promotion checks) is needed before this dataset is trained on that candidate.

The planned 40 web-evidence examples remain pending. They should be built from real, source-cited material with provenance/licensing checks, rather than fabricating synthetic evidence and presenting it as real web results.

## 5. Recursive-improvement handoff and memory boundary

The model-facing memory action contract now requires plan-slot writes to contain:
- hypothesis
- baseline
- measurable metric
- test procedure
- rollback condition

Model scratch is stored in a separate model_scratch logical slot rather than the runtime's own scratch slot. It must be explicitly marked ephemeral with a 1–3 turn TTL, cannot overwrite an occupied slot, and can only be cleared through a separate inspection-confirmed action. Runtime scratch is preserved. The model can propose a plan, but it cannot directly mutate active weights, start arbitrary jobs, or promote checkpoints.

## 6. Remaining verification and open work

- Build the Android sidecar APK in CI and install it on the handset.
- Confirm the actual GPU identity/driver and run hardware OpenCL benchmarks.
- Add GRU-sequence kernels and a real inference adapter only after GPU correctness and end-to-end benefit are measured.
- Evaluate standalone LiteRT CompiledModel/QNN for the actual SoC and model operator set; do not assume the device is SM8850.
- Add a fresh paraphrase-held-out generation-policy dataset and only then consider runtime integration.
- Train and evaluate the 30 structured code-answer examples.
- Curate the 40 real web-evidence examples with sources.
- Re-run repository-wide dead-code/unused-import analysis after these additions. No broad source deletion was made without evidence that the implementation was unreachable or obsolete.

## 7. Emergency cycle-guard memory ceiling

The emergency repeated-cycle detector now rejects configurations whose retained history could exceed 65,536 tokens. The minimum generated-token threshold is also capped at 65,536. This keeps the last-resort guard memory-bounded even when a caller supplies extreme period/cycle values; ordinary repeated code remains unaffected unless it matches the existing exact-cycle conditions.

## 8. Official references checked

- Android NNAPI migration rationale and recommended replacement paths: https://developer.android.com/ndk/guides/neuralnetworks/migration-guide
- NNAPI deprecation warning and expectation that most future devices may use the CPU backend: https://developer.android.com/ndk/guides/neuralnetworks/
- NNAPI partition/compile/execute CPU-fallback behavior, including CPU operations even when fallback is disabled: https://developer.android.com/ndk/guides/neuralnetworks/#error-management-and-cpu-fallback
- AOSP note that the NNAPI HAL continues to be supported: https://source.android.com/docs/core/interaction/neural-networks/best-practices
- Android 12+ vendor native-library access and optional uses-native-library behavior: https://developer.android.com/guide/topics/manifest/uses-native-library-element
- LiteRT 2.x CompiledModel recommendation and Android CPU/GPU/NPU backend matrix: https://developers.google.com/edge/litert/overview
- LiteRT standalone NPU delegate overview and Qualcomm AI Engine Direct/QNN route: https://developers.google.com/edge/litert/android/npu/overview
- Google Play services LiteRT currently CPU/GPU, with NPU support marked as coming soon; standalone LiteRT is the NPU route: https://developers.google.com/edge/litert/android/play_services
- PyTorch-to-LiteRT conversion uses torch.export-compatible models; conversion parity must be verified before deployment: https://developers.google.com/edge/litert/conversion/pytorch/overview
